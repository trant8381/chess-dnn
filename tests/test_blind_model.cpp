#include "training_objective.h"
#include "replay_budget.h"

#include <torch/torch.h>

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void require_close(const torch::Tensor &actual, const torch::Tensor &expected,
                   const std::string &message) {
  require(torch::allclose(actual, expected, 1e-4, 1e-5), message);
}

void check_copied_collection(
    const torch::OrderedDict<std::string, torch::Tensor> &source,
    const torch::OrderedDict<std::string, torch::Tensor> &destination,
    const std::string &label) {
  require(source.size() == destination.size(),
          label + ": registered item counts differ");

  auto src = source.begin();
  auto dst = destination.begin();
  for (; src != source.end(); ++src, ++dst) {
    require(src->key() == dst->key(), label + ": registered item names differ");
    require_close(dst->value(), src->value(),
                  label + ": copied tensor values differ for " + src->key());

    if (src->value().numel() != 0) {
      require(src->value().data_ptr() != dst->value().data_ptr(),
              label + ": copied tensor aliases source storage for " +
                  src->key());
    }
  }
}

bool any_parameter_gradient(const DNN &model) {
  for (const auto &item : model->named_parameters(true)) {
    const auto gradient = item.value().grad();
    if (gradient.defined()) {
      require(torch::isfinite(gradient).all().item<bool>(),
              "gradient contains a non-finite value: " + item.key());
      if (gradient.abs().max().item<float>() > 0.0f)
        return true;
    }
  }
  return false;
}

void check_output_shapes_and_value_range(const Eval &result,
                                         int64_t batch_size) {
  require(result.initialized, "forward result is not initialized");
  require(result.value.defined(), "value output is undefined");
  require(result.policy.defined(), "policy output is undefined");
  require(result.value.sizes() == torch::IntArrayRef({batch_size, 1}),
          "value output has the wrong shape");
  require(result.policy.sizes() == torch::IntArrayRef({batch_size, 4672}),
          "policy output has the wrong shape");
  require(torch::isfinite(result.value).all().item<bool>(),
          "value output contains a non-finite element");
  require(torch::isfinite(result.policy).all().item<bool>(),
          "policy output contains a non-finite element");
  require((result.value >= -1.0).all().item<bool>() &&
              (result.value <= 1.0).all().item<bool>(),
          "value output is outside [-1, 1]");
}

void check_training_contract() {
  Sample position{};
  position.policy = {{0, 1.f}, {1, 0.f}};
  auto targets = makeTrainingTargets({position}, torch::kCPU);
  auto logits = torch::zeros({1, POLICY_SIZE});
  logits[0][2] = 1000;
  logits.requires_grad_(true);
  auto loss = policyCrossEntropy(logits, targets);
  require(std::abs(loss.item<double>() - std::log(2.0)) < 1e-6,
          "only legal logits enter the denominator, including zero-visit moves");
  loss.backward();
  require(logits.grad()[0][0].item<float>() == -.5f &&
              logits.grad()[0][1].item<float>() == .5f &&
              logits.grad().slice(1, 2).abs().sum().item<float>() == 0,
          "only legal moves get policy gradients");
  ReplayBudget budget(4);
  budget.add(3);
  require(budget.charge(8) && !budget.charge(8) && budget.drawn() == 8,
          "draw cap denies an entire unaffordable batch");
  budget.add(1);
  require(budget.charge(8) && !budget.charge(1) && budget.added() == 4,
          "new samples grant credits without resetting lifetime totals");
}

} // namespace

int main() {
  try {
    check_training_contract();
    Eval default_eval;
    require(!default_eval.initialized, "default Eval should be uninitialized");

    const auto options =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto input = (torch::arange(2 * 63 * 8 * 8, options).remainder(101) - 50.0)
                     .div(50.0)
                     .reshape({2, 63, 8, 8});

    DNN model;
    model->eval();

    Eval batch_result;
    {
      torch::NoGradGuard no_grad;
      batch_result = model->forward(input);
      check_output_shapes_and_value_range(batch_result, 2);

      for (int64_t i = 0; i < 2; ++i) {
        const auto single = model->forward(input.narrow(0, i, 1));
        check_output_shapes_and_value_range(single, 1);
        require_close(batch_result.value.narrow(0, i, 1), single.value,
                      "batched and single-position value outputs differ");
        require_close(batch_result.policy.narrow(0, i, 1), single.policy,
                      "batched and single-position policy outputs differ");
      }

      const auto repeated = model->forward(input);
      require_close(batch_result.value, repeated.value,
                    "eval-mode value forwards are not deterministic");
      require_close(batch_result.policy, repeated.policy,
                    "eval-mode policy forwards are not deterministic");
    }

    model->train();
    model->zero_grad();
    auto value_result = model->forward(input);
    require(value_result.value.requires_grad(),
            "value output does not track gradients");
    value_result.value.sum().backward();
    require(any_parameter_gradient(model),
            "value output has no gradient path to registered parameters");

    model->zero_grad();
    auto policy_result = model->forward(input);
    require(policy_result.policy.requires_grad(),
            "policy output does not track gradients");
    policy_result.policy.square().mean().backward();
    require(any_parameter_gradient(model),
            "policy output has no gradient path to registered parameters");

    DNN source;
    DNN destination;
    {
      torch::NoGradGuard no_grad;
      for (auto &buffer : source->buffers())
        buffer.fill_(2);
    }
    copyWeights(source, destination);

    const auto source_parameters = source->named_parameters(true);
    const auto destination_parameters = destination->named_parameters(true);
    require(source_parameters.size() > 0, "model has no registered parameters");
    check_copied_collection(source_parameters, destination_parameters,
                            "parameters");
    check_copied_collection(source->named_buffers(true),
                            destination->named_buffers(true), "buffers");

    for (const auto &item : destination_parameters) {
      require(item.value().is_leaf(),
              "copied parameter is not a leaf tensor: " + item.key());
      require(!item.value().grad_fn(),
              "copied parameter has a gradient function: " + item.key());
    }

    source->eval();
    destination->eval();
    {
      torch::NoGradGuard no_grad;
      const auto source_output = source->forward(input);
      const auto destination_output = destination->forward(input);
      require_close(source_output.value, destination_output.value,
                    "copied model value output differs from source");
      require_close(source_output.policy, destination_output.policy,
                    "copied model policy output differs from source");
    }

    auto source_before = source_parameters.begin()->value().clone();
    {
      torch::NoGradGuard no_grad;
      destination_parameters.begin()->value().add_(1.0);
    }
    require_close(source_parameters.begin()->value(), source_before,
                  "changing destination parameter changed source parameter");

    std::cout << "All blind DNN tests passed.\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Blind DNN test failure: " << error.what() << '\n';
    return 1;
  }
}
