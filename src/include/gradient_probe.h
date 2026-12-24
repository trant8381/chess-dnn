#pragma once

#include "training_objective.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <ostream>
#include <torch/autograd.h>

// Uses autograd::grad rather than backward: does not accumulate parameter
// gradients or change the optimizer. Evaluation mode does not update BN buffers.
inline void probeGradients(DNN &model, const Eval &out,
                           const TrainingTargets &targets, int step,
                           const char *mode, std::ostream &log) {
  const auto policy = out.policy.view_as(targets.policy);
  const auto value = out.value.view_as(targets.value);
  const auto full = policyCrossEntropy(policy, targets, false);
  const auto legal = policyCrossEntropy(policy, targets);
  const auto mse = torch::mse_loss(value, targets.value);
  const auto named = model->named_parameters();
  const auto params = named.values();
  auto gradients = [&](const torch::Tensor &loss) {
    return torch::autograd::grad({loss}, params, {}, true, false, true);
  };
  const auto vg = gradients(mse);
  const auto illegalMass = (policy.softmax(1) * targets.legal.logical_not())
                               .sum(1).mean().item<double>();
  const auto saturation = value.abs().gt(0.99).to(torch::kFloat32)
                              .mean().item<double>();
  for (const auto &[objective, loss] : std::array{
           std::pair{"full", full}, std::pair{"legal", legal}}) {
    const auto pg = gradients(loss);
    std::array<std::vector<torch::Tensor>, 5> squares;
    for (size_t i = 0; i < params.size(); ++i) {
      const auto &name = named[i].key();
      const int group = name.starts_with("policyHead.") ? 1
                      : name.starts_with("valueHead.") ? 2 : 0;
      if (pg[i].defined()) squares[group].push_back(pg[i].square().sum());
      if (vg[i].defined()) squares[group == 0 ? 2 : 3].push_back(vg[i].square().sum());
      if (group == 0 && pg[i].defined() && vg[i].defined())
        squares[4].push_back((pg[i] * vg[i]).sum());
    }
    auto sum = [](const std::vector<torch::Tensor> &v) {
      return v.empty() ? 0.0 : torch::stack(v).sum().item<double>();
    };
    const double pTrunk = sum(squares[0]), pHead = sum(squares[1]);
    const double vTrunk = sum(squares[2]), vHead = sum(squares[3]);
    const double dot = sum(squares[4]);
    const double total = std::sqrt(std::max(0.0, pTrunk + pHead + vTrunk + vHead + 2 * dot));
    log << step << ',' << mode << ',' << objective << ',' << loss.item<double>()
        << ',' << mse.item<double>() << ',' << illegalMass << ',' << saturation
        << ',' << std::sqrt(pTrunk) << ',' << std::sqrt(pHead)
        << ',' << std::sqrt(vTrunk) << ',' << std::sqrt(vHead)
        << ',' << dot << ',' << total << '\n';
  }
}
