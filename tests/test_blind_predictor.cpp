#include "checkpoint.h"
#include "node.h"
#include "predictor.h"

#include <torch/torch.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::unique_ptr<Node> makeNode(const std::string &fen) {
  return std::make_unique<Node>(nullptr, std::set<Node *>{},
                                Midnight::Position(fen));
}

void await(const std::shared_ptr<Request> &request) {
  require(request->future.wait_for(std::chrono::seconds(30)) ==
              std::future_status::ready,
          "request did not complete within the bounded wait");
}

void checkEval(const Eval &eval) {
  require(eval.initialized, "completed evaluation is not initialized");
  require(eval.value.device().is_cpu(), "value is not on CPU");
  require(eval.policy.device().is_cpu(), "policy is not on CPU");
  require(eval.value.scalar_type() == torch::kFloat32, "value is not float32");
  require(eval.policy.scalar_type() == torch::kFloat32,
          "policy is not float32");
  require(eval.value.numel() == 1, "value is not scalar");
  require(eval.policy.dim() == 1 && eval.policy.numel() == 4672,
          "policy is not a flat 4672-logit tensor");
  require(torch::isfinite(eval.value).all().item<bool>(),
          "value is not finite");
  require(torch::isfinite(eval.policy).all().item<bool>(),
          "policy is not finite");
  const float value = eval.value.item<float>();
  require(value >= -1.0f && value <= 1.0f, "value is outside [-1, 1]");
}

} // namespace

int main() {
  try {
    const torch::Device cpu(torch::kCPU);
    const std::array<std::string, 4> fens{
        std::string(Midnight::START_FEN), "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 b - - 0 1", "4k3/8/8/8/8/8/3P4/4K3 w - - 0 1"};

    // Prepare one deterministic checkpoint source and exercise both weight
    // publication paths against it.
    DNN source;
    {
      torch::NoGradGuard noGrad;
      for (auto &parameter : source->parameters()) {
        parameter.fill_(0.01);
      }
      for (auto &buffer : source->buffers()) {
        buffer.zero_();
      }
    }

    struct TempCheckpoint {
      std::filesystem::path path;
      ~TempCheckpoint() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
      }
    };
    const TempCheckpoint checkpoint{
        std::filesystem::temp_directory_path() /
        ("blind_predictor_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".pt")};
    saveNetworkCheckpoint(source, checkpoint.path.string());

    // Declaration order keeps every borrowed node alive on test failure.
    auto referenceNode = makeNode(fens[0]);
    std::vector<std::unique_ptr<Node>> nodes;
    std::vector<std::unique_ptr<Node>> drainNodes;
    Predictor published(cpu);
    Predictor loaded(cpu);
    require(published.device().is_cpu(), "published predictor is not CPU");
    published.publishWeights(source);
    loaded.loadCheckpoint(checkpoint.path.string());
    auto publishedRequest = published.enqueue(referenceNode.get());
    auto loadedRequest = loaded.enqueue(referenceNode.get());
    await(publishedRequest);
    await(loadedRequest);
    const Eval publishedEval = publishedRequest->future.get().asEval();
    const Eval loadedEval = loadedRequest->future.get().asEval();
    checkEval(publishedEval);
    checkEval(loadedEval);
    require(torch::allclose(publishedEval.value, loadedEval.value),
            "checkpoint and published weights produced different values");
    require(torch::allclose(publishedEval.policy, loadedEval.policy),
            "checkpoint and published weights produced different policies");

    // Concurrent submissions must all complete with independent output
    // storage. Nodes remain alive until every request has completed.
    constexpr std::size_t count = 12;
    nodes.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      nodes.push_back(makeNode(fens[i % fens.size()]));
    }

    std::vector<std::shared_ptr<Request>> requests(count);
    std::vector<std::exception_ptr> threadErrors(count);
    std::vector<std::jthread> submitters;
    submitters.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      submitters.emplace_back([&, i] {
        try {
          requests[i] = published.enqueue(nodes[i].get());
        } catch (...) {
          threadErrors[i] = std::current_exception();
        }
      });
    }
    for (auto &thread : submitters) {
      thread.join();
    }
    for (std::size_t i = 0; i < count; ++i) {
      if (threadErrors[i]) {
        std::rethrow_exception(threadErrors[i]);
      }
      require(requests[i] != nullptr, "concurrent enqueue returned null");
      require(requests[i]->node == nodes[i].get(),
              "request does not retain its submitted node pointer");
    }

    for (const auto &request : requests) {
      await(request);
    }
    std::vector<Eval> evaluations;
    evaluations.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      evaluations.push_back(requests[i]->future.get().asEval());
      checkEval(evaluations.back());
      auto serial = loaded.enqueue(nodes[i].get());
      await(serial);
      const Eval expected = serial->future.get().asEval();
      require(torch::allclose(evaluations.back().value, expected.value),
              "concurrent request returned another position's value");
      require(torch::allclose(evaluations.back().policy, expected.policy),
              "concurrent request returned another position's policy");
    }
    for (std::size_t i = 0; i < count; ++i) {
      for (std::size_t j = i + 1; j < count; ++j) {
        require(evaluations[i].value.data_ptr() !=
                    evaluations[j].value.data_ptr(),
                "requests share value tensor storage");
        require(evaluations[i].policy.data_ptr() !=
                    evaluations[j].policy.data_ptr(),
                "requests share policy tensor storage");
      }
    }

    const PredictorStatsSnapshot snapshot = published.stats();
    require(snapshot.positions == count + 1,
            "stats do not account for completed positions");
    require(snapshot.forwards > 0, "stats report no forward batches");
    require(snapshot.pending == 0,
            "stats report pending requests after completion");
    require(published.pendingRequestCount() == 0,
            "pending request count is nonzero after completion");

    // stop() must be idempotent, drain accepted work, and reject new work.
    std::vector<std::shared_ptr<Request>> drainRequests;
    for (std::size_t i = 0; i < 4; ++i) {
      drainNodes.push_back(makeNode(fens[i]));
      drainRequests.push_back(published.enqueue(drainNodes.back().get()));
    }
    published.stop();
    published.stop();
    for (const auto &request : drainRequests) {
      await(request);
      checkEval(request->future.get().asEval());
    }
    bool rejected = false;
    try {
      auto afterStop = published.enqueue(referenceNode.get());
      (void)afterStop;
    } catch (const std::logic_error &) {
      rejected = true;
    }
    require(rejected, "enqueue after stop did not throw std::logic_error");

    loaded.stop();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "blind predictor regression test failed: " << error.what()
              << '\n';
    return 1;
  }
}
