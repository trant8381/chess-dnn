#pragma once

#include "mcts.h"

struct TrainingTargets {
  torch::Tensor policy;
  torch::Tensor legal;
  torch::Tensor value;
};

inline TrainingTargets makeTrainingTargets(const std::vector<Sample> &batch,
                                           const torch::Device &device) {
  const auto n = static_cast<int64_t>(batch.size());
  auto target = torch::zeros({n, POLICY_SIZE});
  auto legal = torch::zeros({n, POLICY_SIZE}, torch::kBool);
  auto value = torch::empty({n});
  auto p = target.accessor<float, 2>();
  auto l = legal.accessor<bool, 2>();
  auto v = value.accessor<float, 1>();
  for (int64_t i = 0; i < n; ++i) {
    if (batch[i].policy.empty()) throw std::logic_error("empty self-play target");
    for (const auto &[index, share] : batch[i].policy) {
      if (index < 0 || index >= POLICY_SIZE || l[i][index])
        throw std::logic_error("invalid or duplicate self-play policy index");
      p[i][index] = share;
      l[i][index] = true;
    }
    v[i] = batch[i].value;
  }
  return {target.to(device), legal.to(device), value.to(device)};
}

inline torch::Tensor policyCrossEntropy(const torch::Tensor &logits,
                                        const TrainingTargets &targets,
                                        bool legalOnly = true) {
  if (!legalOnly) return -(targets.policy * logits.log_softmax(1)).sum(1).mean();
  const auto illegal = targets.legal.logical_not();
  auto logProb = logits.masked_fill(illegal, -INFINITY).log_softmax(1);
  // Avoid 0 * -Inf on illegal entries; legal zero-visit moves still compete.
  return -(targets.policy * logProb.masked_fill(illegal, 0)).sum(1).mean();
}
