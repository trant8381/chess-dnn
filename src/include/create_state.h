#pragma once

#include "constants.h"
#include "node.h"
#include <torch/torch.h>

using namespace Midnight;

using History = std::array<Position, HISTORY_BOARDS>;

// All boards share the newest side-to-move perspective: our six piece
// planes first, then theirs, followed by the two repetition planes.
struct StateFeatures {
  std::array<uint64_t, HISTORY_BOARDS * 14> bitboards;
  std::array<float, 7> scalars;
};

History constructHistory(Node *node);
StateFeatures encodeFeatures(const Node *node);
torch::Tensor expandFeatures(const StateFeatures &features,
                             const torch::Device &device);
torch::Tensor createState(const Node *node, const torch::Device &device);
torch::Tensor createState(const std::array<Position, HISTORY_BOARDS> &boards,
                          const torch::Device &device);
