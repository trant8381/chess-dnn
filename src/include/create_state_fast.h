#ifndef CREATE_STATE_FAST_H
#define CREATE_STATE_FAST_H

#include "node.h"
#include <torch/torch.h>
#include <vector>

torch::Tensor createStateFast(const std::vector<Node *> &nodes,
                              const torch::Device &device);

#endif