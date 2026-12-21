#include "create_state_fast.h"
#include "arange.cuh"
#include "batch_and_ne.cuh"
#include "create_state.h"
#include "sq.cuh"
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>
#include <vector>

torch::Tensor createStateFast(const std::vector<Node *> &nodes,
                              const torch::Device &device) {
  const c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const long B = nodes.size();
  if (B == 0) {
    return torch::empty(
        {0, INPUT_PLANES, 8, 8},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
  }

  std::vector<decltype(StateFeatures::bitboards)> histories;
  std::vector<decltype(StateFeatures::scalars)> scalars;
  histories.reserve(nodes.size());
  scalars.reserve(nodes.size());
  for (const Node *node : nodes) {
    const auto features = encodeFeatures(node);
    histories.push_back(features.bitboards);
    scalars.push_back(features.scalars);
  }

  torch::Tensor batch =
      torch::from_blob(histories.data(), {B, HISTORY_BOARDS * 14},
                       torch::TensorOptions().dtype(torch::kUInt64))
          .to(device);
  torch::Tensor mask = torch::empty(
      {64}, torch::TensorOptions().dtype(torch::kUInt64).device(device));
  torch::Tensor binPlanes =
      torch::empty({B, HISTORY_BOARDS * 14, 8, 8},
                   torch::TensorOptions().dtype(torch::kFloat).device(device));

  uint64_t *maskPtr = mask.data_ptr<uint64_t>();
  uint64_t *batchPtr = batch.data_ptr<uint64_t>();
  float *binPlanesPtr = binPlanes.data_ptr<float>();

  arange(64, maskPtr, stream);
  sq(64, maskPtr, stream);
  batch_and_ne(B, maskPtr, batchPtr, binPlanesPtr, stream);
  torch::Tensor scalar_vals =
      torch::from_blob(scalars.data(), {B, 7},
                       torch::TensorOptions().dtype(torch::kFloat))
          .to(device);

  torch::Tensor scalar_planes =
      scalar_vals.view({B, 7, 1, 1}).expand({B, 7, 8, 8});

  return torch::cat({binPlanes, scalar_planes}, 1);
}