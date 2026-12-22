#include "constants.h"
#include "expand_state.cuh"
#include "handle_error.cuh"
#include <cuda_runtime.h>

namespace {
__global__ void predictor_timeline_clock_anchor() {}

__global__ void predictor_expand_state(int count, const uint64_t *boards, const float *scalars,
                       float *output) {
  constexpr int binaryPlanes = HISTORY_BOARDS * 14;
  constexpr int scalarPlanes = INPUT_PLANES - binaryPlanes;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int plane = i / 64 % INPUT_PLANES;
  const int row = i / (INPUT_PLANES * 64);
  output[i] = plane < binaryPlanes
                  ? static_cast<float>(
                        (boards[row * binaryPlanes + plane] >> (i % 64)) & 1ULL)
                  : scalars[row * scalarPlanes + plane - binaryPlanes];
}
} // namespace

void predictorClockAnchor(cudaStream_t stream) {
  predictor_timeline_clock_anchor<<<1, 1, 0, stream>>>();
  handleCUDAErrors();
}

void expandStateBatch(int positions, const uint64_t *boards,
                      const float *scalars, float *output,
                      cudaStream_t stream) {
  const int count = positions * INPUT_PLANES * 64;
  constexpr int threads = 256;
  predictor_expand_state<<<(count + threads - 1) / threads, threads, 0, stream>>>(
      count, boards, scalars, output);
  handleCUDAErrors();
}
