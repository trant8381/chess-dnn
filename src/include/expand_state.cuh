#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

// Expand a packed batch directly into the network's contiguous NCHW input.
// Opt-in profiling marker; the analyzer matches this kernel in the Nsight
// trace.
void predictorClockAnchor(cudaStream_t stream);

void expandStateBatch(int positions, const uint64_t *boards,
                      const float *scalars, float *output, cudaStream_t stream);
