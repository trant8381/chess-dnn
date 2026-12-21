#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

void batch_and_ne(int numBatches, uint64_t *mask, uint64_t *batch,
                  float *result, cudaStream_t stream);