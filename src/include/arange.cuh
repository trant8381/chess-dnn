#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

void arange(int N, uint64_t *result, cudaStream_t stream);