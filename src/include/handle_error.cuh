#pragma once

#include <cuda_runtime.h>
#include <stdexcept>

inline void handleCUDAErrors() {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }
}