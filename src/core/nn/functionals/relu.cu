//
// Created by Bartosz Kasyna on 03.03.2026.
//

#include <cuda_runtime.h>
#include <stdexcept>

__global__ void relu_kernel(const float *input, float *output, size_t n) {
    if (const size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}