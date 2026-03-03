// src/core/ops/reduction.cpp
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#include "../../../include/polonium/tensor.h"
#include "cuda_ops.cuh"
#include <stdexcept>
#include <limits>
#include <cmath>
#include <cuda_runtime.h>

// Helper – scalarny wynik GPU (jeden float) do CPU przez tymczasowy bufor
static float read_scalar_from_gpu(void* gpu_ptr) {
    float val = 0.f;
    cudaMemcpy(&val, gpu_ptr, sizeof(float), cudaMemcpyDeviceToHost);
    return val;
}

Tensor Tensor::sum(int dim, bool keepdim) const {
    if (dtype != DType::FLOAT32)
        throw std::runtime_error("sum: only FLOAT32 is supported");

    if (device.is_cuda()) {
        Tensor src = is_contiguous() ? *this : contiguous();

        if (dim == -1) {
            // Redukcja wszystkich elementów
            Tensor result({}, DType::FLOAT32, device);
            cuda_sum_f32(static_cast<const float*>(src.data_ptr()),
                         static_cast<float*>(result.data_ptr()),
                         src.numel());
            return result;
        }

        const int64_t d = normalize_dim(dim);
        const int64_t dim_size   = shape[d];
        const int64_t outer_size = numel() / dim_size;
        const int64_t stride     = strides[d];

        std::vector<int64_t> new_shape;
        for (int64_t i = 0; i < ndim(); ++i) {
            if (i == d) { if (keepdim) new_shape.push_back(1); }
            else          new_shape.push_back(shape[i]);
        }

        Tensor result(new_shape, DType::FLOAT32, device);
        cuda_sum_dim_f32(static_cast<const float*>(src.data_ptr()),
                         static_cast<float*>(result.data_ptr()),
                         outer_size, dim_size, stride, offset);
        return result;
    }

    // ---- CPU ----
    if (dim == -1) {
        const int64_t n = numel();
        const auto* p = static_cast<const float*>(data_ptr());
        float total = 0.0f;
        for (int64_t i = 0; i < n; ++i) total += p[i];

        Tensor result({}, DType::FLOAT32, device);
        *static_cast<float*>(result.data_ptr()) = total;
        return result;
    }

    const int64_t d = normalize_dim(dim);
    std::vector<int64_t> new_shape;
    for (int64_t i = 0; i < ndim(); ++i) {
        if (i == d) { if (keepdim) new_shape.push_back(1); }
        else          new_shape.push_back(shape[i]);
    }

    Tensor result(new_shape, DType::FLOAT32, device);
    const int64_t dim_size   = shape[d];
    const int64_t outer_size = numel() / dim_size;
    const int64_t stride     = strides[d];

    auto*       p_out = static_cast<float*>(result.data_ptr());
    const auto* p_in  = static_cast<const float*>(data_ptr());

    for (int64_t i = 0; i < outer_size; ++i) {
        p_out[i] = 0.0f;
        for (int64_t j = 0; j < dim_size; ++j)
            p_out[i] += p_in[offset + i * stride + j];
    }
    return result;
}

Tensor Tensor::mean(int dim, bool keepdim) const {
    Tensor s = sum(dim, keepdim);
    if (dim == -1) {
        const float count = static_cast<float>(numel());
        return s / count;
    }
    const int64_t d = normalize_dim(dim);
    const float count = static_cast<float>(shape[d]);
    return s / count;
}

Tensor Tensor::max(int dim, bool keepdim) const {
    if (dtype != DType::FLOAT32)
        throw std::runtime_error("max: only FLOAT32 is supported");

    if (device.is_cuda()) {
        Tensor src = is_contiguous() ? *this : contiguous();

        if (dim == -1) {
            Tensor result({}, DType::FLOAT32, device);
            cuda_max_f32(static_cast<const float*>(src.data_ptr()),
                         static_cast<float*>(result.data_ptr()),
                         src.numel());
            return result;
        }

        const int64_t d = normalize_dim(dim);
        const int64_t dim_size   = shape[d];
        const int64_t outer_size = numel() / dim_size;
        const int64_t stride     = strides[d];

        std::vector<int64_t> new_shape;
        for (int64_t i = 0; i < ndim(); ++i) {
            if (i == d) { if (keepdim) new_shape.push_back(1); }
            else          new_shape.push_back(shape[i]);
        }

        Tensor result(new_shape, DType::FLOAT32, device);
        cuda_max_dim_f32(static_cast<const float*>(src.data_ptr()),
                         static_cast<float*>(result.data_ptr()),
                         outer_size, dim_size, stride, offset);
        return result;
    }

    // ---- CPU ----
    if (dim == -1) {
        const int64_t n = numel();
        const auto* p = static_cast<const float*>(data_ptr());
        float max_val = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < n; ++i) if (p[i] > max_val) max_val = p[i];

        Tensor result({}, DType::FLOAT32, device);
        *static_cast<float*>(result.data_ptr()) = max_val;
        return result;
    }

    const int64_t d = normalize_dim(dim);
    std::vector<int64_t> new_shape;
    for (int64_t i = 0; i < ndim(); ++i) {
        if (i == d) { if (keepdim) new_shape.push_back(1); }
        else          new_shape.push_back(shape[i]);
    }

    Tensor result(new_shape, DType::FLOAT32, device);
    const int64_t dim_size   = shape[d];
    const int64_t outer_size = numel() / dim_size;
    const int64_t stride     = strides[d];

    auto*       p_out = static_cast<float*>(result.data_ptr());
    const auto* p_in  = static_cast<const float*>(data_ptr());

    for (int64_t i = 0; i < outer_size; ++i) {
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < dim_size; ++j) {
            const float v = p_in[offset + i * stride + j];
            if (v > mx) mx = v;
        }
        p_out[i] = mx;
    }
    return result;
}

Tensor Tensor::min(int dim, bool keepdim) const {
    if (dtype != DType::FLOAT32)
        throw std::runtime_error("min: only FLOAT32 is supported");

    if (device.is_cuda()) {
        Tensor src = is_contiguous() ? *this : contiguous();

        if (dim == -1) {
            Tensor result({}, DType::FLOAT32, device);
            cuda_min_f32(static_cast<const float*>(src.data_ptr()),
                         static_cast<float*>(result.data_ptr()),
                         src.numel());
            return result;
        }

        const int64_t d = normalize_dim(dim);
        const int64_t dim_size   = shape[d];
        const int64_t outer_size = numel() / dim_size;
        const int64_t stride     = strides[d];

        std::vector<int64_t> new_shape;
        for (int64_t i = 0; i < ndim(); ++i) {
            if (i == d) { if (keepdim) new_shape.push_back(1); }
            else          new_shape.push_back(shape[i]);
        }

        Tensor result(new_shape, DType::FLOAT32, device);
        cuda_min_dim_f32(static_cast<const float*>(src.data_ptr()),
                         static_cast<float*>(result.data_ptr()),
                         outer_size, dim_size, stride, offset);
        return result;
    }

    // ---- CPU ----
    if (dim == -1) {
        const int64_t n = numel();
        const auto* p = static_cast<const float*>(data_ptr());
        float min_val = std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < n; ++i) if (p[i] < min_val) min_val = p[i];

        Tensor result({}, DType::FLOAT32, device);
        *static_cast<float*>(result.data_ptr()) = min_val;
        return result;
    }

    const int64_t d = normalize_dim(dim);
    std::vector<int64_t> new_shape;
    for (int64_t i = 0; i < ndim(); ++i) {
        if (i == d) { if (keepdim) new_shape.push_back(1); }
        else          new_shape.push_back(shape[i]);
    }

    Tensor result(new_shape, DType::FLOAT32, device);
    const int64_t dim_size   = shape[d];
    const int64_t outer_size = numel() / dim_size;
    const int64_t stride     = strides[d];

    auto*       p_out = static_cast<float*>(result.data_ptr());
    const auto* p_in  = static_cast<const float*>(data_ptr());

    for (int64_t i = 0; i < outer_size; ++i) {
        float mn = std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < dim_size; ++j) {
            const float v = p_in[offset + i * stride + j];
            if (v < mn) mn = v;
        }
        p_out[i] = mn;
    }
    return result;
}
