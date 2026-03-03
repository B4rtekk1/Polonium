// src/core/ops/arithmetic.cpp
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#include "../../../include/polonium/tensor.h"
#include "cuda_ops.cuh"
#include <stdexcept>

// Helper: upewnij się, że tensor jest ciągły w pamięci GPU/CPU
static Tensor ensure_contiguous(const Tensor& t) {
    return t.is_contiguous() ? t : t.contiguous();
}

// Binary arithmetic operators
Tensor Tensor::operator+(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);
    Tensor ca = ensure_contiguous(a);
    Tensor cb = ensure_contiguous(b);

    Tensor result(ca.shape, ca.dtype, ca.device);
    const int64_t n = ca.numel();

    if (ca.device.is_cuda()) {
        switch (ca.dtype) {
            case DType::FLOAT32:
                cuda_add_f32(static_cast<const float*>(ca.data_ptr()),
                             static_cast<const float*>(cb.data_ptr()),
                             static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_add_i32(static_cast<const int32_t*>(ca.data_ptr()),
                             static_cast<const int32_t*>(cb.data_ptr()),
                             static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator+: unsupported dtype on CUDA");
        }
        return result;
    }

    switch (ca.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(ca.data_ptr());
            const auto* pb = static_cast<const float*>(cb.data_ptr());
            auto* pr = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] + pb[i];
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(ca.data_ptr());
            const auto* pb = static_cast<const int32_t*>(cb.data_ptr());
            auto* pr = static_cast<int32_t*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] + pb[i];
            break;
        }
        default:
            throw std::runtime_error("operator+: unsupported dtype");
    }
    return result;
}

Tensor Tensor::operator-(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);
    Tensor ca = ensure_contiguous(a);
    Tensor cb = ensure_contiguous(b);

    Tensor result(ca.shape, ca.dtype, ca.device);
    const int64_t n = ca.numel();

    if (ca.device.is_cuda()) {
        switch (ca.dtype) {
            case DType::FLOAT32:
                cuda_sub_f32(static_cast<const float*>(ca.data_ptr()),
                             static_cast<const float*>(cb.data_ptr()),
                             static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_sub_i32(static_cast<const int32_t*>(ca.data_ptr()),
                             static_cast<const int32_t*>(cb.data_ptr()),
                             static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator-: unsupported dtype on CUDA");
        }
        return result;
    }

    switch (ca.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(ca.data_ptr());
            const auto* pb = static_cast<const float*>(cb.data_ptr());
            auto* pr = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] - pb[i];
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(ca.data_ptr());
            const auto* pb = static_cast<const int32_t*>(cb.data_ptr());
            auto* pr = static_cast<int32_t*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] - pb[i];
            break;
        }
        default:
            throw std::runtime_error("operator-: unsupported dtype");
    }
    return result;
}

Tensor Tensor::operator*(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);
    Tensor ca = ensure_contiguous(a);
    Tensor cb = ensure_contiguous(b);

    Tensor result(ca.shape, ca.dtype, ca.device);
    const int64_t n = ca.numel();

    if (ca.device.is_cuda()) {
        switch (ca.dtype) {
            case DType::FLOAT32:
                cuda_mul_f32(static_cast<const float*>(ca.data_ptr()),
                             static_cast<const float*>(cb.data_ptr()),
                             static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_mul_i32(static_cast<const int32_t*>(ca.data_ptr()),
                             static_cast<const int32_t*>(cb.data_ptr()),
                             static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator*: unsupported dtype on CUDA");
        }
        return result;
    }

    switch (ca.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(ca.data_ptr());
            const auto* pb = static_cast<const float*>(cb.data_ptr());
            auto* pr = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] * pb[i];
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(ca.data_ptr());
            const auto* pb = static_cast<const int32_t*>(cb.data_ptr());
            auto* pr = static_cast<int32_t*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] * pb[i];
            break;
        }
        default:
            throw std::runtime_error("operator*: unsupported dtype");
    }
    return result;
}

Tensor Tensor::operator/(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);
    Tensor ca = ensure_contiguous(a);
    Tensor cb = ensure_contiguous(b);

    Tensor result(ca.shape, ca.dtype, ca.device);
    const int64_t n = ca.numel();

    if (ca.device.is_cuda()) {
        switch (ca.dtype) {
            case DType::FLOAT32:
                cuda_div_f32(static_cast<const float*>(ca.data_ptr()),
                             static_cast<const float*>(cb.data_ptr()),
                             static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_div_i32(static_cast<const int32_t*>(ca.data_ptr()),
                             static_cast<const int32_t*>(cb.data_ptr()),
                             static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator/: unsupported dtype on CUDA");
        }
        return result;
    }

    switch (ca.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(ca.data_ptr());
            const auto* pb = static_cast<const float*>(cb.data_ptr());
            auto* pr = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] / pb[i];
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(ca.data_ptr());
            const auto* pb = static_cast<const int32_t*>(cb.data_ptr());
            auto* pr = static_cast<int32_t*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) pr[i] = pa[i] / pb[i];
            break;
        }
        default:
            throw std::runtime_error("operator/: unsupported dtype");
    }
    return result;
}

// Unary negation operator
Tensor Tensor::operator-() const {
    Tensor src = ensure_contiguous(*this);
    Tensor result(src.shape, src.dtype, src.device);
    const int64_t n = src.numel();

    if (src.device.is_cuda()) {
        switch (src.dtype) {
            case DType::FLOAT32:
                cuda_neg_f32(static_cast<const float*>(src.data_ptr()),
                             static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_neg_i32(static_cast<const int32_t*>(src.data_ptr()),
                             static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator- (unary): unsupported dtype on CUDA");
        }
        return result;
    }

    switch (src.dtype) {
        case DType::FLOAT32: {
            const auto* p_src = static_cast<const float*>(src.data_ptr());
            auto* p_dst = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) p_dst[i] = -p_src[i];
            break;
        }
        case DType::INT32: {
            const auto* p_src = static_cast<const int32_t*>(src.data_ptr());
            auto* p_dst = static_cast<int32_t*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) p_dst[i] = -p_src[i];
            break;
        }
        default:
            throw std::runtime_error("operator- (unary): unsupported dtype");
    }
    return result;
}

// Scalar arithmetic operators
Tensor Tensor::operator+(float scalar) const {
    Tensor src = ensure_contiguous(*this);
    Tensor result(src.shape, src.dtype, src.device);
    const int64_t n = src.numel();

    if (src.device.is_cuda()) {
        switch (src.dtype) {
            case DType::FLOAT32:
                cuda_add_scalar_f32(static_cast<const float*>(src.data_ptr()),
                                    scalar, static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_add_scalar_i32(static_cast<const int32_t*>(src.data_ptr()),
                                    static_cast<int32_t>(scalar),
                                    static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator+ (scalar): unsupported dtype on CUDA");
        }
        return result;
    }

    switch (src.dtype) {
        case DType::FLOAT32: {
            const auto* p_src = static_cast<const float*>(src.data_ptr());
            auto* p_dst = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] + scalar;
            break;
        }
        case DType::INT32: {
            const auto* p_src = static_cast<const int32_t*>(src.data_ptr());
            auto* p_dst = static_cast<int32_t*>(result.data_ptr());
            const auto s = static_cast<int32_t>(scalar);
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] + s;
            break;
        }
        default:
            throw std::runtime_error("operator+ (scalar): unsupported dtype");
    }
    return result;
}

Tensor Tensor::operator-(float scalar) const {
    Tensor src = ensure_contiguous(*this);
    Tensor result(src.shape, src.dtype, src.device);
    const int64_t n = src.numel();

    if (src.device.is_cuda()) {
        switch (src.dtype) {
            case DType::FLOAT32:
                cuda_sub_scalar_f32(static_cast<const float*>(src.data_ptr()),
                                    scalar, static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_sub_scalar_i32(static_cast<const int32_t*>(src.data_ptr()),
                                    static_cast<int32_t>(scalar),
                                    static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator- (scalar): unsupported dtype on CUDA");
        }
        return result;
    }

    switch (src.dtype) {
        case DType::FLOAT32: {
            const auto* p_src = static_cast<const float*>(src.data_ptr());
            auto* p_dst = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] - scalar;
            break;
        }
        case DType::INT32: {
            const auto* p_src = static_cast<const int32_t*>(src.data_ptr());
            auto* p_dst = static_cast<int32_t*>(result.data_ptr());
            const auto s = static_cast<int32_t>(scalar);
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] - s;
            break;
        }
        default:
            throw std::runtime_error("operator- (scalar): unsupported dtype");
    }
    return result;
}

Tensor Tensor::operator*(float scalar) const {
    Tensor src = ensure_contiguous(*this);
    Tensor result(src.shape, src.dtype, src.device);
    const int64_t n = src.numel();

    if (src.device.is_cuda()) {
        switch (src.dtype) {
            case DType::FLOAT32:
                cuda_mul_scalar_f32(static_cast<const float*>(src.data_ptr()),
                                    scalar, static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_mul_scalar_i32(static_cast<const int32_t*>(src.data_ptr()),
                                    static_cast<int32_t>(scalar),
                                    static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator* (scalar): unsupported dtype on CUDA");
        }
        return result;
    }

    switch (src.dtype) {
        case DType::FLOAT32: {
            const auto* p_src = static_cast<const float*>(src.data_ptr());
            auto* p_dst = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] * scalar;
            break;
        }
        case DType::INT32: {
            const auto* p_src = static_cast<const int32_t*>(src.data_ptr());
            auto* p_dst = static_cast<int32_t*>(result.data_ptr());
            const auto s = static_cast<int32_t>(scalar);
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] * s;
            break;
        }
        default:
            throw std::runtime_error("operator* (scalar): unsupported dtype");
    }
    return result;
}

Tensor Tensor::operator/(float scalar) const {
    Tensor src = ensure_contiguous(*this);
    Tensor result(src.shape, src.dtype, src.device);
    const int64_t n = src.numel();

    if (src.device.is_cuda()) {
        switch (src.dtype) {
            case DType::FLOAT32:
                cuda_div_scalar_f32(static_cast<const float*>(src.data_ptr()),
                                    scalar, static_cast<float*>(result.data_ptr()), n);
                break;
            case DType::INT32:
                cuda_div_scalar_i32(static_cast<const int32_t*>(src.data_ptr()),
                                    static_cast<int32_t>(scalar),
                                    static_cast<int32_t*>(result.data_ptr()), n);
                break;
            default:
                throw std::runtime_error("operator/ (scalar): unsupported dtype on CUDA");
        }
        return result;
    }

    switch (src.dtype) {
        case DType::FLOAT32: {
            const auto* p_src = static_cast<const float*>(src.data_ptr());
            auto* p_dst = static_cast<float*>(result.data_ptr());
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] / scalar;
            break;
        }
        case DType::INT32: {
            const auto* p_src = static_cast<const int32_t*>(src.data_ptr());
            auto* p_dst = static_cast<int32_t*>(result.data_ptr());
            const auto s = static_cast<int32_t>(scalar);
            for (int64_t i = 0; i < n; ++i) p_dst[i] = p_src[i] / s;
            break;
        }
        default:
            throw std::runtime_error("operator/ (scalar): unsupported dtype");
    }
    return result;
}

// In-place arithmetic operators
Tensor& Tensor::operator+=(const Tensor& other) {
    *this = *this + other;
    return *this;
}

Tensor& Tensor::operator-=(const Tensor& other) {
    *this = *this - other;
    return *this;
}

Tensor& Tensor::operator*=(const Tensor& other) {
    *this = *this * other;
    return *this;
}

Tensor& Tensor::operator/=(const Tensor& other) {
    *this = *this / other;
    return *this;
}

