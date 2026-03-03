// src/core/ops/comparison.cpp
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#include "../../../include/polonium/tensor.h"
#include <stdexcept>

// Comparison operators
Tensor Tensor::operator==(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);

    if (!a.device.is_cpu()) {
        throw std::runtime_error("operator==: CUDA path is not implemented");
    }

    Tensor result(a.shape, DType::BOOL, a.device);
    const int64_t n = a.numel();
    auto* pr = static_cast<bool*>(result.data_ptr());

    switch (a.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(a.data_ptr());
            const auto* pb = static_cast<const float*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] == pb[i]);
            }
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(a.data_ptr());
            const auto* pb = static_cast<const int32_t*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] == pb[i]);
            }
            break;
        }
        case DType::BOOL: {
            const auto* pa = static_cast<const bool*>(a.data_ptr());
            const auto* pb = static_cast<const bool*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] == pb[i]);
            }
            break;
        }
        default:
            throw std::runtime_error("operator==: unsupported dtype");
    }

    return result;
}

Tensor Tensor::operator!=(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);

    if (!a.device.is_cpu()) {
        throw std::runtime_error("operator!=: CUDA path is not implemented");
    }

    Tensor result(a.shape, DType::BOOL, a.device);
    const int64_t n = a.numel();
    auto* pr = static_cast<bool*>(result.data_ptr());

    switch (a.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(a.data_ptr());
            const auto* pb = static_cast<const float*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] != pb[i]);
            }
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(a.data_ptr());
            const auto* pb = static_cast<const int32_t*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] != pb[i]);
            }
            break;
        }
        case DType::BOOL: {
            const auto* pa = static_cast<const bool*>(a.data_ptr());
            const auto* pb = static_cast<const bool*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] != pb[i]);
            }
            break;
        }
        default:
            throw std::runtime_error("operator!=: unsupported dtype");
    }

    return result;
}

Tensor Tensor::operator<(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);

    if (!a.device.is_cpu()) {
        throw std::runtime_error("operator<: CUDA path is not implemented");
    }

    Tensor result(a.shape, DType::BOOL, a.device);
    const int64_t n = a.numel();
    auto* pr = static_cast<bool*>(result.data_ptr());

    switch (a.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(a.data_ptr());
            const auto* pb = static_cast<const float*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] < pb[i]);
            }
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(a.data_ptr());
            const auto* pb = static_cast<const int32_t*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] < pb[i]);
            }
            break;
        }
        default:
            throw std::runtime_error("operator<: unsupported dtype");
    }

    return result;
}

Tensor Tensor::operator<=(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);

    if (!a.device.is_cpu()) {
        throw std::runtime_error("operator<=: CUDA path is not implemented");
    }

    Tensor result(a.shape, DType::BOOL, a.device);
    const int64_t n = a.numel();
    auto* pr = static_cast<bool*>(result.data_ptr());

    switch (a.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(a.data_ptr());
            const auto* pb = static_cast<const float*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] <= pb[i]);
            }
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(a.data_ptr());
            const auto* pb = static_cast<const int32_t*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] <= pb[i]);
            }
            break;
        }
        default:
            throw std::runtime_error("operator<=: unsupported dtype");
    }

    return result;
}

Tensor Tensor::operator>(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);

    if (!a.device.is_cpu()) {
        throw std::runtime_error("operator>: CUDA path is not implemented");
    }

    Tensor result(a.shape, DType::BOOL, a.device);
    const int64_t n = a.numel();
    auto* pr = static_cast<bool*>(result.data_ptr());

    switch (a.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(a.data_ptr());
            const auto* pb = static_cast<const float*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] > pb[i]);
            }
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(a.data_ptr());
            const auto* pb = static_cast<const int32_t*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] > pb[i]);
            }
            break;
        }
        default:
            throw std::runtime_error("operator>: unsupported dtype");
    }

    return result;
}

Tensor Tensor::operator>=(const Tensor& other) const {
    auto [a, b] = broadcast_tensors(*this, other);

    if (!a.device.is_cpu()) {
        throw std::runtime_error("operator>=: CUDA path is not implemented");
    }

    Tensor result(a.shape, DType::BOOL, a.device);
    const int64_t n = a.numel();
    auto* pr = static_cast<bool*>(result.data_ptr());

    switch (a.dtype) {
        case DType::FLOAT32: {
            const auto* pa = static_cast<const float*>(a.data_ptr());
            const auto* pb = static_cast<const float*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] >= pb[i]);
            }
            break;
        }
        case DType::INT32: {
            const auto* pa = static_cast<const int32_t*>(a.data_ptr());
            const auto* pb = static_cast<const int32_t*>(b.data_ptr());
            for (int64_t i = 0; i < n; ++i) {
                pr[i] = (pa[i] >= pb[i]);
            }
            break;
        }
        default:
            throw std::runtime_error("operator>=: unsupported dtype");
    }

    return result;
}

