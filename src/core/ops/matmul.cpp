// src/core/ops/matmul.cpp
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#include "../../../include/polonium/tensor.h"
#include "cuda_ops.cuh"
#include <stdexcept>

Tensor Tensor::matmul(const Tensor& other) const {
    if (ndim() < 2 || other.ndim() < 2) {
        throw std::runtime_error("matmul: both inputs must be at least 2D");
    }

    const int64_t m  = shape[ndim() - 2];
    const int64_t k  = shape[ndim() - 1];
    const int64_t k2 = other.shape[other.ndim() - 2];
    const int64_t n  = other.shape[other.ndim() - 1];

    if (k != k2) {
        throw std::runtime_error("matmul: incompatible dimensions");
    }

    if (dtype != DType::FLOAT32 || other.dtype != DType::FLOAT32) {
        throw std::runtime_error("matmul: only FLOAT32 is supported");
    }

    // Upewnij się, że oba tensory są ciągłe
    Tensor A = is_contiguous()         ? *this  : contiguous();
    Tensor B = other.is_contiguous()   ? other  : other.contiguous();

    // ---- GPU: cuBLAS ----
    if (device.is_cuda()) {
        if (B.device != device) {
            throw std::runtime_error("matmul: both tensors must be on the same device");
        }

        if (ndim() == 2 && other.ndim() == 2) {
            Tensor result({m, n}, DType::FLOAT32, device);
            cuda_sgemm(
                static_cast<const float*>(A.data_ptr()),
                static_cast<const float*>(B.data_ptr()),
                static_cast<float*>(result.data_ptr()),
                static_cast<int>(m),
                static_cast<int>(n),
                static_cast<int>(k));
            return result;
        }

        // Batched: obsługa wymiaru batch (pierwsze ndim-2 wymiary muszą być zgodne)
        // Oblicz batch_size jako iloczyn wszystkich wymiarów poza ostatnimi dwoma
        if (ndim() != other.ndim()) {
            throw std::runtime_error("matmul: batched matmul requires equal ndim");
        }
        int64_t batch_size = 1;
        for (int64_t i = 0; i < ndim() - 2; ++i) {
            if (shape[i] != other.shape[i]) {
                throw std::runtime_error("matmul: batch dimensions mismatch");
            }
            batch_size *= shape[i];
        }

        Tensor result(
            std::vector<int64_t>(shape.begin(), shape.begin() + ndim() - 2),
            DType::FLOAT32, device);

        // Dodaj wymiary m×n do kształtu wyniku
        {
            auto rs = std::vector<int64_t>(shape.begin(), shape.begin() + ndim() - 2);
            rs.push_back(m);
            rs.push_back(n);
            result = Tensor(rs, DType::FLOAT32, device);
        }

        cuda_sgemm_batched(
            static_cast<const float*>(A.data_ptr()),
            static_cast<const float*>(B.data_ptr()),
            static_cast<float*>(result.data_ptr()),
            static_cast<int>(m),
            static_cast<int>(n),
            static_cast<int>(k),
            static_cast<int>(batch_size));
        return result;
    }

    // ---- CPU: naiwna implementacja ----
    if (ndim() == 2 && other.ndim() == 2) {
        Tensor result({m, n}, DType::FLOAT32, device);

        const auto* pA = static_cast<const float*>(A.data_ptr());
        const auto* pB = static_cast<const float*>(B.data_ptr());
        auto*       pC = static_cast<float*>(result.data_ptr());

        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                float sum = 0.0f;
                for (int64_t p = 0; p < k; ++p) {
                    sum += pA[i * k + p] * pB[p * n + j];
                }
                pC[i * n + j] = sum;
            }
        }
        return result;
    }

    throw std::runtime_error("matmul: batched CPU matmul is not yet implemented");
}

