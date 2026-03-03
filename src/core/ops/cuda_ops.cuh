// src/core/ops/cuda_ops.cuh
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#pragma once
#include <cstdint>

void cuda_add_f32(const float* a, const float* b, float* c, int64_t n);
void cuda_sub_f32(const float* a, const float* b, float* c, int64_t n);
void cuda_mul_f32(const float* a, const float* b, float* c, int64_t n);
void cuda_div_f32(const float* a, const float* b, float* c, int64_t n);
void cuda_neg_f32(const float* a, float* c, int64_t n);

void cuda_add_scalar_f32(const float* a, float s, float* c, int64_t n);
void cuda_sub_scalar_f32(const float* a, float s, float* c, int64_t n);
void cuda_mul_scalar_f32(const float* a, float s, float* c, int64_t n);
void cuda_div_scalar_f32(const float* a, float s, float* c, int64_t n);

void cuda_add_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n);
void cuda_sub_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n);
void cuda_mul_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n);
void cuda_div_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n);
void cuda_neg_i32(const int32_t* a, int32_t* c, int64_t n);

void cuda_add_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n);
void cuda_sub_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n);
void cuda_mul_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n);
void cuda_div_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n);

// ---------- Redukcje (FLOAT32) ----------
// Zwracają wynik w *out (wskaźnik na GPU lub CPU – zależy od implementacji)
void cuda_sum_f32(const float* in, float* out, int64_t n);
void cuda_max_f32(const float* in, float* out, int64_t n);
void cuda_min_f32(const float* in, float* out, int64_t n);

// Redukcja wzdłuż wymiaru: outer_size wektorów, każdy o długości dim_size
// stride = krok (w elementach) między kolejnymi elementami wzdłuż redukowanego wymiaru
void cuda_sum_dim_f32(const float* in, float* out,
                      int64_t outer_size, int64_t dim_size, int64_t stride,
                      int64_t base_offset);
void cuda_max_dim_f32(const float* in, float* out,
                      int64_t outer_size, int64_t dim_size, int64_t stride,
                      int64_t base_offset);
void cuda_min_dim_f32(const float* in, float* out,
                      int64_t outer_size, int64_t dim_size, int64_t stride,
                      int64_t base_offset);

// ---------- Mnożenie macierzy przez cuBLAS (FLOAT32) ----------
// C = A * B,  A: [m,k],  B: [k,n],  C: [m,n]
void cuda_sgemm(const float* A, const float* B, float* C,
                int m, int n, int k);

// Batched: A[i]: [m,k], B[i]: [k,n], C[i]: [m,n]  (batch_count macierzy)
void cuda_sgemm_batched(const float* A, const float* B, float* C,
                        int m, int n, int k, int batch_count);

