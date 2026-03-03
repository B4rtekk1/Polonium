// src/core/ops/cuda_ops.cu
//
// Implementacja operacji GPU: arytmetyka element-wise, redukcje, cuBLAS matmul
//

#include "cuda_ops.cuh"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <device_launch_parameters.h>
#include <cfloat>
#include <stdexcept>
#include <string>

// ============================================================
//  Helpers
// ============================================================

static void check_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
}

static void check_cublas(cublasStatus_t s, const char* msg) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(msg) + ": cublasStatus=" + std::to_string(s));
}

// Singleton uchwytu cuBLAS – tworzony przy pierwszym użyciu
static cublasHandle_t get_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        check_cublas(cublasCreate(&handle), "cublasCreate");
    }
    return handle;
}

constexpr int BLOCK = 256;

// ============================================================
//  Kernele FLOAT32 – element-wise
// ============================================================

__global__ void k_add_f32(const float* a, const float* b, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
__global__ void k_sub_f32(const float* a, const float* b, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] - b[i];
}
__global__ void k_mul_f32(const float* a, const float* b, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] * b[i];
}
__global__ void k_div_f32(const float* a, const float* b, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] / b[i];
}
__global__ void k_neg_f32(const float* a, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = -a[i];
}

__global__ void k_add_scalar_f32(const float* a, float s, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + s;
}
__global__ void k_sub_scalar_f32(const float* a, float s, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] - s;
}
__global__ void k_mul_scalar_f32(const float* a, float s, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] * s;
}
__global__ void k_div_scalar_f32(const float* a, float s, float* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] / s;
}

// ============================================================
//  Kernele INT32 – element-wise
// ============================================================

__global__ void k_add_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
__global__ void k_sub_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] - b[i];
}
__global__ void k_mul_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] * b[i];
}
__global__ void k_div_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] / b[i];
}
__global__ void k_neg_i32(const int32_t* a, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = -a[i];
}

__global__ void k_add_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + s;
}
__global__ void k_sub_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] - s;
}
__global__ void k_mul_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] * s;
}
__global__ void k_div_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] / s;
}

// ============================================================
//  Redukcje – sum / max / min całego tensora (FLOAT32)
//  Dwuetapowe: warp-shuffle + shared memory
// ============================================================

__global__ void k_sum_f32(const float* in, float* partials, int64_t n) {
    extern __shared__ float sdata[];
    int64_t tid = threadIdx.x;
    int64_t i   = blockIdx.x * blockDim.x + tid;

    float val = 0.0f;
    if (i < n) val = in[i];
    sdata[tid] = val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sdata[0];
}

__global__ void k_max_f32(const float* in, float* partials, int64_t n) {
    extern __shared__ float sdata[];
    int64_t tid = threadIdx.x;
    int64_t i   = blockIdx.x * blockDim.x + tid;

    float val = -FLT_MAX;
    if (i < n) val = in[i];
    sdata[tid] = val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sdata[0];
}

__global__ void k_min_f32(const float* in, float* partials, int64_t n) {
    extern __shared__ float sdata[];
    int64_t tid = threadIdx.x;
    int64_t i   = blockIdx.x * blockDim.x + tid;

    float val = FLT_MAX;
    if (i < n) val = in[i];
    sdata[tid] = val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sdata[0];
}

// -------- Pomocnicza funkcja rekurencyjnej redukcji całego wektora --------
static void reduce_all_f32(
    const float* in, float* out_gpu, int64_t n,
    void(*kernel)(const float*, float*, int64_t))
{
    if (n == 0) {
        check_cuda(cudaMemset(out_gpu, 0, sizeof(float)), "reduce memset");
        return;
    }

    int blocks = static_cast<int>((n + BLOCK - 1) / BLOCK);
    float* partials = nullptr;
    check_cuda(cudaMalloc(&partials, blocks * sizeof(float)), "reduce malloc partials");

    kernel<<<blocks, BLOCK, BLOCK * sizeof(float)>>>(in, partials, n);
    check_cuda(cudaGetLastError(), "reduce kernel");

    if (blocks == 1) {
        check_cuda(cudaMemcpy(out_gpu, partials, sizeof(float), cudaMemcpyDeviceToDevice),
                   "reduce final copy");
    } else {
        reduce_all_f32(partials, out_gpu, blocks, kernel);
    }
    cudaFree(partials);
}

// ============================================================
//  Redukcje wzdłuż wymiaru (FLOAT32)
// ============================================================

__global__ void k_sum_dim_f32(
    const float* in, float* out,
    int64_t outer_size, int64_t dim_size, int64_t stride, int64_t base_off)
{
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outer_size) return;

    float acc = 0.0f;
    for (int64_t j = 0; j < dim_size; ++j)
        acc += in[base_off + i * stride + j];
    out[i] = acc;
}

__global__ void k_max_dim_f32(
    const float* in, float* out,
    int64_t outer_size, int64_t dim_size, int64_t stride, int64_t base_off)
{
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outer_size) return;

    float mx = -FLT_MAX;
    for (int64_t j = 0; j < dim_size; ++j) {
        float v = in[base_off + i * stride + j];
        if (v > mx) mx = v;
    }
    out[i] = mx;
}

__global__ void k_min_dim_f32(
    const float* in, float* out,
    int64_t outer_size, int64_t dim_size, int64_t stride, int64_t base_off)
{
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outer_size) return;

    float mn = FLT_MAX;
    for (int64_t j = 0; j < dim_size; ++j) {
        float v = in[base_off + i * stride + j];
        if (v < mn) mn = v;
    }
    out[i] = mn;
}

// ============================================================
//  Publiczne funkcje C – arytmetyka FLOAT32
// ============================================================
#define LAUNCH(kernel, n, ...) \
    kernel<<<((n)+BLOCK-1)/BLOCK, BLOCK>>>(__VA_ARGS__, n); \
    check_cuda(cudaGetLastError(), #kernel)

void cuda_add_f32(const float* a, const float* b, float* c, int64_t n) { LAUNCH(k_add_f32, n, a, b, c); }
void cuda_sub_f32(const float* a, const float* b, float* c, int64_t n) { LAUNCH(k_sub_f32, n, a, b, c); }
void cuda_mul_f32(const float* a, const float* b, float* c, int64_t n) { LAUNCH(k_mul_f32, n, a, b, c); }
void cuda_div_f32(const float* a, const float* b, float* c, int64_t n) { LAUNCH(k_div_f32, n, a, b, c); }
void cuda_neg_f32(const float* a, float* c, int64_t n)                 { LAUNCH(k_neg_f32, n, a, c); }

void cuda_add_scalar_f32(const float* a, float s, float* c, int64_t n) { LAUNCH(k_add_scalar_f32, n, a, s, c); }
void cuda_sub_scalar_f32(const float* a, float s, float* c, int64_t n) { LAUNCH(k_sub_scalar_f32, n, a, s, c); }
void cuda_mul_scalar_f32(const float* a, float s, float* c, int64_t n) { LAUNCH(k_mul_scalar_f32, n, a, s, c); }
void cuda_div_scalar_f32(const float* a, float s, float* c, int64_t n) { LAUNCH(k_div_scalar_f32, n, a, s, c); }

// ============================================================
//  Publiczne funkcje C – arytmetyka INT32
// ============================================================
void cuda_add_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) { LAUNCH(k_add_i32, n, a, b, c); }
void cuda_sub_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) { LAUNCH(k_sub_i32, n, a, b, c); }
void cuda_mul_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) { LAUNCH(k_mul_i32, n, a, b, c); }
void cuda_div_i32(const int32_t* a, const int32_t* b, int32_t* c, int64_t n) { LAUNCH(k_div_i32, n, a, b, c); }
void cuda_neg_i32(const int32_t* a, int32_t* c, int64_t n)                    { LAUNCH(k_neg_i32, n, a, c); }

void cuda_add_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) { LAUNCH(k_add_scalar_i32, n, a, s, c); }
void cuda_sub_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) { LAUNCH(k_sub_scalar_i32, n, a, s, c); }
void cuda_mul_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) { LAUNCH(k_mul_scalar_i32, n, a, s, c); }
void cuda_div_scalar_i32(const int32_t* a, int32_t s, int32_t* c, int64_t n) { LAUNCH(k_div_scalar_i32, n, a, s, c); }

// ============================================================
//  Publiczne funkcje C – redukcje całego wektora
// ============================================================
void cuda_sum_f32(const float* in, float* out, int64_t n) {
    reduce_all_f32(in, out, n, k_sum_f32);
}
void cuda_max_f32(const float* in, float* out, int64_t n) {
    reduce_all_f32(in, out, n, k_max_f32);
}
void cuda_min_f32(const float* in, float* out, int64_t n) {
    reduce_all_f32(in, out, n, k_min_f32);
}

// ============================================================
//  Publiczne funkcje C – redukcje wzdłuż wymiaru
// ============================================================
void cuda_sum_dim_f32(const float* in, float* out,
                      int64_t outer_size, int64_t dim_size, int64_t stride,
                      int64_t base_offset)
{
    int blocks = static_cast<int>((outer_size + BLOCK - 1) / BLOCK);
    k_sum_dim_f32<<<blocks, BLOCK>>>(in, out, outer_size, dim_size, stride, base_offset);
    check_cuda(cudaGetLastError(), "k_sum_dim_f32");
}
void cuda_max_dim_f32(const float* in, float* out,
                      int64_t outer_size, int64_t dim_size, int64_t stride,
                      int64_t base_offset)
{
    int blocks = static_cast<int>((outer_size + BLOCK - 1) / BLOCK);
    k_max_dim_f32<<<blocks, BLOCK>>>(in, out, outer_size, dim_size, stride, base_offset);
    check_cuda(cudaGetLastError(), "k_max_dim_f32");
}
void cuda_min_dim_f32(const float* in, float* out,
                      int64_t outer_size, int64_t dim_size, int64_t stride,
                      int64_t base_offset)
{
    int blocks = static_cast<int>((outer_size + BLOCK - 1) / BLOCK);
    k_min_dim_f32<<<blocks, BLOCK>>>(in, out, outer_size, dim_size, stride, base_offset);
    check_cuda(cudaGetLastError(), "k_min_dim_f32");
}

// ============================================================
//  cuBLAS – mnożenie macierzy FLOAT32
//  cuBLAS używa column-major, ale A i B są row-major.
//  Trick: C^T = B^T * A^T  (cuBLAS traktuje wejście jako kolumnowe)
// ============================================================
void cuda_sgemm(const float* A, const float* B, float* C,
                int m, int n, int k)
{
    // cuBLAS: C(col) = op(B) * op(A)
    // Jeśli macierze są row-major [m×k] i [k×n],
    // możemy wywołać: C_col[n×m] = B_col[n×k] * A_col[k×m]
    // co odpowiada: C_row[m×n] = A_row[m×k] * B_row[k×n]
    cublasHandle_t h = get_cublas_handle();
    const float alpha = 1.0f, beta = 0.0f;
    check_cublas(
        cublasSgemm(h,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    n, m, k,       // dims of C(col): n rows, m cols
                    &alpha,
                    B, n,          // B jako lda=n (leading dim)
                    A, k,          // A jako ldb=k
                    &beta,
                    C, n),         // C jako ldc=n
        "cublasSgemm");
}

void cuda_sgemm_batched(const float* A, const float* B, float* C,
                        int m, int n, int k, int batch_count)
{
    cublasHandle_t h = get_cublas_handle();
    const float alpha = 1.0f, beta = 0.0f;

    const long long strideA = (long long)m * k;
    const long long strideB = (long long)k * n;
    const long long strideC = (long long)m * n;

    check_cublas(
        cublasSgemmStridedBatched(h,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  n, m, k,
                                  &alpha,
                                  B, n, strideB,
                                  A, k, strideA,
                                  &beta,
                                  C, n, strideC,
                                  batch_count),
        "cublasSgemmStridedBatched");
}

