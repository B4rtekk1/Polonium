// include/polonium/device.cuh
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#pragma once
#include "device.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

inline int cuda_device_count() {
    int n = 0;
    cudaGetDeviceCount(&n);
    return n;
}

inline void set_device(const Device& device) {
    if (!device.is_cuda()) return;
    cudaSetDevice(device.id);
}

inline void cuda_malloc_or_throw(void** ptr, size_t nbytes) {
    cudaError_t err = cudaMalloc(ptr, nbytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
    }
}

inline void cuda_free_no_throw(void* ptr) noexcept {
    if (ptr) cudaFree(ptr);
}

inline void cuda_memcpy_or_throw(
    void* dst,
    const void* src,
    size_t nbytes,
    const Device& dst_device,
    const Device& src_device) {
    cudaMemcpyKind kind;
    if (src_device.is_cpu() && dst_device.is_cuda()) kind = cudaMemcpyHostToDevice;
    else if (src_device.is_cuda() && dst_device.is_cpu()) kind = cudaMemcpyDeviceToHost;
    else if (src_device.is_cuda() && dst_device.is_cuda()) kind = cudaMemcpyDeviceToDevice;
    else kind = cudaMemcpyHostToHost;

    if (dst_device.is_cuda()) set_device(dst_device);
    cudaError_t err = cudaMemcpy(dst, src, nbytes, kind);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("cudaMemcpy failed: ") + cudaGetErrorString(err));
    }
}

inline void check_device_compatible(const Device& a, const Device& b) {
    if (a != b)
        throw std::runtime_error(
            "Device mismatch: " + a.str() + " vs " + b.str());
}

