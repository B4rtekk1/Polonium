// include/polonium/dtype.cuh
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#pragma once
#include "dtype.h"
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template<DType D> struct dtype_traits;
template<> struct dtype_traits<DType::FLOAT32> {using type = float;};
template<> struct dtype_traits<DType::FLOAT16> {using type = __half;};
template<> struct dtype_traits<DType::BFLOAT16> {using type = __nv_bfloat16;};
template<> struct dtype_traits<DType::INT32> {using type = int32_t;};
template<> struct dtype_traits<DType::INT16> {using type = int16_t;};
template<> struct dtype_traits<DType::INT8> {using type = int8_t;};
template<> struct dtype_traits<DType::UINT8> {using type = uint8_t;};
template<> struct dtype_traits<DType::BOOL> {using type = bool;};

template<DType D> using dtype_t = typename dtype_traits<D>::type;