// include/polonium/dtype.h
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#pragma once

#include <stdexcept>
#include <string>
#include <cstdint>

enum class DType : uint8_t {
    FLOAT32,
    FLOAT16,
    BFLOAT16,
    INT32,
    INT16,
    INT8,
    UINT8,
    BOOL
};

inline size_t itemsize(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return 4;
        case DType::FLOAT16: return 2;
        case DType::BFLOAT16: return 2;
        case DType::INT32: return 4;
        case DType::INT16: return 2;
        case DType::INT8: return 1;
        case DType::UINT8: return 1;
        case DType::BOOL: return 1;
        default:
            throw std::invalid_argument("Unknown dtype");
    }
}

inline std::string dtype_to_string(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return "float32";
        case DType::FLOAT16: return "float16";
        case DType::BFLOAT16: return "bfloat16";
        case DType::INT32: return "int32";
        case DType::INT16: return "int16";
        case DType::INT8: return "int8";
        case DType::UINT8: return "uint8";
        case DType::BOOL: return "bool";
        default:
            throw std::invalid_argument("Unknown dtype");
    }
}