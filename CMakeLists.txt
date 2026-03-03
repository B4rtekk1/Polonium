cmake_minimum_required(VERSION 4.1)
project(Polonium CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# Znajdź pakiet CUDA (dostarcza cublas)
find_package(CUDAToolkit REQUIRED)

add_library(Polonium SHARED
        library.cu
        include/polonium/device.h
        include/polonium/device.cuh
        include/polonium/dtype.h
        include/polonium/dtype.cuh
        include/polonium/tensor.h
        include/polonium/tensor.cpp
        include/polonium/export.h
        src/core/ops/arithmetic.cpp
        src/core/ops/comparison.cpp
        src/core/ops/matmul.cpp
        src/core/ops/reduction.cpp
        src/core/ops/cuda_ops.cu
        src/core/ops/cuda_ops.cuh
        src/core/nn/functionals/activation.cpp
        src/core/nn/functionals/relu.cu
        src/core/nn/functionals/relu.cu
        src/core/nn/functionals/activation.cuh)

set_target_properties(Polonium PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)

target_include_directories(Polonium PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Linkowanie z cuBLAS
target_link_libraries(Polonium PRIVATE CUDA::cublas)

add_executable(test_operators example/test_operators.cpp)
target_link_libraries(test_operators PRIVATE Polonium)
target_include_directories(test_operators PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
