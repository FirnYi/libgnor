# Standalone build for train_gpt2_simple.cu (GPT-2 CUDA trainer, bundled llmc).
#
#   cd application/gpt2/origin
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#
# GPU arch: default is "native" (CMake 3.24+). Override e.g.:
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES=80
#
# Precision (matches llmc train_gpt2 Makefile):
#   cmake -B build -DGPT2_PRECISION=BF16   # default
#   cmake -B build -DGPT2_PRECISION=FP32
#   cmake -B build -DGPT2_PRECISION=FP16

cmake_minimum_required(VERSION 3.18)

project(train_gpt2_simple_proj LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()
endif()

find_package(CUDAToolkit REQUIRED)

set(GPT2_PRECISION "BF16" CACHE STRING "Training precision: BF16, FP32, or FP16")
set_property(CACHE GPT2_PRECISION PROPERTY STRINGS BF16 FP32 FP16)

# cufile.h is usually under targets/.../include, not the top-level CUDA include.
set(_cufile_include "")
foreach(_root IN ITEMS "${CUDAToolkit_ROOT}" "$ENV{CUDA_PATH}" "$ENV{CUDA_HOME}")
    if(_root)
        if(EXISTS "${_root}/targets/x86_64-linux/include/cufile.h")
            set(_cufile_include "${_root}/targets/x86_64-linux/include")
            break()
        elseif(EXISTS "${_root}/targets/x86_64-linux-gnu/include/cufile.h")
            set(_cufile_include "${_root}/targets/x86_64-linux-gnu/include")
            break()
        endif()
    endif()
endforeach()
if(NOT _cufile_include AND EXISTS "${CUDAToolkit_INCLUDE_DIRS}/cufile.h")
    set(_cufile_include "${CUDAToolkit_INCLUDE_DIRS}")
endif()

set(CUFILE_INCLUDE_DIR "${_cufile_include}" CACHE PATH "Directory containing cufile.h")
if(NOT CUFILE_INCLUDE_DIR OR NOT EXISTS "${CUFILE_INCLUDE_DIR}/cufile.h")
    message(FATAL_ERROR
        "cufile.h not found. Install CUDA GPUDirect Storage or set -DCUFILE_INCLUDE_DIR=... "
        "(expected next to CUDAToolkit under targets/x86_64-linux/include).")
endif()

find_library(CUFILE_LIBRARY cufile
    HINTS
        "${CUDAToolkit_ROOT}/targets/x86_64-linux/lib"
        "${CUDAToolkit_ROOT}/targets/x86_64-linux-gnu/lib"
        "${CUDAToolkit_LIBRARY_DIR}"
)
if(NOT CUFILE_LIBRARY)
    message(FATAL_ERROR "libcufile not found; install CUDA GDS or set CUFILE_LIBRARY.")
endif()

find_library(NVML_LIBRARY nvidia-ml
    HINTS
        "${CUDAToolkit_LIBRARY_DIR}/stubs"
        "${CUDAToolkit_LIBRARY_DIR}"
)
if(NOT NVML_LIBRARY)
    message(FATAL_ERROR "libnvidia-ml not found (needed by mfu.h).")
endif()

add_executable(train_gpt2_simple train_gpt2_simple.cu gpt2_train_disk_io.cu)

set_target_properties(train_gpt2_simple PROPERTIES
    LINKER_LANGUAGE CUDA
    CUDA_SEPARABLE_COMPILATION ON
)

target_include_directories(train_gpt2_simple PRIVATE "${CUFILE_INCLUDE_DIR}")

if(GPT2_PRECISION STREQUAL "FP32")
    target_compile_definitions(train_gpt2_simple PRIVATE ENABLE_FP32)
elseif(GPT2_PRECISION STREQUAL "FP16")
    target_compile_definitions(train_gpt2_simple PRIVATE ENABLE_FP16)
else()
    target_compile_definitions(train_gpt2_simple PRIVATE ENABLE_BF16)
endif()

target_compile_options(train_gpt2_simple PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Wno-deprecated-gpu-targets>
)

target_link_libraries(train_gpt2_simple PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    ${CUFILE_LIBRARY}
    ${NVML_LIBRARY}
)
