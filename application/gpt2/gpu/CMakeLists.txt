# train_gpt2_nvmf_gpu: GPT-2 trainer; NVMf model load/checkpoint on GPU path (libnvmf GPU channel).
#
# From libnvmf repo root (recommended):
#   cmake -B build && cmake --build build --target train_gpt2_nvmf_gpu -j
#
# Standalone from this directory:
#   cmake -B build && cmake --build build -j

cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(gpt2_gpu_nvmf LANGUAGES CXX CUDA)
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
endif()

if(NOT TARGET nvmf_static)
    get_filename_component(_libnvmf_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
    add_subdirectory("${_libnvmf_root}" "${CMAKE_BINARY_DIR}/_libnvmf_for_gpt2_gpu")
endif()

if(NOT DEFINED DOCA_DIR)
    set(DOCA_DIR "/opt/mellanox/doca")
endif()

find_package(CUDAToolkit REQUIRED)

set(GPT2_PRECISION "BF16" CACHE STRING "Training precision: BF16, FP32, or FP16")
set_property(CACHE GPT2_PRECISION PROPERTY STRINGS BF16 FP32 FP16)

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
if(NOT _cufile_include)
    message(FATAL_ERROR "cufile.h not found.")
endif()

find_library(CUFILE_LIBRARY cufile
    HINTS
        "${CUDAToolkit_ROOT}/targets/x86_64-linux/lib"
        "${CUDAToolkit_ROOT}/targets/x86_64-linux-gnu/lib"
        "${CUDAToolkit_LIBRARY_DIR}"
)
if(NOT CUFILE_LIBRARY)
    message(FATAL_ERROR "libcufile not found.")
endif()

find_library(NVML_LIBRARY nvidia-ml
    HINTS
        "${CUDAToolkit_LIBRARY_DIR}/stubs"
        "${CUDAToolkit_LIBRARY_DIR}"
)
if(NOT NVML_LIBRARY)
    message(FATAL_ERROR "libnvidia-ml not found.")
endif()

if(NOT DOCA_GPUNETIO_LIBRARY)
    find_library(DOCA_GPUNETIO_LIBRARY doca_gpunetio PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
    find_library(DOCA_GPUNETIO_DEVICE_LIBRARY doca_gpunetio_device PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
    find_library(DOCA_COMMON_LIBRARY doca_common PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
    find_library(DOCA_RDMA_LIBRARY doca_rdma PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
endif()

add_executable(train_gpt2_nvmf_gpu
    train_gpt2_nvmf.cu
    gpt2_train_disk_io.cu
    gpt2_nvmf_model_load.cu
    gpt2_nvmf_checkpoint_write.cu
)

set_target_properties(train_gpt2_nvmf_gpu PROPERTIES
    LINKER_LANGUAGE CUDA
    CUDA_SEPARABLE_COMPILATION ON
)

get_filename_component(_origin_dir "${CMAKE_CURRENT_SOURCE_DIR}/../origin" ABSOLUTE)
target_include_directories(train_gpt2_nvmf_gpu PRIVATE
    "${_origin_dir}"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cufile_include}"
    "${DOCA_DIR}/include"
)

if(GPT2_PRECISION STREQUAL "FP32")
    target_compile_definitions(train_gpt2_nvmf_gpu PRIVATE ENABLE_FP32)
elseif(GPT2_PRECISION STREQUAL "FP16")
    target_compile_definitions(train_gpt2_nvmf_gpu PRIVATE ENABLE_FP16)
else()
    target_compile_definitions(train_gpt2_nvmf_gpu PRIVATE ENABLE_BF16)
endif()

target_compile_options(train_gpt2_nvmf_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Wno-deprecated-gpu-targets>
)

target_link_libraries(train_gpt2_nvmf_gpu PRIVATE
    nvmf_static
    ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive
    ${DOCA_GPUNETIO_DEVICE_LIBRARY}
    -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY}
    ${DOCA_RDMA_LIBRARY}
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    ${CUFILE_LIBRARY}
    ${NVML_LIBRARY}
)
