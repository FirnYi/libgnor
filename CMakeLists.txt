cmake_minimum_required(VERSION 3.16)

project(libnvmf C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80")
endif()

option(LAT_DEBUG "Enable latency debug" OFF)
option(DEBUG "Enable debug" OFF)
option(MALLOC_DEBUG "Enable malloc debug" OFF)
option(NVMF_FIO_GPU_TIMING "Enable --timing fine-grained poll/commit/submit stats in nvmf-fio-gpu (adds overhead when disabled at runtime)" OFF)
option(NVMF_GPU_VALIDATE_RDMA_ADDR "Enable GPU-side RDMA buffer and offset validation in submit fast path (adds per-IO overhead, disabled by default)" ON)
option(EXPORT_COMPILE_COMMANDS "Export compile_commands.json for clangd" ON)

if(EXPORT_COMPILE_COMMANDS)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    file(REMOVE "${CMAKE_CURRENT_SOURCE_DIR}/compile_commands.json")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E create_symlink
                "${CMAKE_BINARY_DIR}/compile_commands.json"
                "${CMAKE_CURRENT_SOURCE_DIR}/compile_commands.json"
    )
endif()

set(LIBNVMF_OUTPUT_DIR ${CMAKE_BINARY_DIR}/libnvmf)
set(EXAMPLES_OUTPUT_DIR ${CMAKE_BINARY_DIR}/examples)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${EXAMPLES_OUTPUT_DIR})

find_package(Threads REQUIRED)
find_library(RDMACM_LIBRARY rdmacm)
find_library(IBVERBS_LIBRARY ibverbs)
find_library(MLX5_LIBRARY mlx5)

# DOCA Support
set(DOCA_DIR "/opt/mellanox/doca")
find_library(DOCA_GPUNETIO_LIBRARY doca_gpunetio PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
find_library(DOCA_GPUNETIO_DEVICE_LIBRARY doca_gpunetio_device PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
find_library(DOCA_COMMON_LIBRARY doca_common PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
find_library(DOCA_RDMA_LIBRARY doca_rdma PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)

if(NOT RDMACM_LIBRARY)
    message(FATAL_ERROR "rdmacm library not found")
endif()
if(NOT IBVERBS_LIBRARY)
    message(FATAL_ERROR "ibverbs library not found")
endif()
if(NOT MLX5_LIBRARY)
    message(WARNING "mlx5 library not found, GPU Direct IO might fail")
endif()
if(NOT DOCA_GPUNETIO_LIBRARY)
    message(WARNING "doca_gpunetio library not found, GPU Direct IO will be disabled")
endif()
if(NOT DOCA_RDMA_LIBRARY)
    message(WARNING "doca_rdma library not found, DOCA Native will be disabled")
endif()

find_library(CUDART_LIBRARY cudart PATHS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES} NO_DEFAULT_PATH)
if(NOT CUDART_LIBRARY)
    find_library(CUDART_LIBRARY cudart)
endif()

set(LIBNVMF_SOURCES
    src/common/buddy.c
    src/common/channel.c
    src/cpu/channel_cpu.c
    src/gpu/channel_gpu.cu
    src/gpu/mem_gpu.cu
    src/common/ctrl.c
    src/common/fabrics.c
    src/cpu/io_cpu.c
    src/gpu/io_gpu.cu
    src/common/options.c
    src/common/queue.c
    src/host/admin_queue.c
    src/common/slab.c
    src/common/transport-rdma.c
    src/common/transport-rdma_verbs.c
    src/host/transport-rdma_admin.c
    src/gpu/transport-rdma_gpu.c
    src/cpu/transport-rdma_cpu.c
    src/common/transport.c
    src/common/utils.c
)

set(COMMON_C_FLAGS
    -g
    -O2
    -fno-strict-aliasing
    -Wall
    -Wstrict-prototypes
    -Werror
    -Wno-format-truncation
    -Wno-unused-result
    -Wno-deprecated-declarations
    -Wno-deprecated-gpu-targets
)

set(COMMON_CUDA_FLAGS
    -g
    -O2
    -Wno-deprecated-declarations
    -Wno-deprecated-gpu-targets
)

add_library(nvmf_shared SHARED ${LIBNVMF_SOURCES})
set_property(TARGET nvmf_shared PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET nvmf_shared PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(nvmf_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${DOCA_DIR}/include
)
target_compile_definitions(nvmf_shared PRIVATE _GNU_SOURCE)
target_compile_options(nvmf_shared PRIVATE
    $<$<COMPILE_LANGUAGE:C>:${COMMON_C_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>
)
target_link_libraries(nvmf_shared PUBLIC Threads::Threads ${RDMACM_LIBRARY} ${IBVERBS_LIBRARY} ${MLX5_LIBRARY} ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY} ${CUDART_LIBRARY})

add_library(nvmf_static STATIC ${LIBNVMF_SOURCES})
set_property(TARGET nvmf_static PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(nvmf_static PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${DOCA_DIR}/include
)
target_compile_definitions(nvmf_static PRIVATE _GNU_SOURCE)
target_compile_options(nvmf_static PRIVATE
    $<$<COMPILE_LANGUAGE:C>:${COMMON_C_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>
)
target_link_libraries(nvmf_static PUBLIC Threads::Threads ${RDMACM_LIBRARY} ${IBVERBS_LIBRARY} ${MLX5_LIBRARY} ${DOCA_GPUNETIO_LIBRARY} ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY})

if(LAT_DEBUG)
    target_compile_definitions(nvmf_shared PRIVATE LAT_DEBUG)
    target_compile_definitions(nvmf_static PRIVATE LAT_DEBUG)
endif()
if(DEBUG)
    target_compile_definitions(nvmf_shared PRIVATE DEBUG)
    target_compile_definitions(nvmf_static PRIVATE DEBUG)
endif()
if(MALLOC_DEBUG)
    target_compile_definitions(nvmf_shared PRIVATE MALLOC_DEBUG)
    target_compile_definitions(nvmf_static PRIVATE MALLOC_DEBUG)
endif()
if(NVMF_FIO_GPU_TIMING)
    target_compile_definitions(nvmf_shared PRIVATE NVMF_FIO_GPU_ENABLE_TIMING)
    target_compile_definitions(nvmf_static PRIVATE NVMF_FIO_GPU_ENABLE_TIMING)
endif()
if(NVMF_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(nvmf_shared PRIVATE NVMF_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(nvmf_static PRIVATE NVMF_GPU_VALIDATE_RDMA_ADDR)
endif()

set_target_properties(nvmf_shared PROPERTIES
    OUTPUT_NAME nvmf
    ARCHIVE_OUTPUT_DIRECTORY ${LIBNVMF_OUTPUT_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${LIBNVMF_OUTPUT_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${LIBNVMF_OUTPUT_DIR}
)

set_target_properties(nvmf_static PROPERTIES
    OUTPUT_NAME nvmf
    ARCHIVE_OUTPUT_DIRECTORY ${LIBNVMF_OUTPUT_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${LIBNVMF_OUTPUT_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${LIBNVMF_OUTPUT_DIR}
)

add_custom_target(libnvmf DEPENDS nvmf_shared nvmf_static)

# Examples - link nvmf_static (same as GPU examples). Using nvmf_shared causes
# CUDA RegisterLinkedBinary to run when .so loads and can segfault; static link
# runs init in executable context.
add_executable(nvmf-fio examples/nvmf-fio.c)
target_link_libraries(nvmf-fio nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY})

add_executable(nvmf-fio-cpu-to-gpu examples/nvmf-fio-cpu-to-gpu.cu)
set_target_properties(nvmf-fio-cpu-to-gpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(nvmf-fio-cpu-to-gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(nvmf-fio-cpu-to-gpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(nvmf-fio-cpu-to-gpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY})
target_compile_options(nvmf-fio-cpu-to-gpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(nvmf-io examples/nvmf-io.c)
target_link_libraries(nvmf-io nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY})

add_executable(nvmf-identify examples/nvmf-identify.c)
target_link_libraries(nvmf-identify nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY})

add_executable(nvmf-gpu-io examples/nvmf-gpu-io.cu)
set_target_properties(nvmf-gpu-io PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(nvmf-gpu-io PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(nvmf-gpu-io PRIVATE ${DOCA_DIR}/include)
target_link_libraries(nvmf-gpu-io nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(nvmf-gpu-io PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(nvmf-gpu-io-verify examples/nvmf-gpu-io-verify.cu)
set_target_properties(nvmf-gpu-io-verify PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(nvmf-gpu-io-verify PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(nvmf-gpu-io-verify PRIVATE ${DOCA_DIR}/include)
target_link_libraries(nvmf-gpu-io-verify nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(nvmf-gpu-io-verify PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(nvmf-fio-gpu examples/nvmf-fio-gpu.cu)
set_target_properties(nvmf-fio-gpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(nvmf-fio-gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(nvmf-fio-gpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(nvmf-fio-gpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(nvmf-fio-gpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
if(NVMF_FIO_GPU_TIMING)
    target_compile_definitions(nvmf-fio-gpu PRIVATE NVMF_FIO_GPU_ENABLE_TIMING)
endif()
if(NVMF_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(nvmf-fio-gpu PRIVATE NVMF_GPU_VALIDATE_RDMA_ADDR)
endif()

add_executable(nvmf-fio-gpu-replica examples/nvmf-fio-gpu-replica.cu)
set_target_properties(nvmf-fio-gpu-replica PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(nvmf-fio-gpu-replica PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(nvmf-fio-gpu-replica PRIVATE ${DOCA_DIR}/include)
target_link_libraries(nvmf-fio-gpu-replica nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(nvmf-fio-gpu-replica PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
if(NVMF_FIO_GPU_TIMING)
    target_compile_definitions(nvmf-fio-gpu-replica PRIVATE NVMF_FIO_GPU_ENABLE_TIMING)
endif()
if(NVMF_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(nvmf-fio-gpu-replica PRIVATE NVMF_GPU_VALIDATE_RDMA_ADDR)
endif()

add_custom_target(examples DEPENDS
    nvmf-fio
    nvmf-fio-cpu-to-gpu
    nvmf-io
    nvmf-identify
    nvmf-gpu-io
    nvmf-gpu-io-verify
    nvmf-fio-gpu
    nvmf-fio-gpu-replica)
