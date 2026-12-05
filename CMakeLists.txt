cmake_minimum_required(VERSION 3.16)

project(libgnor C CXX)

option(GNOR_BUILD_CLIENT "Build the GPU client library and examples (requires CUDA and DOCA)" ON)
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
if(NOT GNOR_BUILD_CLIENT)
    if(NOT BUILD_TESTING)
        message(FATAL_ERROR "Enable GNOR_BUILD_CLIENT or BUILD_TESTING")
    endif()
    return()
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80")
endif()

enable_language(CUDA)

option(LAT_DEBUG "Enable latency debug" OFF)
option(DEBUG "Enable debug" OFF)
option(MALLOC_DEBUG "Enable malloc debug" OFF)
option(GNOR_FIO_GPU_TIMING "Enable --timing fine-grained poll/commit/submit stats in gnor-fio-gpu (adds overhead when disabled at runtime)" OFF)
option(GNOR_GPU_VALIDATE_RDMA_ADDR "Enable GPU-side RDMA buffer and offset validation in submit fast path (adds per-IO overhead)" ON)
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

set(LIBGNOR_OUTPUT_DIR ${CMAKE_BINARY_DIR}/libgnor)
set(EXAMPLES_OUTPUT_DIR ${CMAKE_BINARY_DIR}/examples)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${EXAMPLES_OUTPUT_DIR})

find_package(Threads REQUIRED)
find_library(RDMACM_LIBRARY rdmacm)
find_library(IBVERBS_LIBRARY ibverbs)
find_library(MLX5_LIBRARY mlx5)

# DOCA Support
set(DOCA_DIR "/opt/mellanox/doca" CACHE PATH "DOCA SDK installation prefix")
find_library(DOCA_GPUNETIO_LIBRARY doca_gpunetio PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
find_library(DOCA_GPUNETIO_DEVICE_LIBRARY doca_gpunetio_device PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
find_library(DOCA_COMMON_LIBRARY doca_common PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
find_library(DOCA_RDMA_LIBRARY doca_rdma PATHS ${DOCA_DIR}/lib/x86_64-linux-gnu NO_DEFAULT_PATH)

find_library(CUDART_LIBRARY cudart PATHS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES} NO_DEFAULT_PATH)
if(NOT CUDART_LIBRARY)
    find_library(CUDART_LIBRARY cudart)
endif()

# The client only implements GPU data I/O; none of these backends is optional.
foreach(dependency IN ITEMS RDMACM_LIBRARY IBVERBS_LIBRARY MLX5_LIBRARY
        DOCA_GPUNETIO_LIBRARY DOCA_GPUNETIO_DEVICE_LIBRARY
        DOCA_COMMON_LIBRARY DOCA_RDMA_LIBRARY CUDART_LIBRARY)
    if(NOT ${dependency})
        message(FATAL_ERROR
            "Missing required GPU client dependency: ${dependency}. "
            "Install the RDMA/CUDA/DOCA development libraries and set DOCA_DIR as needed. "
            "For offline host tests only, configure with -DGNOR_BUILD_CLIENT=OFF.")
    endif()
endforeach()

set(LIBGNOR_SOURCES
    src/common/buddy.c
    src/common/channel.c
    src/gpu/channel_gpu.cu
    src/gpu/mem_gpu.cu
    src/common/ctrl.c
    src/common/fabrics.c
    src/gpu/io_gpu.cu
    src/common/options.c
    src/common/queue.c
    src/host/admin_queue.c
    src/common/slab.c
    src/common/transport-rdma.c
    src/common/transport-rdma_verbs.c
    src/host/transport-rdma_admin.c
    src/gpu/transport-rdma_gpu.c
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

add_library(gnor_shared SHARED ${LIBGNOR_SOURCES})
set_property(TARGET gnor_shared PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET gnor_shared PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(gnor_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${DOCA_DIR}/include
)
target_compile_definitions(gnor_shared PRIVATE _GNU_SOURCE)
target_compile_options(gnor_shared PRIVATE
    $<$<COMPILE_LANGUAGE:C>:${COMMON_C_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>
)
target_link_libraries(gnor_shared PUBLIC Threads::Threads ${RDMACM_LIBRARY} ${IBVERBS_LIBRARY} ${MLX5_LIBRARY} ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY} ${CUDART_LIBRARY})

add_library(gnor_static STATIC ${LIBGNOR_SOURCES})
set_property(TARGET gnor_static PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(gnor_static PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${DOCA_DIR}/include
)
target_compile_definitions(gnor_static PRIVATE _GNU_SOURCE)
target_compile_options(gnor_static PRIVATE
    $<$<COMPILE_LANGUAGE:C>:${COMMON_C_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>
)
target_link_libraries(gnor_static PUBLIC Threads::Threads ${RDMACM_LIBRARY} ${IBVERBS_LIBRARY} ${MLX5_LIBRARY} ${DOCA_GPUNETIO_LIBRARY} ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY})

if(LAT_DEBUG)
    target_compile_definitions(gnor_shared PRIVATE LAT_DEBUG)
    target_compile_definitions(gnor_static PRIVATE LAT_DEBUG)
endif()
if(DEBUG)
    target_compile_definitions(gnor_shared PRIVATE DEBUG)
    target_compile_definitions(gnor_static PRIVATE DEBUG)
endif()
if(MALLOC_DEBUG)
    target_compile_definitions(gnor_shared PRIVATE MALLOC_DEBUG)
    target_compile_definitions(gnor_static PRIVATE MALLOC_DEBUG)
endif()
if(GNOR_FIO_GPU_TIMING)
    target_compile_definitions(gnor_shared PRIVATE GNOR_FIO_GPU_ENABLE_TIMING)
    target_compile_definitions(gnor_static PRIVATE GNOR_FIO_GPU_ENABLE_TIMING)
endif()
if(GNOR_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(gnor_shared PRIVATE GNOR_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(gnor_static PRIVATE GNOR_GPU_VALIDATE_RDMA_ADDR)
endif()

set_target_properties(gnor_shared PROPERTIES
    OUTPUT_NAME gnor
    ARCHIVE_OUTPUT_DIRECTORY ${LIBGNOR_OUTPUT_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${LIBGNOR_OUTPUT_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${LIBGNOR_OUTPUT_DIR}
)

set_target_properties(gnor_static PROPERTIES
    OUTPUT_NAME gnor
    ARCHIVE_OUTPUT_DIRECTORY ${LIBGNOR_OUTPUT_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${LIBGNOR_OUTPUT_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${LIBGNOR_OUTPUT_DIR}
)

add_custom_target(libgnor DEPENDS gnor_shared gnor_static)

# GPU examples use static linking for CUDA device code.
add_executable(gnor-gpu-io examples/gnor-gpu-io.cu)
set_target_properties(gnor-gpu-io PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(gnor-gpu-io PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(gnor-gpu-io PRIVATE ${DOCA_DIR}/include)
target_link_libraries(gnor-gpu-io gnor_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(gnor-gpu-io PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(gnor-gpu-io-verify examples/gnor-gpu-io-verify.cu)
set_target_properties(gnor-gpu-io-verify PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(gnor-gpu-io-verify PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(gnor-gpu-io-verify PRIVATE ${DOCA_DIR}/include)
target_link_libraries(gnor-gpu-io-verify gnor_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(gnor-gpu-io-verify PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(gnor-fio-gpu examples/gnor-fio-gpu.cu)
set_target_properties(gnor-fio-gpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(gnor-fio-gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(gnor-fio-gpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(gnor-fio-gpu gnor_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(gnor-fio-gpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
if(GNOR_FIO_GPU_TIMING)
    target_compile_definitions(gnor-fio-gpu PRIVATE GNOR_FIO_GPU_ENABLE_TIMING)
endif()
if(GNOR_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(gnor-fio-gpu PRIVATE GNOR_GPU_VALIDATE_RDMA_ADDR)
endif()

add_executable(gnor-fio-gpu-replica examples/gnor-fio-gpu-replica.cu)
set_target_properties(gnor-fio-gpu-replica PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(gnor-fio-gpu-replica PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(gnor-fio-gpu-replica PRIVATE ${DOCA_DIR}/include)
target_link_libraries(gnor-fio-gpu-replica gnor_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(gnor-fio-gpu-replica PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
if(GNOR_FIO_GPU_TIMING)
    target_compile_definitions(gnor-fio-gpu-replica PRIVATE GNOR_FIO_GPU_ENABLE_TIMING)
endif()
if(GNOR_GPU_VALIDATE_RDMA_ADDR)
    target_compile_definitions(gnor-fio-gpu-replica PRIVATE GNOR_GPU_VALIDATE_RDMA_ADDR)
endif()

add_custom_target(examples DEPENDS
    gnor-gpu-io
    gnor-gpu-io-verify
    gnor-fio-gpu
    gnor-fio-gpu-replica)

if(BUILD_TESTING)
    foreach(example IN ITEMS gnor-gpu-io gnor-gpu-io-verify gnor-fio-gpu gnor-fio-gpu-replica)
        add_test(NAME ${example}_help COMMAND $<TARGET_FILE:${example}> --help)
        set_tests_properties(${example}_help PROPERTIES
            LABELS "offline;cli" TIMEOUT 15)
    endforeach()
endif()
