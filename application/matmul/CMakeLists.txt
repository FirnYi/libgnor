add_executable(matmul matmul.cu)
set_target_properties(matmul PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(matmul PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(matmul PRIVATE ${DOCA_DIR}/include)
target_link_libraries(matmul nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(matmul PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(matmul_cpu matmul_cpu.cu)
set_target_properties(matmul_cpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(matmul_cpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(matmul_cpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(matmul_cpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(matmul_cpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
