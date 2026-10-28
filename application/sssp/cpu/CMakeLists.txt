add_executable(sssp_cpu sssp_cpu.cu)
set_target_properties(sssp_cpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(sssp_cpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(sssp_cpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(sssp_cpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(sssp_cpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

