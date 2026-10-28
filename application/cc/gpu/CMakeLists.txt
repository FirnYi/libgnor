add_executable(cc_gpu cc_gpu.cu)
set_target_properties(cc_gpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(cc_gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(cc_gpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(cc_gpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(cc_gpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
