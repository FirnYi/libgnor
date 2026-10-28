add_executable(bfs_gpu bfs_gpu.cu)
set_target_properties(bfs_gpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(bfs_gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(bfs_gpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(bfs_gpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(bfs_gpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
