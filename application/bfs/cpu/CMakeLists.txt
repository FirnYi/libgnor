add_executable(bfs_cpu bfs_cpu.cu)
set_target_properties(bfs_cpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(bfs_cpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(bfs_cpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(bfs_cpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(bfs_cpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
