add_executable(bin_striped_write bin_striped_write.c)
target_link_libraries(bin_striped_write nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY} ${DOCA_RDMA_LIBRARY})
target_compile_options(bin_striped_write PRIVATE -g -O2)

add_executable(image_cpu image_cpu.cu)
set_target_properties(image_cpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(image_cpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(image_cpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(image_cpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(image_cpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(image image.cu)
set_target_properties(image PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(image PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(image PRIVATE ${DOCA_DIR}/include)
target_link_libraries(image nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(image PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
