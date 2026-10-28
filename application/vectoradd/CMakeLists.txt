add_executable(vectoradd vectoradd.cu)
set_target_properties(vectoradd PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(vectoradd PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(vectoradd PRIVATE ${DOCA_DIR}/include)
target_link_libraries(vectoradd nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(vectoradd PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)

add_executable(vectoradd_cpu vectoradd_cpu.cu)
set_target_properties(vectoradd_cpu PROPERTIES LINKER_LANGUAGE CUDA)
set_target_properties(vectoradd_cpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(vectoradd_cpu PRIVATE ${DOCA_DIR}/include)
target_link_libraries(vectoradd_cpu nvmf_static ${DOCA_GPUNETIO_LIBRARY}
    -Wl,--whole-archive ${DOCA_GPUNETIO_DEVICE_LIBRARY} -Wl,--no-whole-archive
    ${DOCA_COMMON_LIBRARY})
target_compile_options(vectoradd_cpu PRIVATE -g -O2 -Wno-deprecated-declarations -Wno-deprecated-gpu-targets)
