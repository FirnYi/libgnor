#ifndef LIBGNOR_GPU_CONNECT_CUH
#define LIBGNOR_GPU_CONNECT_CUH

#include "libgnor/gnor_gpu.cuh"

extern "C" {
#ifdef __CUDACC__
/** GPU Connect kernel: builds capsule from params, uses slot 0, same flow as IO. */
extern __global__ void gnor_gpu_io_qp_connect_kernel(struct gnor_gpu_channel_desc *ctx,
                                                     volatile uint32_t *flag);
#endif
}

#endif /* LIBGNOR_GPU_CONNECT_CUH */
