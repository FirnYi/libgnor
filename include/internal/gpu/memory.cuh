#ifndef LIBGNOR_GPU_MEMORY_CUH
#define LIBGNOR_GPU_MEMORY_CUH

#include "libgnor/gnor_gpu.cuh"

/* GPU-internal helpers shared between memory.cu and io.cu.
 * These are not part of the public host API and are only intended
 * to be used from device code. */

/* Validate that [addr, addr+len) is within the buddy allocator and block-aligned. */
__device__ int gnor_gpu_check_buddy(struct gnor_gpu_buddy_desc *buddy,
                                    const void *addr,
                                    uint64_t len);

/* Get RDMA address + rkey for buddy-backed GPU data buffer. */
__device__ void gnor_gpu_get_buddy_addr_rkey(struct gnor_gpu_channel_desc *ctx,
                                            void *buf,
                                            uint64_t *addr_out,
                                            uint32_t *rkey_out);

/* Resolve an external buffer handle + sub-range into RDMA address + rkey. */
__device__ int gnor_gpu_get_ext_addr_rkey(struct gnor_gpu_channel_desc *ctx,
                                          void *buf,
                                          unsigned long count,
                                          int ext_handle,
                                          uint64_t *addr_out,
                                          uint32_t *rkey_out);

#endif /* LIBGNOR_GPU_MEMORY_CUH */

