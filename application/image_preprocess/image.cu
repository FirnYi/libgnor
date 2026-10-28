/*
 * Image resize over NVMe-oF GPU path: read striped 512×512×3 RGB pages from a target, bilinear
 * resize on GPU, write striped output pages back.
 *
 * Logical page: 4096 bytes. Striping: global page index M → ns_idx = M % N,
 * page_in_ns = M / N, offset = page_in_ns * 4096 (same as image_cpu.cu / matmul read path).
 *
 * Data buffers: zero-copy via ext_buf (same pattern as application/matmul/matmul.cu).
 *
 * --replica=R: phase-3 write issues R NVMe writes per logical output page to consecutive LBAs
 * (page_in_ns = j*R + r) per channel, matching matmul/vectoradd.
 */

#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

#include "libnvmf/nvmf.h"
#include "libnvmf/nvmf_gpu.cuh"

#define CUDA_CHECK(call)                                                                               \
    do {                                                                                               \
        cudaError_t err = call;                                                                        \
        if (err != cudaSuccess) {                                                                      \
            fprintf(stderr, "CUDA error at %s:%d code=%d(%s)\n", __FILE__, __LINE__, err,              \
                    cudaGetErrorString(err));                                                          \
            exit(1);                                                                                   \
        }                                                                                              \
    } while (0)

#define IMAGE_PAGE_BYTES 4096U

#define IMAGE_IN_W 512U
#define IMAGE_IN_H 512U
#define IMAGE_IN_C 3U
#define IMAGE_IN_PAYLOAD_BYTES ((size_t)IMAGE_IN_W * (size_t)IMAGE_IN_H * (size_t)IMAGE_IN_C)
#define IMAGE_IN_PAGES_PER_IMAGE ((unsigned int)(IMAGE_IN_PAYLOAD_BYTES / (size_t)IMAGE_PAGE_BYTES))

#ifndef NVMF_DEF_MAX_CHANNELS
#define NVMF_DEF_MAX_CHANNELS 128U
#endif

#ifndef IMAGE_IO_DEPTH_MAX
#define IMAGE_IO_DEPTH_MAX 64U
#endif

#ifndef IMAGE_POLL_THREADS_MAX
#define IMAGE_POLL_THREADS_MAX 32U
#endif

struct vec_async_cb {
    volatile int done;
    unsigned short status;
    int handled;
};

struct vec_io_slot {
    struct vec_async_cb cb;
    struct iovec iov;
    uint32_t iovcnt;
    uint8_t *dst;
    int ext_handle;
};

__device__ void vec_io_async_cb(unsigned short status, void *opaque)
{
    struct vec_io_slot *s = (struct vec_io_slot *)opaque;
    if (!s)
        return;
    s->cb.status = status;
    s->cb.done = 1;
}

__device__ void image_read_ext_unreg(struct nvmf_gpu_channel_desc *ctx, uint32_t ext_h)
{
    nvmf_gpu_unregister_ext_buf(ctx, ext_h);
}

__device__ void image_write_ext_unreg(struct nvmf_gpu_channel_desc *ctx, uint32_t ext_h)
{
    nvmf_gpu_unregister_ext_buf(ctx, ext_h);
}

/*
 * Phase 1: read input pages into d_in (striped, global M in [0, P_read)).
 */
__global__ void image_read_ns_kernel(struct nvmf_gpu_channel_desc ctx, uint8_t *d_in, unsigned int nsid,
                                     unsigned int ns_idx, unsigned int N, unsigned long P_read,
                                     unsigned int iodepth, int *d_err, uint64_t buf_bytes,
                                     uint32_t ext_rkey)
{
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t bdim = (uint32_t)blockDim.x;

    __shared__ struct vec_io_slot slots[IMAGE_IO_DEPTH_MAX];
    __shared__ struct nvmf_gpu_poll_parallel_state shared_poll_state;
    __shared__ int shared_poll_ret;
    __shared__ int shared_proto_mismatch;
    __shared__ int shared_err;
    __shared__ int shared_io_err;
    __shared__ unsigned int shared_batch;
    __shared__ unsigned int shared_completed;
    __shared__ unsigned long shared_M;
    __shared__ unsigned int shared_pool_depth;
    __shared__ uint32_t shared_ext_h;

    if (tid == 0) {
        shared_err = 0;
        shared_io_err = 0;
        shared_M = (unsigned long)ns_idx;
        if (!ctx.gpu_rdma || !ctx.cmd_buf_arr || ctx.qsize == 0 || !ctx.slot_ring.recv_ring_head ||
            !ctx.slot_ring.recv_ring_tail || !ctx.req_state.req_by_cid || !ctx.req_state.slot_bind_cid)
            shared_err = -22;
        else if (ctx.data_buddy.block_size == 0 || ctx.data_buddy.l0_units == 0 ||
                 !ctx.data_buddy.base_addr || !ctx.data_buddy.bitmap_l0 || !ctx.data_buddy.bitmap_l1 ||
                 !ctx.data_buddy.bitmap_l2 || !ctx.data_buddy.alloc_order ||
                 !ctx.data_buddy.alloc_span_blocks)
            shared_err = -22;
    }
    __syncthreads();
    if (shared_err != 0) {
        if (tid == 0 && d_err)
            *d_err = shared_err;
        return;
    }

    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > IMAGE_IO_DEPTH_MAX)
        depth = IMAGE_IO_DEPTH_MAX;

    if (tid == 0) {
        shared_err = 0;
        shared_pool_depth = depth;
        uint32_t h = 0U;
        if (nvmf_gpu_register_ext_buf(&ctx, d_in, buf_bytes, ext_rkey, &h) != 0) {
            shared_pool_depth = 0U;
            if (d_err)
                *d_err = -EINVAL;
            shared_err = -EINVAL;
        } else {
            shared_ext_h = h;
        }
        for (unsigned int i = 0; i < depth; i++)
            slots[i].iovcnt = 0U;
    }
    __syncthreads();
    if (shared_err != 0 || shared_pool_depth == 0U)
        return;

    struct nvmf_gpu_io_opts opts;
    opts.flags = NVMF_GPU_IO_F_DEFER_COMMIT;
    opts.timing_slot_sum = NULL;
    opts.timing_validate_sum = NULL;
    opts.timing_get_buf_sum = NULL;
    opts.timing_build_sum = NULL;
    opts.timing_send_sum = NULL;
    opts.timing_count = NULL;

    while (shared_M < P_read) {
        if (tid == 0) {
            shared_err = 0;
            shared_io_err = 0;
            unsigned long limit = P_read;
            unsigned long span = (limit > shared_M) ? (limit - shared_M) : 0UL;
            unsigned long remain = (span + (unsigned long)N - 1UL) / (unsigned long)N;
            unsigned int batch =
                (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
            if (batch > shared_pool_depth)
                batch = shared_pool_depth;
            shared_batch = batch;
            if (batch == 0U)
                shared_err = -EINVAL;
            shared_completed = 0U;
        }
        __syncthreads();
        if (shared_err != 0) {
            if (tid == 0)
                image_read_ext_unreg(&ctx, shared_ext_h);
            return;
        }

        for (unsigned int i = tid; i < shared_batch; i += bdim) {
            unsigned long Mi = shared_M + (unsigned long)i * (unsigned long)N;
            slots[i].dst = d_in + Mi * (unsigned long)IMAGE_PAGE_BYTES;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;

            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = page_in_ns * (unsigned long)IMAGE_PAGE_BYTES;

            slots[i].iov.iov_base = slots[i].dst;
            slots[i].iov.iov_len = IMAGE_PAGE_BYTES;
            slots[i].iovcnt = 1U;
            slots[i].ext_handle = (int)shared_ext_h;
            opts.ext_handles = &slots[i].ext_handle;
            opts.num_ext_handles = 1;

            struct nvmf_gpu_req *req =
                nvmf_gpu_read_async(&ctx, nsid, slots[i].iov.iov_base, IMAGE_PAGE_BYTES, offset, &opts,
                                    vec_io_async_cb, (void *)&slots[i]);
            if (!req) {
                int e = -((int)Mi + 1000);
                (void)atomicCAS(&shared_err, 0, e);
                if (d_err)
                    (void)atomicCAS(d_err, 0, e);
            }
        }
        __syncthreads();
        if (tid == 0 && shared_err == 0) {
            int cret = nvmf_gpu_channel_io_commit(&ctx);
            if (cret != 0) {
                if (d_err)
                    *d_err = cret;
                shared_err = cret;
            }
        }
        __syncthreads();
        if (shared_err != 0) {
            if (tid == 0)
                image_read_ext_unreg(&ctx, shared_ext_h);
            return;
        }

        while (shared_completed < shared_batch) {
            if (tid == 0) {
                shared_proto_mismatch = 0;
                shared_poll_state.proto_mismatch = &shared_proto_mismatch;
                shared_poll_ret = nvmf_gpu_poll_begin(&ctx, &shared_poll_state);
            }
            __syncthreads();
            if (shared_poll_ret == 0 && shared_poll_state.num_ops > 0) {
                for (uint32_t i = tid; i < shared_poll_state.num_ops; i += bdim)
                    nvmf_gpu_poll_dispatch_one(&ctx, &shared_poll_state, i);
            }
            __syncthreads();
            if (tid == 0 && shared_poll_ret == 0 && shared_poll_state.num_ops > 0)
                shared_poll_ret = nvmf_gpu_poll_commit(&ctx, &shared_poll_state);
            __syncthreads();

            if (shared_poll_ret != 0 && shared_poll_ret != -EBUSY) {
                if (tid == 0) {
                    if (d_err)
                        *d_err = shared_poll_ret;
                    shared_err = shared_poll_ret;
                }
            } else if (shared_poll_ret == 0) {
                for (unsigned int i = tid; i < shared_batch; i += bdim) {
                    if (slots[i].cb.done && !slots[i].cb.handled) {
                        slots[i].cb.handled = 1;
                        if (slots[i].cb.status != 0) {
                            int e = -(int)slots[i].cb.status - 3000;
                            (void)atomicCAS(&shared_io_err, 0, e);
                        }
                        atomicAdd(&shared_completed, 1U);
                    }
                }
            }
            __syncthreads();
            if (tid == 0 && shared_io_err != 0) {
                shared_err = shared_io_err;
                if (d_err)
                    *d_err = shared_io_err;
            }
            __syncthreads();
            if (shared_err != 0) {
                if (tid == 0)
                    image_read_ext_unreg(&ctx, shared_ext_h);
                return;
            }
        }

        if (tid == 0)
            shared_M += (unsigned long)shared_batch * (unsigned long)N;
        __syncthreads();
    }

    if (tid == 0) {
        if (d_err)
            *d_err = 0;
        image_read_ext_unreg(&ctx, shared_ext_h);
    }
}

__global__ void resize_bilinear_rgb_kernel(const uint8_t *src_base, uint8_t *dst_base,
                                           unsigned int num_images, unsigned int in_w, unsigned int in_h,
                                           unsigned int out_w, unsigned int out_h, size_t stride_in_bytes,
                                           size_t stride_out_bytes)
{
    size_t out_pixels = (size_t)out_w * (size_t)out_h;
    size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = out_pixels * (size_t)num_images;

    for (; tid < total; tid += stride) {
        unsigned int img = (unsigned int)(tid / out_pixels);
        size_t rem = tid - (size_t)img * out_pixels;
        unsigned int oy = (unsigned int)(rem / (size_t)out_w);
        unsigned int ox = (unsigned int)(rem % (size_t)out_w);

        const uint8_t *src = src_base + (size_t)img * stride_in_bytes;
        uint8_t *dst = dst_base + (size_t)img * stride_out_bytes;

        float fx = (((float)ox + 0.5f) * (float)in_w / (float)out_w) - 0.5f;
        float fy = (((float)oy + 0.5f) * (float)in_h / (float)out_h) - 0.5f;

        int x0 = (int)floorf(fx);
        int y0 = (int)floorf(fy);
        float dx = fx - (float)x0;
        float dy = fy - (float)y0;

        int x1 = x0 + 1;
        int y1 = y0 + 1;
        if (x0 < 0)
            x0 = 0;
        if (y0 < 0)
            y0 = 0;
        if (x1 >= (int)in_w)
            x1 = (int)in_w - 1;
        if (y1 >= (int)in_h)
            y1 = (int)in_h - 1;
        if (x0 > x1)
            x0 = x1;
        if (y0 > y1)
            y0 = y1;

        size_t row0 = (size_t)y0 * (size_t)in_w;
        size_t row1 = (size_t)y1 * (size_t)in_w;

        for (int c = 0; c < 3; c++) {
            float v00 = (float)src[(row0 + (size_t)x0) * 3U + (size_t)c];
            float v01 = (float)src[(row0 + (size_t)x1) * 3U + (size_t)c];
            float v10 = (float)src[(row1 + (size_t)x0) * 3U + (size_t)c];
            float v11 = (float)src[(row1 + (size_t)x1) * 3U + (size_t)c];
            float v0 = v00 * (1.f - dx) + v01 * dx;
            float v1 = v10 * (1.f - dx) + v11 * dx;
            float v = v0 * (1.f - dy) + v1 * dy;
            if (v < 0.f)
                v = 0.f;
            if (v > 255.f)
                v = 255.f;
            dst[((size_t)oy * (size_t)out_w + (size_t)ox) * 3U + (size_t)c] = (uint8_t)(v + 0.5f);
        }
    }
}

/*
 * Phase 3: write output pages from d_out. Per channel, logical output pages M = first_k, first_k+N, ...
 * in [P_read, P_read+P_write). n_replica: each logical j maps to LBAs page_in_ns = j*R + r (matmul layout).
 */
__global__ void image_write_ns_kernel(struct nvmf_gpu_channel_desc ctx, const uint8_t *d_out,
                                      unsigned int nsid, unsigned int ns_idx, unsigned int N,
                                      unsigned long P_read, unsigned long P_write, unsigned int n_replica,
                                      unsigned int iodepth, int *d_err, uint64_t buf_bytes, uint32_t ext_rkey)
{
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t bdim = (uint32_t)blockDim.x;

    __shared__ struct vec_io_slot slots[IMAGE_IO_DEPTH_MAX];
    __shared__ struct nvmf_gpu_poll_parallel_state shared_poll_state;
    __shared__ int shared_poll_ret;
    __shared__ int shared_proto_mismatch;
    __shared__ int shared_err;
    __shared__ int shared_io_err;
    __shared__ unsigned int shared_batch;
    __shared__ unsigned int shared_completed;
    __shared__ unsigned long shared_W;
    __shared__ unsigned long shared_total_W;
    __shared__ unsigned long shared_first_M;
    __shared__ unsigned int shared_pool_depth;
    __shared__ uint32_t shared_ext_h;

    if (tid == 0) {
        shared_err = 0;
        shared_io_err = 0;
        shared_W = 0UL;
        {
            unsigned long M = P_read;
            while (M % (unsigned long)N != (unsigned long)ns_idx)
                M++;
            shared_first_M = M;
            unsigned long limit = P_read + P_write;
            unsigned long num_pages = 0UL;
            if (limit > shared_first_M && shared_first_M < limit)
                num_pages = (limit - 1UL - shared_first_M) / (unsigned long)N + 1UL;
            unsigned int Rrep = n_replica ? n_replica : 1U;
            shared_total_W = num_pages * (unsigned long)Rrep;
        }
        if (!ctx.gpu_rdma || !ctx.cmd_buf_arr || ctx.qsize == 0 || !ctx.slot_ring.recv_ring_head ||
            !ctx.slot_ring.recv_ring_tail || !ctx.req_state.req_by_cid || !ctx.req_state.slot_bind_cid)
            shared_err = -22;
        else if (ctx.data_buddy.block_size == 0 || ctx.data_buddy.l0_units == 0 ||
                 !ctx.data_buddy.base_addr || !ctx.data_buddy.bitmap_l0 || !ctx.data_buddy.bitmap_l1 ||
                 !ctx.data_buddy.bitmap_l2 || !ctx.data_buddy.alloc_order ||
                 !ctx.data_buddy.alloc_span_blocks)
            shared_err = -22;
    }
    __syncthreads();
    if (shared_err != 0) {
        if (tid == 0 && d_err)
            *d_err = shared_err;
        return;
    }

    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > IMAGE_IO_DEPTH_MAX)
        depth = IMAGE_IO_DEPTH_MAX;

    if (tid == 0) {
        shared_err = 0;
        shared_pool_depth = depth;
        uint32_t h = 0U;
        if (nvmf_gpu_register_ext_buf(&ctx, (void *)d_out, buf_bytes, ext_rkey, &h) != 0) {
            shared_pool_depth = 0U;
            if (d_err)
                *d_err = -EINVAL;
            shared_err = -EINVAL;
        } else {
            shared_ext_h = h;
        }
        for (unsigned int i = 0; i < depth; i++)
            slots[i].iovcnt = 0U;
    }
    __syncthreads();
    if (shared_err != 0 || shared_pool_depth == 0U)
        return;

    struct nvmf_gpu_io_opts opts;
    opts.flags = NVMF_GPU_IO_F_DEFER_COMMIT;
    opts.timing_slot_sum = NULL;
    opts.timing_validate_sum = NULL;
    opts.timing_get_buf_sum = NULL;
    opts.timing_build_sum = NULL;
    opts.timing_send_sum = NULL;
    opts.timing_count = NULL;

    unsigned int Rrep = n_replica ? n_replica : 1U;

    while (shared_W < shared_total_W) {
        if (tid == 0) {
            shared_err = 0;
            shared_io_err = 0;
            unsigned long span = (shared_total_W > shared_W) ? (shared_total_W - shared_W) : 0UL;
            unsigned int batch =
                (unsigned int)((span > (unsigned long)depth) ? (unsigned long)depth : span);
            if (batch > shared_pool_depth)
                batch = shared_pool_depth;
            shared_batch = batch;
            if (batch == 0U)
                shared_err = -EINVAL;
        }
        __syncthreads();
        if (shared_err != 0) {
            if (tid == 0)
                image_write_ext_unreg(&ctx, shared_ext_h);
            return;
        }

        for (unsigned int i = tid; i < shared_batch; i += bdim) {
            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;

            unsigned long Wi = shared_W + (unsigned long)i;
            unsigned long j = Wi / (unsigned long)Rrep;
            unsigned long r = Wi % (unsigned long)Rrep;
            unsigned long Mi_global = shared_first_M + j * (unsigned long)N;
            unsigned long page_in_ns = j * (unsigned long)Rrep + r;
            unsigned long offset = page_in_ns * (unsigned long)IMAGE_PAGE_BYTES;

            slots[i].iov.iov_base =
                (void *)(d_out + (Mi_global - P_read) * (unsigned long)IMAGE_PAGE_BYTES);
            slots[i].iov.iov_len = IMAGE_PAGE_BYTES;
            slots[i].iovcnt = 1U;
            slots[i].ext_handle = (int)shared_ext_h;
            opts.ext_handles = &slots[i].ext_handle;
            opts.num_ext_handles = 1;

            struct nvmf_gpu_req *req =
                nvmf_gpu_write_async(&ctx, nsid, slots[i].iov.iov_base, IMAGE_PAGE_BYTES, offset, &opts,
                                     vec_io_async_cb, (void *)&slots[i]);
            if (!req) {
                int e = -((int)Wi + 2000);
                (void)atomicCAS(&shared_err, 0, e);
                if (d_err)
                    (void)atomicCAS(d_err, 0, e);
            }
        }
        __syncthreads();
        if (tid == 0 && shared_err == 0) {
            int cret = nvmf_gpu_channel_io_commit(&ctx);
            if (cret != 0) {
                if (d_err)
                    *d_err = cret;
                shared_err = cret;
            }
            shared_completed = 0U;
        }
        __syncthreads();
        if (shared_err != 0) {
            if (tid == 0)
                image_write_ext_unreg(&ctx, shared_ext_h);
            return;
        }

        while (shared_completed < shared_batch) {
            if (tid == 0) {
                shared_proto_mismatch = 0;
                shared_poll_state.proto_mismatch = &shared_proto_mismatch;
                shared_poll_ret = nvmf_gpu_poll_begin(&ctx, &shared_poll_state);
            }
            __syncthreads();
            if (shared_poll_ret == 0 && shared_poll_state.num_ops > 0) {
                for (uint32_t i = tid; i < shared_poll_state.num_ops; i += bdim)
                    nvmf_gpu_poll_dispatch_one(&ctx, &shared_poll_state, i);
            }
            __syncthreads();
            if (tid == 0 && shared_poll_ret == 0 && shared_poll_state.num_ops > 0)
                shared_poll_ret = nvmf_gpu_poll_commit(&ctx, &shared_poll_state);
            __syncthreads();

            if (shared_poll_ret != 0 && shared_poll_ret != -EBUSY) {
                if (tid == 0) {
                    if (d_err)
                        *d_err = shared_poll_ret;
                    shared_err = shared_poll_ret;
                }
            } else if (shared_poll_ret == 0) {
                for (unsigned int i = tid; i < shared_batch; i += bdim) {
                    if (slots[i].cb.done && !slots[i].cb.handled) {
                        slots[i].cb.handled = 1;
                        if (slots[i].cb.status != 0)
                            (void)atomicCAS(&shared_io_err, 0, -(int)slots[i].cb.status - 4000);
                        atomicAdd(&shared_completed, 1U);
                    }
                }
            }
            __syncthreads();
            if (tid == 0 && shared_io_err != 0) {
                shared_err = shared_io_err;
                if (d_err)
                    *d_err = shared_io_err;
            }
            __syncthreads();
            if (shared_err != 0) {
                if (tid == 0)
                    image_write_ext_unreg(&ctx, shared_ext_h);
                return;
            }
        }

        if (tid == 0)
            shared_W += (unsigned long)shared_batch;
        __syncthreads();
    }

    if (tid == 0) {
        if (d_err)
            *d_err = 0;
        image_write_ext_unreg(&ctx, shared_ext_h);
    }
}

static inline size_t image_align_up_bytes(size_t x, size_t align)
{
    return (x + align - 1) / align * align;
}

static void print_usage(void)
{
    printf("Usage: image [options]\n");
    printf("\t--transport=<trtype>    Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>           Transport address\n");
    printf("\t--trsvcid=<port>        Transport service ID (port)\n");
    printf("\t--nqn=<nqn>             Target NQN\n");
    printf("\t--images=<n>            Number of 512x512x3 RGB images (192 pages each)\n");
    printf("\t--out-w=<n>             Output width (default: 256)\n");
    printf("\t--out-h=<n>             Output height (default: 256)\n");
    printf("\t--channels=<n>          GPU I/O channels (default: namespace count; must equal N)\n");
    printf("\t--iodepth=<n>           Async batch depth per channel (default: 32, max %u)\n",
           (unsigned)IMAGE_IO_DEPTH_MAX);
    printf("\t--add-blocks=<n>        Resize kernel grid blocks (default: 0 = auto, ceil(pixels/256))\n");
    printf("\t--replica=<n>           Write each logical output page n times to consecutive LBAs (default: 1)\n");
    printf("\t--gpu-pcie=<addr>       GPU PCIe address (e.g. 0000:01:00.0); auto from CUDA if omitted\n");
    printf("\t--ib-dev=<name>         IB device name (e.g. mlx5_0)\n");
}

static int validate_image_ns_capacity(nvmf_ctrl_t ctrl, unsigned int N, unsigned long P_read,
                                      unsigned long P_write, unsigned int *nsids,
                                      unsigned int n_replica)
{
    unsigned int R = n_replica ? n_replica : 1U;
    unsigned long limit = P_read + P_write;

    for (unsigned int k = 0; k < N; k++) {
        unsigned long max_page_in_ns = 0;
        int used = 0;

        for (unsigned long M = 0; M < P_read; M++) {
            if (M % (unsigned long)N != (unsigned long)k)
                continue;
            used = 1;
            {
                unsigned long pin = M / (unsigned long)N;
                if (pin > max_page_in_ns)
                    max_page_in_ns = pin;
            }
        }

        {
            unsigned long first_k = P_read;
            while (first_k % (unsigned long)N != (unsigned long)k)
                first_k++;
            if (first_k < limit) {
                for (unsigned long M = first_k; M < limit; M += (unsigned long)N) {
                    used = 1;
                    unsigned long j_local = (M - first_k) / (unsigned long)N;
                    for (unsigned int r = 0; r < R; r++) {
                        unsigned long pin = j_local * (unsigned long)R + (unsigned long)r;
                        if (pin > max_page_in_ns)
                            max_page_in_ns = pin;
                    }
                }
            }
        }

        if (!used)
            continue;
        {
            unsigned int nsid = nsids[k];
            unsigned long ns_bytes =
                (unsigned long)nvmf_ns_nsze(ctrl, nsid) * (1UL << (unsigned)nvmf_ns_lbads(ctrl, nsid));
            unsigned long need = (max_page_in_ns + 1UL) * (unsigned long)IMAGE_PAGE_BYTES;
            if (need > ns_bytes) {
                fprintf(stderr,
                        "namespace index %u (nsid %u): need at least %" PRIu64 " bytes for layout, have %lu\n",
                        k, nsid, (uint64_t)need, ns_bytes);
                return -EINVAL;
            }
        }
    }
    return 0;
}

int main(int argc, char *argv[])
{
    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    char *gpu_pcie = NULL;
    char *ib_dev = NULL;
    char gpu_pcie_buf[32];
    unsigned int num_images = 0;
    unsigned int out_w = 256;
    unsigned int out_h = 256;
    unsigned int channels_cfg = 0;
    unsigned int iodepth = 32;
    unsigned int add_blocks_cfg = 0U;
    unsigned int n_replica = 1U;
    int long_index = 0, opt;
    int *d_read_errs = NULL;
    int *d_write_errs = NULL;
    uint8_t *d_in = NULL;
    uint8_t *d_out = NULL;
    nvmf_gpu_ext_buf_t *ext_buf_in = NULL;
    nvmf_gpu_ext_buf_t *ext_buf_out = NULL;
    uint32_t *host_rkey_in = NULL;
    uint32_t *host_rkey_out = NULL;
    unsigned int ext_registered_count = 0;
    int read_err = 0;
    int write_err = 0;
    float ms_read = 0.f;
    float ms_compute = 0.f;
    float ms_write = 0.f;

    static struct option long_options[] = {{"transport", required_argument, 0, 'T'},
                                           {"traddr", required_argument, 0, 'a'},
                                           {"trsvcid", required_argument, 0, 's'},
                                           {"nqn", required_argument, 0, 'n'},
                                           {"images", required_argument, 0, 'I'},
                                           {"out-w", required_argument, 0, 'W'},
                                           {"out-h", required_argument, 0, 'H'},
                                           {"channels", required_argument, 0, 'c'},
                                           {"iodepth", required_argument, 0, 'd'},
                                           {"add-blocks", required_argument, 0, 'B'},
                                           {"replica", required_argument, 0, 'r'},
                                           {"gpu-pcie", required_argument, 0, 'g'},
                                           {"ib-dev", required_argument, 0, 'i'},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:I:W:H:c:d:B:r:g:i:", long_options, &long_index)) != -1) {
        switch (opt) {
        case 'T':
            transport = optarg;
            break;
        case 'a':
            traddr = optarg;
            break;
        case 's':
            trsvcid = optarg;
            break;
        case 'n':
            nqn = optarg;
            break;
        case 'I':
            num_images = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'W':
            out_w = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'H':
            out_h = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'c':
            channels_cfg = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'd':
            iodepth = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'B':
            add_blocks_cfg = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'r':
            n_replica = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'g':
            gpu_pcie = optarg;
            break;
        case 'i':
            ib_dev = optarg;
            break;
        default:
            print_usage();
            return 1;
        }
    }

    if (!traddr || !trsvcid || !nqn || num_images == 0) {
        print_usage();
        return 1;
    }
    if (out_w == 0 || out_h == 0) {
        fprintf(stderr, "out-w and out-h must be positive\n");
        return 1;
    }
    if (iodepth == 0 || iodepth > IMAGE_IO_DEPTH_MAX) {
        fprintf(stderr, "iodepth must be 1..%u\n", (unsigned)IMAGE_IO_DEPTH_MAX);
        return 1;
    }
    if (n_replica == 0) {
        fprintf(stderr, "--replica must be at least 1\n");
        return 1;
    }

    size_t stride_out_bytes = 0;
    unsigned int out_pages_per_image = 0;
    {
        size_t out_payload = (size_t)out_w * (size_t)out_h * 3U;
        stride_out_bytes = image_align_up_bytes(out_payload, (size_t)IMAGE_PAGE_BYTES);
        if (stride_out_bytes / (size_t)IMAGE_PAGE_BYTES > (size_t)UINT_MAX) {
            fprintf(stderr, "output stride per image too large\n");
            return 1;
        }
        out_pages_per_image = (unsigned int)(stride_out_bytes / (size_t)IMAGE_PAGE_BYTES);
    }

    unsigned long P_read = (unsigned long)num_images * (unsigned long)IMAGE_IN_PAGES_PER_IMAGE;
    unsigned long P_write = (unsigned long)num_images * (unsigned long)out_pages_per_image;

    nvmf_options_t options = nvmf_options_init();
    if (!options) {
        fprintf(stderr, "nvmf_options_init failed\n");
        return 1;
    }
    nvmf_options_set_transport(options, transport);
    nvmf_options_set_traddr(options, traddr);
    nvmf_options_set_trsvcid(options, trsvcid);
    nvmf_options_set_trnqn(options, nqn);

    if (nvmf_options_set_gpu_data_buddy_block_size(options, IMAGE_PAGE_BYTES) != 0) {
        fprintf(stderr, "nvmf_options_set_gpu_data_buddy_block_size failed\n");
        nvmf_options_free(options);
        return 1;
    }
    {
        unsigned int bb = iodepth + 16U;
        if (bb < 64U)
            bb = 64U;
        if (nvmf_options_set_gpu_data_buddy_blocks(options, bb) != 0) {
            fprintf(stderr, "nvmf_options_set_gpu_data_buddy_blocks failed\n");
            nvmf_options_free(options);
            return 1;
        }
    }

    if (gpu_pcie && gpu_pcie[0]) {
        nvmf_options_set_gpu_pcie_addr(options, gpu_pcie);
    } else if (nvmf_get_gpu_pcie_addr_from_cuda(gpu_pcie_buf, sizeof(gpu_pcie_buf)) == 0) {
        nvmf_options_set_gpu_pcie_addr(options, gpu_pcie_buf);
        printf("Auto-detected GPU PCIe: %s\n", gpu_pcie_buf);
    } else {
        fprintf(stderr, "GPU PCIe address required (--gpu-pcie or CUDA device)\n");
        nvmf_options_free(options);
        return 1;
    }
    if (ib_dev && ib_dev[0])
        nvmf_options_set_ib_dev_name(options, ib_dev);

    if (channels_cfg != 0)
        nvmf_options_set_max_channels(options, channels_cfg);

    nvmf_ctrl_t ctrl = nvmf_ctrl_create(options);
    if (!ctrl) {
        fprintf(stderr, "nvmf_ctrl_create failed\n");
        nvmf_options_free(options);
        return 1;
    }

    unsigned int N = nvmf_ns_count(ctrl);
    if (N == 0) {
        fprintf(stderr, "no namespaces on controller\n");
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return 1;
    }

    if (N > NVMF_DEF_MAX_CHANNELS && channels_cfg == 0) {
        nvmf_ctrl_release(ctrl);
        nvmf_options_set_max_channels(options, N);
        ctrl = nvmf_ctrl_create(options);
        if (!ctrl) {
            fprintf(stderr, "nvmf_ctrl_create failed (max_channels=%u)\n", N);
            nvmf_options_free(options);
            return 1;
        }
        N = nvmf_ns_count(ctrl);
        if (N == 0) {
            fprintf(stderr, "no namespaces on controller\n");
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            return 1;
        }
    }

    unsigned int channels = channels_cfg ? channels_cfg : N;
    if (channels != N) {
        fprintf(stderr, "image: --channels must equal namespace count (%u); got %u\n", N, channels);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return 1;
    }

    unsigned int *nsids = (unsigned int *)calloc(N, sizeof(unsigned int));
    if (!nsids) {
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return 1;
    }
    for (unsigned int i = 0; i < N; i++)
        nsids[i] = nvmf_ns_nsid(ctrl, i);

    if (validate_image_ns_capacity(ctrl, N, P_read, P_write, nsids, n_replica) != 0) {
        free(nsids);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return 1;
    }

    {
        size_t in_bytes = (size_t)P_read * (size_t)IMAGE_PAGE_BYTES;
        size_t out_bytes = (size_t)P_write * (size_t)IMAGE_PAGE_BYTES;
        if (P_read != 0 && in_bytes / (size_t)IMAGE_PAGE_BYTES != P_read) {
            fprintf(stderr, "input size overflow\n");
            free(nsids);
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            return 1;
        }
        if (P_write != 0 && out_bytes / (size_t)IMAGE_PAGE_BYTES != P_write) {
            fprintf(stderr, "output size overflow\n");
            free(nsids);
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            return 1;
        }
    }

    nvmf_channel_t *ch = (nvmf_channel_t *)calloc(N, sizeof(nvmf_channel_t));
    struct nvmf_gpu_channel_desc *h_ctx =
        (struct nvmf_gpu_channel_desc *)calloc(N, sizeof(struct nvmf_gpu_channel_desc));
    cudaStream_t *streams = (cudaStream_t *)calloc(N, sizeof(cudaStream_t));

    if (!ch || !h_ctx || !streams) {
        free(ch);
        free(h_ctx);
        free(streams);
        free(nsids);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return 1;
    }

    size_t in_bytes = (size_t)P_read * (size_t)IMAGE_PAGE_BYTES;
    size_t out_bytes = (size_t)P_write * (size_t)IMAGE_PAGE_BYTES;

    for (unsigned int k = 0; k < N; k++) {
        ch[k] = nvmf_channel_create_gpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_gpu failed for channel %u\n", k);
            goto fail_channels;
        }
        if (nvmf_gpu_get_channel_desc(ch[k], &h_ctx[k]) != 0) {
            fprintf(stderr, "nvmf_gpu_get_channel_desc failed for channel %u\n", k);
            goto fail_channels;
        }
        CUDA_CHECK(cudaStreamCreate(&streams[k]));
    }

    CUDA_CHECK(cudaMalloc((void **)&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_out, out_bytes));

    ext_buf_in = (nvmf_gpu_ext_buf_t *)calloc(N, sizeof(nvmf_gpu_ext_buf_t));
    ext_buf_out = (nvmf_gpu_ext_buf_t *)calloc(N, sizeof(nvmf_gpu_ext_buf_t));
    host_rkey_in = (uint32_t *)calloc(N, sizeof(uint32_t));
    host_rkey_out = (uint32_t *)calloc(N, sizeof(uint32_t));
    if (!ext_buf_in || !ext_buf_out || !host_rkey_in || !host_rkey_out) {
        fprintf(stderr, "calloc ext_buf registration arrays failed\n");
        free(ext_buf_in);
        free(ext_buf_out);
        free(host_rkey_in);
        free(host_rkey_out);
        ext_buf_in = NULL;
        ext_buf_out = NULL;
        host_rkey_in = NULL;
        host_rkey_out = NULL;
        goto fail_channels;
    }
    for (unsigned int k = 0; k < N; k++) {
        if (nvmf_gpu_ext_buf_register_ptr(ch[k], d_in, in_bytes, &host_rkey_in[k], &ext_buf_in[k]) != 0) {
            fprintf(stderr,
                    "nvmf_gpu_ext_buf_register_ptr(d_in) failed for channel %u "
                    "(each channel/QP needs its own ibv_mr on that channel's PD)\n",
                    k);
            goto fail_ext;
        }
        if (nvmf_gpu_ext_buf_register_ptr(ch[k], d_out, out_bytes, &host_rkey_out[k], &ext_buf_out[k]) !=
            0) {
            fprintf(stderr, "nvmf_gpu_ext_buf_register_ptr(d_out) failed for channel %u\n", k);
            nvmf_gpu_ext_buf_destroy(ext_buf_in[k]);
            goto fail_ext;
        }
        ext_registered_count++;
    }

    CUDA_CHECK(cudaMalloc(&d_read_errs, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_write_errs, sizeof(int) * N));
    CUDA_CHECK(cudaMemset(d_read_errs, 0, sizeof(int) * N));
    CUDA_CHECK(cudaMemset(d_write_errs, 0, sizeof(int) * N));

    cudaEvent_t ev_read_a, ev_read_b, ev_comp_a, ev_comp_b, ev_write_a, ev_write_b;
    CUDA_CHECK(cudaEventCreate(&ev_read_a));
    CUDA_CHECK(cudaEventCreate(&ev_read_b));
    CUDA_CHECK(cudaEventCreate(&ev_comp_a));
    CUDA_CHECK(cudaEventCreate(&ev_comp_b));
    CUDA_CHECK(cudaEventCreate(&ev_write_a));
    CUDA_CHECK(cudaEventCreate(&ev_write_b));

    CUDA_CHECK(cudaEventRecord(ev_read_a));
    {
        unsigned int tpb = iodepth;
        if (tpb > IMAGE_POLL_THREADS_MAX)
            tpb = IMAGE_POLL_THREADS_MAX;
        if (tpb < 1U)
            tpb = 1U;
        for (unsigned int k = 0; k < N; k++) {
            image_read_ns_kernel<<<1, tpb, 0, streams[k]>>>(h_ctx[k], d_in, nsids[k], k, N, P_read,
                                                              iodepth, d_read_errs + k, (uint64_t)in_bytes,
                                                              host_rkey_in[k]);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev_read_b));
    CUDA_CHECK(cudaEventSynchronize(ev_read_b));
    CUDA_CHECK(cudaEventElapsedTime(&ms_read, ev_read_a, ev_read_b));

    {
        int *h_errs = (int *)malloc(sizeof(int) * N);
        if (!h_errs) {
            read_err = -ENOMEM;
        } else {
            CUDA_CHECK(cudaMemcpy(h_errs, d_read_errs, sizeof(int) * N, cudaMemcpyDeviceToHost));
            for (unsigned int k = 0; k < N; k++) {
                if (h_errs[k] != 0) {
                    read_err = h_errs[k];
                    fprintf(stderr, "phase 1 read failed (channel/ns %u): %d\n", k, h_errs[k]);
                    break;
                }
            }
            free(h_errs);
        }
    }

    if (read_err == 0) {
        size_t total_out_pix = (size_t)num_images * (size_t)out_w * (size_t)out_h;
        const unsigned int resize_threads = 256U;
        unsigned int resize_auto_full =
            (unsigned int)((total_out_pix + (size_t)resize_threads - 1U) / (size_t)resize_threads);
        unsigned int resize_blocks;
        if (resize_auto_full == 0U)
            resize_auto_full = 1U;
        if (add_blocks_cfg == 0U)
            resize_blocks = resize_auto_full;
        else
            resize_blocks = (add_blocks_cfg < resize_auto_full) ? add_blocks_cfg : resize_auto_full;
        if (resize_blocks == 0U)
            resize_blocks = 1U;
        if (resize_blocks > 65535U)
            resize_blocks = 65535U;

        CUDA_CHECK(cudaMemset(d_out, 0, out_bytes));
        CUDA_CHECK(cudaEventRecord(ev_comp_a));
        resize_bilinear_rgb_kernel<<<resize_blocks, resize_threads>>>(
            d_in, d_out, num_images, IMAGE_IN_W, IMAGE_IN_H, out_w, out_h, IMAGE_IN_PAYLOAD_BYTES,
            stride_out_bytes);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_comp_b));
        CUDA_CHECK(cudaEventSynchronize(ev_comp_b));
        CUDA_CHECK(cudaEventElapsedTime(&ms_compute, ev_comp_a, ev_comp_b));

        CUDA_CHECK(cudaEventRecord(ev_write_a));
        {
            unsigned int tpb = iodepth;
            if (tpb > IMAGE_POLL_THREADS_MAX)
                tpb = IMAGE_POLL_THREADS_MAX;
            if (tpb < 1U)
                tpb = 1U;
            for (unsigned int k = 0; k < N; k++) {
                image_write_ns_kernel<<<1, tpb, 0, streams[k]>>>(
                    h_ctx[k], d_out, nsids[k], k, N, P_read, P_write, n_replica, iodepth, d_write_errs + k,
                    (uint64_t)out_bytes, host_rkey_out[k]);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_write_b));
        CUDA_CHECK(cudaEventSynchronize(ev_write_b));
        CUDA_CHECK(cudaEventElapsedTime(&ms_write, ev_write_a, ev_write_b));

        int *h_werrs = (int *)malloc(sizeof(int) * N);
        if (!h_werrs) {
            write_err = -ENOMEM;
        } else {
            CUDA_CHECK(cudaMemcpy(h_werrs, d_write_errs, sizeof(int) * N, cudaMemcpyDeviceToHost));
            for (unsigned int k = 0; k < N; k++) {
                if (h_werrs[k] != 0) {
                    write_err = h_werrs[k];
                    fprintf(stderr, "phase 3 write failed (channel/ns %u): %d\n", k, h_werrs[k]);
                    break;
                }
            }
            free(h_werrs);
        }

        if (write_err == 0) {
            printf("image: completed (images=%u, out %ux%u, pages/out=%u, replica=%u, N=%u, iodepth=%u; resize "
                   "<<<%u,%u>>> (auto_full=%u); DEFER_COMMIT + parallel poll; ext_buf zero-copy, per-channel "
                   "ibv_mr)\n",
                   num_images, out_w, out_h, out_pages_per_image, n_replica, N, iodepth, resize_blocks,
                   resize_threads, resize_auto_full);
        }
    }

    printf("image timing (ms): read %.3f", ms_read);
    if (read_err == 0)
        printf(", compute %.3f, write %.3f, total %.3f", ms_compute, ms_write,
               ms_read + ms_compute + ms_write);
    printf("\n");

    CUDA_CHECK(cudaEventDestroy(ev_read_a));
    CUDA_CHECK(cudaEventDestroy(ev_read_b));
    CUDA_CHECK(cudaEventDestroy(ev_comp_a));
    CUDA_CHECK(cudaEventDestroy(ev_comp_b));
    CUDA_CHECK(cudaEventDestroy(ev_write_a));
    CUDA_CHECK(cudaEventDestroy(ev_write_b));

    cudaFree(d_read_errs);
    cudaFree(d_write_errs);
    if (ext_buf_in && ext_buf_out) {
        for (unsigned int k = 0; k < N; k++) {
            nvmf_gpu_ext_buf_destroy(ext_buf_in[k]);
            nvmf_gpu_ext_buf_destroy(ext_buf_out[k]);
        }
    }
    free(ext_buf_in);
    free(ext_buf_out);
    free(host_rkey_in);
    free(host_rkey_out);

    cudaFree(d_in);
    cudaFree(d_out);

    for (unsigned int k = 0; k < N; k++) {
        if (streams[k])
            cudaStreamDestroy(streams[k]);
        if (ch[k])
            nvmf_channel_destroy(ch[k]);
    }

    free(streams);
    free(h_ctx);
    free(ch);
    free(nsids);
    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);

    return (read_err != 0 || write_err != 0) ? 1 : 0;

fail_ext:
    for (unsigned int j = 0; j < ext_registered_count; j++) {
        nvmf_gpu_ext_buf_destroy(ext_buf_in[j]);
        nvmf_gpu_ext_buf_destroy(ext_buf_out[j]);
    }
    free(ext_buf_in);
    free(ext_buf_out);
    free(host_rkey_in);
    free(host_rkey_out);
    ext_buf_in = NULL;
    ext_buf_out = NULL;
    host_rkey_in = NULL;
    host_rkey_out = NULL;
    ext_registered_count = 0;

fail_channels:
    if (d_in)
        cudaFree(d_in);
    if (d_out)
        cudaFree(d_out);
    if (d_read_errs)
        cudaFree(d_read_errs);
    if (d_write_errs)
        cudaFree(d_write_errs);
    for (unsigned int k = 0; k < N; k++) {
        if (streams && streams[k])
            cudaStreamDestroy(streams[k]);
        if (ch && ch[k])
            nvmf_channel_destroy(ch[k]);
    }
    free(streams);
    free(h_ctx);
    free(ch);
    free(nsids);
    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);
    return 1;
}
