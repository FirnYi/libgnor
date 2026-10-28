/*
 * Square matrix multiply over NVMe-oF GPU path: read two striped row-major matrices A, B from a
 * target, compute C = A*B on GPU (row-major), copy result into A's buffer, write back over A's layout.
 *
 * Logical page: 512 doubles x 8 bytes = 4096 bytes. Total elements per matrix = pages * 512 must
 * be n^2 for an n×n matrix.
 *
 * Global page index M: ns_idx = M % N, page_in_ns = M / N, offset = page_in_ns * 4096.
 *
 * Data buffers: zero-copy via ext_buf (same pattern as vectoradd / nvmf-fio-gpu.cu).
 */

#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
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

#define MATMUL_ELEMENTS_PER_PAGE 512U
#define MATMUL_ELEM_BYTES 8U
#define MATMUL_PAGE_BYTES (MATMUL_ELEMENTS_PER_PAGE * MATMUL_ELEM_BYTES)

#ifndef NVMF_DEF_MAX_CHANNELS
#define NVMF_DEF_MAX_CHANNELS 128U
#endif

#ifndef MATMUL_IO_DEPTH_MAX
#define MATMUL_IO_DEPTH_MAX 64U
#endif

#ifndef MATMUL_POLL_THREADS_MAX
#define MATMUL_POLL_THREADS_MAX 32U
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
    uint8_t *dst; /* target page; iov.iov_base matches this for ext_buf I/O */
    int ext_handle; /* ext_buf path: handle for nvmf_gpu_io_opts.ext_handles */
};

__device__ void vec_io_async_cb(unsigned short status, void *opaque)
{
    struct vec_io_slot *s = (struct vec_io_slot *)opaque;
    if (!s)
        return;
    s->cb.status = status;
    s->cb.done = 1;
}

__device__ void matmul_read_ext_unreg(struct nvmf_gpu_channel_desc *ctx, uint32_t ext_h1,
                                         uint32_t ext_h2)
{
    nvmf_gpu_unregister_ext_buf(ctx, ext_h1);
    nvmf_gpu_unregister_ext_buf(ctx, ext_h2);
}

__device__ void matmul_write_ext_unreg(struct nvmf_gpu_channel_desc *ctx, uint32_t ext_h1)
{
    nvmf_gpu_unregister_ext_buf(ctx, ext_h1);
}

/*
 * Phase 1 (per NS / channel): ext_buf — register d_vec1/d_vec2 and read directly into those pages.
 */
__global__ void matmul_read_ns_kernel(struct nvmf_gpu_channel_desc ctx, uint8_t *d_vec1,
                                         uint8_t *d_vec2, unsigned int nsid, unsigned int ns_idx,
                                         unsigned int N, unsigned int p, unsigned int iodepth,
                                         int *d_err, uint64_t vec_bytes, uint32_t ext_rkey1,
                                         uint32_t ext_rkey2)
{
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t bdim = (uint32_t)blockDim.x;

    __shared__ struct vec_io_slot slots[MATMUL_IO_DEPTH_MAX];
    __shared__ struct nvmf_gpu_poll_parallel_state shared_poll_state;
    __shared__ int shared_poll_ret;
    __shared__ int shared_proto_mismatch;
    __shared__ int shared_err;
    __shared__ int shared_io_err;
    __shared__ unsigned int shared_batch;
    __shared__ unsigned int shared_completed;
    __shared__ unsigned long shared_M;
    __shared__ unsigned int shared_pool_depth;
    __shared__ uint32_t shared_ext_h1;
    __shared__ uint32_t shared_ext_h2;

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
    if (depth > MATMUL_IO_DEPTH_MAX)
        depth = MATMUL_IO_DEPTH_MAX;

    if (tid == 0) {
        shared_err = 0;
        shared_pool_depth = depth;
        uint32_t h1 = 0U, h2 = 0U;
        if (nvmf_gpu_register_ext_buf(&ctx, d_vec1, vec_bytes, ext_rkey1, &h1) != 0) {
            shared_pool_depth = 0U;
            if (d_err)
                *d_err = -EINVAL;
            shared_err = -EINVAL;
        } else if (nvmf_gpu_register_ext_buf(&ctx, d_vec2, vec_bytes, ext_rkey2, &h2) != 0) {
            nvmf_gpu_unregister_ext_buf(&ctx, h1);
            shared_pool_depth = 0U;
            if (d_err)
                *d_err = -EINVAL;
            shared_err = -EINVAL;
        } else {
            shared_ext_h1 = h1;
            shared_ext_h2 = h2;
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

    while (shared_M < 2UL * (unsigned long)p) {
        if (tid == 0) {
            shared_err = 0;
            shared_io_err = 0;
            unsigned long limit = 2UL * (unsigned long)p;
            unsigned long span = (limit > shared_M) ? (limit - shared_M) : 0UL;
            unsigned long remain = (span + (unsigned long)N - 1UL) / (unsigned long)N;
            unsigned int batch =
                (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
            if (batch > shared_pool_depth)
                batch = shared_pool_depth;
            shared_batch = batch;
            if (shared_err == 0) {
                if (batch == 0U) {
                    shared_err = -EINVAL;
                }
            }
            shared_completed = 0U;
        }
        __syncthreads();
        if (shared_err != 0) {
            if (tid == 0)
                matmul_read_ext_unreg(&ctx, shared_ext_h1, shared_ext_h2);
            return;
        }
        for (unsigned int i = tid; i < shared_batch; i += bdim) {
            unsigned long Mi = shared_M + (unsigned long)i * (unsigned long)N;
            if (Mi < (unsigned long)p) {
                slots[i].dst = d_vec1 + Mi * (unsigned long)MATMUL_PAGE_BYTES;
            } else {
                slots[i].dst = d_vec2 + (Mi - (unsigned long)p) * (unsigned long)MATMUL_PAGE_BYTES;
            }

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;

            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = page_in_ns * (unsigned long)MATMUL_PAGE_BYTES;

            slots[i].iov.iov_base = slots[i].dst;
            slots[i].iov.iov_len = MATMUL_PAGE_BYTES;
            slots[i].iovcnt = 1U;
            slots[i].ext_handle = (Mi < (unsigned long)p) ? (int)shared_ext_h1 : (int)shared_ext_h2;
            opts.ext_handles = &slots[i].ext_handle;
            opts.num_ext_handles = 1;

            struct nvmf_gpu_req *req =
                nvmf_gpu_read_async(&ctx, nsid, slots[i].iov.iov_base, MATMUL_PAGE_BYTES, offset,
                                    &opts, vec_io_async_cb, (void *)&slots[i]);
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
                matmul_read_ext_unreg(&ctx, shared_ext_h1, shared_ext_h2);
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
                    matmul_read_ext_unreg(&ctx, shared_ext_h1, shared_ext_h2);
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
        matmul_read_ext_unreg(&ctx, shared_ext_h1, shared_ext_h2);
    }
}

/*
 * Phase 2: C = A * B, row-major n×n double matrices. Writes only to c; a and b are read-only.
 * Grid-stride over n*n output elements; --matmul-blocks can cap grid size (same as vectoradd --add-blocks).
 */
__global__ void matmul_square_kernel(double *c, const double *a, const double *b, size_t n)
{
    size_t total = n * n;
    size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; idx < total;
         idx += stride) {
        size_t i = idx / n;
        size_t j = idx % n;
        double sum = 0.0;
        for (size_t k = 0; k < n; ++k)
            sum += a[i * n + k] * b[k * n + j];
        c[idx] = sum;
    }
}

/* Phase 3 (per NS / channel): ext_buf — write directly from d_vec1 pages.
 * n_replica: each logical page M is written n_replica times to consecutive LBAs (j*R+r), not overwriting. */
__global__ void matmul_write_ns_kernel(struct nvmf_gpu_channel_desc ctx, const uint8_t *d_vec1,
                                          unsigned int nsid, unsigned int ns_idx, unsigned int N,
                                          unsigned int p, unsigned int n_replica, unsigned int iodepth,
                                          int *d_err, uint64_t vec_bytes, uint32_t ext_rkey1)
{
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t bdim = (uint32_t)blockDim.x;

    __shared__ struct vec_io_slot slots[MATMUL_IO_DEPTH_MAX];
    __shared__ struct nvmf_gpu_poll_parallel_state shared_poll_state;
    __shared__ int shared_poll_ret;
    __shared__ int shared_proto_mismatch;
    __shared__ int shared_err;
    __shared__ int shared_io_err;
    __shared__ unsigned int shared_batch;
    __shared__ unsigned int shared_completed;
    __shared__ unsigned long shared_W;
    __shared__ unsigned long shared_total_W;
    __shared__ unsigned int shared_pool_depth;
    __shared__ uint32_t shared_ext_h1;

    if (tid == 0) {
        shared_err = 0;
        shared_io_err = 0;
        shared_W = 0UL;
        {
            unsigned int R = n_replica ? n_replica : 1U;
            unsigned long num_pages =
                (p > ns_idx) ? ((unsigned long)p - 1UL - (unsigned long)ns_idx) / (unsigned long)N + 1UL
                             : 0UL;
            shared_total_W = num_pages * R;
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
    if (depth > MATMUL_IO_DEPTH_MAX)
        depth = MATMUL_IO_DEPTH_MAX;

    if (tid == 0) {
        shared_err = 0;
        shared_pool_depth = depth;
        uint32_t h1 = 0U;
        if (nvmf_gpu_register_ext_buf(&ctx, (void *)d_vec1, vec_bytes, ext_rkey1, &h1) != 0) {
            shared_pool_depth = 0U;
            if (d_err)
                *d_err = -EINVAL;
            shared_err = -EINVAL;
        } else {
            shared_ext_h1 = h1;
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
                matmul_write_ext_unreg(&ctx, shared_ext_h1);
            return;
        }

        for (unsigned int i = tid; i < shared_batch; i += bdim) {
            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;

            unsigned long Wi = shared_W + (unsigned long)i;
            unsigned long j = Wi / (unsigned long)Rrep;
            unsigned long r = Wi % (unsigned long)Rrep;
            unsigned long Mi = (unsigned long)ns_idx + j * (unsigned long)N;
            unsigned long page_in_ns = j * (unsigned long)Rrep + r;
            unsigned long offset = page_in_ns * (unsigned long)MATMUL_PAGE_BYTES;

            slots[i].iov.iov_base = (void *)(d_vec1 + Mi * (unsigned long)MATMUL_PAGE_BYTES);
            slots[i].iov.iov_len = MATMUL_PAGE_BYTES;
            slots[i].iovcnt = 1U;
            slots[i].ext_handle = (int)shared_ext_h1;
            opts.ext_handles = &slots[i].ext_handle;
            opts.num_ext_handles = 1;

            struct nvmf_gpu_req *req =
                nvmf_gpu_write_async(&ctx, nsid, slots[i].iov.iov_base, MATMUL_PAGE_BYTES, offset,
                                     &opts, vec_io_async_cb, (void *)&slots[i]);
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
                matmul_write_ext_unreg(&ctx, shared_ext_h1);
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
                    matmul_write_ext_unreg(&ctx, shared_ext_h1);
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
        matmul_write_ext_unreg(&ctx, shared_ext_h1);
    }
}

static int matmul_n_from_pages(unsigned int p, size_t *n_out)
{
    uint64_t total = (uint64_t)p * (uint64_t)MATMUL_ELEMENTS_PER_PAGE;
    uint64_t n = (uint64_t)sqrt((double)total);
    if (n * n != total) {
        fprintf(stderr,
                "matmul: pages * %u elements must be n^2 for row-major n×n matrices; got %" PRIu64
                " elements\n",
                MATMUL_ELEMENTS_PER_PAGE, total);
        return -EINVAL;
    }
    *n_out = (size_t)n;
    return 0;
}

static void print_usage(void)
{
    printf("Usage: matmul [options]\n");
    printf("\t--transport=<trtype>    Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>           Transport address\n");
    printf("\t--trsvcid=<port>        Transport service ID (port)\n");
    printf("\t--nqn=<nqn>             Target NQN\n");
    printf("\t--pages=<n>             Pages per matrix (512 doubles/page; total = n^2 elements)\n");
    printf("\t--channels=<n>          GPU I/O channels (default: namespace count; must equal N)\n");
    printf("\t--iodepth=<n>           Async batch depth per channel (default: 32, max %u)\n",
           (unsigned)MATMUL_IO_DEPTH_MAX);
    printf("\t--matmul-blocks=<n>     Matmul kernel grid blocks (default: 0 = auto, ceil(n^2/256))\n");
    printf("\t--replica=<n>           Write each logical page n times to consecutive LBAs (default: 1)\n");
    printf("\t--gpu-pcie=<addr>       GPU PCIe address (e.g. 0000:01:00.0); auto from CUDA if omitted\n");
    printf("\t--ib-dev=<name>         IB device name (e.g. mlx5_0)\n");
}

static int validate_ns_capacity(nvmf_ctrl_t ctrl, unsigned int N, unsigned int p,
                                unsigned int *nsids, unsigned int n_replica)
{
    unsigned int R = n_replica ? n_replica : 1U;

    for (unsigned int k = 0; k < N; k++) {
        unsigned long max_page_in_ns = 0;
        int used = 0;

        for (unsigned long M = 0; M < 2UL * (unsigned long)p; M++) {
            if (M % (unsigned long)N != (unsigned long)k)
                continue;
            used = 1;
            unsigned long pin = M / (unsigned long)N;
            if (pin > max_page_in_ns)
                max_page_in_ns = pin;
        }

        for (unsigned long M = 0; M < (unsigned long)p; M++) {
            if (M % (unsigned long)N != (unsigned long)k)
                continue;
            used = 1;
            unsigned long j = M / (unsigned long)N;
            for (unsigned int r = 0; r < R; r++) {
                unsigned long pin = j * (unsigned long)R + (unsigned long)r;
                if (pin > max_page_in_ns)
                    max_page_in_ns = pin;
            }
        }

        if (!used)
            continue;

        unsigned int nsid = nsids[k];
        unsigned long ns_bytes =
            (unsigned long)nvmf_ns_nsze(ctrl, nsid) * (1UL << (unsigned)nvmf_ns_lbads(ctrl, nsid));
        unsigned long need = (max_page_in_ns + 1UL) * (unsigned long)MATMUL_PAGE_BYTES;

        if (need > ns_bytes) {
            fprintf(stderr,
                    "namespace index %u (nsid %u): need at least %" PRIu64 " bytes for layout, have %lu\n", k,
                    nsid, (uint64_t)need, ns_bytes);
            return -EINVAL;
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
    unsigned int p = 0;
    unsigned int channels_cfg = 0;
    unsigned int iodepth = 32;
    unsigned int matmul_blocks_cfg = 0U;
    unsigned int n_replica = 1U;
    int long_index = 0, opt;
    int *d_read_errs = NULL;
    int *d_write_errs = NULL;
    uint8_t *d_vec1 = NULL;
    uint8_t *d_vec2 = NULL;
    nvmf_gpu_ext_buf_t *ext_buf_v1 = NULL;
    nvmf_gpu_ext_buf_t *ext_buf_v2 = NULL;
    uint32_t *host_rkey1 = NULL;
    uint32_t *host_rkey2 = NULL;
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
                                           {"pages", required_argument, 0, 'P'},
                                           {"channels", required_argument, 0, 'c'},
                                           {"iodepth", required_argument, 0, 'd'},
                                           {"matmul-blocks", required_argument, 0, 'B'},
                                           {"replica", required_argument, 0, 'r'},
                                           {"gpu-pcie", required_argument, 0, 'g'},
                                           {"ib-dev", required_argument, 0, 'i'},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:P:c:d:B:r:g:i:", long_options, &long_index)) != -1) {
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
        case 'P':
            p = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'c':
            channels_cfg = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'd':
            iodepth = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'B':
            matmul_blocks_cfg = (unsigned int)strtoul(optarg, NULL, 10);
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

    if (!traddr || !trsvcid || !nqn || p == 0) {
        print_usage();
        return 1;
    }
    if (iodepth == 0 || iodepth > MATMUL_IO_DEPTH_MAX) {
        fprintf(stderr, "iodepth must be 1..%u\n", (unsigned)MATMUL_IO_DEPTH_MAX);
        return 1;
    }
    if (n_replica == 0) {
        fprintf(stderr, "--replica must be at least 1\n");
        return 1;
    }
    {
        size_t n_chk = 0;
        if (matmul_n_from_pages(p, &n_chk) != 0)
            return 1;
    }

    nvmf_options_t options = nvmf_options_init();
    if (!options) {
        fprintf(stderr, "nvmf_options_init failed\n");
        return 1;
    }
    nvmf_options_set_transport(options, transport);
    nvmf_options_set_traddr(options, traddr);
    nvmf_options_set_trsvcid(options, trsvcid);
    nvmf_options_set_trnqn(options, nqn);

    /* Buddy I/O size: one logical page per block (library default is often 4096). */
    if (nvmf_options_set_gpu_data_buddy_block_size(options, MATMUL_PAGE_BYTES) != 0) {
        fprintf(stderr, "nvmf_options_set_gpu_data_buddy_block_size failed\n");
        nvmf_options_free(options);
        return 1;
    }
    /* Each channel may hold up to iodepth buddy blocks in flight during async I/O. */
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
        fprintf(stderr, "matmul: --channels must equal namespace count (%u); got %u\n", N, channels);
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

    if (validate_ns_capacity(ctrl, N, p, nsids, n_replica) != 0) {
        free(nsids);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return 1;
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

    size_t vec_bytes = (size_t)p * (size_t)MATMUL_PAGE_BYTES;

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

    CUDA_CHECK(cudaMalloc((void **)&d_vec1, vec_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_vec2, vec_bytes));

    ext_buf_v1 = (nvmf_gpu_ext_buf_t *)calloc(N, sizeof(nvmf_gpu_ext_buf_t));
    ext_buf_v2 = (nvmf_gpu_ext_buf_t *)calloc(N, sizeof(nvmf_gpu_ext_buf_t));
    host_rkey1 = (uint32_t *)calloc(N, sizeof(uint32_t));
    host_rkey2 = (uint32_t *)calloc(N, sizeof(uint32_t));
    if (!ext_buf_v1 || !ext_buf_v2 || !host_rkey1 || !host_rkey2) {
        fprintf(stderr, "calloc ext_buf registration arrays failed\n");
        free(ext_buf_v1);
        free(ext_buf_v2);
        free(host_rkey1);
        free(host_rkey2);
        ext_buf_v1 = NULL;
        ext_buf_v2 = NULL;
        host_rkey1 = NULL;
        host_rkey2 = NULL;
        goto fail_channels;
    }
    for (unsigned int k = 0; k < N; k++) {
        if (nvmf_gpu_ext_buf_register_ptr(ch[k], d_vec1, vec_bytes, &host_rkey1[k], &ext_buf_v1[k]) !=
            0) {
            fprintf(stderr,
                    "nvmf_gpu_ext_buf_register_ptr(d_vec1) failed for channel %u "
                    "(each channel/QP needs its own ibv_mr on that channel's PD)\n",
                    k);
            goto fail_ext;
        }
        if (nvmf_gpu_ext_buf_register_ptr(ch[k], d_vec2, vec_bytes, &host_rkey2[k], &ext_buf_v2[k]) !=
            0) {
            fprintf(stderr, "nvmf_gpu_ext_buf_register_ptr(d_vec2) failed for channel %u\n", k);
            nvmf_gpu_ext_buf_destroy(ext_buf_v1[k]);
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
        if (tpb > MATMUL_POLL_THREADS_MAX)
            tpb = MATMUL_POLL_THREADS_MAX;
        if (tpb < 1U)
            tpb = 1U;
        for (unsigned int k = 0; k < N; k++) {
            matmul_read_ns_kernel<<<1, tpb, 0, streams[k]>>>(h_ctx[k], d_vec1, d_vec2, nsids[k], k, N, p,
                                                                iodepth, d_read_errs + k, (uint64_t)vec_bytes,
                                                                host_rkey1[k], host_rkey2[k]);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev_read_b));
    /* Record is async on the default stream; elapsed needs the end event completed. */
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
        const unsigned int threads = 256U;
        unsigned int blocks = 1U;
        unsigned int auto_full = 1U;
        size_t n_side = 0;
        double *d_a = (double *)d_vec1;
        double *d_b = (double *)d_vec2;

        (void)matmul_n_from_pages(p, &n_side);
        {
            size_t n_elem = n_side * n_side;
            double *d_c = NULL;
            CUDA_CHECK(cudaMalloc((void **)&d_c, vec_bytes));
            auto_full = (unsigned int)((n_elem + (size_t)threads - 1U) / (size_t)threads);
            if (auto_full == 0U)
                auto_full = 1U;
            if (matmul_blocks_cfg == 0U)
                blocks = auto_full;
            else
                blocks = (matmul_blocks_cfg < auto_full) ? matmul_blocks_cfg : auto_full;
            if (blocks == 0U)
                blocks = 1U;
            CUDA_CHECK(cudaEventRecord(ev_comp_a));
            matmul_square_kernel<<<blocks, threads>>>(d_c, d_a, d_b, n_side);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(d_vec1, d_c, vec_bytes, cudaMemcpyDeviceToDevice));
            cudaFree(d_c);
            CUDA_CHECK(cudaEventRecord(ev_comp_b));
            CUDA_CHECK(cudaEventSynchronize(ev_comp_b));
            CUDA_CHECK(cudaEventElapsedTime(&ms_compute, ev_comp_a, ev_comp_b));
        }

        if (read_err == 0) {
            CUDA_CHECK(cudaEventRecord(ev_write_a));
            {
                unsigned int tpb = iodepth;
                if (tpb > MATMUL_POLL_THREADS_MAX)
                    tpb = MATMUL_POLL_THREADS_MAX;
                if (tpb < 1U)
                    tpb = 1U;
                for (unsigned int k = 0; k < N; k++) {
                    matmul_write_ns_kernel<<<1, tpb, 0, streams[k]>>>(
                        h_ctx[k], d_vec1, nsids[k], k, N, p, n_replica, iodepth, d_write_errs + k,
                        (uint64_t)vec_bytes, host_rkey1[k]);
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

            if (write_err == 0)
                printf("matmul: completed (pages/matrix=%u, n=%zu, replica=%u, N=%u channels, iodepth=%u; "
                       "square matmul <<<%u,%u>>> (auto_full=%u); DEFER_COMMIT + parallel poll; "
                       "ext_buf zero-copy, per-channel ibv_mr)\n",
                       p, n_side, n_replica, N, iodepth, blocks, threads, auto_full);
        }
    }

    printf("matmul timing (ms): read %.3f", ms_read);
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
    if (ext_buf_v1 && ext_buf_v2) {
        for (unsigned int k = 0; k < N; k++) {
            nvmf_gpu_ext_buf_destroy(ext_buf_v1[k]);
            nvmf_gpu_ext_buf_destroy(ext_buf_v2[k]);
        }
    }
    free(ext_buf_v1);
    free(ext_buf_v2);
    free(host_rkey1);
    free(host_rkey2);

    cudaFree(d_vec1);
    cudaFree(d_vec2);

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
        nvmf_gpu_ext_buf_destroy(ext_buf_v1[j]);
        nvmf_gpu_ext_buf_destroy(ext_buf_v2[j]);
    }
    free(ext_buf_v1);
    free(ext_buf_v2);
    free(host_rkey1);
    free(host_rkey2);
    ext_buf_v1 = NULL;
    ext_buf_v2 = NULL;
    host_rkey1 = NULL;
    host_rkey2 = NULL;
    ext_registered_count = 0;

fail_channels:
    if (d_vec1)
        cudaFree(d_vec1);
    if (d_vec2)
        cudaFree(d_vec2);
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
