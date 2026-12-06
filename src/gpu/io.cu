#include <errno.h>
#include <stddef.h>
#include <cuda_runtime.h>
#include <doca_gpunetio.h>
#include <doca_dev.h>
#include <doca_gpunetio_dev_rdma.cuh>
#include <doca_gpunetio_dev_buf.cuh>

#include "libgnor/gnor_gpu.cuh"
#include "internal/gpu/connect.cuh"
#include "internal/gpu/memory.cuh"

extern "C" {
#include "internal/protocol/nvme.h"
}

#ifndef NVME_CMD_OPCODE_READ
#define NVME_CMD_OPCODE_READ 0x02
#endif

#ifndef NVME_CMD_OPCODE_WRITE
#define NVME_CMD_OPCODE_WRITE 0x01
#endif

#ifndef NVME_SC_SUCCESS
#define NVME_SC_SUCCESS 0x0
#endif

#ifndef NVME_SC_INTERNAL
#define NVME_SC_INTERNAL 0x6
#endif

#ifndef EPROTO
#define EPROTO 71
#endif

/* SGL for scatter/gather - must match channel.cu */
#ifndef GNOR_GPU_MAX_SGL_DESCS
#define GNOR_GPU_MAX_SGL_DESCS 16
#endif
#define GNOR_GPU_SGL_DESC_SIZE 16

#define GNOR_CONNECT_CAPSULE_SIZE_IO (sizeof(struct nvme_command) + sizeof(struct nvmf_connect_data))

/* Debug counters for async submission failures, used for host-side debugging. */
__device__ unsigned int g_gnor_gpu_async_fail_slot_full;
__device__ unsigned int g_gnor_gpu_async_fail_validate;
__device__ unsigned int g_gnor_gpu_async_fail_offset;
__device__ unsigned int g_gnor_gpu_async_fail_ext_addr;
__device__ unsigned int g_gnor_gpu_async_fail_internal;
__device__ unsigned int g_gnor_gpu_dup_cqe_log_count;
__device__ unsigned int g_gnor_gpu_stale_cqe_log_count;
__device__ unsigned int g_gnor_gpu_cid_remap_log_count;
__device__ unsigned int g_gnor_gpu_stale_req_log_count;
__device__ unsigned int g_gnor_gpu_req_clear_seq;

#define GNOR_GPU_SLOT_BIND_RESERVED 0xFFFFFFFFU
#define GNOR_GPU_CLEAR_REASON_UNBIND 1U
#define GNOR_GPU_CLEAR_REASON_DISPATCH 2U

/* Rate-limited debug helper: prints first few failures per category. */
#define GNOR_GPU_ASYNC_FAIL(counter, fmt, ...)                                  \
    do {                                                                        \
        unsigned int old = atomicAdd(&(counter), 1U);                           \
        if (old < 8U) {                                                         \
            printf("[gpu_async_fail] " fmt "\n", ##__VA_ARGS__);                \
        }                                                                       \
    } while (0)

#define GNOR_GPU_LOG_LIMIT(counter, limit, fmt, ...)                            \
    do {                                                                        \
        unsigned int old = atomicAdd(&(counter), 1U);                           \
        if (old < (limit)) {                                                    \
            printf(fmt "\n", ##__VA_ARGS__);                                    \
        }                                                                       \
    } while (0)
/*
 * NVMe wire format uses little-endian. Use these helpers for portability.
 * On little-endian (x86, ARM) these are no-ops; on big-endian they swap.
 */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
static __device__ __forceinline__ uint16_t gnor_htole16(uint16_t x)
{
    return (uint16_t)(((x & 0xFFU) << 8) | ((x >> 8) & 0xFFU));
}
static __device__ __forceinline__ uint32_t gnor_htole32(uint32_t x)
{
    return ((x & 0xFFU) << 24) | ((x & 0xFF00U) << 8) | ((x & 0xFF0000U) >> 8) | ((x >> 24) & 0xFFU);
}
static __device__ __forceinline__ uint64_t gnor_htole64(uint64_t x)
{
    return ((uint64_t)gnor_htole32((uint32_t)(x & 0xFFFFFFFFUL)) << 32) |
           (uint64_t)gnor_htole32((uint32_t)(x >> 32));
}
#else
static __device__ __forceinline__ __attribute__((unused)) uint16_t gnor_htole16(uint16_t x) { return x; }
static __device__ __forceinline__ uint32_t gnor_htole32(uint32_t x) { return x; }
static __device__ __forceinline__ uint64_t gnor_htole64(uint64_t x) { return x; }
#endif

/* Sync waiter: used when req->cb == NULL to signal completion to blocking sync path */
struct gnor_gpu_sync_waiter {
    volatile uint32_t done;
    uint16_t status;
};

static __device__ __forceinline__ bool gnor_gpu_defer_commit(const struct gnor_gpu_io_opts *opts)
{
    return (opts && ((opts->flags & GNOR_GPU_IO_F_DEFER_COMMIT) != 0));
}

static __device__ __forceinline__ uint16_t gnor_gpu_make_cid(uint32_t ticket, uint32_t slot, uint32_t qsize)
{
    if (qsize != 0 && (qsize & (qsize - 1U)) == 0) {
        return (uint16_t)(ticket & 0xFFFFU);
    }
    return (uint16_t)(slot & 0xFFFFU);
}

static __device__ __forceinline__ void gnor_gpu_bind_req(struct gnor_gpu_channel_desc *ctx,
                                                          struct gnor_gpu_req *req)
{
    ctx->req_state.slot_bind_cid[req->slot] = (uint32_t)req->cid + 1U;
    req->in_use = 1U;
}

static __device__ __forceinline__ int gnor_gpu_reserve_free_slot(struct gnor_gpu_channel_desc *ctx,
                                                                  uint32_t qsize,
                                                                  uint32_t seed_slot,
                                                                  uint32_t *slot_out)
{
    if (!ctx || !ctx->req_state.slot_bind_cid || qsize == 0 || !slot_out) {
        return -EINVAL;
    }
    for (uint32_t i = 0; i < qsize; i++) {
        uint32_t slot = (seed_slot + i) % qsize;
        if (atomicCAS((unsigned int *)&ctx->req_state.slot_bind_cid[slot],
                      0U, GNOR_GPU_SLOT_BIND_RESERVED) == 0U) {
            *slot_out = slot;
            return 0;
        }
    }
    return -EBUSY;
}

static __device__ __forceinline__ void gnor_gpu_release_reserved_slot(struct gnor_gpu_channel_desc *ctx,
                                                                       uint32_t slot)
{
    if (!ctx || !ctx->req_state.slot_bind_cid || slot >= ctx->req_state.slot_count) {
        return;
    }
    atomicCAS((unsigned int *)&ctx->req_state.slot_bind_cid[slot], GNOR_GPU_SLOT_BIND_RESERVED, 0U);
}

static __device__ __forceinline__ void gnor_gpu_clear_req_by_cid(struct gnor_gpu_channel_desc *ctx,
                                                                  uint16_t cid,
                                                                  uint8_t reason,
                                                                  uint16_t trigger_cid,
                                                                  uint16_t status)
{
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[cid];
    uint32_t slot = req->slot;
    if (slot < ctx->req_state.slot_count &&
        ctx->req_state.slot_bind_cid[slot] == ((uint32_t)cid + 1U)) {
        ctx->req_state.slot_bind_cid[slot] = 0;
    }
    req->last_clear_reason = reason;
    req->last_clear_status = status;
    req->last_clear_trigger_cid = trigger_cid;
    req->last_clear_seq = atomicAdd(&g_gnor_gpu_req_clear_seq, 1U) + 1U;
    req->in_use = 0U;
    req->cb = NULL;
    req->opaque = NULL;
    req->slot = 0;
    req->issue_id = 0;
    req->nsid = 0;
    req->cid = 0;
}

static __device__ __forceinline__ void gnor_gpu_unbind_req(struct gnor_gpu_channel_desc *ctx,
                                                            struct gnor_gpu_req *req)
{
    if (req->in_use) {
        gnor_gpu_clear_req_by_cid(ctx, req->cid, GNOR_GPU_CLEAR_REASON_UNBIND, req->cid, 0);
    }
}

/* Dispatch completion to the callback/waiter saved in req_by_cid[cid].
 * This is used for stale/mismatched CQE recovery paths where we still want
 * to notify the original owner and then clear the cid entry. */
static __device__ __forceinline__ void gnor_gpu_dispatch_cid_saved(struct gnor_gpu_channel_desc *ctx,
                                                                    uint16_t cid,
                                                                    uint16_t status)
{
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[cid];
    void (*cb)(unsigned short, void *) = req->cb;
    void *opaque = req->opaque;
    if (cb) {
        cb(status, opaque);
    } else if (opaque) {
        struct gnor_gpu_sync_waiter *w = (struct gnor_gpu_sync_waiter *)opaque;
        w->status = status;
        __threadfence_block();
        w->done = 1;
    }
    gnor_gpu_clear_req_by_cid(ctx, cid, GNOR_GPU_CLEAR_REASON_DISPATCH, cid, status);
}

__device__ int gnor_gpu_force_complete_if_unbound(
    struct gnor_gpu_channel_desc *ctx,
    uint16_t cid,
    uint16_t status)
{
    struct gnor_gpu_req *req;
    uint32_t slot;
    uint32_t bound;

    if (!ctx || !ctx->req_state.req_by_cid || !ctx->req_state.slot_bind_cid) {
        return -EINVAL;
    }
    req = &ctx->req_state.req_by_cid[cid];
    if (!req->in_use || req->cid != cid) {
        return 0;
    }
    slot = req->slot;
    if (slot >= ctx->req_state.slot_count) {
        gnor_gpu_dispatch_cid_saved(ctx, cid, status);
        return 1;
    }
    bound = ctx->req_state.slot_bind_cid[slot];
    if (bound == ((uint32_t)cid + 1U)) {
        return 0;
    }
    gnor_gpu_dispatch_cid_saved(ctx, cid, status);
    return 1;
}

__device__ int gnor_gpu_channel_io_commit(struct gnor_gpu_channel_desc *ctx)
{
    if (!ctx || !ctx->gpu_rdma) return -EINVAL;
    doca_error_t res = doca_gpu_dev_rdma_commit_strong(ctx->gpu_rdma, 0);
    return (res == DOCA_SUCCESS) ? 0 : -EIO;
}

static __device__ __forceinline__ void gnor_gpu_handle_completion_entry(
    struct gnor_gpu_channel_desc *ctx,
    uintptr_t recv_addr,
    uint32_t qsize,
    const char *stale_log_tag,
    const char *dup_log_tag,
    int dup_log_with_qsize)
{
    struct nvme_completion *comp = (struct nvme_completion *)recv_addr;
    uint16_t status = (uint16_t)comp->status;
    uint16_t raw_comp_cid = (uint16_t)comp->command_id;
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[raw_comp_cid];
    if (req->in_use && req->cid == raw_comp_cid) {
        uint32_t slot = req->slot;
        if (slot >= ctx->req_state.slot_count) {
            GNOR_GPU_LOG_LIMIT(g_gnor_gpu_stale_req_log_count, 64U,
                               "[gpu_stale_req] raw_cid=%u slot=%u slot_count=%u status=0x%x",
                               (unsigned)raw_comp_cid, (unsigned)slot, (unsigned)ctx->req_state.slot_count, (unsigned)status);
            gnor_gpu_dispatch_cid_saved(ctx, raw_comp_cid, GNOR_GPU_STATUS_STALE_CQE);
            return;
        }
        uint32_t bound = ctx->req_state.slot_bind_cid[slot];
        if (bound != 0 && bound != GNOR_GPU_SLOT_BIND_RESERVED &&
            (uint16_t)(bound - 1U) != raw_comp_cid) {
            uint16_t bound_cid = (uint16_t)(bound - 1U);
            GNOR_GPU_LOG_LIMIT(g_gnor_gpu_stale_req_log_count, 64U,
                               "[gpu_stale_req] raw_cid=%u slot=%u bound=%u bound_cid=%u slot_count=%u raw_in_use=%u",
                               (unsigned)raw_comp_cid, (unsigned)slot, (unsigned)bound, (unsigned)bound_cid,
                               (unsigned)ctx->req_state.slot_count, (unsigned)req->in_use);
            gnor_gpu_dispatch_cid_saved(ctx, raw_comp_cid, GNOR_GPU_STATUS_STALE_CQE);
            return;
        }
        if (req->cb) {
            req->cb(status, req->opaque);
        } else if (req->opaque) {
            struct gnor_gpu_sync_waiter *w = (struct gnor_gpu_sync_waiter *)req->opaque;
            w->status = status;
            __threadfence_block();
            w->done = 1;
        }
        gnor_gpu_unbind_req(ctx, req);
    } else if (req->in_use) {
        GNOR_GPU_LOG_LIMIT(g_gnor_gpu_stale_cqe_log_count, 16U,
                           "%s STALE_CQE slot=%u exp_cid=%u got_cid=%u raw_cid=%u status=0x%x",
                           stale_log_tag,
                           (unsigned)req->slot, (unsigned)req->cid, (unsigned)raw_comp_cid, (unsigned)raw_comp_cid, (unsigned)status);
        gnor_gpu_dispatch_cid_saved(ctx, raw_comp_cid, GNOR_GPU_STATUS_STALE_CQE);
    } else {
        uint32_t slot_guess = qsize ? ((uint32_t)raw_comp_cid % qsize) : 0U;
        uint32_t bound_guess = (qsize && slot_guess < ctx->req_state.slot_count) ?
                               ctx->req_state.slot_bind_cid[slot_guess] : 0U;
        if (dup_log_with_qsize) {
            GNOR_GPU_LOG_LIMIT(g_gnor_gpu_dup_cqe_log_count, 32U,
                               "%s DUP_CQE cid=%u status=0x%x qsize=%u slot_guess=%u bound_guess=%u clr_reason=%u clr_cid=%u clr_status=0x%x clr_seq=%u",
                               dup_log_tag,
                               (unsigned)raw_comp_cid, (unsigned)status, qsize, (unsigned)slot_guess, (unsigned)bound_guess,
                               (unsigned)req->last_clear_reason,
                               (unsigned)req->last_clear_trigger_cid,
                               (unsigned)req->last_clear_status,
                               (unsigned)req->last_clear_seq);
        } else {
            GNOR_GPU_LOG_LIMIT(g_gnor_gpu_dup_cqe_log_count, 32U,
                               "%s DUP_CQE cid=%u status=0x%x slot_guess=%u bound_guess=%u clr_reason=%u clr_cid=%u clr_status=0x%x clr_seq=%u",
                               dup_log_tag,
                               (unsigned)raw_comp_cid, (unsigned)status, (unsigned)slot_guess, (unsigned)bound_guess,
                               (unsigned)req->last_clear_reason,
                               (unsigned)req->last_clear_trigger_cid,
                               (unsigned)req->last_clear_status,
                               (unsigned)req->last_clear_seq);
        }
    }
}


static __device__ __forceinline__ int gnor_gpu_offset_to_slba(unsigned long offset,
                                                              uint32_t block_size,
                                                              uint64_t *slba_out)
{
    /* Convert byte offset to SLBA using namespace block size (matches target LBA format). */
    if (!slba_out || block_size == 0) {
        return -EINVAL;
    }
    if ((offset % block_size) != 0) {
        return -EINVAL;
    }
    *slba_out = (uint64_t)(offset / block_size);
    return 0;
}

__device__ int gnor_gpu_poll_and_dispatch(
    struct gnor_gpu_channel_desc *ctx,
    uint64_t *cons_index)
{
    (void)cons_index;
    if (!ctx || !ctx->gpu_rdma || !ctx->req_state.req_by_cid ||
        !ctx->req_state.slot_bind_cid ||
        ctx->req_state.slot_count == 0) return -EINVAL;
    if (!ctx->slot_ring.recv_ring_head || !ctx->slot_ring.recv_ring_tail) return -EINVAL;

#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    int do_timing = (ctx->timing_poll_doca_sum != NULL);
    int do_doca_split = (ctx->timing_poll_doca_get_recv_sum != NULL);
    int do_loop_split = (ctx->timing_poll_loop_buf_sum != NULL);
    unsigned long long t_doca_start = (do_timing || do_doca_split) ? clock64() : 0ULL;
    unsigned long long t0 = t_doca_start;
#endif
    uint32_t num_ops = 0;
    struct doca_gpu_dev_rdma_r *rdma_r = NULL;
    uint32_t qsize = ctx->qsize ? ctx->qsize : ctx->req_state.slot_count;

    doca_error_t res = doca_gpu_dev_rdma_get_recv(ctx->gpu_rdma, &rdma_r);
    if (res != DOCA_SUCCESS) return -EIO;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (do_doca_split) {
        unsigned long long t1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_doca_get_recv_sum, t1 - t0);
        atomicAdd((unsigned int *)ctx->timing_poll_doca_get_recv_count, 1U);
        t0 = t1;
    }
#endif
    res = doca_gpu_dev_rdma_recv_wait_all(rdma_r, DOCA_GPU_RDMA_RECV_WAIT_FLAG_NB, &num_ops, NULL, NULL);
    if (res != DOCA_SUCCESS) return -EIO;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (do_doca_split) {
        unsigned long long t1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_doca_wait_all_sum, t1 - t0);
        atomicAdd((unsigned int *)ctx->timing_poll_doca_wait_all_count, 1U);
    }
    if (do_timing) {
        unsigned long long t1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_doca_sum, t1 - t_doca_start);
        atomicAdd((unsigned int *)ctx->timing_poll_doca_count, 1U);
    }
#endif
    if (num_ops == 0) return -EBUSY;

#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    unsigned long long t_loop0 = do_timing || do_loop_split ? clock64() : 0ULL;
#endif
    uint32_t h0 = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, 0);
    uint32_t reposted = 0;
    for (uint32_t i = 0; i < num_ops; i++) {
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        unsigned long long t_it0 = do_loop_split ? clock64() : 0ULL;
#endif
        uint32_t recv_slot = (h0 + i) % qsize;

        struct doca_gpu_buf *recv_buf = NULL;
        doca_gpu_dev_buf_get_buf(ctx->recv_buf_arr, recv_slot, &recv_buf);
        uintptr_t recv_addr = 0;
        doca_gpu_dev_buf_get_addr(recv_buf, &recv_addr);
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        unsigned long long t_it1 = do_loop_split ? clock64() : 0ULL;
        if (do_loop_split) {
            atomicAdd((unsigned long long *)ctx->timing_poll_loop_buf_sum, t_it1 - t_it0);
            atomicAdd((unsigned int *)ctx->timing_poll_loop_buf_count, 1U);
        }
        unsigned long long t_req_end = do_loop_split ? clock64() : 0ULL;
        if (do_loop_split && ctx->timing_poll_loop_lookup_sum) {
            atomicAdd((unsigned long long *)ctx->timing_poll_loop_lookup_sum, t_req_end - t_it1);
            atomicAdd((unsigned int *)ctx->timing_poll_loop_lookup_count, 1U);
        }
#endif
        gnor_gpu_handle_completion_entry(ctx, recv_addr, qsize,
                                         "[gpu_poll_and_dispatch]",
                                         "[gpu_poll_and_dispatch]",
                                         0);
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        unsigned long long t_it2 = do_loop_split ? clock64() : 0ULL;
        if (do_loop_split) {
            atomicAdd((unsigned long long *)ctx->timing_poll_loop_dispatch_sum, t_it2 - t_it1);
            atomicAdd((unsigned int *)ctx->timing_poll_loop_dispatch_count, 1U);
            if (ctx->timing_poll_loop_callback_sum) {
                atomicAdd((unsigned long long *)ctx->timing_poll_loop_callback_sum, t_it2 - t_req_end);
                atomicAdd((unsigned int *)ctx->timing_poll_loop_callback_count, 1U);
            }
        }
#endif
        res = doca_gpu_dev_rdma_recv_strong(rdma_r, recv_buf, sizeof(struct nvme_completion), 0, 0);
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        if (do_loop_split) {
            unsigned long long t_it3 = clock64();
            atomicAdd((unsigned long long *)ctx->timing_poll_loop_recv_strong_sum, t_it3 - t_it2);
            atomicAdd((unsigned int *)ctx->timing_poll_loop_recv_strong_count, 1U);
        }
#endif
        if (res != DOCA_SUCCESS) {
            if (reposted > 0) {
                res = doca_gpu_dev_rdma_recv_commit_strong(rdma_r);
                if (res != DOCA_SUCCESS) return -EIO;
                atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, reposted);
            }
            return -EIO;
        }
        reposted++;
    }

#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (do_timing) {
        unsigned long long t_loop1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_loop_sum, t_loop1 - t_loop0);
        atomicAdd((unsigned int *)ctx->timing_poll_loop_count, 1U);
    }
    unsigned long long t_commit0 = do_timing ? clock64() : 0ULL;
#endif
    if (reposted > 0) {
        res = doca_gpu_dev_rdma_recv_commit_strong(rdma_r);
        if (res != DOCA_SUCCESS) return -EIO;
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, reposted);
    }
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (do_timing && reposted > 0) {
        unsigned long long t_commit1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_commit_sum, t_commit1 - t_commit0);
        atomicAdd((unsigned int *)ctx->timing_poll_commit_count, 1U);
    }
#endif
    return 0;
}

/* Parallel poll: begin (thread 0 only), dispatch_one (any thread), commit (thread 0 only). */
__device__ int gnor_gpu_poll_begin(
    struct gnor_gpu_channel_desc *ctx,
    struct gnor_gpu_poll_parallel_state *state)
{
    if (!ctx || !ctx->gpu_rdma || !ctx->req_state.req_by_cid ||
        !ctx->req_state.slot_bind_cid ||
        ctx->req_state.slot_count == 0 ||
        !ctx->slot_ring.recv_ring_head || !state)
        return -EINVAL;
    state->num_ops = 0;
    state->h0 = 0;
    state->reposted = 0;
    state->rdma_r = NULL;
    state->first_err = 0;
    if (state->proto_mismatch)
        *state->proto_mismatch = 0;

#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    unsigned long long t_doca0 = (ctx->timing_poll_doca_sum || ctx->timing_poll_doca_get_recv_sum) ? clock64() : 0ULL;
    unsigned long long t0 = t_doca0;
#endif
    uint32_t num_ops = 0;
    struct doca_gpu_dev_rdma_r *rdma_r = NULL;
    doca_error_t res = doca_gpu_dev_rdma_get_recv(ctx->gpu_rdma, &rdma_r);
    if (res != DOCA_SUCCESS) return -EIO;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (ctx->timing_poll_doca_get_recv_sum) {
        unsigned long long t1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_doca_get_recv_sum, t1 - t0);
        atomicAdd((unsigned int *)ctx->timing_poll_doca_get_recv_count, 1U);
        t0 = t1;
    }
#endif
    res = doca_gpu_dev_rdma_recv_wait_all(rdma_r, DOCA_GPU_RDMA_RECV_WAIT_FLAG_NB, &num_ops, NULL, NULL);
    if (res != DOCA_SUCCESS) return -EIO;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (ctx->timing_poll_doca_wait_all_sum) {
        unsigned long long t1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_doca_wait_all_sum, t1 - t0);
        atomicAdd((unsigned int *)ctx->timing_poll_doca_wait_all_count, 1U);
    }
    if (ctx->timing_poll_doca_sum) {
        unsigned long long t1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_doca_sum, t1 - t_doca0);
        atomicAdd((unsigned int *)ctx->timing_poll_doca_count, 1U);
    }
#endif
    if (num_ops == 0) return -EBUSY;

    uint32_t h0 = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, 0);
    state->num_ops = num_ops;
    state->h0 = h0;
    state->reposted = 0;
    state->rdma_r = rdma_r;
    state->first_err = 0;
    return 0;
}

__device__ void gnor_gpu_poll_dispatch_one(
    struct gnor_gpu_channel_desc *ctx,
    struct gnor_gpu_poll_parallel_state *state,
    uint32_t i)
{
    if (!ctx || !state || i >= state->num_ops) return;
    uint32_t qsize = ctx->qsize ? ctx->qsize : ctx->req_state.slot_count;
    uint32_t recv_slot = (state->h0 + i) % qsize;

#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    unsigned long long t_loop_start = (ctx->timing_poll_loop_sum || ctx->timing_poll_loop_buf_sum) ? clock64() : 0ULL;
    unsigned long long t_it0 = t_loop_start;
#endif
    struct doca_gpu_buf *recv_buf = NULL;
    doca_gpu_dev_buf_get_buf(ctx->recv_buf_arr, recv_slot, &recv_buf);
    uintptr_t recv_addr = 0;
    doca_gpu_dev_buf_get_addr(recv_buf, &recv_addr);
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (ctx->timing_poll_loop_buf_sum) {
        unsigned long long t1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_loop_buf_sum, t1 - t_it0);
        atomicAdd((unsigned int *)ctx->timing_poll_loop_buf_count, 1U);
        t_it0 = t1;
    }
    unsigned long long t_req_end = (ctx->timing_poll_loop_lookup_sum || ctx->timing_poll_loop_callback_sum) ? clock64() : 0ULL;
    if (ctx->timing_poll_loop_lookup_sum) {
        atomicAdd((unsigned long long *)ctx->timing_poll_loop_lookup_sum, t_req_end - t_it0);
        atomicAdd((unsigned int *)ctx->timing_poll_loop_lookup_count, 1U);
    }
#endif
    gnor_gpu_handle_completion_entry(ctx, recv_addr, qsize,
                                     "[gpu_poll_dispatch_one]",
                                     "[gpu_poll_dispatch_one]",
                                     1);
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (ctx->timing_poll_loop_callback_sum) {
        unsigned long long t2 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_loop_dispatch_sum, t2 - t_it0);
        atomicAdd((unsigned int *)ctx->timing_poll_loop_dispatch_count, 1U);
        atomicAdd((unsigned long long *)ctx->timing_poll_loop_callback_sum, t2 - t_req_end);
        atomicAdd((unsigned int *)ctx->timing_poll_loop_callback_count, 1U);
    }
    unsigned long long t_it2 = ctx->timing_poll_loop_recv_strong_sum ? clock64() : 0ULL;
#endif

    doca_error_t res = doca_gpu_dev_rdma_recv_strong(state->rdma_r, recv_buf,
                                                     sizeof(struct nvme_completion), 0, 0);
    if (res == DOCA_SUCCESS) {
        atomicAdd((unsigned int *)&state->reposted, 1U);
    } else {
        atomicCAS((int *)&state->first_err, 0, -EIO);
    }
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (ctx->timing_poll_loop_recv_strong_sum) {
        unsigned long long t3 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_loop_recv_strong_sum, t3 - t_it2);
        atomicAdd((unsigned int *)ctx->timing_poll_loop_recv_strong_count, 1U);
    }
    if (ctx->timing_poll_loop_sum) {
        unsigned long long t3 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_loop_sum, t3 - t_loop_start);
        atomicAdd((unsigned int *)ctx->timing_poll_loop_count, 1U);
    }
#endif
}

__device__ int gnor_gpu_poll_commit(
    struct gnor_gpu_channel_desc *ctx,
    struct gnor_gpu_poll_parallel_state *state)
{
    if (!ctx || !state || state->num_ops == 0) return 0;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    unsigned long long t_commit0 = ctx->timing_poll_commit_sum ? clock64() : 0ULL;
#endif
    if (state->reposted > 0) {
        doca_error_t res = doca_gpu_dev_rdma_recv_commit_strong(state->rdma_r);
        if (res != DOCA_SUCCESS) {
            if (state->first_err == 0)
                state->first_err = -EIO;
        } else {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, state->reposted);
        }
    }
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (ctx->timing_poll_commit_sum && state->reposted > 0) {
        unsigned long long t_commit1 = clock64();
        atomicAdd((unsigned long long *)ctx->timing_poll_commit_sum, t_commit1 - t_commit0);
        atomicAdd((unsigned int *)ctx->timing_poll_commit_count, 1U);
    }
#endif
    return state->first_err;
}

/*
 * GPU Connect: build Connect capsule from params, allocate slot (same as IO), send, poll.
 * Same flow as normal IO - slot allocation via recv_ring/slot_bind_cid, recv_buf_arr, poll_and_dispatch.
 */
__global__ void gnor_gpu_io_qp_connect_kernel(struct gnor_gpu_channel_desc *ctx,
                                                   volatile uint32_t *flag)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    *flag = 0;

    if (!ctx || !ctx->gpu_rdma || !ctx->connect_capsule_buf_arr ||
        !ctx->req_state.req_by_cid || !ctx->req_state.slot_bind_cid ||
        !ctx->slot_ring.recv_ring_head || !ctx->slot_ring.recv_ring_tail) {
        *flag = 2;
        return;
    }

    uint32_t qsize = ctx->qsize ? ctx->qsize : ctx->req_state.slot_count;
    uint32_t t = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, 1);
    uint32_t h = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, 0);
    if (t - h >= qsize) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        *flag = 2;
        return;
    }
    uint32_t slot = t % qsize;
    uint16_t cid = gnor_gpu_make_cid(t, slot, qsize);

    struct doca_gpu_buf *connect_buf = NULL;
    doca_gpu_dev_buf_get_buf(ctx->connect_capsule_buf_arr, 0, &connect_buf);
    if (!connect_buf) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        *flag = 2;
        return;
    }

    uintptr_t cap_addr = 0;
    doca_gpu_dev_buf_get_addr(connect_buf, &cap_addr);
    uint8_t *capsule = (uint8_t *)cap_addr;

    /* Build Connect command (first 64 bytes) */
    struct nvme_command *cmd = (struct nvme_command *)capsule;
    memset(capsule, 0, GNOR_CONNECT_CAPSULE_SIZE_IO);

    cmd->connect.opcode = nvme_fabrics_command;
    cmd->connect.fctype = nvme_fabrics_type_connect;
    cmd->common.command_id = cid;
    cmd->common.flags |= NVME_CMD_SGL_METABUF;
    *(uint64_t *)&cmd->connect.dptr.sgl.addr = gnor_htole64(0);
    *(uint32_t *)&cmd->connect.dptr.sgl.length = gnor_htole32(sizeof(struct nvmf_connect_data));
    cmd->connect.dptr.sgl.type = (NVME_SGL_FMT_DATA_DESC << 4) | NVME_SGL_FMT_OFFSET;
    cmd->connect.recfmt = 0;
    cmd->connect.qid = gnor_htole16(ctx->connect_params.qid);
    cmd->connect.sqsize = gnor_htole16(ctx->connect_params.sqsize);
    cmd->connect.kato = gnor_htole32(ctx->connect_params.kato);

    /* Build Connect data (after 64-byte cmd) */
    struct nvmf_connect_data *data = (struct nvmf_connect_data *)(capsule + sizeof(struct nvme_command));
    memcpy((void *)&data->hostid, ctx->connect_params.hostid, 16);
    data->cntlid = gnor_htole16(ctx->connect_params.cntlid);
    memcpy(data->subsysnqn, ctx->connect_params.subnqn, GNOR_GPU_CONNECT_NQN_LEN);
    memcpy(data->hostnqn, ctx->connect_params.hostnqn, GNOR_GPU_CONNECT_NQN_LEN);

    /* Set up slot/cid binding for completion (same as sync IO) */
    struct gnor_gpu_sync_waiter waiter = { 0, 0 };
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[cid];
    req->cid = cid;
    req->slot = slot;
    req->nsid = 0;
    req->cb = NULL;
    req->opaque = &waiter;
    gnor_gpu_bind_req(ctx, req);

    doca_error_t res = doca_gpu_dev_rdma_send_strong(ctx->gpu_rdma, 0, connect_buf, 0,
                                                     GNOR_CONNECT_CAPSULE_SIZE_IO,
                                                     0, DOCA_GPU_RDMA_SEND_FLAG_NONE);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        *flag = 2;
        return;
    }
    res = doca_gpu_dev_rdma_commit_strong(ctx->gpu_rdma, 0);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        *flag = 2;
        return;
    }

    /* Poll until completion (same as gnor_gpu_read sync path) */
    uint64_t *cq_idx = ctx->poll_state.cq_idx;
    while (waiter.done == 0) {
        int pr = gnor_gpu_poll_and_dispatch(ctx, cq_idx);
        if (pr == -EBUSY)
            continue;
        if (pr != 0) {
            gnor_gpu_unbind_req(ctx, req);
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            *flag = 2;
            return;
        }
    }

    gnor_gpu_unbind_req(ctx, req);
    *flag = (waiter.status == 0) ? 1 : 2;
}

/* Effective LBA size for NLB/SLBA: strict by nsid, unknown nsid returns 0. */
static __device__ __forceinline__ uint32_t gnor_gpu_lba_size_for_nsid(struct gnor_gpu_channel_desc *ctx,
                                                                       uint32_t nsid)
{
    uint32_t i;
    if (!ctx) {
        return 0;
    }
    if (ctx->ns_map_nsid && ctx->ns_map_lba_size && ctx->ns_map_count > 0) {
        for (i = 0; i < ctx->ns_map_count; i++) {
            if (ctx->ns_map_nsid[i] == nsid) {
                uint32_t lba_size = ctx->ns_map_lba_size[i];
                if (lba_size != 0) {
                    return lba_size;
                }
                break;
            }
        }
    }
    return 0;
}

/* Register and use external, user-provided GPU buffers.
 * Implementations live in memory.cu as part of the memory management module. */

/* Keyed SGL types - match nvme.h */
#ifndef NVME_KEY_SGL_FMT_DATA_DESC
#define NVME_KEY_SGL_FMT_DATA_DESC 0x04
#endif
#ifndef NVME_SGL_FMT_LAST_SEG_DESC
#define NVME_SGL_FMT_LAST_SEG_DESC 0x03
#endif
#ifndef NVME_SGL_FMT_ADDRESS
#define NVME_SGL_FMT_ADDRESS 0x00
#endif
#ifndef NVME_SGL_FMT_OFFSET
#define NVME_SGL_FMT_OFFSET 0x01
#endif

/* Build single Keyed SGL in cmd (for contiguous buf). Uses LE for wire format.
 * block_size: namespace LBA size (e.g. 4096), used for NLB encoding. */
static __device__ void gnor_gpu_build_cmd_sgl(uint8_t *cmd_data, uint16_t cid, uint8_t opcode,
                                               uint32_t nsid, uint64_t data_addr, uint32_t data_mkey,
                                               uint32_t length_bytes, uint64_t slba,
                                               uint32_t block_size)
{
    uint32_t nlb = (block_size > 0 && length_bytes > 0) ? (length_bytes / block_size) : 0;
    uint32_t *dw = (uint32_t *)cmd_data;
    dw[0] = gnor_htole32((cid << 16) | opcode);
    dw[1] = gnor_htole32(nsid);
    dw[2] = 0; dw[3] = 0; dw[4] = 0; dw[5] = 0;
    *(uint64_t *)&cmd_data[24] = gnor_htole64(data_addr);
    cmd_data[32] = length_bytes & 0xFF;
    cmd_data[33] = (length_bytes >> 8) & 0xFF;
    cmd_data[34] = (length_bytes >> 16) & 0xFF;
    cmd_data[35] = data_mkey & 0xFF;
    cmd_data[36] = (data_mkey >> 8) & 0xFF;
    cmd_data[37] = (data_mkey >> 16) & 0xFF;
    cmd_data[38] = (data_mkey >> 24) & 0xFF;
    cmd_data[39] = (NVME_KEY_SGL_FMT_DATA_DESC << 4) | NVME_SGL_FMT_ADDRESS;
    dw[10] = gnor_htole32((uint32_t)(slba & 0xFFFFFFFFUL));
    dw[11] = gnor_htole32((uint32_t)(slba >> 32));
    dw[12] = gnor_htole32((nlb > 0 ? nlb - 1 : 0) & 0xFFFF);
    dw[13] = 0; dw[14] = 0; dw[15] = 0;
}

static __device__ int gnor_gpu_prepare_rw(struct gnor_gpu_channel_desc *ctx,
                                          uint32_t nsid,
                                          void *buf,
                                          unsigned long count,
                                          unsigned long offset,
                                          uint64_t *slba_out,
                                          uint32_t *length_out)
{
    /*
     * Validate buddy ownership and alignment, then translate byte offset to SLBA.
     * This keeps the public API identical to CPU-style inputs.
     */
    int ret;
    if (!ctx || !buf || count == 0) {
        return -EINVAL;
    }
    if (count > UINT32_MAX) {
        return -EINVAL;
    }
    ret = gnor_gpu_check_buddy(&ctx->data_buddy, buf, (uint64_t)count);
    if (ret != 0) {
        return ret;
    }
    {
        uint32_t lba_size = gnor_gpu_lba_size_for_nsid(ctx, nsid);
        if (lba_size == 0) {
            return -EINVAL;
        }
        ret = gnor_gpu_offset_to_slba(offset, lba_size, slba_out);
    }
    if (ret != 0) {
        return ret;
    }
    *length_out = (uint32_t)count;
    return 0;
}

/* Sync readv/writev with SGL list - shared logic. Uses slot allocation for sync/async mixing. */
static __device__ int gnor_gpu_rwv_sync_impl(struct gnor_gpu_channel_desc *ctx, uint32_t nsid,
                                             struct iovec *iovs, int iovcnt, unsigned long offset,
                                             uint8_t opcode,
                                             const struct gnor_gpu_io_opts *opts)
{
    struct doca_gpu_buf *sgl_buf = NULL;
    uint64_t slba;
    uint32_t total_bytes = 0;
    uint32_t lba_size = gnor_gpu_lba_size_for_nsid(ctx, nsid);
    uint16_t cid;
    doca_error_t res;
    int ret;

    if (iovcnt <= 0 || iovcnt > GNOR_GPU_MAX_SGL_DESCS) return -EINVAL;
    if (!ctx->sgl_buf_arr || !ctx->req_state.req_by_cid ||
        !ctx->req_state.slot_bind_cid) return -ENOTSUP;
    if (!ctx->slot_ring.recv_ring_head || !ctx->slot_ring.recv_ring_tail) return -EINVAL;

    bool use_ext = (opts && opts->ext_handles && opts->num_ext_handles > 0);
    if (use_ext) {
        if (opts->num_ext_handles != iovcnt) {
            return -EINVAL;
        }
        for (int i = 0; i < iovcnt; i++) {
            if (!iovs[i].iov_base || iovs[i].iov_len == 0 || iovs[i].iov_len > UINT32_MAX) {
                return -EINVAL;
            }
            int ext_handle = opts->ext_handles[i];
            if (ext_handle < 0) {
                return -EINVAL;
            }
            uint64_t tmp_addr = 0;
            uint32_t tmp_rkey = 0;
            ret = gnor_gpu_get_ext_addr_rkey(ctx,
                                             iovs[i].iov_base,
                                             (unsigned long)iovs[i].iov_len,
                                             ext_handle,
                                             &tmp_addr,
                                             &tmp_rkey);
            if (ret != 0) {
                return ret;
            }
            total_bytes += (uint32_t)iovs[i].iov_len;
        }
    } else {
        for (int i = 0; i < iovcnt; i++) {
            ret = gnor_gpu_check_buddy(&ctx->data_buddy, iovs[i].iov_base, (uint64_t)iovs[i].iov_len);
            if (ret != 0) return ret;
            total_bytes += (uint32_t)iovs[i].iov_len;
        }
    }
    lba_size = gnor_gpu_lba_size_for_nsid(ctx, nsid);
    if (lba_size == 0) return -EINVAL;
    ret = gnor_gpu_offset_to_slba(offset, lba_size, &slba);
    if (ret != 0) return ret;

    uint32_t qsize = ctx->qsize ? ctx->qsize : ctx->req_state.slot_count;
    uint32_t t = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, 1);
    uint32_t h = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, 0);
    if (t - h >= qsize) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EBUSY;
    }
    uint32_t slot = t % qsize;

    doca_gpu_dev_buf_get_buf(ctx->sgl_buf_arr, slot, &sgl_buf);

    uintptr_t capsule_addr = 0;
    doca_gpu_dev_buf_get_addr(sgl_buf, &capsule_addr);
    uint8_t *capsule = (uint8_t *)capsule_addr;

    /* In-capsule SGL per SPDK: capsule = [64B cmd][SGL descriptors]. Use LAST_SEGMENT+OFFSET. */
    const uint32_t sgl_list_len = iovcnt * GNOR_GPU_SGL_DESC_SIZE;
    const uint32_t capsule_len = sizeof(struct gnor_gpu_command_capsule) + sgl_list_len;

    /* Fill SGL list at offset 64 (Keyed Data Block descriptors, LE) */
    uint8_t *sgl_data = capsule + sizeof(struct gnor_gpu_command_capsule);
    for (int i = 0; i < iovcnt; i++) {
        uint64_t data_addr = 0;
        uint32_t data_mkey = 0;
        if (use_ext) {
            int ext_handle = opts->ext_handles[i];
            ret = gnor_gpu_get_ext_addr_rkey(ctx,
                                             iovs[i].iov_base,
                                             (unsigned long)iovs[i].iov_len,
                                             ext_handle,
                                             &data_addr,
                                             &data_mkey);
            if (ret != 0) {
                atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
                return ret;
            }
        } else {
            gnor_gpu_get_buddy_addr_rkey(ctx, iovs[i].iov_base, &data_addr, &data_mkey);
        }

        uint32_t len = (uint32_t)iovs[i].iov_len;
        *(uint64_t *)&sgl_data[i * 16] = gnor_htole64(data_addr);
        sgl_data[i * 16 + 8] = len & 0xFF;
        sgl_data[i * 16 + 9] = (len >> 8) & 0xFF;
        sgl_data[i * 16 + 10] = (len >> 16) & 0xFF;
        sgl_data[i * 16 + 11] = data_mkey & 0xFF;
        sgl_data[i * 16 + 12] = (data_mkey >> 8) & 0xFF;
        sgl_data[i * 16 + 13] = (data_mkey >> 16) & 0xFF;
        sgl_data[i * 16 + 14] = (data_mkey >> 24) & 0xFF;
        sgl_data[i * 16 + 15] = (NVME_KEY_SGL_FMT_DATA_DESC << 4) | NVME_SGL_FMT_ADDRESS;
    }

    cid = gnor_gpu_make_cid(t, slot, qsize);
    /* Build NVMe cmd at capsule[0:64] with sgl1 = LAST_SEGMENT, subtype OFFSET, address=64 */
    {
        uint8_t *cmd_data = capsule;
        uint32_t *dw = (uint32_t *)cmd_data;
        dw[0] = gnor_htole32((cid << 16) | opcode);
        dw[1] = gnor_htole32(nsid);
        dw[2] = 0; dw[3] = 0; dw[4] = 0; dw[5] = 0;
        cmd_data[1] |= 0x40; /* NVME_CMD_SGL_METABUF - flags at byte 1, NOT byte 6 (byte 6 is nsid!) */
        *(uint64_t *)&cmd_data[24] = gnor_htole64(0); /* SPDK: recv->buf holds data; SGL at offset 0 */
        cmd_data[32] = sgl_list_len & 0xFF;
        cmd_data[33] = (sgl_list_len >> 8) & 0xFF;
        cmd_data[34] = (sgl_list_len >> 16) & 0xFF;
        cmd_data[35] = 0; cmd_data[36] = 0; cmd_data[37] = 0; cmd_data[38] = 0; /* unkeyed, no key */
        cmd_data[39] = (NVME_SGL_FMT_LAST_SEG_DESC << 4) | NVME_SGL_FMT_OFFSET; /* SPDK expects OFFSET */
        dw[10] = gnor_htole32((uint32_t)(slba & 0xFFFFFFFFUL));
        dw[11] = gnor_htole32((uint32_t)(slba >> 32));
        dw[12] = gnor_htole32(((lba_size > 0 && total_bytes > 0 ?
                                (total_bytes / lba_size) - 1 : 0)) & 0xFFFF);
        dw[13] = 0; dw[14] = 0; dw[15] = 0;
    }

    struct gnor_gpu_sync_waiter waiter = { 0, 0 };
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[cid];
    req->cid = cid;
    req->slot = slot;
    req->nsid = nsid;
    req->cb = NULL;
    req->opaque = &waiter;
    gnor_gpu_bind_req(ctx, req);

    res = doca_gpu_dev_rdma_send_strong(ctx->gpu_rdma, 0, sgl_buf, 0,
                                        capsule_len,
                                        0, DOCA_GPU_RDMA_SEND_FLAG_NONE);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EIO;
    }
    res = doca_gpu_dev_rdma_commit_strong(ctx->gpu_rdma, 0);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EIO;
    }

    while (waiter.done == 0) {
        ret = gnor_gpu_poll_and_dispatch(ctx, ctx->poll_state.cq_idx);
        if (ret == -EBUSY) continue;
        if (ret != 0) {
            gnor_gpu_unbind_req(ctx, req);
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
    }

    gnor_gpu_unbind_req(ctx, req);
    if (waiter.status == GNOR_GPU_STATUS_CID_MISMATCH) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EPROTO;
    }
    ret = (waiter.status == 0) ? 0 : -EIO;
    return ret;
}

/* DOCA Native async: submit single-buffer or SGL cmd, return req. Multi in-flight via FIFO. */
static __device__ struct gnor_gpu_req *gnor_gpu_rwv_async_impl(struct gnor_gpu_channel_desc *ctx,
                                                               uint32_t nsid,
                                                               struct iovec *iovs,
                                                               int iovcnt,
                                                               unsigned long offset,
                                                               uint8_t opcode,
                                                               const struct gnor_gpu_io_opts *opts,
                                                               void (*cb)(unsigned short status, void *opaque),
                                                               void *opaque)
{
    unsigned long long t_slot0 = 0, t_validate0 = 0, t_getbuf0 = 0, t_build0 = 0, t_send0 = 0;
    int do_timing = (opts && opts->timing_slot_sum && opts->timing_count);

    if (!ctx->req_state.req_by_cid || !ctx->req_state.slot_bind_cid ||
        ctx->req_state.slot_count == 0) {
        GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_internal,
                            "ctx/req_state invalid (ctx=%p slot_count=%u)",
                            (void *)ctx,
                            ctx->req_state.slot_count);
        return NULL;
    }
    if (!ctx->slot_ring.recv_ring_head || !ctx->slot_ring.recv_ring_tail) {
        GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_internal,
                            "slot_ring invalid (head=%p tail=%p)",
                            (void *)ctx->slot_ring.recv_ring_head,
                            (void *)ctx->slot_ring.recv_ring_tail);
        return NULL;
    }

    if (do_timing) t_slot0 = clock64();
    uint32_t qsize = ctx->qsize ? ctx->qsize : ctx->req_state.slot_count;
    uint32_t t = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, 1);
    uint32_t slot = 0;
    if (gnor_gpu_reserve_free_slot(ctx, qsize, t % qsize, &slot) != 0) {
        GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_slot_full,
                            "slot_full qsize=%u t=%u", qsize, t);
        return NULL;
    }
    if (do_timing) {
        atomicAdd((unsigned long long *)opts->timing_slot_sum, clock64() - t_slot0);
        t_validate0 = clock64();
    }

    struct doca_gpu_buf *cmd_buf = NULL;
    uint64_t slba;
    uint32_t total_bytes = 0;
    uint32_t lba_size = gnor_gpu_lba_size_for_nsid(ctx, nsid);
    uint16_t cid;
    doca_error_t res;
    int i;

    if (iovcnt <= 0 || iovcnt > GNOR_GPU_MAX_SGL_DESCS) {
        gnor_gpu_release_reserved_slot(ctx, slot);
        GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_validate,
                            "bad_iovcnt slot=%u iovcnt=%d", slot, iovcnt);
        return NULL;
    }
    if (lba_size == 0) {
        gnor_gpu_release_reserved_slot(ctx, slot);
        GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_validate, "lba_zero nsid=%u", nsid);
        return NULL;
    }

    bool use_ext = (opts && opts->ext_handles && opts->num_ext_handles > 0);
#if defined(GNOR_GPU_VALIDATE_RDMA_ADDR)
    if (use_ext) {
        if (opts->num_ext_handles != iovcnt) {
            gnor_gpu_release_reserved_slot(ctx, slot);
            GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_validate,
                                "ext_handle_mismatch slot=%u iovcnt=%d num_ext=%u",
                                slot, iovcnt, opts->num_ext_handles);
            return NULL;
        }
        for (i = 0; i < iovcnt; i++) {
            if (!iovs[i].iov_base || iovs[i].iov_len == 0 || iovs[i].iov_len > UINT32_MAX) {
                gnor_gpu_release_reserved_slot(ctx, slot);
                GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_ext_addr,
                                    "get_ext_addr_fail slot=%u iov_idx=%d len=%zu",
                                    slot, i, (size_t)iovs[i].iov_len);
                return NULL;
            }
            int ext_handle = opts->ext_handles[i];
            if (ext_handle < 0) {
                gnor_gpu_release_reserved_slot(ctx, slot);
                GNOR_GPU_ASYNC_FAIL(g_gnor_gpu_async_fail_validate,
                                    "buddy_check_fail slot=%u iov_idx=%d len=%zu",
                                    slot, i, (size_t)iovs[i].iov_len);
                return NULL;
            }
            uint64_t tmp_addr = 0;
            uint32_t tmp_rkey = 0;
            if (gnor_gpu_get_ext_addr_rkey(ctx,
                                           iovs[i].iov_base,
                                           (unsigned long)iovs[i].iov_len,
                                           ext_handle,
                                           &tmp_addr,
                                           &tmp_rkey) != 0) {
                gnor_gpu_release_reserved_slot(ctx, slot);
                return NULL;
            }
            total_bytes += (uint32_t)iovs[i].iov_len;
        }
    } else {
        for (i = 0; i < iovcnt; i++) {
            if (gnor_gpu_check_buddy(&ctx->data_buddy, iovs[i].iov_base, (uint64_t)iovs[i].iov_len) != 0) {
                gnor_gpu_release_reserved_slot(ctx, slot);
                return NULL;
            }
            total_bytes += (uint32_t)iovs[i].iov_len;
        }
    }
    if (gnor_gpu_offset_to_slba(offset, lba_size, &slba) != 0) {
        gnor_gpu_release_reserved_slot(ctx, slot);
        return NULL;
    }
#else
    if (use_ext) {
        if (opts->num_ext_handles != iovcnt) {
            gnor_gpu_release_reserved_slot(ctx, slot);
            return NULL;
        }
        for (i = 0; i < iovcnt; i++) {
            if (!iovs[i].iov_base || iovs[i].iov_len == 0 || iovs[i].iov_len > UINT32_MAX) {
                gnor_gpu_release_reserved_slot(ctx, slot);
                return NULL;
            }
            total_bytes += (uint32_t)iovs[i].iov_len;
        }
    } else {
        for (i = 0; i < iovcnt; i++) {
            if (!iovs[i].iov_base || iovs[i].iov_len == 0 || iovs[i].iov_len > UINT32_MAX) {
                gnor_gpu_release_reserved_slot(ctx, slot);
                return NULL;
            }
            total_bytes += (uint32_t)iovs[i].iov_len;
        }
    }
    {
        slba = (uint64_t)(offset / (unsigned long)lba_size);
    }
#endif
    if (do_timing) {
        atomicAdd((unsigned long long *)opts->timing_validate_sum, clock64() - t_validate0);
        t_getbuf0 = clock64();
    }

    doca_gpu_dev_buf_get_buf(ctx->cmd_buf_arr, slot, &cmd_buf);
    if (do_timing) {
        atomicAdd((unsigned long long *)opts->timing_get_buf_sum, clock64() - t_getbuf0);
        t_build0 = clock64();
    }

    cid = gnor_gpu_make_cid(t, slot, qsize);

    if (iovcnt == 1) {
        uint64_t data_addr = 0;
        uint32_t data_mkey = 0;
        if (use_ext) {
            int ext_handle = opts->ext_handles[0];
#if defined(GNOR_GPU_VALIDATE_RDMA_ADDR)
            if (gnor_gpu_get_ext_addr_rkey(ctx,
                                           iovs[0].iov_base,
                                           (unsigned long)iovs[0].iov_len,
                                           ext_handle,
                                           &data_addr,
                                           &data_mkey) != 0) {
                gnor_gpu_release_reserved_slot(ctx, slot);
                return NULL;
            }
#else
            data_addr = (uint64_t)(uintptr_t)iovs[0].iov_base;
            data_mkey = ctx->ext_bufs[(uint32_t)ext_handle].rkey;
#endif
        } else {
            gnor_gpu_get_buddy_addr_rkey(ctx, iovs[0].iov_base, &data_addr, &data_mkey);
        }
        {
            uintptr_t cmd_addr;
            doca_gpu_dev_buf_get_addr(cmd_buf, &cmd_addr);
            gnor_gpu_build_cmd_sgl((uint8_t *)cmd_addr, cid, opcode, nsid, data_addr, data_mkey,
                                   total_bytes, slba, lba_size);
        }
        if (do_timing) {
            atomicAdd((unsigned long long *)opts->timing_build_sum, clock64() - t_build0);
            t_send0 = clock64();
        }
    } else {
        /* Multi-iov: in-capsule SGL per SPDK. Capsule = [64B cmd][SGL descriptors]. */
        struct doca_gpu_buf *sgl_buf = NULL;
        doca_gpu_dev_buf_get_buf(ctx->sgl_buf_arr, slot, &sgl_buf);
        uintptr_t capsule_addr = 0;
        doca_gpu_dev_buf_get_addr(sgl_buf, &capsule_addr);
        uint8_t *capsule = (uint8_t *)capsule_addr;
        const uint32_t sgl_list_len = iovcnt * GNOR_GPU_SGL_DESC_SIZE;
        const uint32_t capsule_len = sizeof(struct gnor_gpu_command_capsule) + sgl_list_len;

        uint8_t *sgl_data = capsule + sizeof(struct gnor_gpu_command_capsule);
        for (i = 0; i < iovcnt; i++) {
            uint64_t data_addr = 0;
            uint32_t data_mkey = 0;
            if (use_ext) {
                int ext_handle = opts->ext_handles[i];
#if defined(GNOR_GPU_VALIDATE_RDMA_ADDR)
                if (gnor_gpu_get_ext_addr_rkey(ctx,
                                               iovs[i].iov_base,
                                               (unsigned long)iovs[i].iov_len,
                                               ext_handle,
                                               &data_addr,
                                               &data_mkey) != 0) {
                    gnor_gpu_release_reserved_slot(ctx, slot);
                    return NULL;
                }
#else
                data_addr = (uint64_t)(uintptr_t)iovs[i].iov_base;
                data_mkey = ctx->ext_bufs[(uint32_t)ext_handle].rkey;
#endif
            } else {
                gnor_gpu_get_buddy_addr_rkey(ctx, iovs[i].iov_base, &data_addr, &data_mkey);
            }
            uint32_t len = (uint32_t)iovs[i].iov_len;
            *(uint64_t *)&sgl_data[i * 16] = gnor_htole64(data_addr);
            sgl_data[i * 16 + 8] = len & 0xFF;
            sgl_data[i * 16 + 9] = (len >> 8) & 0xFF;
            sgl_data[i * 16 + 10] = (len >> 16) & 0xFF;
            sgl_data[i * 16 + 11] = data_mkey & 0xFF;
            sgl_data[i * 16 + 12] = (data_mkey >> 8) & 0xFF;
            sgl_data[i * 16 + 13] = (data_mkey >> 16) & 0xFF;
            sgl_data[i * 16 + 14] = (data_mkey >> 24) & 0xFF;
            sgl_data[i * 16 + 15] = (NVME_KEY_SGL_FMT_DATA_DESC << 4) | NVME_SGL_FMT_ADDRESS;
        }
        {
            uint8_t *cmd_data = capsule;
            uint32_t *dw = (uint32_t *)cmd_data;
            dw[0] = gnor_htole32((cid << 16) | opcode);
            dw[1] = gnor_htole32(nsid);
            dw[2] = 0; dw[3] = 0; dw[4] = 0; dw[5] = 0;
            cmd_data[1] |= 0x40; /* NVME_CMD_SGL_METABUF - flags at byte 1 */
            *(uint64_t *)&cmd_data[24] = gnor_htole64(0); /* SPDK: recv->buf = data; SGL at offset 0 */
            cmd_data[32] = sgl_list_len & 0xFF;
            cmd_data[33] = (sgl_list_len >> 8) & 0xFF;
            cmd_data[34] = (sgl_list_len >> 16) & 0xFF;
            cmd_data[35] = 0; cmd_data[36] = 0; cmd_data[37] = 0; cmd_data[38] = 0; /* unkeyed */
            cmd_data[39] = (NVME_SGL_FMT_LAST_SEG_DESC << 4) | NVME_SGL_FMT_OFFSET; /* SPDK expects OFFSET */
            dw[10] = gnor_htole32((uint32_t)(slba & 0xFFFFFFFFUL));
            dw[11] = gnor_htole32((uint32_t)(slba >> 32));
            dw[12] = gnor_htole32(((lba_size > 0 && total_bytes > 0 ?
                                    (total_bytes / lba_size) - 1 : 0)) & 0xFFFF);
            dw[13] = 0; dw[14] = 0; dw[15] = 0;
        }
        if (do_timing) {
            atomicAdd((unsigned long long *)opts->timing_build_sum, clock64() - t_build0);
            t_send0 = clock64();
        }

        /* RECV pre-posted at init */
        {
            struct gnor_gpu_req *r = &ctx->req_state.req_by_cid[cid];
            r->cid = cid;
            r->slot = slot;
            r->nsid = nsid;
            r->cb = cb;
            r->opaque = opaque;
            gnor_gpu_bind_req(ctx, r);

            res = doca_gpu_dev_rdma_send_strong(ctx->gpu_rdma, 0, sgl_buf, 0,
                                                capsule_len,
                                                0, DOCA_GPU_RDMA_SEND_FLAG_NONE);
            if (do_timing) {
                atomicAdd((unsigned long long *)opts->timing_send_sum, clock64() - t_send0);
                atomicAdd((unsigned int *)opts->timing_count, 1U);
            }
            if (res != DOCA_SUCCESS) {
                gnor_gpu_unbind_req(ctx, r);
                return NULL;
            }
            if (!gnor_gpu_defer_commit(opts)) {
                res = doca_gpu_dev_rdma_commit_strong(ctx->gpu_rdma, 0);
                if (res != DOCA_SUCCESS) {
                    gnor_gpu_unbind_req(ctx, r);
                    return NULL;
                }
            }
            return r;
        }
    }

    /* Single iov path: RECV pre-posted at init */
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[cid];
    req->cid = cid;
    req->slot = slot;
    req->nsid = nsid;
    req->cb = cb;
    req->opaque = opaque;
    gnor_gpu_bind_req(ctx, req);

    res = doca_gpu_dev_rdma_send_strong(ctx->gpu_rdma, 0, cmd_buf, 0,
                                        sizeof(struct gnor_gpu_command_capsule),
                                        0, DOCA_GPU_RDMA_SEND_FLAG_NONE);
    if (do_timing) {
        atomicAdd((unsigned long long *)opts->timing_send_sum, clock64() - t_send0);
        atomicAdd((unsigned int *)opts->timing_count, 1U);
    }
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        return NULL;
    }
    if (!gnor_gpu_defer_commit(opts)) {
        res = doca_gpu_dev_rdma_commit_strong(ctx->gpu_rdma, 0);
        if (res != DOCA_SUCCESS) {
            gnor_gpu_unbind_req(ctx, req);
            return NULL;
        }
    }

    return req;
}

__device__ int gnor_gpu_read(struct gnor_gpu_channel_desc *ctx, unsigned int nsid, void *buf,
                             unsigned long count, unsigned long offset,
                             const struct gnor_gpu_io_opts *opts)
{
    if (!ctx || !ctx->gpu_rdma || !ctx->req_state.req_by_cid ||
        !ctx->req_state.slot_bind_cid) {
        return -EINVAL;
    }
    if (!ctx->slot_ring.recv_ring_head || !ctx->slot_ring.recv_ring_tail) {
        return -EINVAL;
    }

    uint32_t qsize = ctx->qsize ? ctx->qsize : ctx->req_state.slot_count;
    uint32_t t = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, 1);
    uint32_t h = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, 0);
    if (t - h >= qsize) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EBUSY;
    }
    uint32_t slot = t % qsize;

    struct doca_gpu_buf *cmd_buf = NULL;
    uint64_t data_addr = 0;
    uint32_t data_mkey = 0;
    uint64_t slba;
    uint32_t length_bytes;
    uint32_t lba_size = gnor_gpu_lba_size_for_nsid(ctx, nsid);
    uint16_t cid;
    doca_error_t res;
    int ret;

    /* Decide between buddy-backed buffer and external buffer based on opts. */
    int ext_handle = GNOR_GPU_EXT_BUF_INVALID_HANDLE;
    if (opts && opts->ext_handles && opts->num_ext_handles > 0) {
        ext_handle = opts->ext_handles[0];
    }
    if (ext_handle < 0) {
        /* Buddy-backed path: enforce buddy range + alignment. */
        ret = gnor_gpu_prepare_rw(ctx, nsid, buf, count, offset, &slba, &length_bytes);
        if (ret != 0) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
        gnor_gpu_get_buddy_addr_rkey(ctx, buf, &data_addr, &data_mkey);
    } else {
        /* External buffer path: only namespace/length + ext range check. */
        if (!buf || count == 0 || count > UINT32_MAX) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return -EINVAL;
        }
        ret = gnor_gpu_offset_to_slba(offset, lba_size, &slba);
        if (ret != 0) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
        length_bytes = (uint32_t)count;
        ret = gnor_gpu_get_ext_addr_rkey(ctx, buf, count, ext_handle, &data_addr, &data_mkey);
        if (ret != 0) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
    }

    doca_gpu_dev_buf_get_buf(ctx->cmd_buf_arr, slot, &cmd_buf);

    cid = gnor_gpu_make_cid(t, slot, qsize);
    {
        uintptr_t cmd_addr;
        doca_gpu_dev_buf_get_addr(cmd_buf, &cmd_addr);
        gnor_gpu_build_cmd_sgl((uint8_t *)cmd_addr, cid, NVME_CMD_OPCODE_READ, nsid,
                               data_addr, data_mkey, length_bytes, slba,
                               lba_size);
    }

    struct gnor_gpu_sync_waiter waiter = { 0, 0 };
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[cid];
    req->cid = cid;
    req->slot = slot;
    req->nsid = nsid;
    req->cb = NULL;
    req->opaque = &waiter;
    gnor_gpu_bind_req(ctx, req);

    res = doca_gpu_dev_rdma_send_strong(ctx->gpu_rdma, 0, cmd_buf, 0,
                                        sizeof(struct gnor_gpu_command_capsule),
                                        0, DOCA_GPU_RDMA_SEND_FLAG_NONE);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EIO;
    }
    res = doca_gpu_dev_rdma_commit_strong(ctx->gpu_rdma, 0);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EIO;
    }

    while (waiter.done == 0) {
        ret = gnor_gpu_poll_and_dispatch(ctx, ctx->poll_state.cq_idx);
        if (ret == -EBUSY) continue;
        if (ret != 0) {
            gnor_gpu_unbind_req(ctx, req);
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
    }

    gnor_gpu_unbind_req(ctx, req);
    if (waiter.status == GNOR_GPU_STATUS_CID_MISMATCH) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EPROTO;
    }
    ret = (waiter.status == 0) ? 0 : -EIO;
    return ret;
}

__device__ int gnor_gpu_write(struct gnor_gpu_channel_desc *ctx, unsigned int nsid, void *buf,
                              unsigned long count, unsigned long offset,
                              const struct gnor_gpu_io_opts *opts)
{
    if (!ctx || !ctx->gpu_rdma || !ctx->req_state.req_by_cid ||
        !ctx->req_state.slot_bind_cid) {
        return -EINVAL;
    }
    if (!ctx->slot_ring.recv_ring_head || !ctx->slot_ring.recv_ring_tail) {
        return -EINVAL;
    }

    uint32_t qsize = ctx->qsize ? ctx->qsize : ctx->req_state.slot_count;
    uint32_t t = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, 1);
    uint32_t h = atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_head, 0);
    if (t - h >= qsize) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EBUSY;
    }
    uint32_t slot = t % qsize;

    struct doca_gpu_buf *cmd_buf = NULL;
    uint64_t data_addr = 0;
    uint32_t data_mkey = 0;
    uint64_t slba;
    uint32_t length_bytes;
    uint32_t lba_size = gnor_gpu_lba_size_for_nsid(ctx, nsid);
    uint16_t cid;
    doca_error_t res;
    int ret;

    int ext_handle = GNOR_GPU_EXT_BUF_INVALID_HANDLE;
    if (opts && opts->ext_handles && opts->num_ext_handles > 0) {
        ext_handle = opts->ext_handles[0];
    }
    if (ext_handle < 0) {
        ret = gnor_gpu_prepare_rw(ctx, nsid, buf, count, offset, &slba, &length_bytes);
        if (ret != 0) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
        gnor_gpu_get_buddy_addr_rkey(ctx, buf, &data_addr, &data_mkey);
    } else {
        if (!buf || count == 0 || count > UINT32_MAX) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return -EINVAL;
        }
        ret = gnor_gpu_offset_to_slba(offset, lba_size, &slba);
        if (ret != 0) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
        length_bytes = (uint32_t)count;
        ret = gnor_gpu_get_ext_addr_rkey(ctx, buf, count, ext_handle, &data_addr, &data_mkey);
        if (ret != 0) {
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
    }

    doca_gpu_dev_buf_get_buf(ctx->cmd_buf_arr, slot, &cmd_buf);

    cid = gnor_gpu_make_cid(t, slot, qsize);
    {
        uintptr_t cmd_addr;
        doca_gpu_dev_buf_get_addr(cmd_buf, &cmd_addr);
        gnor_gpu_build_cmd_sgl((uint8_t *)cmd_addr, cid, NVME_CMD_OPCODE_WRITE, nsid,
                               data_addr, data_mkey, length_bytes, slba,
                               lba_size);
    }

    struct gnor_gpu_sync_waiter waiter = { 0, 0 };
    struct gnor_gpu_req *req = &ctx->req_state.req_by_cid[cid];
    req->cid = cid;
    req->slot = slot;
    req->nsid = nsid;
    req->cb = NULL;
    req->opaque = &waiter;
    gnor_gpu_bind_req(ctx, req);

    res = doca_gpu_dev_rdma_send_strong(ctx->gpu_rdma, 0, cmd_buf, 0,
                                        sizeof(struct gnor_gpu_command_capsule),
                                        0, DOCA_GPU_RDMA_SEND_FLAG_NONE);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EIO;
    }
    res = doca_gpu_dev_rdma_commit_strong(ctx->gpu_rdma, 0);
    if (res != DOCA_SUCCESS) {
        gnor_gpu_unbind_req(ctx, req);
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EIO;
    }

    while (waiter.done == 0) {
        ret = gnor_gpu_poll_and_dispatch(ctx, ctx->poll_state.cq_idx);
        if (ret == -EBUSY) continue;
        if (ret != 0) {
            gnor_gpu_unbind_req(ctx, req);
            atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
            return ret;
        }
    }

    gnor_gpu_unbind_req(ctx, req);
    if (waiter.status == GNOR_GPU_STATUS_CID_MISMATCH) {
        atomicAdd((unsigned int *)ctx->slot_ring.recv_ring_tail, (unsigned int)-1);
        return -EPROTO;
    }
    ret = (waiter.status == 0) ? 0 : -EIO;
    return ret;
}

__device__ int gnor_gpu_readv(struct gnor_gpu_channel_desc *ctx, uint32_t nsid,
                              struct iovec *iovs, int iovcnt,
                              unsigned long offset,
                              const struct gnor_gpu_io_opts *opts)
{
    if (!ctx || !ctx->gpu_rdma || !iovs || iovcnt <= 0) {
        return -EINVAL;
    }
    if (iovcnt == 1) {
        return gnor_gpu_read(ctx, nsid, iovs[0].iov_base, iovs[0].iov_len, offset, opts);
    }
    return gnor_gpu_rwv_sync_impl(ctx, nsid, iovs, iovcnt, offset, NVME_CMD_OPCODE_READ, opts);
}

__device__ int gnor_gpu_writev(struct gnor_gpu_channel_desc *ctx, uint32_t nsid,
                               struct iovec *iovs, int iovcnt,
                               unsigned long offset,
                               const struct gnor_gpu_io_opts *opts)
{
    if (!ctx || !ctx->gpu_rdma || !iovs || iovcnt <= 0) {
        return -EINVAL;
    }
    if (iovcnt == 1) {
        return gnor_gpu_write(ctx, nsid, iovs[0].iov_base, iovs[0].iov_len, offset, opts);
    }
    return gnor_gpu_rwv_sync_impl(ctx, nsid, iovs, iovcnt, offset, NVME_CMD_OPCODE_WRITE, opts);
}

__device__ struct gnor_gpu_req *gnor_gpu_read_async(struct gnor_gpu_channel_desc *ctx,
                                                    uint32_t nsid,
                                                    void *buf,
                                                    unsigned long count,
                                                    unsigned long offset,
                                                    const struct gnor_gpu_io_opts *opts,
                                                    void (*cb)(unsigned short status, void *opaque),
                                                    void *opaque)
{
    if (!ctx || !ctx->gpu_rdma || !buf || count == 0 || count > UINT32_MAX) {
        return NULL;
    }

    struct iovec iov;
    iov.iov_base = buf;
    iov.iov_len = count;

    return gnor_gpu_rwv_async_impl(ctx, nsid, &iov, 1, offset,
                                   NVME_CMD_OPCODE_READ, opts, cb, opaque);
}

__device__ struct gnor_gpu_req *gnor_gpu_write_async(struct gnor_gpu_channel_desc *ctx,
                                                     uint32_t nsid,
                                                     void *buf,
                                                     unsigned long count,
                                                     unsigned long offset,
                                                     const struct gnor_gpu_io_opts *opts,
                                                     void (*cb)(unsigned short status, void *opaque),
                                                     void *opaque)
{
    if (!ctx || !ctx->gpu_rdma || !buf || count == 0 || count > UINT32_MAX) {
        return NULL;
    }

    struct iovec iov;
    iov.iov_base = buf;
    iov.iov_len = count;

    return gnor_gpu_rwv_async_impl(ctx, nsid, &iov, 1, offset,
                                   NVME_CMD_OPCODE_WRITE, opts, cb, opaque);
}

__device__ struct gnor_gpu_req *gnor_gpu_readv_async(struct gnor_gpu_channel_desc *ctx,
                                                     uint32_t nsid,
                                                     struct iovec *iovs,
                                                     int iovcnt,
                                                     unsigned long offset,
                                                     const struct gnor_gpu_io_opts *opts,
                                                     void (*cb)(unsigned short status, void *opaque),
                                                     void *opaque)
{
    if (!ctx || !ctx->gpu_rdma || !iovs) return NULL;
    return gnor_gpu_rwv_async_impl(ctx, nsid, iovs, iovcnt, offset, NVME_CMD_OPCODE_READ, opts, cb, opaque);
}

__device__ struct gnor_gpu_req *gnor_gpu_writev_async(struct gnor_gpu_channel_desc *ctx,
                                                      uint32_t nsid,
                                                      struct iovec *iovs,
                                                      int iovcnt,
                                                      unsigned long offset,
                                                     const struct gnor_gpu_io_opts *opts,
                                                     void (*cb)(unsigned short status, void *opaque),
                                                     void *opaque)
{
    if (!ctx || !ctx->gpu_rdma || !iovs) return NULL;
    return gnor_gpu_rwv_async_impl(ctx, nsid, iovs, iovcnt, offset, NVME_CMD_OPCODE_WRITE, opts, cb, opaque);
}
