/*
 * NVMe-oF GPU Path FIO-style Benchmark
 *
 * Fio-style I/O stress test over the GPU path with:
 * - Runtime-based execution (--runtime seconds)
 * - Per-second stats (IOPS, BW) via SIGALRM
 * - seqread, seqwrite, randread, randwrite patterns
 * - Same CLI as gnor-fio where applicable
 *
 * Options: --bs, --iodepth, --transport, --traddr, --trsvcid, --nqn,
 *          --nsid, --kato, --runtime,
 *          --randread, --randwrite, --randrw,
 *          --gpu-pcie, --ib-dev
 */

#include <assert.h>
#include <getopt.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>

#include "libgnor/gnor.h"
#include "libgnor/gnor_gpu.cuh"
 
#define MAX_QD 256
#define MAX_CHANNELS 32
#define REQIOVS 16
#define MIN_GPU_IO_THREADS 32
#define MAX_CELLS_PER_THREAD ((MAX_QD + MIN_GPU_IO_THREADS - 1) / MIN_GPU_IO_THREADS)

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static unsigned int bs = 4096;
static unsigned int iodepth = 64;
static unsigned int runtime = 60;
static unsigned int etatime;
static unsigned int channels = 0;

#define RANDREAD 0x1
#define RANDWRITE 0x2
#define SEQREAD 0x20
#define SEQWRITE 0x40
static unsigned int iotype;

/* Per-run host-side stats (snapshots of device counters) */
static volatile uint64_t total_reqdone;
static volatile uint64_t total_iodone;
static volatile uint64_t last_sec_reqdone;
static volatile uint64_t last_sec_iodone;
static volatile uint64_t total_reqtime;
static volatile uint64_t last_sec_reqtime;
static volatile sig_atomic_t stop_requested = 0;

static void handle_stop_signal(int signo)
{
    (void)signo;
    stop_requested = 1;
}

static unsigned int choose_gpu_io_threads(const cudaDeviceProp *prop, unsigned int depth)
{
    unsigned int warp = (prop && prop->warpSize > 0) ? (unsigned int)prop->warpSize : 32U;
    unsigned int max_tpb = (prop && prop->maxThreadsPerBlock > 0) ? (unsigned int)prop->maxThreadsPerBlock : 1024U;
    unsigned int target = (depth >= warp * 2U) ? (warp * 2U) : warp;
    if (target > depth) {
        target = depth;
    }
    if (target < warp) {
        target = warp;
    }
    if (target > max_tpb) {
        target = (max_tpb / warp) * warp;
    }
    if (target == 0) {
        target = (max_tpb > 0) ? 1U : warp;
    }
    return target;
}

struct fio_gpu_params {
    uint32_t io_size;
    uint32_t qd;
    uint32_t block_size;
    uint64_t ns_size_bytes;
    unsigned int nsid;
    const unsigned int *nsids;
    const uint64_t *ns_size_bytes_arr;
    uint64_t *ns_next_offsets;
    unsigned long long *ns_reqdone;
    unsigned long long *ns_iodone;
    unsigned long long *ns_lat_cycles;
    uint32_t ns_count;
    uint32_t channel_ns_idx;
    uint64_t start_lba;  /* starting LBA for seq IO */
    unsigned int iotype; /* RANDREAD, RANDWRITE, SEQREAD, SEQWRITE */
    uint32_t replica;
    uint32_t *d_global_logical_inflight;
    uint32_t logical_inflight_limit;
    /* Debug logging: print commit/poll batch sizes from GPU (thread 0 only). */
    int io_log;
    uint32_t io_log_every;
    /* External GPU buffer parameters (host-allocated, RDMA-registered). */
    uint8_t *ext_base;
    uint64_t ext_len;
    uint32_t ext_rkey;
    int use_buddy;        /* Non-zero to use legacy buddy-backed buffers instead of ext_buf. */
    /* Optional timing: when non-NULL, accumulate GPU cycles for poll/commit/submit (--timing). */
    unsigned long long *d_timing_poll_sum;
    unsigned int *d_timing_poll_count;
    unsigned int *d_timing_poll_ebusy_count;   /* poll returned -EBUSY (no completions) */
    unsigned int *d_timing_poll_success_count; /* poll returned 0 (had completions or ok) */
    unsigned long long *d_timing_commit_sum;
    unsigned int *d_timing_commit_count;
    unsigned long long *d_timing_submit_sum;
    unsigned int *d_timing_submit_count;
    /* Submit breakdown (inside gnor_gpu_*_async_impl via gnor_gpu_io_opts) */
    unsigned long long *d_timing_submit_slot_sum;
    unsigned long long *d_timing_submit_validate_sum;
    unsigned long long *d_timing_submit_get_buf_sum;
    unsigned long long *d_timing_submit_build_sum;
    unsigned long long *d_timing_submit_send_sum;
    unsigned int *d_timing_submit_breakdown_count;
};

struct cell_ctx {
    int in_use;
    unsigned short status;
    unsigned long long start_clock;
    uint32_t issue_id;
    uint32_t orphan_loops;
    unsigned long long *lat_cycles_sum;
    unsigned int *reqdone_total;
    int *inflight_total;
    uint32_t io_size;
    unsigned long long *ns_reqdone;
    unsigned long long *ns_iodone;
    unsigned long long *ns_lat_cycles;
    uint32_t ns_idx;
    uint32_t ns_count;
    uint32_t replica_mode;
    uint32_t replica_expected;
    uint32_t replica_done;
    uint32_t replica_success;
    uint32_t replica_failed;
    uint32_t replica_begin;
    uint32_t replica_end;
    uint32_t *global_logical_inflight;
    uint32_t logical_inflight_limit;
    uint32_t logical_token_held;
    uint32_t logical_token_issue_id;
};

struct fio_cb_token {
    struct cell_ctx *ctx;
    uint32_t issue_id;
    uint32_t *d_stale_cb_ignored;
};

/* LCG for random offset: returns value in [0, max) */
__device__ uint64_t fio_lcg(uint64_t seed, uint64_t max)
{
    if (max <= 1) return 0;
    uint64_t a = 1103515245ULL;
    uint64_t c = 12345ULL;
    uint64_t state = a * seed + c;
    return state % max;
}

__device__ void fio_async_cb(unsigned short status, void *opaque)
{
    struct fio_cb_token *token = (struct fio_cb_token *)opaque;
    struct cell_ctx *ctx = token ? token->ctx : NULL;
    if (ctx) {
        if (token->issue_id != ctx->issue_id) {
            if (token->d_stale_cb_ignored) {
                atomicAdd((unsigned int *)token->d_stale_cb_ignored, 1U);
            }
            if (ctx->inflight_total) {
                atomicSub(ctx->inflight_total, 1);
            }
            return;
        }
        if (ctx->replica_mode) {
            if (status == 0) {
                atomicAdd((unsigned int *)&ctx->replica_success, 1U);
            } else {
                ctx->status = status;
                atomicExch((unsigned int *)&ctx->replica_failed, 1U);
            }
            unsigned int done = atomicAdd((unsigned int *)&ctx->replica_done, 1U) + 1U;
            if (ctx->inflight_total) {
                atomicSub(ctx->inflight_total, 1);
            }
            if (done == ctx->replica_expected) {
                unsigned int success = atomicAdd((unsigned int *)&ctx->replica_success, 0U);
                unsigned int failed = atomicAdd((unsigned int *)&ctx->replica_failed, 0U);
                unsigned long long end = clock64();
                unsigned long long diff = end - ctx->start_clock;
                if (!failed && success == ctx->replica_expected) {
                    if (ctx->lat_cycles_sum) {
                        atomicAdd((unsigned long long *)ctx->lat_cycles_sum, diff);
                    }
                    if (ctx->reqdone_total) {
                        atomicAdd((unsigned int *)ctx->reqdone_total, 1U);
                    }
                    if (ctx->replica_end > ctx->replica_begin && ctx->replica_end <= ctx->ns_count) {
                        for (uint32_t n = ctx->replica_begin; n < ctx->replica_end; n++) {
                            if (ctx->ns_reqdone) {
                                atomicAdd((unsigned long long *)&ctx->ns_reqdone[n], 1ULL);
                            }
                            if (ctx->ns_iodone) {
                                atomicAdd((unsigned long long *)&ctx->ns_iodone[n], (unsigned long long)ctx->io_size);
                            }
                            if (ctx->ns_lat_cycles) {
                                atomicAdd((unsigned long long *)&ctx->ns_lat_cycles[n], diff);
                            }
                        }
                    } else if (ctx->ns_idx < ctx->ns_count) {
                        if (ctx->ns_reqdone) {
                            atomicAdd((unsigned long long *)&ctx->ns_reqdone[ctx->ns_idx], 1ULL);
                        }
                        if (ctx->ns_iodone) {
                            atomicAdd((unsigned long long *)&ctx->ns_iodone[ctx->ns_idx], (unsigned long long)ctx->io_size);
                        }
                        if (ctx->ns_lat_cycles) {
                            atomicAdd((unsigned long long *)&ctx->ns_lat_cycles[ctx->ns_idx], diff);
                        }
                    }
                    ctx->status = 0;
                } else if (ctx->status == 0) {
                    ctx->status = 0x7FFE;
                }
                if (ctx->logical_token_held && ctx->global_logical_inflight &&
                    ctx->logical_token_issue_id == ctx->issue_id) {
                    atomicSub((unsigned int *)ctx->global_logical_inflight, 1U);
                    ctx->logical_token_held = 0;
                }
                ctx->orphan_loops = 0;
                ctx->in_use = 0;
                __threadfence_block();
            }
            return;
        }
        unsigned long long end = clock64();
        unsigned long long diff = end - ctx->start_clock;
        if (ctx->lat_cycles_sum) {
            atomicAdd((unsigned long long *)ctx->lat_cycles_sum, diff);
        }
        if (ctx->reqdone_total) {
            atomicAdd((unsigned int *)ctx->reqdone_total, 1U);
        }
        if (ctx->ns_idx < ctx->ns_count) {
            if (ctx->ns_reqdone) {
                atomicAdd((unsigned long long *)&ctx->ns_reqdone[ctx->ns_idx], 1ULL);
            }
            if (ctx->ns_iodone) {
                atomicAdd((unsigned long long *)&ctx->ns_iodone[ctx->ns_idx], (unsigned long long)ctx->io_size);
            }
            if (ctx->ns_lat_cycles) {
                atomicAdd((unsigned long long *)&ctx->ns_lat_cycles[ctx->ns_idx], diff);
            }
        }
        if (ctx->inflight_total) {
            atomicSub(ctx->inflight_total, 1);
        }
        if (ctx->logical_token_held && ctx->global_logical_inflight &&
            ctx->logical_token_issue_id == ctx->issue_id) {
            atomicSub((unsigned int *)ctx->global_logical_inflight, 1U);
            ctx->logical_token_held = 0;
        }
        ctx->status = status;
        ctx->orphan_loops = 0;
        ctx->in_use = 0;
        __threadfence_block();
    }
}

/*
 * Kernel: long-running fio-style I/O worker.
 * Maintains up to QD in-flight requests, until stop flag is set and all are drained.
 */
__global__ void fio_gpu_kernel(
    struct gnor_gpu_channel_desc *ctx_arr,
    struct fio_gpu_params params,
    uint32_t *d_completed,
    uint32_t *d_errors,
    uint32_t *d_stale_cqe,
    uint32_t *d_orphan_reclaim,
    uint32_t *d_stale_cb_ignored,
    unsigned long long *d_lat_cycles,
    volatile int *d_stop_flag)
{
    __shared__ int shared_ready;
    __shared__ int shared_stop;
    __shared__ int shared_inflight;
    __shared__ unsigned long long shared_lat_sum;
    __shared__ uint32_t shared_reqdone;
    __shared__ uint32_t shared_submit_index;
    __shared__ uint32_t shared_qd_effective;
    __shared__ uint32_t shared_worker_cnt;
    __shared__ int shared_init_failed;
    __shared__ int shared_buddy_lock[MAX_CHANNELS];
    __shared__ int shared_commit_needed[MAX_CHANNELS];
    __shared__ uint32_t shared_submitted_since_commit[MAX_CHANNELS];
    __shared__ uint32_t shared_commit_log_seq;
    __shared__ uint32_t shared_poll_log_seq;
    __shared__ struct gnor_gpu_poll_parallel_state shared_poll_state;
    __shared__ int shared_poll_proto_mismatch;
    __shared__ int shared_poll_ret;
    __shared__ struct cell_ctx shared_cell_ctxs[MAX_QD];
    __shared__ struct fio_cb_token shared_cb_tokens[MAX_QD];
    __shared__ uint32_t shared_stop_loops;
    __shared__ int shared_debug_dumped;

    uint32_t tid = threadIdx.x;
    uint32_t block_size = params.block_size;
    uint32_t io_size = params.io_size;
    uint32_t qd = params.qd;
    unsigned int iotype_val = params.iotype;
    uint64_t default_ns_size_bytes = params.ns_size_bytes;
    unsigned int default_nsid = params.nsid;
    uint32_t channel_count = params.ns_count;

    if (tid == 0) {
        *d_completed = 0;
        *d_errors = 0;
        *d_stale_cqe = 0;
        *d_orphan_reclaim = 0;
        *d_stale_cb_ignored = 0;
        *d_lat_cycles = 0;
        shared_ready = 0;
        shared_stop = 0;
        shared_inflight = 0;
        shared_lat_sum = 0ULL;
        shared_reqdone = 0U;
        shared_submit_index = 0;
        shared_qd_effective = 0;
        shared_init_failed = 0;
        shared_commit_log_seq = 0;
        shared_poll_log_seq = 0;
        shared_stop_loops = 0;
        shared_debug_dumped = 0;
        for (uint32_t ch = 0; ch < MAX_CHANNELS; ch++) {
            shared_buddy_lock[ch] = 0;
            shared_commit_needed[ch] = 0;
            shared_submitted_since_commit[ch] = 0;
        }
    }
    __syncthreads();

    if (block_size == 0 || io_size == 0 || (io_size % block_size) != 0)
        return;
    if (channel_count == 0 || channel_count > MAX_CHANNELS || !ctx_arr)
        return;
    for (uint32_t ch = tid; ch < channel_count; ch += blockDim.x) {
        struct gnor_gpu_channel_desc *ctx = &ctx_arr[ch];
        if (!ctx->poll_state.cq_idx || ctx->data_buddy.block_size == 0 || ctx->data_buddy.l0_units == 0 ||
            !ctx->data_buddy.base_addr || !ctx->data_buddy.bitmap_l0 || !ctx->cmd_buf_arr || ctx->qsize == 0) {
            atomicExch((unsigned int *)&shared_init_failed, 1U);
        }
    }
    __syncthreads();
    if (shared_init_failed) {
        if (tid == 0) {
            atomicAdd((unsigned int *)d_errors, 1U);
        }
        return;
    }

    if (qd > MAX_QD) qd = MAX_QD;
    if (qd == 0) qd = 1;
    uint32_t qd_limit = qd;

    uint32_t local_cell_ids[MAX_CELLS_PER_THREAD];
    struct iovec local_iovs[MAX_CELLS_PER_THREAD][MAX_CHANNELS][REQIOVS];
    int local_iovcnt[MAX_CELLS_PER_THREAD][MAX_CHANNELS];
    struct gnor_gpu_io_opts local_opts[MAX_CELLS_PER_THREAD][MAX_CHANNELS];
    uint32_t local_cell_count = 0;

    if (tid == 0) {
        shared_qd_effective = qd_limit;
        shared_worker_cnt = (qd_limit < blockDim.x) ? qd_limit : blockDim.x;
        shared_ready = 1;
    }
    __syncthreads();

    for (uint32_t cell = tid; cell < shared_qd_effective; cell += shared_worker_cnt) {
        if (local_cell_count >= MAX_CELLS_PER_THREAD) {
            atomicAdd((unsigned int *)&shared_init_failed, 1U);
            break;
        }
        /* Common per-cell context: use shared batch buffers to cut global atomics (flush per poll). */
        struct cell_ctx *cell_ctx = &shared_cell_ctxs[cell];
        cell_ctx->in_use = 0;
        cell_ctx->status = 0;
        cell_ctx->start_clock = 0;
        cell_ctx->issue_id = 0;
        cell_ctx->orphan_loops = 0;
        cell_ctx->lat_cycles_sum = &shared_lat_sum;
        cell_ctx->reqdone_total = &shared_reqdone;
        cell_ctx->inflight_total = &shared_inflight;
        cell_ctx->io_size = io_size;
        cell_ctx->ns_reqdone = params.ns_reqdone;
        cell_ctx->ns_iodone = params.ns_iodone;
        cell_ctx->ns_lat_cycles = params.ns_lat_cycles;
        cell_ctx->ns_idx = channel_count ? (cell % channel_count) : 0;
        cell_ctx->ns_count = channel_count;
        cell_ctx->replica_mode = 0;
        cell_ctx->replica_expected = 1;
        cell_ctx->replica_done = 0;
        cell_ctx->replica_success = 0;
        cell_ctx->replica_failed = 0;
        cell_ctx->replica_begin = cell_ctx->ns_idx;
        cell_ctx->replica_end = cell_ctx->ns_idx + 1;
        cell_ctx->global_logical_inflight = params.d_global_logical_inflight;
        cell_ctx->logical_inflight_limit = params.logical_inflight_limit;
        cell_ctx->logical_token_held = 0;
        cell_ctx->logical_token_issue_id = 0;
        shared_cb_tokens[cell].ctx = cell_ctx;
        shared_cb_tokens[cell].issue_id = 0;
        shared_cb_tokens[cell].d_stale_cb_ignored = d_stale_cb_ignored;
        local_cell_ids[local_cell_count] = cell;
        for (uint32_t ch = 0; ch < channel_count; ch++) {
            local_iovcnt[local_cell_count][ch] = 0;
            local_opts[local_cell_count][ch].ext_handles = NULL;
            local_opts[local_cell_count][ch].num_ext_handles = 0;
            local_opts[local_cell_count][ch].flags = GNOR_GPU_IO_F_DEFER_COMMIT;
            local_opts[local_cell_count][ch].timing_slot_sum = params.d_timing_submit_slot_sum;
            local_opts[local_cell_count][ch].timing_validate_sum = params.d_timing_submit_validate_sum;
            local_opts[local_cell_count][ch].timing_get_buf_sum = params.d_timing_submit_get_buf_sum;
            local_opts[local_cell_count][ch].timing_build_sum = params.d_timing_submit_build_sum;
            local_opts[local_cell_count][ch].timing_send_sum = params.d_timing_submit_send_sum;
            local_opts[local_cell_count][ch].timing_count = params.d_timing_submit_breakdown_count;
            while (atomicCAS(&shared_buddy_lock[ch], 0, 1) != 0) {
                /* spin */
            }
            int iovcnt = gnor_gpu_channel_mem_alloc(&ctx_arr[ch], io_size, local_iovs[local_cell_count][ch], REQIOVS);
            atomicExch(&shared_buddy_lock[ch], 0);
            if (iovcnt <= 0) {
                atomicAdd((unsigned int *)&shared_init_failed, 1U);
                break;
            }
            local_iovcnt[local_cell_count][ch] = iovcnt;
        }
        local_cell_count++;
    }
    __syncthreads();

    if (shared_init_failed) {
        for (uint32_t i = 0; i < local_cell_count; i++) {
            for (uint32_t ch = 0; ch < channel_count; ch++) {
                if (local_iovcnt[i][ch] > 0) {
                    while (atomicCAS(&shared_buddy_lock[ch], 0, 1) != 0) {
                        /* spin */
                    }
                    gnor_gpu_channel_mem_free(&ctx_arr[ch], local_iovs[i][ch], (uint32_t)local_iovcnt[i][ch]);
                    atomicExch(&shared_buddy_lock[ch], 0);
                }
            }
        }
        if (tid == 0) {
            atomicAdd((unsigned int *)d_errors, 1U);
        }
        return;
    }
    int is_worker = (tid < shared_worker_cnt) ? 1 : 0;

    while (1) {
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        unsigned long long t_poll0 = 0ULL;
#endif
        uint32_t poll_ops_total = 0;
        if (tid == 0) {
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
            t_poll0 = params.d_timing_poll_sum ? clock64() : 0ULL;
#endif
        }
        __syncthreads();
        for (uint32_t ch = 0; ch < channel_count; ch++) {
            uint32_t head_before = 0;
            uint32_t poll_ops = 0;
            if (tid == 0) {
                head_before = atomicAdd((unsigned int *)ctx_arr[ch].slot_ring.recv_ring_head, 0U);
                shared_poll_state.proto_mismatch = &shared_poll_proto_mismatch;
                shared_poll_ret = gnor_gpu_poll_begin(&ctx_arr[ch], &shared_poll_state);
            }
            __syncthreads();
            if (shared_poll_ret == 0 && shared_poll_state.num_ops > 0) {
                for (uint32_t i = (uint32_t)tid; i < shared_poll_state.num_ops; i += (uint32_t)blockDim.x)
                    gnor_gpu_poll_dispatch_one(&ctx_arr[ch], &shared_poll_state, i);
            }
            __syncthreads();
            if (tid == 0) {
                if (shared_poll_ret == 0 && shared_poll_state.num_ops > 0)
                    shared_poll_ret = gnor_gpu_poll_commit(&ctx_arr[ch], &shared_poll_state);
                uint32_t head_after = atomicAdd((unsigned int *)ctx_arr[ch].slot_ring.recv_ring_head, 0U);
                poll_ops = (head_after >= head_before) ? (head_after - head_before) : 0U;
                poll_ops_total += poll_ops;
                int fatal_poll_err = (shared_poll_ret != 0 && shared_poll_ret != -EBUSY) ? 1 : 0;
                if (fatal_poll_err) {
                    atomicAdd((unsigned int *)d_errors, 1U);
                    shared_stop = 1;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
            if (params.d_timing_poll_sum) {
                unsigned long long t_poll1 = clock64();
                atomicAdd((unsigned long long *)params.d_timing_poll_sum, t_poll1 - t_poll0);
                atomicAdd((unsigned int *)params.d_timing_poll_count, 1U);
            }
#endif
            if (params.io_log && poll_ops_total > 0) {
                uint32_t seq = shared_poll_log_seq++;
                uint32_t every = params.io_log_every ? params.io_log_every : 1024U;
                if ((seq % every) == 0) {
                    printf("[fio_gpu] poll completions=%u inflight=%d\n", poll_ops_total, shared_inflight);
                }
            }
            int stop = d_stop_flag ? *d_stop_flag : 0;
            if (stop) {
                shared_stop = 1;
            }
            if (shared_stop) {
                uint32_t infl = (uint32_t)atomicAdd((unsigned int *)&shared_inflight, 0);
                if (infl == 0) {
                    shared_ready = 0;
                } else {
                    /* Force exit if I/O remains in flight long after stop is requested to avoid hanging. */
                    shared_stop_loops++;
                    if (shared_stop_loops >= 100000U) {
                        if (!shared_debug_dumped) {
                            shared_debug_dumped = 1;
                            printf("[fio_gpu_debug] error: forcing stop: inflight=%u qd_eff=%u\n",
                                   infl, shared_qd_effective);
                            uint32_t dump_cells = shared_qd_effective;
                            for (uint32_t s = 0; s < dump_cells; s++) {
                                struct cell_ctx *cell_ctx = &shared_cell_ctxs[s];
                                if (cell_ctx->in_use) {
                                    printf("[fio_gpu_debug] cell=%u in_use=%d status=%u ns_idx=%u\n",
                                           s,
                                           cell_ctx->in_use,
                                           (unsigned int)cell_ctx->status,
                                           cell_ctx->ns_idx);
                                }
                            }
                        }
                        atomicAdd((unsigned int *)d_errors, infl);
                        shared_ready = 0;
                    }
                }
            }
            /* Flush shared lat/reqdone batch to global so host stats stay correct. */
            if (shared_reqdone > 0) {
                atomicAdd(d_lat_cycles, shared_lat_sum);
                atomicAdd(d_completed, shared_reqdone);
                shared_lat_sum = 0ULL;
                shared_reqdone = 0U;
            }
        }
        __syncthreads();

        if (!shared_ready) {
            break;
        }

        if (is_worker) {
            for (uint32_t i = 0; i < local_cell_count; i++) {
                uint32_t cell_id = local_cell_ids[i];
                struct cell_ctx *cell_ctx = &shared_cell_ctxs[cell_id];
                /*
                 * 1) Error completion through the normal callback path: in_use=0 but status!=0.
                 */
                if (cell_ctx->in_use == 0 && cell_ctx->status != 0) {
                    if (cell_ctx->status == GNOR_GPU_STATUS_STALE_CQE) {
                        atomicAdd((unsigned int *)d_stale_cqe, 1U);
                    } else {
                        atomicAdd((unsigned int *)d_errors, 1U);
                    }
                    cell_ctx->status = 0;
                }
                if (cell_ctx->in_use) {
                    cell_ctx->orphan_loops = 0;
                }
            }
        }

        if (is_worker && !shared_stop) {
            for (uint32_t i = 0; i < local_cell_count; i++) {
                struct cell_ctx *cell_ctx = &shared_cell_ctxs[local_cell_ids[i]];
                if (cell_ctx->in_use) {
                    continue;
                }
                if (cell_ctx->global_logical_inflight && cell_ctx->logical_inflight_limit > 0) {
                    int token_acquired = 0;
                    while (!token_acquired) {
                        unsigned int infl = atomicAdd((unsigned int *)cell_ctx->global_logical_inflight, 0U);
                        if (infl >= cell_ctx->logical_inflight_limit) {
                            break;
                        }
                        if (atomicCAS((unsigned int *)cell_ctx->global_logical_inflight, infl, infl + 1U) == infl) {
                            token_acquired = 1;
                        }
                    }
                    if (!token_acquired) {
                        continue;
                    }
                    cell_ctx->logical_token_held = 1;
                } else {
                    cell_ctx->logical_token_held = 0;
                }
                uint32_t submit_id = atomicAdd((unsigned int *)&shared_submit_index, 1U);
                unsigned int target_nsid = default_nsid;
                uint64_t target_ns_size_bytes = default_ns_size_bytes;
                uint32_t target_ns_idx = cell_ctx->ns_idx;
                uint32_t replica = params.replica ? params.replica : 1U;
                uint32_t replica_begin = target_ns_idx;
                uint32_t replica_end = target_ns_idx + 1U;
                if (channel_count > 0 && params.nsids && params.ns_size_bytes_arr) {
                    if (target_ns_idx >= channel_count) {
                        target_ns_idx %= channel_count;
                    }
                    if (replica > 1U) {
                        uint32_t group = target_ns_idx / replica;
                        replica_begin = group * replica;
                        replica_end = replica_begin + replica;
                    } else {
                        replica_begin = target_ns_idx;
                        replica_end = target_ns_idx + 1U;
                    }
                    target_nsid = params.nsids[target_ns_idx];
                    target_ns_size_bytes = params.ns_size_bytes_arr[target_ns_idx];
                }
                if (target_nsid == 0 || target_ns_size_bytes == 0) {
                    atomicAdd((unsigned int *)d_errors, 1U);
                    continue;
                }
                int do_read = (iotype_val == RANDREAD || iotype_val == SEQREAD);
                if (!do_read && replica > 1U && channel_count > 0 && params.nsids && params.ns_size_bytes_arr) {
                    uint64_t replica_min_ns_size_bytes = target_ns_size_bytes;
                    for (uint32_t r = replica_begin; r < replica_end; r++) {
                        uint64_t ns_bytes = params.ns_size_bytes_arr[r];
                        if (ns_bytes == 0) {
                            replica_min_ns_size_bytes = 0;
                            break;
                        }
                        if (ns_bytes < replica_min_ns_size_bytes) {
                            replica_min_ns_size_bytes = ns_bytes;
                        }
                    }
                    target_ns_size_bytes = replica_min_ns_size_bytes;
                }
                if (target_ns_size_bytes < io_size) {
                    atomicAdd((unsigned int *)d_errors, 1U);
                    continue;
                }
                uint64_t max_offset = (target_ns_size_bytes > io_size) ? (target_ns_size_bytes - io_size) : 0;
                uint64_t max_io_steps = io_size ? (max_offset / io_size) : 0;
                max_io_steps += 1;
                uint64_t offset;
                if (iotype_val == SEQREAD || iotype_val == SEQWRITE) {
                    uint64_t start_step = io_size ? (params.start_lba * (uint64_t)block_size) / io_size : 0;
                    uint64_t current_step = start_step;
                    if (params.ns_next_offsets && channel_count > 0) {
                        unsigned long long prev = atomicAdd(
                            (unsigned long long *)&params.ns_next_offsets[target_ns_idx],
                            (unsigned long long)io_size);
                        current_step += (uint64_t)(prev / (unsigned long long)io_size);
                    } else {
                        current_step += submit_id;
                    }
                    uint64_t step_idx = current_step % max_io_steps;
                    offset = step_idx * (uint64_t)io_size;
                } else {
                    uint64_t step_idx = fio_lcg((uint64_t)submit_id, max_io_steps);
                    offset = step_idx * (uint64_t)io_size;
                }
                if (!do_read && replica > 1U && channel_count > 0 && params.nsids && params.ns_size_bytes_arr) {
                    cell_ctx->in_use = 1;
                    cell_ctx->status = 0;
                    cell_ctx->start_clock = clock64();
                    cell_ctx->issue_id++;
                    cell_ctx->orphan_loops = 0;
                    cell_ctx->ns_idx = target_ns_idx;
                    cell_ctx->replica_mode = 1;
                    cell_ctx->replica_expected = 0;
                    cell_ctx->replica_done = 0;
                    cell_ctx->replica_success = 0;
                    cell_ctx->replica_failed = 0;
                    cell_ctx->replica_begin = replica_begin;
                    cell_ctx->replica_end = replica_end;
                    cell_ctx->logical_token_issue_id = cell_ctx->issue_id;
                    shared_cb_tokens[local_cell_ids[i]].issue_id = cell_ctx->issue_id;
                    uint32_t submitted_replicas = 0;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
                    unsigned long long t_submit0 = params.d_timing_submit_sum ? clock64() : 0ULL;
#endif
                    for (uint32_t r = replica_begin; r < replica_end; r++) {
                        unsigned int replica_nsid = params.nsids[r];
                        if (replica_nsid == 0) {
                            cell_ctx->replica_failed = 1;
                            cell_ctx->status = 0x7FFE;
                            break;
                        }
                        struct gnor_gpu_req *replica_req =
                            gnor_gpu_writev_async(&ctx_arr[r], replica_nsid, local_iovs[i][r], local_iovcnt[i][r],
                                                  offset, &local_opts[i][r], fio_async_cb, &shared_cb_tokens[local_cell_ids[i]]);
                        if (!replica_req) {
                            cell_ctx->replica_failed = 1;
                            cell_ctx->status = 0x7FFE;
                            break;
                        }
                        submitted_replicas++;
                        shared_commit_needed[r] = 1;
                        atomicAdd((unsigned int *)&shared_submitted_since_commit[r], 1U);
                    }
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
                    if (params.d_timing_submit_sum) {
                        unsigned long long t_submit1 = clock64();
                        atomicAdd((unsigned long long *)params.d_timing_submit_sum, t_submit1 - t_submit0);
                        atomicAdd((unsigned int *)params.d_timing_submit_count, 1U);
                    }
#endif
                    if (submitted_replicas == 0) {
                        cell_ctx->in_use = 0;
                        if (cell_ctx->logical_token_held && cell_ctx->global_logical_inflight &&
                            cell_ctx->logical_token_issue_id == cell_ctx->issue_id) {
                            atomicSub((unsigned int *)cell_ctx->global_logical_inflight, 1U);
                            cell_ctx->logical_token_held = 0;
                        }
                        atomicAdd((unsigned int *)d_errors, 1U);
                        continue;
                    }
                    cell_ctx->replica_expected = submitted_replicas;
                    atomicAdd((unsigned int *)&shared_inflight, submitted_replicas);
                    if (submitted_replicas != (replica_end - replica_begin)) {
                        cell_ctx->replica_failed = 1;
                        if (cell_ctx->status == 0) {
                            cell_ctx->status = 0x7FFE;
                        }
                    }
                    continue;
                }
                cell_ctx->in_use = 1;
                cell_ctx->status = 0;
                cell_ctx->start_clock = clock64();
                cell_ctx->issue_id++;
                cell_ctx->orphan_loops = 0;
                cell_ctx->ns_idx = target_ns_idx;
                cell_ctx->replica_mode = 0;
                cell_ctx->replica_expected = 1;
                cell_ctx->replica_done = 0;
                cell_ctx->replica_success = 0;
                cell_ctx->replica_failed = 0;
                cell_ctx->replica_begin = target_ns_idx;
                cell_ctx->replica_end = target_ns_idx + 1;
                cell_ctx->logical_token_issue_id = cell_ctx->issue_id;
                shared_cb_tokens[local_cell_ids[i]].issue_id = cell_ctx->issue_id;
                atomicAdd((unsigned int *)&shared_inflight, 1U);
                struct gnor_gpu_req *req = NULL;
                const struct gnor_gpu_io_opts *io_opts = &local_opts[i][target_ns_idx];
                struct gnor_gpu_channel_desc *submit_ctx = &ctx_arr[target_ns_idx];
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
                unsigned long long t_submit0 = params.d_timing_submit_sum ? clock64() : 0ULL;
#endif
                if (do_read) {
                    req = gnor_gpu_readv_async(submit_ctx, target_nsid, local_iovs[i][target_ns_idx], local_iovcnt[i][target_ns_idx],
                                               offset, io_opts, fio_async_cb, &shared_cb_tokens[local_cell_ids[i]]);
                } else {
                    req = gnor_gpu_writev_async(submit_ctx, target_nsid, local_iovs[i][target_ns_idx], local_iovcnt[i][target_ns_idx],
                                                offset, io_opts, fio_async_cb, &shared_cb_tokens[local_cell_ids[i]]);
                }
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
                if (params.d_timing_submit_sum) {
                    unsigned long long t_submit1 = clock64();
                    atomicAdd((unsigned long long *)params.d_timing_submit_sum, t_submit1 - t_submit0);
                    atomicAdd((unsigned int *)params.d_timing_submit_count, 1U);
                }
#endif
                if (!req) {
                    cell_ctx->in_use = 0;
                    atomicSub((unsigned int *)&shared_inflight, 1U);
                    if (cell_ctx->logical_token_held && cell_ctx->global_logical_inflight &&
                        cell_ctx->logical_token_issue_id == cell_ctx->issue_id) {
                        atomicSub((unsigned int *)cell_ctx->global_logical_inflight, 1U);
                        cell_ctx->logical_token_held = 0;
                    }
                    atomicAdd((unsigned int *)d_errors, 1);
                } else {
                    shared_commit_needed[target_ns_idx] = 1;
                    atomicAdd((unsigned int *)&shared_submitted_since_commit[target_ns_idx], 1U);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t commit_ops = 0;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
            unsigned long long t_commit0 = params.d_timing_commit_sum ? clock64() : 0ULL;
#endif
            int cret = 0;
            for (uint32_t ch = 0; ch < channel_count; ch++) {
                if (!shared_commit_needed[ch]) {
                    continue;
                }
                uint32_t ch_ops = atomicExch((unsigned int *)&shared_submitted_since_commit[ch], 0U);
                commit_ops += ch_ops;
                int r = gnor_gpu_channel_io_commit(&ctx_arr[ch]);
                if (r != 0) {
                    cret = r;
                }
                shared_commit_needed[ch] = 0;
            }
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
            if (params.d_timing_commit_sum && commit_ops > 0) {
                unsigned long long t_commit1 = clock64();
                atomicAdd((unsigned long long *)params.d_timing_commit_sum, t_commit1 - t_commit0);
                atomicAdd((unsigned int *)params.d_timing_commit_count, 1U);
            }
#endif
            if (cret != 0) {
                atomicAdd((unsigned int *)d_errors, 1U);
            }
            if (params.io_log && commit_ops > 0) {
                uint32_t seq = shared_commit_log_seq++;
                uint32_t every = params.io_log_every ? params.io_log_every : 1024U;
                if ((seq % every) == 0) {
                    printf("[fio_gpu] commit ops=%u inflight=%d\n", commit_ops, shared_inflight);
                }
            }
        }
        __syncthreads();
    }

    for (uint32_t i = 0; i < local_cell_count; i++) {
        for (uint32_t ch = 0; ch < channel_count; ch++) {
            if (local_iovcnt[i][ch] > 0) {
                while (atomicCAS(&shared_buddy_lock[ch], 0, 1) != 0) {
                    /* spin */
                }
                gnor_gpu_channel_mem_free(&ctx_arr[ch], local_iovs[i][ch], (uint32_t)local_iovcnt[i][ch]);
                atomicExch(&shared_buddy_lock[ch], 0);
            }
        }
    }
}
/*
 * We no longer use a SIGALRM handler to print stats directly, because we want to
 * query device-side counters from the main loop. Per-second stats are emitted
 * from main() based on CLOCK_MONOTONIC timestamps.
 */

static void print_usage(void)
{
    printf("Usage: gnor-fio-gpu [options]\n");
    printf("  Connection (same as gnor-fio):\n");
    printf("\t--bs=<N>               Block size in bytes (default: 4096)\n");
    printf("\t--iodepth=<N>          Queue depth (default: 64)\n");
    printf("\t--transport=<trtype>   Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>          Transport address\n");
    printf("\t--trsvcid=<port>       Transport service ID\n");
    printf("\t--nqn=<nqn>            Target NQN\n");
    printf("\t--nsid=<id>            Namespace ID (optional)\n");
    printf("\t--kato=<ms>            Keep-alive timeout (default: 3000)\n");
    printf("\t--runtime=<sec>        Run time in seconds (default: 60)\n");
    printf("  I/O pattern:\n");
    printf("\t--iotype={seqread|seqwrite|randread|randwrite}\n");
    printf("\t--replica=<R>           Write replication factor (default: 1)\n");
    printf("  GPU specific:\n");
    printf("\t--gpu-pcie=<addr>      GPU PCIe address (auto from CUDA if omitted)\n");
    printf("\t--ib-dev=<name>        IB device (default: mlx5_0)\n");
    printf("  Buffer selection:\n");
    printf("\t(always uses buddy-backed buffers; ext_buf is disabled)\n");
    printf("  Debug:\n");
    printf("\t--io-log                Print GPU-side commit/poll batch sizes (rate-limited)\n");
    printf("\t--io-log-every=<N>       Print 1 out of N events (default: 1024)\n");
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    printf("\t--timing                Accumulate GPU cycles for poll/commit/submit and print summary\n");
#endif
}

int main(int argc, char *argv[])
{
    gnor_ctrl_t ctrl = NULL;
    gnor_channel_t *fio_channels = NULL;
    gnor_options_t options = NULL;

    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    char *gpu_pcie = NULL;
    char *ib_dev = NULL;
    char gpu_pcie_buf[32];
    unsigned int nsid_input = 0;
    unsigned int kato_ms = 3000;
    unsigned int replica = 1;

    int use_buddy = 1;
    int io_log = 0;
    unsigned int io_log_every = 1024;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    int enable_timing = 0;
#endif

    struct gnor_gpu_channel_desc *h_ctx_arr = NULL;
    struct gnor_gpu_channel_desc *d_ctx_arr = NULL;
    unsigned int *h_nsids = NULL;
    uint64_t *h_ns_size_bytes_arr = NULL;
    unsigned int *d_nsids = NULL;
    uint64_t *d_ns_size_bytes_arr = NULL;
    uint32_t *d_global_logical_inflight = NULL;
    uint64_t **d_ns_next_offsets_arr = NULL;
    unsigned long long **d_ns_reqdone_arr = NULL;
    unsigned long long **d_ns_iodone_arr = NULL;
    unsigned long long **d_ns_lat_cycles_arr = NULL;
    uint32_t **d_completed_arr = NULL;
    uint32_t **d_errors_arr = NULL;
    uint32_t **d_stale_cqe_arr = NULL;
    uint32_t **d_orphan_reclaim_arr = NULL;
    uint32_t **d_stale_cb_ignored_arr = NULL;
    unsigned long long **d_lat_cycles_arr = NULL;
    int **d_stop_arr = NULL;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    /* Timing (--timing): per-channel device buffers for poll/commit/submit cycles */
    unsigned long long **d_timing_poll_sum = NULL;
    unsigned int **d_timing_poll_count = NULL;
    unsigned int **d_timing_poll_ebusy_count = NULL;
    unsigned int **d_timing_poll_success_count = NULL;
    unsigned long long **d_timing_poll_doca_sum = NULL;
    unsigned int **d_timing_poll_doca_count = NULL;
    unsigned long long **d_timing_poll_doca_get_recv_sum = NULL;
    unsigned int **d_timing_poll_doca_get_recv_count = NULL;
    unsigned long long **d_timing_poll_doca_wait_all_sum = NULL;
    unsigned int **d_timing_poll_doca_wait_all_count = NULL;
    unsigned long long **d_timing_poll_loop_sum = NULL;
    unsigned int **d_timing_poll_loop_count = NULL;
    unsigned long long **d_timing_poll_loop_buf_sum = NULL;
    unsigned int **d_timing_poll_loop_buf_count = NULL;
    unsigned long long **d_timing_poll_loop_dispatch_sum = NULL;
    unsigned int **d_timing_poll_loop_dispatch_count = NULL;
    unsigned long long **d_timing_poll_loop_lookup_sum = NULL;
    unsigned int **d_timing_poll_loop_lookup_count = NULL;
    unsigned long long **d_timing_poll_loop_callback_sum = NULL;
    unsigned int **d_timing_poll_loop_callback_count = NULL;
    unsigned long long **d_timing_poll_loop_recv_strong_sum = NULL;
    unsigned int **d_timing_poll_loop_recv_strong_count = NULL;
    unsigned long long **d_timing_poll_commit_sum = NULL;
    unsigned int **d_timing_poll_commit_count = NULL;
    unsigned long long **d_timing_commit_sum = NULL;
    unsigned int **d_timing_commit_count = NULL;
    unsigned long long **d_timing_submit_sum = NULL;
    unsigned int **d_timing_submit_count = NULL;
    unsigned long long **d_timing_submit_slot_sum = NULL;
    unsigned long long **d_timing_submit_validate_sum = NULL;
    unsigned long long **d_timing_submit_get_buf_sum = NULL;
    unsigned long long **d_timing_submit_build_sum = NULL;
    unsigned long long **d_timing_submit_send_sum = NULL;
    unsigned int **d_timing_submit_breakdown_count = NULL;
#endif
    cudaStream_t *streams = NULL;
    cudaStream_t stat_stream = NULL;

    unsigned int nsid;
    unsigned char lbads;
    unsigned long nsze;
    uint64_t ns_size_bytes;
    uint32_t block_size;
    uint32_t ns_count = 0;
    double ns_per_cycle = 0.0;
    uint64_t max_blocks = 1;
    unsigned int gpu_io_threads = 32;
    uint32_t qd_per_channel = 1;
    cudaDeviceProp prop;

    uint32_t n_created = 0;
    uint32_t n_active_kernels = 1;
    unsigned long start_us;
    unsigned long now_us;
    unsigned long next_print_us;
    struct timespec ts;
    unsigned long long *h_ns_reqdone_prev = NULL;
    unsigned long long *h_ns_iodone_prev = NULL;
    unsigned long long *h_ns_lat_cycles_prev = NULL;
    unsigned long long *h_ns_reqdone_total = NULL;
    unsigned long long *h_ns_iodone_total = NULL;
    unsigned long long *h_ns_lat_cycles_total = NULL;
    unsigned long long *h_ns_reqdone_tmp = NULL;
    unsigned long long *h_ns_iodone_tmp = NULL;
    unsigned long long *h_ns_lat_cycles_tmp = NULL;

    static struct option long_options[] = {
        {"bs", required_argument, 0, 'b'},
        {"iodepth", required_argument, 0, 'd'},
        {"transport", required_argument, 0, 'T'},
        {"traddr", required_argument, 0, 'a'},
        {"trsvcid", required_argument, 0, 's'},
        {"nqn", required_argument, 0, 'n'},
        {"nsid", required_argument, 0, 'i'},
        {"kato", required_argument, 0, 'k'},
        {"runtime", required_argument, 0, 't'},
        {"gpu-pcie", required_argument, 0, 'g'},
        {"ib-dev", required_argument, 0, 'I'},
        {"iotype", required_argument, 0, 'o'},
        {"replica", required_argument, 0, 'R'},
        {"buddy", no_argument, 0, 'S'},
        {"io-log", no_argument, 0, 'L'},
        {"io-log-every", required_argument, 0, 'E'},
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        {"timing", no_argument, 0, 'M'},
#endif
        {0, 0, 0, 0}
    };

    int long_index = 0, opt;
    const char *optstring =
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        "b:d:T:a:s:n:i:k:t:g:I:o:R:SLE:Mh";
#else
        "b:d:T:a:s:n:i:k:t:g:I:o:R:SLE:h";
#endif
    while ((opt = getopt_long(argc, argv, optstring, long_options,
                              &long_index)) != -1) {
        switch (opt) {
        case 'b': bs = (unsigned int)atoi(optarg); break;
        case 'd': iodepth = (unsigned int)atoi(optarg); break;
        case 'T': transport = optarg; break;
        case 'a': traddr = optarg; break;
        case 's': trsvcid = optarg; break;
        case 'n': nqn = optarg; break;
        case 'i': nsid_input = (unsigned int)atoi(optarg); break;
        case 'k': kato_ms = (unsigned int)atoi(optarg); break;
        case 't': runtime = (unsigned int)atoi(optarg); break;
        case 'g': gpu_pcie = optarg; break;
        case 'I': ib_dev = optarg; break;
        case 'o':
            if (!strcmp(optarg, "randread")) {
                iotype = RANDREAD;
            } else if (!strcmp(optarg, "randwrite")) {
                iotype = RANDWRITE;
            } else if (!strcmp(optarg, "seqread")) {
                iotype = SEQREAD;
            } else if (!strcmp(optarg, "seqwrite")) {
                iotype = SEQWRITE;
            } else {
                fprintf(stderr, "Unknown iotype '%s'\n", optarg);
                print_usage();
                return 1;
            }
            break;
        case 'R':
            replica = (unsigned int)atoi(optarg);
            break;
        case 'S':
            use_buddy = 1;
            break;
        case 'L':
            io_log = 1;
            break;
        case 'E':
            io_log_every = (unsigned int)atoi(optarg);
            if (io_log_every == 0) io_log_every = 1;
            break;
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        case 'M':
            enable_timing = 1;
            break;
#endif
        case 'h':
        default:
            print_usage();
            return 0;
        }
    }

    if (!iotype) {
        fprintf(stderr, "Missing --iotype\n");
        return 1;
    }
    if (!traddr || !trsvcid || !nqn) {
        fprintf(stderr, "Missing --traddr, --trsvcid, or --nqn\n");
        print_usage();
        return 1;
    }
    if (!iodepth || !bs || !runtime) {
        fprintf(stderr, "iodepth, bs, runtime must be > 0\n");
        return 1;
    }
    if (replica == 0) {
        fprintf(stderr, "replica must be > 0\n");
        return 1;
    }
    if (iodepth > MAX_QD) {
        fprintf(stderr, "iodepth must be <= %d\n", MAX_QD);
        return 1;
    }
    {
        int dev = 0;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        if (prop.clockRate > 0) {
            ns_per_cycle = 1e9 / (prop.clockRate * 1000.0);
        }
    }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, handle_stop_signal);
    signal(SIGTERM, handle_stop_signal);

    options = gnor_options_init();
    if (!options) {
        fprintf(stderr, "Failed to allocate options\n");
        return -1;
    }

    gnor_options_set_transport(options, transport);
    gnor_options_set_traddr(options, traddr);
    gnor_options_set_trsvcid(options, trsvcid);
    gnor_options_set_trnqn(options, nqn);
    if (nsid_input)
        gnor_options_set_nsid(options, nsid_input);
    gnor_options_set_kato(options, kato_ms);
    gnor_options_set_max_channels(options, MAX_CHANNELS);

    if (gpu_pcie && gpu_pcie[0]) {
        gnor_options_set_gpu_pcie_addr(options, gpu_pcie);
    } else if (gnor_get_gpu_pcie_addr_from_cuda(gpu_pcie_buf, sizeof(gpu_pcie_buf)) == 0) {
        gnor_options_set_gpu_pcie_addr(options, gpu_pcie_buf);
        printf("Auto-detected GPU PCIe: %s\n", gpu_pcie_buf);
    } else {
        fprintf(stderr, "GPU PCIe address required. Use --gpu-pcie=...\n");
        gnor_options_free(options);
        return 1;
    }
    if (ib_dev && ib_dev[0])
        gnor_options_set_ib_dev_name(options, ib_dev);

    /*
     * IMPORTANT: Do not override GPU buddy "blocks" sizing here.
     *
     * The library default (gpu_buddy_blocks=0) enables runtime sizing based on
     * controller MDTS and queue depth, rounded up to a power of two. Overriding
     * it with a fixed value derived from iodepth can accidentally shrink the
     * slab below the default (e.g. iodepth=32), causing device-side buddy
     * allocations to fail and the kernel to exit without any completions.
     */

    ctrl = gnor_ctrl_create(options);
    if (!ctrl) {
        fprintf(stderr, "Failed to create controller\n");
        gnor_options_free(options);
        return -1;
    }

    {
        unsigned int discovered_count = gnor_ns_count(ctrl);
        bool nsid_found = false;
        unsigned int valid_count = 0;
        unsigned int max_block_size = 0;
        unsigned int *tmp_nsids = NULL;
        uint64_t *tmp_ns_size_bytes = NULL;
        unsigned int *tmp_block_sizes = NULL;

        if (discovered_count == 0) {
            fprintf(stderr, "No namespace discovered\n");
            gnor_ctrl_release(ctrl);
            gnor_options_free(options);
            return -1;
        }

        tmp_nsids = (unsigned int *)calloc(discovered_count, sizeof(unsigned int));
        tmp_ns_size_bytes = (uint64_t *)calloc(discovered_count, sizeof(uint64_t));
        tmp_block_sizes = (unsigned int *)calloc(discovered_count, sizeof(unsigned int));
        if (!tmp_nsids || !tmp_ns_size_bytes || !tmp_block_sizes) {
            fprintf(stderr, "Failed to allocate namespace metadata arrays\n");
            free(tmp_nsids);
            free(tmp_ns_size_bytes);
            free(tmp_block_sizes);
            gnor_ctrl_release(ctrl);
            gnor_options_free(options);
            return -1;
        }

        if (nsid_input != 0) {
            for (unsigned int i = 0; i < discovered_count; i++) {
                if (gnor_ns_nsid(ctrl, i) == nsid_input) {
                    nsid_found = true;
                    break;
                }
            }
            if (!nsid_found) {
                fprintf(stderr, "Requested --nsid=%u not found on target. Discovered nsids:", nsid_input);
                for (unsigned int i = 0; i < discovered_count; i++) {
                    fprintf(stderr, " %u", gnor_ns_nsid(ctrl, i));
                }
                fprintf(stderr, "\n");
                gnor_ctrl_release(ctrl);
                gnor_options_free(options);
                return -1;
            }
            nsid = nsid_input;
        } else {
            nsid = 0;
        }

        for (unsigned int i = 0; i < discovered_count; i++) {
            unsigned int discovered_nsid = gnor_ns_nsid(ctrl, i);
            if (!discovered_nsid) {
                continue;
            }
            if (nsid_input != 0 && discovered_nsid != nsid_input) {
                continue;
            }
            lbads = gnor_ns_lbads(ctrl, discovered_nsid);
            nsze = gnor_ns_nsze(ctrl, discovered_nsid);
            unsigned int ns_block_size = (1U << (lbads > 0 ? lbads : 12));
            uint64_t ns_bytes = (uint64_t)nsze * (uint64_t)ns_block_size;
            if (ns_bytes == 0) {
                continue;
            }
            tmp_nsids[valid_count] = discovered_nsid;
            tmp_ns_size_bytes[valid_count] = ns_bytes;
            tmp_block_sizes[valid_count] = ns_block_size;
            if (ns_block_size > max_block_size) {
                max_block_size = ns_block_size;
            }
            valid_count++;
        }

        if (valid_count == 0) {
            if (nsid_input != 0) {
                fprintf(stderr, "Namespace %u has zero usable size\n", nsid_input);
            } else {
                fprintf(stderr, "No usable namespace discovered\n");
            }
            free(tmp_nsids);
            free(tmp_ns_size_bytes);
            free(tmp_block_sizes);
            gnor_ctrl_release(ctrl);
            gnor_options_free(options);
            return -1;
        }

        block_size = max_block_size ? max_block_size : 4096U;

        if (bs % block_size != 0)
            bs = ((bs + block_size - 1) / block_size) * block_size;
        if (bs < block_size)
            bs = block_size;

        h_nsids = (unsigned int *)calloc(valid_count, sizeof(unsigned int));
        h_ns_size_bytes_arr = (uint64_t *)calloc(valid_count, sizeof(uint64_t));
        if (!h_nsids || !h_ns_size_bytes_arr) {
            fprintf(stderr, "Failed to allocate selected namespace arrays\n");
            free(tmp_nsids);
            free(tmp_ns_size_bytes);
            free(tmp_block_sizes);
            gnor_ctrl_release(ctrl);
            gnor_options_free(options);
            return -1;
        }

        for (unsigned int i = 0; i < valid_count; i++) {
            if (tmp_ns_size_bytes[i] < (uint64_t)bs) {
                if (nsid_input == 0) {
                    continue;
                }
                fprintf(stderr, "Requested --nsid=%u size %llu is smaller than bs=%u\n",
                        tmp_nsids[i], (unsigned long long)tmp_ns_size_bytes[i], bs);
                free(tmp_nsids);
                free(tmp_ns_size_bytes);
                free(tmp_block_sizes);
                gnor_ctrl_release(ctrl);
                gnor_options_free(options);
                return -1;
            }
            h_nsids[ns_count] = tmp_nsids[i];
            h_ns_size_bytes_arr[ns_count] = tmp_ns_size_bytes[i];
            ns_count++;
        }

        free(tmp_nsids);
        free(tmp_ns_size_bytes);
        free(tmp_block_sizes);

        if (ns_count == 0) {
            fprintf(stderr, "No namespace size is large enough for bs=%u\n", bs);
            gnor_ctrl_release(ctrl);
            gnor_options_free(options);
            return -1;
        }
        if (ns_count > MAX_CHANNELS) {
            fprintf(stderr, "ns_count (%u) exceeds MAX_CHANNELS (%u)\n", ns_count, (unsigned int)MAX_CHANNELS);
            gnor_ctrl_release(ctrl);
            gnor_options_free(options);
            return -1;
        }
        channels = ns_count;
        printf("auto channels: one ns one channel, channels=%u\n", channels);
        if (replica > 1) {
            if ((ns_count % replica) != 0) {
                fprintf(stderr, "When --replica=%u, namespace count (%u) must be a multiple of replica\n",
                        replica, ns_count);
                gnor_ctrl_release(ctrl);
                gnor_options_free(options);
                return -1;
            }
            printf("replica enabled: R=%u\n", replica);
        }

        nsid = h_nsids[0];
        ns_size_bytes = h_ns_size_bytes_arr[0];

        CUDA_CHECK(cudaMalloc(&d_nsids, sizeof(unsigned int) * ns_count));
        CUDA_CHECK(cudaMalloc(&d_ns_size_bytes_arr, sizeof(uint64_t) * ns_count));
        CUDA_CHECK(cudaMemcpy(d_nsids, h_nsids, sizeof(unsigned int) * ns_count, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ns_size_bytes_arr, h_ns_size_bytes_arr, sizeof(uint64_t) * ns_count,
                              cudaMemcpyHostToDevice));
    }

    {
        uint32_t target_qd = iodepth;
        if (target_qd > MAX_QD) {
            fprintf(stderr, "Requested iodepth=%u exceeds MAX_QD=%u, effective per-channel qd=%u\n",
                    target_qd, (unsigned int)MAX_QD, (unsigned int)MAX_QD);
            target_qd = MAX_QD;
        }
        if (target_qd == 0) {
            target_qd = 1;
        }
        qd_per_channel = target_qd;
        gpu_io_threads = choose_gpu_io_threads(&prop, qd_per_channel);
        printf("GPU IO threads per block: %u (warp=%d, maxThreadsPerBlock=%d, requested_qd=%u, ns_count=%u)\n",
               gpu_io_threads, prop.warpSize, prop.maxThreadsPerBlock, qd_per_channel, ns_count);
        if (qd_per_channel > gpu_io_threads) {
            printf("NOTICE: requested_qd=%u exceeds threads_per_block=%u; one thread may manage multiple cells\n",
                   qd_per_channel, gpu_io_threads);
        }
        printf("ns scheduling: one channel per namespace\n");
    }

    fio_channels = (gnor_channel_t *)calloc(channels, sizeof(gnor_channel_t));
    h_ctx_arr = (struct gnor_gpu_channel_desc *)calloc(channels, sizeof(struct gnor_gpu_channel_desc));
    d_ns_next_offsets_arr = (uint64_t **)calloc(channels, sizeof(uint64_t *));
    d_ns_reqdone_arr = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
    d_ns_iodone_arr = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
    d_ns_lat_cycles_arr = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
    d_completed_arr = (uint32_t **)calloc(channels, sizeof(uint32_t *));
    d_errors_arr = (uint32_t **)calloc(channels, sizeof(uint32_t *));
    d_stale_cqe_arr = (uint32_t **)calloc(channels, sizeof(uint32_t *));
    d_orphan_reclaim_arr = (uint32_t **)calloc(channels, sizeof(uint32_t *));
    d_stale_cb_ignored_arr = (uint32_t **)calloc(channels, sizeof(uint32_t *));
    d_lat_cycles_arr = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
    d_stop_arr = (int **)calloc(channels, sizeof(int *));
    streams = (cudaStream_t *)calloc(channels, sizeof(cudaStream_t));
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (enable_timing) {
        d_timing_poll_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_ebusy_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_success_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_doca_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_doca_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_doca_get_recv_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_doca_get_recv_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_doca_wait_all_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_doca_wait_all_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_loop_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_loop_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_loop_buf_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_loop_buf_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_loop_dispatch_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_loop_dispatch_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_loop_lookup_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_loop_lookup_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_loop_callback_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_loop_callback_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_loop_recv_strong_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_loop_recv_strong_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_poll_commit_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_poll_commit_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_commit_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_commit_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_submit_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_submit_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
        d_timing_submit_slot_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_submit_validate_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_submit_get_buf_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_submit_build_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_submit_send_sum = (unsigned long long **)calloc(channels, sizeof(unsigned long long *));
        d_timing_submit_breakdown_count = (unsigned int **)calloc(channels, sizeof(unsigned int *));
    }
#endif

    if (!fio_channels || !h_ctx_arr || !d_completed_arr || !d_errors_arr || !d_stale_cqe_arr ||
        !d_stale_cb_ignored_arr ||
        !d_orphan_reclaim_arr || !d_lat_cycles_arr || !d_stop_arr ||
        !streams || !d_ns_next_offsets_arr ||
        !d_ns_reqdone_arr || !d_ns_iodone_arr || !d_ns_lat_cycles_arr) {
        fprintf(stderr, "Failed to allocate channel arrays\n");
        goto cleanup;
    }

    for (unsigned int i = 0; i < channels; i++) {
        fio_channels[i] = gnor_channel_create_gpu(ctrl);
        if (!fio_channels[i]) {
            fprintf(stderr, "Failed to create GPU channel %u\n", i);
            goto cleanup;
        }
        if (gnor_gpu_get_channel_desc(fio_channels[i], &h_ctx_arr[i]) != 0) {
            fprintf(stderr, "Failed to get GPU context for channel %u\n", i);
            goto cleanup;
        }
        CUDA_CHECK(cudaMalloc(&d_ns_next_offsets_arr[i], sizeof(uint64_t) * ns_count));
        CUDA_CHECK(cudaMemset(d_ns_next_offsets_arr[i], 0, sizeof(uint64_t) * ns_count));
        CUDA_CHECK(cudaMalloc(&d_ns_reqdone_arr[i], sizeof(unsigned long long) * ns_count));
        CUDA_CHECK(cudaMalloc(&d_ns_iodone_arr[i], sizeof(unsigned long long) * ns_count));
        CUDA_CHECK(cudaMalloc(&d_ns_lat_cycles_arr[i], sizeof(unsigned long long) * ns_count));
        CUDA_CHECK(cudaMemset(d_ns_reqdone_arr[i], 0, sizeof(unsigned long long) * ns_count));
        CUDA_CHECK(cudaMemset(d_ns_iodone_arr[i], 0, sizeof(unsigned long long) * ns_count));
        CUDA_CHECK(cudaMemset(d_ns_lat_cycles_arr[i], 0, sizeof(unsigned long long) * ns_count));
        CUDA_CHECK(cudaMalloc(&d_completed_arr[i], sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_errors_arr[i], sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_stale_cqe_arr[i], sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_orphan_reclaim_arr[i], sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_stale_cb_ignored_arr[i], sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_lat_cycles_arr[i], sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_stop_arr[i], sizeof(int)));
        CUDA_CHECK(cudaMemset(d_completed_arr[i], 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_errors_arr[i], 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_stale_cqe_arr[i], 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_orphan_reclaim_arr[i], 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_stale_cb_ignored_arr[i], 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_lat_cycles_arr[i], 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_stop_arr[i], 0, sizeof(int)));
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        if (enable_timing) {
            CUDA_CHECK(cudaMalloc(&d_timing_poll_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_ebusy_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_success_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_doca_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_doca_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_doca_get_recv_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_doca_get_recv_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_doca_wait_all_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_doca_wait_all_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_buf_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_buf_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_dispatch_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_dispatch_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_lookup_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_lookup_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_callback_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_callback_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_recv_strong_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_loop_recv_strong_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_commit_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_poll_commit_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_commit_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_commit_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_slot_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_validate_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_get_buf_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_build_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_send_sum[i], sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_timing_submit_breakdown_count[i], sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_ebusy_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_success_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_doca_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_doca_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_doca_get_recv_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_doca_get_recv_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_doca_wait_all_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_doca_wait_all_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_buf_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_buf_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_dispatch_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_dispatch_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_lookup_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_lookup_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_callback_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_callback_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_recv_strong_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_loop_recv_strong_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_poll_commit_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_poll_commit_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_commit_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_commit_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_submit_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_submit_count[i], 0, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_timing_submit_slot_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_submit_validate_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_submit_get_buf_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_submit_build_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_submit_send_sum[i], 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_timing_submit_breakdown_count[i], 0, sizeof(unsigned int)));
            h_ctx_arr[i].timing_poll_doca_sum = d_timing_poll_doca_sum[i];
            h_ctx_arr[i].timing_poll_doca_count = d_timing_poll_doca_count[i];
            h_ctx_arr[i].timing_poll_doca_get_recv_sum = d_timing_poll_doca_get_recv_sum[i];
            h_ctx_arr[i].timing_poll_doca_get_recv_count = d_timing_poll_doca_get_recv_count[i];
            h_ctx_arr[i].timing_poll_doca_wait_all_sum = d_timing_poll_doca_wait_all_sum[i];
            h_ctx_arr[i].timing_poll_doca_wait_all_count = d_timing_poll_doca_wait_all_count[i];
            h_ctx_arr[i].timing_poll_loop_sum = d_timing_poll_loop_sum[i];
            h_ctx_arr[i].timing_poll_loop_count = d_timing_poll_loop_count[i];
            h_ctx_arr[i].timing_poll_loop_buf_sum = d_timing_poll_loop_buf_sum[i];
            h_ctx_arr[i].timing_poll_loop_buf_count = d_timing_poll_loop_buf_count[i];
            h_ctx_arr[i].timing_poll_loop_dispatch_sum = d_timing_poll_loop_dispatch_sum[i];
            h_ctx_arr[i].timing_poll_loop_dispatch_count = d_timing_poll_loop_dispatch_count[i];
            h_ctx_arr[i].timing_poll_loop_lookup_sum = d_timing_poll_loop_lookup_sum[i];
            h_ctx_arr[i].timing_poll_loop_lookup_count = d_timing_poll_loop_lookup_count[i];
            h_ctx_arr[i].timing_poll_loop_callback_sum = d_timing_poll_loop_callback_sum[i];
            h_ctx_arr[i].timing_poll_loop_callback_count = d_timing_poll_loop_callback_count[i];
            h_ctx_arr[i].timing_poll_loop_recv_strong_sum = d_timing_poll_loop_recv_strong_sum[i];
            h_ctx_arr[i].timing_poll_loop_recv_strong_count = d_timing_poll_loop_recv_strong_count[i];
            h_ctx_arr[i].timing_poll_commit_sum = d_timing_poll_commit_sum[i];
            h_ctx_arr[i].timing_poll_commit_count = d_timing_poll_commit_count[i];
        }
#endif
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
        n_created = i + 1;
    }
    CUDA_CHECK(cudaMalloc(&d_ctx_arr, sizeof(struct gnor_gpu_channel_desc) * channels));
    CUDA_CHECK(cudaMemcpy(d_ctx_arr, h_ctx_arr, sizeof(struct gnor_gpu_channel_desc) * channels, cudaMemcpyHostToDevice));

    struct fio_gpu_params params;
    params.io_size = bs;
    params.qd = qd_per_channel;
    params.block_size = block_size;
    params.ns_size_bytes = ns_size_bytes;
    params.nsid = nsid;
    params.nsids = d_nsids;
    params.ns_size_bytes_arr = d_ns_size_bytes_arr;
    params.ns_next_offsets = NULL;
    params.ns_reqdone = NULL;
    params.ns_iodone = NULL;
    params.ns_lat_cycles = NULL;
    params.ns_count = ns_count;
    params.channel_ns_idx = 0;
    params.start_lba = 0;
    params.iotype = iotype;
    params.replica = replica;
    params.d_global_logical_inflight = d_global_logical_inflight;
    params.logical_inflight_limit = iodepth;
    params.use_buddy = use_buddy;
    params.io_log = io_log;
    params.io_log_every = io_log_every;
    params.ext_base = NULL;
    params.ext_len = 0;
    params.ext_rkey = 0;
    params.d_timing_poll_sum = NULL;
    params.d_timing_poll_count = NULL;
    params.d_timing_poll_ebusy_count = NULL;
    params.d_timing_poll_success_count = NULL;
    params.d_timing_commit_sum = NULL;
    params.d_timing_commit_count = NULL;
    params.d_timing_submit_sum = NULL;
    params.d_timing_submit_count = NULL;
    params.d_timing_submit_slot_sum = NULL;
    params.d_timing_submit_validate_sum = NULL;
    params.d_timing_submit_get_buf_sum = NULL;
    params.d_timing_submit_build_sum = NULL;
    params.d_timing_submit_send_sum = NULL;
    params.d_timing_submit_breakdown_count = NULL;

    max_blocks = block_size ? (ns_size_bytes / block_size) : 0;
    if (max_blocks == 0) {
        max_blocks = 1;
    }

    total_reqdone = 0;
    total_iodone = 0;
    last_sec_reqdone = 0;
    last_sec_iodone = 0;
    total_reqtime = 0;
    last_sec_reqtime = 0;
    h_ns_reqdone_prev = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_iodone_prev = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_lat_cycles_prev = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_reqdone_total = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_iodone_total = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_lat_cycles_total = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_reqdone_tmp = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_iodone_tmp = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    h_ns_lat_cycles_tmp = (unsigned long long *)calloc(ns_count, sizeof(unsigned long long));
    if (!h_ns_reqdone_prev || !h_ns_iodone_prev || !h_ns_lat_cycles_prev ||
        !h_ns_reqdone_total || !h_ns_iodone_total || !h_ns_lat_cycles_total ||
        !h_ns_reqdone_tmp || !h_ns_iodone_tmp || !h_ns_lat_cycles_tmp) {
        fprintf(stderr, "Failed to allocate host ns stats arrays\n");
        goto cleanup;
    }
    CUDA_CHECK(cudaMalloc(&d_global_logical_inflight, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_global_logical_inflight, 0, sizeof(uint32_t)));
    params.d_global_logical_inflight = d_global_logical_inflight;

    /* Separate non-blocking stream for host-side statistics copies to avoid
     * implicit synchronization with long-running I/O streams. */
    CUDA_CHECK(cudaStreamCreateWithFlags(&stat_stream, cudaStreamNonBlocking));

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        fprintf(stderr, "clock_gettime failed\n");
        goto cleanup;
    }
    start_us = (unsigned long)ts.tv_sec * 1000000UL + (unsigned long)ts.tv_nsec / 1000;
    next_print_us = start_us + 1000000UL;
    etatime = 0;

    if (iotype == SEQREAD || iotype == SEQWRITE) {
        params.start_lba = 0;
    }
    params.ns_next_offsets = d_ns_next_offsets_arr[0];
    params.ns_reqdone = d_ns_reqdone_arr[0];
    params.ns_iodone = d_ns_iodone_arr[0];
    params.ns_lat_cycles = d_ns_lat_cycles_arr[0];
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (enable_timing) {
        params.d_timing_poll_sum = d_timing_poll_sum[0];
        params.d_timing_poll_count = d_timing_poll_count[0];
        params.d_timing_poll_ebusy_count = d_timing_poll_ebusy_count[0];
        params.d_timing_poll_success_count = d_timing_poll_success_count[0];
        params.d_timing_commit_sum = d_timing_commit_sum[0];
        params.d_timing_commit_count = d_timing_commit_count[0];
        params.d_timing_submit_sum = d_timing_submit_sum[0];
        params.d_timing_submit_count = d_timing_submit_count[0];
        params.d_timing_submit_slot_sum = d_timing_submit_slot_sum[0];
        params.d_timing_submit_validate_sum = d_timing_submit_validate_sum[0];
        params.d_timing_submit_get_buf_sum = d_timing_submit_get_buf_sum[0];
        params.d_timing_submit_build_sum = d_timing_submit_build_sum[0];
        params.d_timing_submit_send_sum = d_timing_submit_send_sum[0];
        params.d_timing_submit_breakdown_count = d_timing_submit_breakdown_count[0];
    }
#endif
    n_active_kernels = 1;
    fio_gpu_kernel<<<1, gpu_io_threads, 0, streams[0]>>>(
        d_ctx_arr, params,
        d_completed_arr[0], d_errors_arr[0], d_stale_cqe_arr[0], d_orphan_reclaim_arr[0],
        d_stale_cb_ignored_arr[0], d_lat_cycles_arr[0],
        d_stop_arr[0]);

    /* Main fio loop: poll time and print per-second stats based on device counters. */
    while (1) {
        if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
            break;
        now_us = (unsigned long)ts.tv_sec * 1000000UL + (unsigned long)ts.tv_nsec / 1000;
        if (stop_requested)
            break;
        if ((now_us - start_us) >= (unsigned long)runtime * 1000000UL)
            break;

        if (now_us >= next_print_us) {
            uint32_t sum_errors = 0;
            uint32_t sum_stale_cqe = 0;
            uint32_t sum_orphan_reclaim = 0;
            uint32_t sum_stale_cb_ignored = 0;
            unsigned long long sec_reqdone_total = 0;
            unsigned long long sec_iodone_total = 0;
            unsigned long long sec_lat_cycles_total = 0;
            unsigned long long reqdone_total_cum = 0;
            unsigned long long iodone_total_cum = 0;
            unsigned long long lat_cycles_total_cum = 0;

            memset(h_ns_reqdone_total, 0, sizeof(unsigned long long) * ns_count);
            memset(h_ns_iodone_total, 0, sizeof(unsigned long long) * ns_count);
            memset(h_ns_lat_cycles_total, 0, sizeof(unsigned long long) * ns_count);

            for (unsigned int c = 0; c < n_active_kernels; c++) {
                uint32_t errors, stale_cqe, orphan_reclaim, stale_cb_ignored;
                CUDA_CHECK(cudaMemcpyAsync(&errors, d_errors_arr[c],
                                           sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
                CUDA_CHECK(cudaMemcpyAsync(&stale_cqe, d_stale_cqe_arr[c],
                                           sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
                CUDA_CHECK(cudaMemcpyAsync(&orphan_reclaim, d_orphan_reclaim_arr[c],
                                           sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
                CUDA_CHECK(cudaMemcpyAsync(&stale_cb_ignored, d_stale_cb_ignored_arr[c],
                                           sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_ns_reqdone_tmp, d_ns_reqdone_arr[c],
                                           sizeof(unsigned long long) * ns_count, cudaMemcpyDeviceToHost, stat_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_ns_iodone_tmp, d_ns_iodone_arr[c],
                                           sizeof(unsigned long long) * ns_count, cudaMemcpyDeviceToHost, stat_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_ns_lat_cycles_tmp, d_ns_lat_cycles_arr[c],
                                           sizeof(unsigned long long) * ns_count, cudaMemcpyDeviceToHost, stat_stream));
                CUDA_CHECK(cudaStreamSynchronize(stat_stream));
                sum_errors += errors;
                sum_stale_cqe += stale_cqe;
                sum_orphan_reclaim += orphan_reclaim;
                sum_stale_cb_ignored += stale_cb_ignored;
                for (uint32_t n = 0; n < ns_count; n++) {
                    h_ns_reqdone_total[n] += h_ns_reqdone_tmp[n];
                    h_ns_iodone_total[n] += h_ns_iodone_tmp[n];
                    h_ns_lat_cycles_total[n] += h_ns_lat_cycles_tmp[n];
                }
            }

            etatime++;
            for (uint32_t n = 0; n < ns_count; n++) {
                unsigned long long sec_reqdone = h_ns_reqdone_total[n] - h_ns_reqdone_prev[n];
                unsigned long long sec_iodone = h_ns_iodone_total[n] - h_ns_iodone_prev[n];
                unsigned long long sec_lat_cycles = h_ns_lat_cycles_total[n] - h_ns_lat_cycles_prev[n];
                h_ns_reqdone_prev[n] = h_ns_reqdone_total[n];
                h_ns_iodone_prev[n] = h_ns_iodone_total[n];
                h_ns_lat_cycles_prev[n] = h_ns_lat_cycles_total[n];

                reqdone_total_cum += h_ns_reqdone_total[n];
                iodone_total_cum += h_ns_iodone_total[n];
                lat_cycles_total_cum += h_ns_lat_cycles_total[n];
                sec_reqdone_total += sec_reqdone;
                sec_iodone_total += sec_iodone;
                sec_lat_cycles_total += sec_lat_cycles;

                if (sec_reqdone) {
                    double bw_mib_s = (double)sec_iodone / (1024.0 * 1024.0);
                    double sec_reqtime_ns = (ns_per_cycle > 0.0) ? (ns_per_cycle * (double)sec_lat_cycles) : 0.0;
                    double avg_us = (sec_reqdone > 0) ? (sec_reqtime_ns / (double)sec_reqdone) / 1000.0 : 0.0;
                    printf("[%04u] nsid %u IOPS %llu, BW %.2f MiB/s, AVG %.3f us\n",
                           etatime, h_nsids[n], sec_reqdone, bw_mib_s, avg_us);
                } else {
                    printf("[%04u] nsid %u IOPS --, BW -- MiB/s, AVG -- us\n", etatime, h_nsids[n]);
                }
            }

            total_reqdone = reqdone_total_cum;
            total_iodone = iodone_total_cum;
            if (ns_per_cycle > 0.0 && lat_cycles_total_cum > 0) {
                total_reqtime = (uint64_t)(ns_per_cycle * (double)lat_cycles_total_cum);
            } else {
                total_reqtime = 0;
            }
            last_sec_reqdone = sec_reqdone_total;
            last_sec_iodone = sec_iodone_total;
            if (ns_per_cycle > 0.0 && sec_lat_cycles_total > 0) {
                last_sec_reqtime = (uint64_t)(ns_per_cycle * (double)sec_lat_cycles_total);
            } else {
                last_sec_reqtime = 0;
            }

            if (sec_reqdone_total) {
                double bw_mib_s = (double)sec_iodone_total / (1024.0 * 1024.0);
                double sec_reqtime_ns = (ns_per_cycle > 0.0) ? (ns_per_cycle * (double)sec_lat_cycles_total) : 0.0;
                double avg_us = (sec_reqdone_total > 0) ? (sec_reqtime_ns / (double)sec_reqdone_total) / 1000.0 : 0.0;
                printf("[%04u] TOTAL IOPS %llu, BW %.2f MiB/s, AVG %.3f us\n",
                       etatime, sec_reqdone_total, bw_mib_s, avg_us);
            } else {
                printf("[%04u] TOTAL IOPS --, BW -- MiB/s, AVG -- us\n", etatime);
            }

            if (sum_errors) {
                fprintf(stderr, "I/O errors (cumulative): %u\n", sum_errors);
            }
            if (sum_stale_cqe) {
                fprintf(stderr, "STALE_CQE (cumulative): %u\n", sum_stale_cqe);
            }
            if (sum_orphan_reclaim) {
                fprintf(stderr, "orphan reclaims (cumulative): %u\n", sum_orphan_reclaim);
            }
            if (sum_stale_cb_ignored) {
                fprintf(stderr, "stale cb ignored (cumulative): %u\n", sum_stale_cb_ignored);
            }

            next_print_us += 1000000UL;
        }
    }

    /* Signal kernels to stop and wait for them to drain outstanding I/O. */
    for (unsigned int c = 0; c < n_active_kernels; c++) {
        int one = 1;
        if (d_stop_arr[c]) {
            CUDA_CHECK(cudaMemcpyAsync(d_stop_arr[c], &one, sizeof(int),
                                       cudaMemcpyHostToDevice, stat_stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stat_stream));
    for (unsigned int c = 0; c < n_active_kernels; c++) {
        CUDA_CHECK(cudaStreamSynchronize(streams[c]));
    }

    /* Final summary */
    {
        unsigned long long reqdone = 0;
        unsigned long long iodone = 0;
        unsigned long long lat_cycles_sum = 0;
        uint32_t sum_errors = 0;
        uint32_t sum_stale_cqe = 0;
        uint32_t sum_orphan_reclaim = 0;
        uint32_t sum_stale_cb_ignored = 0;

        memset(h_ns_reqdone_total, 0, sizeof(unsigned long long) * ns_count);
        memset(h_ns_iodone_total, 0, sizeof(unsigned long long) * ns_count);
        memset(h_ns_lat_cycles_total, 0, sizeof(unsigned long long) * ns_count);

        for (unsigned int c = 0; c < n_active_kernels; c++) {
            uint32_t errors, stale_cqe, orphan_reclaim, stale_cb_ignored;
            CUDA_CHECK(cudaMemcpyAsync(&errors, d_errors_arr[c],
                                       sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
            CUDA_CHECK(cudaMemcpyAsync(&stale_cqe, d_stale_cqe_arr[c],
                                       sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
            CUDA_CHECK(cudaMemcpyAsync(&orphan_reclaim, d_orphan_reclaim_arr[c],
                                       sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
            CUDA_CHECK(cudaMemcpyAsync(&stale_cb_ignored, d_stale_cb_ignored_arr[c],
                                       sizeof(uint32_t), cudaMemcpyDeviceToHost, stat_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_ns_reqdone_tmp, d_ns_reqdone_arr[c],
                                       sizeof(unsigned long long) * ns_count, cudaMemcpyDeviceToHost, stat_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_ns_iodone_tmp, d_ns_iodone_arr[c],
                                       sizeof(unsigned long long) * ns_count, cudaMemcpyDeviceToHost, stat_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_ns_lat_cycles_tmp, d_ns_lat_cycles_arr[c],
                                       sizeof(unsigned long long) * ns_count, cudaMemcpyDeviceToHost, stat_stream));
            CUDA_CHECK(cudaStreamSynchronize(stat_stream));
            sum_errors += errors;
            sum_stale_cqe += stale_cqe;
            sum_orphan_reclaim += orphan_reclaim;
            sum_stale_cb_ignored += stale_cb_ignored;
            for (uint32_t n = 0; n < ns_count; n++) {
                h_ns_reqdone_total[n] += h_ns_reqdone_tmp[n];
                h_ns_iodone_total[n] += h_ns_iodone_tmp[n];
                h_ns_lat_cycles_total[n] += h_ns_lat_cycles_tmp[n];
            }
        }

        for (uint32_t n = 0; n < ns_count; n++) {
            reqdone += h_ns_reqdone_total[n];
            iodone += h_ns_iodone_total[n];
            lat_cycles_sum += h_ns_lat_cycles_total[n];
        }

        unsigned long runtime_sec = runtime ? runtime : 1;
        for (uint32_t n = 0; n < ns_count; n++) {
            if (h_ns_reqdone_total[n]) {
                double ns_bw_mib_s = ((double)h_ns_iodone_total[n] / (double)runtime_sec) / (1024.0 * 1024.0);
                double ns_reqtime_ns = (ns_per_cycle > 0.0) ? (ns_per_cycle * (double)h_ns_lat_cycles_total[n]) : 0.0;
                double ns_avg_us = (double)(ns_reqtime_ns / (double)h_ns_reqdone_total[n]) / 1000.0;
                printf("SUMMARY nsid %u IOPS %llu, BW %.2f MiB/s, AVG %.3f us\n",
                       h_nsids[n],
                       (unsigned long long)(h_ns_reqdone_total[n] / runtime_sec),
                       ns_bw_mib_s,
                       ns_avg_us);
            } else {
                printf("SUMMARY nsid %u IOPS --, BW -- MiB/s, AVG -- us\n", h_nsids[n]);
            }
        }

        if (reqdone) {
            double bw_mib_s = ((double)iodone / (double)runtime_sec) / (1024.0 * 1024.0);
            double reqtime_ns = (ns_per_cycle > 0.0) ? (ns_per_cycle * (double)lat_cycles_sum) : 0.0;
            double avg_us = ((double)reqtime_ns / (double)reqdone) / 1000.0;
            printf("SUMMARY TOTAL IOPS %llu, BW %.2f MiB/s, AVG %.3f us\n",
                   (unsigned long long)(reqdone / runtime_sec), bw_mib_s, avg_us);
        } else {
            printf("SUMMARY TOTAL IOPS --, BW -- MiB/s, AVG -- us\n");
        }
        printf("SUMMARY counters: io_errors=%u stale_cqe=%u orphan_reclaims=%u stale_cb_ignored=%u\n",
               sum_errors, sum_stale_cqe, sum_orphan_reclaim, sum_stale_cb_ignored);

#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
        /* Timing summary (--timing): average GPU cycles per poll/commit/submit call */
        if (enable_timing && d_timing_poll_sum && ns_per_cycle > 0.0) {
            unsigned long long total_poll_sum = 0, total_commit_sum = 0, total_submit_sum = 0;
            unsigned long long total_doca_sum = 0, total_loop_sum = 0, total_poll_commit_sum = 0;
            unsigned long long total_doca_gr_sum = 0, total_doca_wa_sum = 0;
            unsigned long long total_loop_buf_sum = 0, total_loop_disp_sum = 0, total_loop_rs_sum = 0;
            unsigned long long total_loop_lookup_sum = 0, total_loop_callback_sum = 0;
            unsigned long long total_submit_slot_sum = 0, total_submit_validate_sum = 0;
            unsigned long long total_submit_get_buf_sum = 0, total_submit_build_sum = 0;
            unsigned long long total_submit_send_sum = 0;
            unsigned int total_poll_cnt = 0, total_commit_cnt = 0, total_submit_cnt = 0;
            unsigned int total_doca_cnt = 0, total_loop_cnt = 0, total_poll_commit_cnt = 0;
            unsigned int total_doca_gr_cnt = 0, total_doca_wa_cnt = 0;
            unsigned int total_loop_buf_cnt = 0, total_loop_disp_cnt = 0, total_loop_rs_cnt = 0;
            unsigned int total_loop_lookup_cnt = 0, total_loop_callback_cnt = 0;
            unsigned int total_poll_ebusy = 0, total_poll_success = 0;
            unsigned int total_submit_breakdown_cnt = 0;
            for (unsigned int c = 0; c < n_active_kernels; c++) {
                unsigned long long ps, cs, ss, ds, ls, pcs, dgr, dwa, lbuf, ldisp, lrs, lrqt, lcb;
                unsigned long long sslot, sval, sgb, sbld, ssnd;
                unsigned int pc, cc, sc, pe, psu, dc, lc, pcc, dgrc, dwac, lbufc, ldispc, lrsc, lrqtc, lcbc;
                unsigned int sbc;
                CUDA_CHECK(cudaMemcpy(&ps, d_timing_poll_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&pc, d_timing_poll_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&pe, d_timing_poll_ebusy_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&psu, d_timing_poll_success_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&ds, d_timing_poll_doca_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&dc, d_timing_poll_doca_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&dgr, d_timing_poll_doca_get_recv_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&dgrc, d_timing_poll_doca_get_recv_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&dwa, d_timing_poll_doca_wait_all_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&dwac, d_timing_poll_doca_wait_all_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&ls, d_timing_poll_loop_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lc, d_timing_poll_loop_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lbuf, d_timing_poll_loop_buf_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lbufc, d_timing_poll_loop_buf_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&ldisp, d_timing_poll_loop_dispatch_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&ldispc, d_timing_poll_loop_dispatch_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lrqt, d_timing_poll_loop_lookup_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lrqtc, d_timing_poll_loop_lookup_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lcb, d_timing_poll_loop_callback_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lcbc, d_timing_poll_loop_callback_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lrs, d_timing_poll_loop_recv_strong_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lrsc, d_timing_poll_loop_recv_strong_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&pcs, d_timing_poll_commit_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&pcc, d_timing_poll_commit_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&cs, d_timing_commit_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&cc, d_timing_commit_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&ss, d_timing_submit_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&sc, d_timing_submit_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&sslot, d_timing_submit_slot_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&sval, d_timing_submit_validate_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&sgb, d_timing_submit_get_buf_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&sbld, d_timing_submit_build_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&ssnd, d_timing_submit_send_sum[c], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&sbc, d_timing_submit_breakdown_count[c], sizeof(unsigned int), cudaMemcpyDeviceToHost));
                total_poll_sum += ps;   total_poll_cnt += pc;
                total_poll_ebusy += pe; total_poll_success += psu;
                total_doca_sum += ds;   total_doca_cnt += dc;
                total_doca_gr_sum += dgr; total_doca_gr_cnt += dgrc;
                total_doca_wa_sum += dwa; total_doca_wa_cnt += dwac;
                total_loop_sum += ls;   total_loop_cnt += lc;
                total_loop_buf_sum += lbuf; total_loop_buf_cnt += lbufc;
                total_loop_disp_sum += ldisp; total_loop_disp_cnt += ldispc;
                total_loop_lookup_sum += lrqt; total_loop_lookup_cnt += lrqtc;
                total_loop_callback_sum += lcb; total_loop_callback_cnt += lcbc;
                total_loop_rs_sum += lrs; total_loop_rs_cnt += lrsc;
                total_poll_commit_sum += pcs; total_poll_commit_cnt += pcc;
                total_commit_sum += cs; total_commit_cnt += cc;
                total_submit_sum += ss; total_submit_cnt += sc;
                total_submit_slot_sum += sslot;
                total_submit_validate_sum += sval;
                total_submit_get_buf_sum += sgb;
                total_submit_build_sum += sbld;
                total_submit_send_sum += ssnd;
                total_submit_breakdown_cnt += sbc;
            }
            printf("GPU path timing (--timing):\n");
            if (total_poll_cnt)
                printf("  poll:   avg %.3f us per call (calls %u, total %.3f us)\n",
                       (ns_per_cycle * (double)total_poll_sum / 1000.0) / (double)total_poll_cnt,
                       total_poll_cnt, ns_per_cycle * (double)total_poll_sum / 1000.0);
            if (total_poll_ebusy || total_poll_success)
                printf("  poll:   ebusy %u, success %u (empty poll ratio %.2f)\n",
                       total_poll_ebusy, total_poll_success,
                       total_poll_cnt ? (100.0 * (double)total_poll_ebusy / (double)total_poll_cnt) : 0.0);
            if (total_doca_cnt) {
                double avg_us = (ns_per_cycle * (double)total_doca_sum / 1000.0) / (double)total_doca_cnt;
                double total_us = ns_per_cycle * (double)total_doca_sum / 1000.0;
                printf("  poll breakdown: doca (get_recv+recv_wait_all) avg %.3f us/call (calls %u, total %.3f us)\n",
                       avg_us, total_doca_cnt, total_us);
            }
            if (total_loop_cnt) {
                double avg_us = (ns_per_cycle * (double)total_loop_sum / 1000.0) / (double)total_loop_cnt;
                double total_us = ns_per_cycle * (double)total_loop_sum / 1000.0;
                printf("  poll breakdown: loop (for completions)      avg %.3f us/call (calls %u, total %.3f us)\n",
                       avg_us, total_loop_cnt, total_us);
            }
            if (total_poll_commit_cnt) {
                double avg_us = (ns_per_cycle * (double)total_poll_commit_sum / 1000.0) / (double)total_poll_commit_cnt;
                double total_us = ns_per_cycle * (double)total_poll_commit_sum / 1000.0;
                printf("  poll breakdown: recv_commit_strong          avg %.3f us/call (calls %u, total %.3f us)\n",
                       avg_us, total_poll_commit_cnt, total_us);
            }
            if (total_doca_gr_cnt) {
                double avg_us = (ns_per_cycle * (double)total_doca_gr_sum / 1000.0) / (double)total_doca_gr_cnt;
                double total_us = ns_per_cycle * (double)total_doca_gr_sum / 1000.0;
                printf("  poll sub:       doca get_recv                avg %.3f us/call (calls %u, total %.3f us)\n",
                       avg_us, total_doca_gr_cnt, total_us);
            }
            if (total_doca_wa_cnt) {
                double avg_us = (ns_per_cycle * (double)total_doca_wa_sum / 1000.0) / (double)total_doca_wa_cnt;
                double total_us = ns_per_cycle * (double)total_doca_wa_sum / 1000.0;
                printf("  poll sub:       doca recv_wait_all           avg %.3f us/call (calls %u, total %.3f us)\n",
                       avg_us, total_doca_wa_cnt, total_us);
            }
            if (total_loop_buf_cnt) {
                double avg_us = (ns_per_cycle * (double)total_loop_buf_sum / 1000.0) / (double)total_loop_buf_cnt;
                double total_us = ns_per_cycle * (double)total_loop_buf_sum / 1000.0;
                printf("  poll sub:       loop get_buf+get_addr        avg %.3f us/comp (comps %u, total %.3f us)\n",
                       avg_us, total_loop_buf_cnt, total_us);
            }
            if (total_loop_disp_cnt) {
                double avg_us = (ns_per_cycle * (double)total_loop_disp_sum / 1000.0) / (double)total_loop_disp_cnt;
                double total_us = ns_per_cycle * (double)total_loop_disp_sum / 1000.0;
                printf("  poll sub:       loop lookup+callback         avg %.3f us/comp (comps %u, total %.3f us)\n",
                       avg_us, total_loop_disp_cnt, total_us);
            }
            if (total_loop_lookup_cnt) {
                double avg_us = (ns_per_cycle * (double)total_loop_lookup_sum / 1000.0) / (double)total_loop_lookup_cnt;
                double total_us = ns_per_cycle * (double)total_loop_lookup_sum / 1000.0;
                printf("  poll sub:       loop lookup only             avg %.3f us/comp (comps %u, total %.3f us)\n",
                       avg_us, total_loop_lookup_cnt, total_us);
            }
            if (total_loop_callback_cnt) {
                double avg_us = (ns_per_cycle * (double)total_loop_callback_sum / 1000.0) / (double)total_loop_callback_cnt;
                double total_us = ns_per_cycle * (double)total_loop_callback_sum / 1000.0;
                printf("  poll sub:       loop callback (cb+clear)      avg %.3f us/comp (comps %u, total %.3f us)\n",
                       avg_us, total_loop_callback_cnt, total_us);
            }
            if (total_loop_rs_cnt) {
                double avg_us = (ns_per_cycle * (double)total_loop_rs_sum / 1000.0) / (double)total_loop_rs_cnt;
                double total_us = ns_per_cycle * (double)total_loop_rs_sum / 1000.0;
                printf("  poll sub:       loop recv_strong             avg %.3f us/comp (comps %u, total %.3f us)\n",
                       avg_us, total_loop_rs_cnt, total_us);
            }
            if (total_commit_cnt)
                printf("  commit: avg %.3f us per call (calls %u, total %.3f us)\n",
                       (ns_per_cycle * (double)total_commit_sum / 1000.0) / (double)total_commit_cnt,
                       total_commit_cnt, ns_per_cycle * (double)total_commit_sum / 1000.0);
            if (total_submit_cnt)
                printf("  submit: avg %.3f us per call (calls %u, total %.3f us)\n",
                       (ns_per_cycle * (double)total_submit_sum / 1000.0) / (double)total_submit_cnt,
                       total_submit_cnt, ns_per_cycle * (double)total_submit_sum / 1000.0);
            if (total_submit_breakdown_cnt) {
                printf("  submit breakdown (device, inside async_impl):\n");
                printf("    alloc: avg %.3f us/submit\n",
                       (ns_per_cycle * (double)total_submit_slot_sum / 1000.0) / (double)total_submit_breakdown_cnt);
                printf("    validate:   avg %.3f us/submit\n",
                       (ns_per_cycle * (double)total_submit_validate_sum / 1000.0) / (double)total_submit_breakdown_cnt);
                printf("    get_buf:    avg %.3f us/submit\n",
                       (ns_per_cycle * (double)total_submit_get_buf_sum / 1000.0) / (double)total_submit_breakdown_cnt);
                printf("    build:      avg %.3f us/submit\n",
                       (ns_per_cycle * (double)total_submit_build_sum / 1000.0) / (double)total_submit_breakdown_cnt);
                printf("    send:       avg %.3f us/submit\n",
                       (ns_per_cycle * (double)total_submit_send_sum / 1000.0) / (double)total_submit_breakdown_cnt);
            }
        }
#endif
    }

cleanup:
    if (stat_stream) {
        cudaStreamDestroy(stat_stream);
    }
    if (streams) {
        for (unsigned int c = 0; c < n_created; c++) {
            cudaStreamDestroy(streams[c]);
        }
        free(streams);
    }
    if (d_completed_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_completed_arr[c]) cudaFree(d_completed_arr[c]);
        }
        free(d_completed_arr);
    }
    if (d_errors_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_errors_arr[c]) cudaFree(d_errors_arr[c]);
        }
        free(d_errors_arr);
    }
    if (d_stale_cqe_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_stale_cqe_arr[c]) cudaFree(d_stale_cqe_arr[c]);
        }
        free(d_stale_cqe_arr);
    }
    if (d_orphan_reclaim_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_orphan_reclaim_arr[c]) cudaFree(d_orphan_reclaim_arr[c]);
        }
        free(d_orphan_reclaim_arr);
    }
    if (d_stale_cb_ignored_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_stale_cb_ignored_arr[c]) cudaFree(d_stale_cb_ignored_arr[c]);
        }
        free(d_stale_cb_ignored_arr);
    }
    if (d_lat_cycles_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_lat_cycles_arr[c]) cudaFree(d_lat_cycles_arr[c]);
        }
        free(d_lat_cycles_arr);
    }
    if (d_stop_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_stop_arr[c]) cudaFree(d_stop_arr[c]);
        }
        free(d_stop_arr);
    }
    if (d_ns_next_offsets_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_ns_next_offsets_arr[c]) cudaFree(d_ns_next_offsets_arr[c]);
        }
        free(d_ns_next_offsets_arr);
    }
    if (d_ns_reqdone_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_ns_reqdone_arr[c]) cudaFree(d_ns_reqdone_arr[c]);
        }
        free(d_ns_reqdone_arr);
    }
    if (d_ns_iodone_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_ns_iodone_arr[c]) cudaFree(d_ns_iodone_arr[c]);
        }
        free(d_ns_iodone_arr);
    }
    if (d_ns_lat_cycles_arr) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_ns_lat_cycles_arr[c]) cudaFree(d_ns_lat_cycles_arr[c]);
        }
        free(d_ns_lat_cycles_arr);
    }
#if defined(GNOR_FIO_GPU_ENABLE_TIMING)
    if (d_timing_poll_sum) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (d_timing_poll_sum[c]) cudaFree(d_timing_poll_sum[c]);
            if (d_timing_poll_count[c]) cudaFree(d_timing_poll_count[c]);
            if (d_timing_poll_ebusy_count[c]) cudaFree(d_timing_poll_ebusy_count[c]);
            if (d_timing_poll_success_count[c]) cudaFree(d_timing_poll_success_count[c]);
            if (d_timing_poll_doca_sum[c]) cudaFree(d_timing_poll_doca_sum[c]);
            if (d_timing_poll_doca_count[c]) cudaFree(d_timing_poll_doca_count[c]);
            if (d_timing_poll_doca_get_recv_sum[c]) cudaFree(d_timing_poll_doca_get_recv_sum[c]);
            if (d_timing_poll_doca_get_recv_count[c]) cudaFree(d_timing_poll_doca_get_recv_count[c]);
            if (d_timing_poll_doca_wait_all_sum[c]) cudaFree(d_timing_poll_doca_wait_all_sum[c]);
            if (d_timing_poll_doca_wait_all_count[c]) cudaFree(d_timing_poll_doca_wait_all_count[c]);
            if (d_timing_poll_loop_sum[c]) cudaFree(d_timing_poll_loop_sum[c]);
            if (d_timing_poll_loop_count[c]) cudaFree(d_timing_poll_loop_count[c]);
            if (d_timing_poll_loop_buf_sum[c]) cudaFree(d_timing_poll_loop_buf_sum[c]);
            if (d_timing_poll_loop_buf_count[c]) cudaFree(d_timing_poll_loop_buf_count[c]);
            if (d_timing_poll_loop_dispatch_sum[c]) cudaFree(d_timing_poll_loop_dispatch_sum[c]);
            if (d_timing_poll_loop_dispatch_count[c]) cudaFree(d_timing_poll_loop_dispatch_count[c]);
            if (d_timing_poll_loop_lookup_sum[c]) cudaFree(d_timing_poll_loop_lookup_sum[c]);
            if (d_timing_poll_loop_lookup_count[c]) cudaFree(d_timing_poll_loop_lookup_count[c]);
            if (d_timing_poll_loop_callback_sum[c]) cudaFree(d_timing_poll_loop_callback_sum[c]);
            if (d_timing_poll_loop_callback_count[c]) cudaFree(d_timing_poll_loop_callback_count[c]);
            if (d_timing_poll_loop_recv_strong_sum[c]) cudaFree(d_timing_poll_loop_recv_strong_sum[c]);
            if (d_timing_poll_loop_recv_strong_count[c]) cudaFree(d_timing_poll_loop_recv_strong_count[c]);
            if (d_timing_poll_commit_sum[c]) cudaFree(d_timing_poll_commit_sum[c]);
            if (d_timing_poll_commit_count[c]) cudaFree(d_timing_poll_commit_count[c]);
            if (d_timing_commit_sum[c]) cudaFree(d_timing_commit_sum[c]);
            if (d_timing_commit_count[c]) cudaFree(d_timing_commit_count[c]);
            if (d_timing_submit_sum[c]) cudaFree(d_timing_submit_sum[c]);
            if (d_timing_submit_count[c]) cudaFree(d_timing_submit_count[c]);
            if (d_timing_submit_slot_sum[c]) cudaFree(d_timing_submit_slot_sum[c]);
            if (d_timing_submit_validate_sum[c]) cudaFree(d_timing_submit_validate_sum[c]);
            if (d_timing_submit_get_buf_sum[c]) cudaFree(d_timing_submit_get_buf_sum[c]);
            if (d_timing_submit_build_sum[c]) cudaFree(d_timing_submit_build_sum[c]);
            if (d_timing_submit_send_sum[c]) cudaFree(d_timing_submit_send_sum[c]);
            if (d_timing_submit_breakdown_count[c]) cudaFree(d_timing_submit_breakdown_count[c]);
        }
        free(d_timing_poll_sum);
        free(d_timing_poll_count);
        free(d_timing_poll_ebusy_count);
        free(d_timing_poll_success_count);
        free(d_timing_poll_doca_sum);
        free(d_timing_poll_doca_count);
        free(d_timing_poll_doca_get_recv_sum);
        free(d_timing_poll_doca_get_recv_count);
        free(d_timing_poll_doca_wait_all_sum);
        free(d_timing_poll_doca_wait_all_count);
        free(d_timing_poll_loop_sum);
        free(d_timing_poll_loop_count);
        free(d_timing_poll_loop_buf_sum);
        free(d_timing_poll_loop_buf_count);
        free(d_timing_poll_loop_dispatch_sum);
        free(d_timing_poll_loop_dispatch_count);
        free(d_timing_poll_loop_lookup_sum);
        free(d_timing_poll_loop_lookup_count);
        free(d_timing_poll_loop_callback_sum);
        free(d_timing_poll_loop_callback_count);
        free(d_timing_poll_loop_recv_strong_sum);
        free(d_timing_poll_loop_recv_strong_count);
        free(d_timing_poll_commit_sum);
        free(d_timing_poll_commit_count);
        free(d_timing_commit_sum);
        free(d_timing_commit_count);
        free(d_timing_submit_sum);
        free(d_timing_submit_count);
        free(d_timing_submit_slot_sum);
        free(d_timing_submit_validate_sum);
        free(d_timing_submit_get_buf_sum);
        free(d_timing_submit_build_sum);
        free(d_timing_submit_send_sum);
        free(d_timing_submit_breakdown_count);
    }
#endif
    if (d_ctx_arr) {
        cudaFree(d_ctx_arr);
    }
    if (d_nsids) {
        cudaFree(d_nsids);
    }
    if (d_ns_size_bytes_arr) {
        cudaFree(d_ns_size_bytes_arr);
    }
    if (d_global_logical_inflight) {
        cudaFree(d_global_logical_inflight);
    }
    if (h_nsids) {
        free(h_nsids);
    }
    if (h_ns_size_bytes_arr) {
        free(h_ns_size_bytes_arr);
    }
    free(h_ns_reqdone_prev);
    free(h_ns_iodone_prev);
    free(h_ns_lat_cycles_prev);
    free(h_ns_reqdone_total);
    free(h_ns_iodone_total);
    free(h_ns_lat_cycles_total);
    free(h_ns_reqdone_tmp);
    free(h_ns_iodone_tmp);
    free(h_ns_lat_cycles_tmp);
    if (fio_channels) {
        for (unsigned int c = 0; c < n_created; c++) {
            if (fio_channels[c]) gnor_channel_destroy(fio_channels[c]);
        }
        free(fio_channels);
    }
    free(h_ctx_arr);
    if (ctrl) gnor_ctrl_release(ctrl);
    gnor_options_free(options);

    return 0;
}
