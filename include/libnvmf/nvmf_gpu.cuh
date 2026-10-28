#ifndef _LIBNVMF_GPU_CUH_
#define _LIBNVMF_GPU_CUH_

#include "libnvmf/nvmf.h"

/* DOCA GPUNetIO Headers */
#include <doca_gpunetio.h>
#include <doca_gpunetio_dev_rdma.cuh>
#include <doca_gpunetio_dev_buf.cuh>

#ifdef __cplusplus
extern "C" {
#endif

/* ====================================================================
 * GPU Host API
 * Functions called from the CPU to manage GPU channels.
 * ==================================================================== */

/**
 * @brief GPU buddy allocator metadata.
 *
 * Describes a fixed-size block pool and its bitmap state in GPU memory.
 */
struct nvmf_gpu_buddy_desc {
    uint8_t *base_addr;
    uint32_t *bitmap_l0;
    uint32_t *bitmap_l1;
    uint32_t *bitmap_l2;
    uint8_t *alloc_order;
    uint32_t *alloc_span_blocks;
    uint32_t block_size;
    uint32_t l0_units;
    uint32_t l1_units;
    uint32_t l2_units;
    uint32_t lkey;
    uint32_t rkey;
};

/* Forward declare DOCA types */
struct doca_gpu_dev_rdma;
struct doca_gpu_buf_arr;

/*
 * req_desc vs slot_desc (per-channel):
 *
 * Think of the I/O queue as a bank with N teller windows (slots).
 *
 * - slot_desc (slot_ring): The "number dispenser" - when you submit I/O you take
 *   a number (tail++), when completion arrives you call the next number (head++).
 *   head/tail implement a lock-free ring: "which slot number to give out" and
 *   "which slot's completion to process next".
 *
 * - req_desc (req_state): The "customer log" - req_by_cid[cid] records the
 *   request and callback payload for exact completion lookup; slot_bind_cid[slot]
 *   tracks which cid currently occupies a slot (0 means unbound).
 *
 * slot_desc answers "which slot"; req_desc answers "what request is in that slot".
 */

/**
 * @brief GPU async request handle.
 *
 * In DOCA Native, req points to ctx->req_state.req_by_cid[cid].
 */
struct nvmf_gpu_req {
    uint16_t cid;                                /**< Command identifier echoed by completion command_id. */
    uint32_t slot;                               /**< Slot index used for per-slot command/recv buffer resources. */
    uint32_t issue_id;                           /**< Compatibility field; core completion matching does not depend on it. */
    uint32_t nsid;                               /**< Namespace identifier carried by this request. */
    void (*cb)(unsigned short status, void *opaque); /**< GPU callback invoked on completion for async requests. */
    void *opaque;                                /**< User context pointer passed back to callback or sync waiter. */
    uint8_t in_use;                              /**< 1 when entry is active in req_by_cid; 0 when free/cleared. */
    uint8_t last_clear_reason;                   /**< Last clear reason code for DUP/STale diagnostics. */
    uint16_t last_clear_status;                  /**< Status used when clearing this entry. */
    uint16_t last_clear_trigger_cid;             /**< Completion CID or owner CID that triggered last clear. */
    uint32_t last_clear_seq;                     /**< Monotonic clear sequence (device-global). */
};

/** Device-side: request binding and metadata (part of channel descriptor). */
struct nvmf_gpu_channel_req_desc {
    struct nvmf_gpu_req *req_by_cid;
    uint32_t *slot_bind_cid;
    uint32_t slot_count;              /**< Number of slots; must equal queue depth */
};

/** Device-side: slot allocation ring (part of channel descriptor). */
struct nvmf_gpu_channel_slot_desc {
    uint32_t *recv_ring_head;  /**< Consumer index; incremented when completion is processed */
    uint32_t *recv_ring_tail;  /**< Producer index; incremented when slot is allocated for submission */
    uint32_t *recv_slot_ring;  /**< Reserved: FIFO of slot indices for out-of-order completion */
    uint32_t *slot_bitmap;     /**< Reserved: per-slot in-use bitmap */
};

/** Device-side: CQ polling indices (part of channel descriptor). */
struct nvmf_gpu_channel_poll_desc {
    uint64_t *cq_idx;   /**< CQ consumer index for poll/verify kernel */
    uint32_t cq_depth;  /**< Queue depth; number of entries in buf_arrs */
};

/**
 * @brief Connect parameters passed from host to GPU.
 *
 * Host fills these; GPU reads and builds the Connect capsule.
 * Matches fields needed for struct nvmf_connect_data.
 */
#define NVMF_GPU_CONNECT_NQN_LEN 256
struct nvmf_gpu_connect_params {
    uint8_t  hostid[16];
    uint16_t cntlid;
    uint16_t qid;
    uint16_t sqsize;
    uint32_t kato;
    char     subnqn[NVMF_GPU_CONNECT_NQN_LEN];
    char     hostnqn[NVMF_GPU_CONNECT_NQN_LEN];
};

/**
 * @brief External GPU buffer descriptor.
 *
 * Describes a user-registered GPU memory region (addr/len/rkey) that can be
 * used directly for NVMe-oF I/O instead of the internal data_buddy.
 */
struct nvmf_gpu_ext_buf_desc {
    uint8_t *base;   /**< Base address of the registered GPU buffer. */
    uint64_t len;    /**< Length in bytes of the buffer. */
    uint32_t rkey;   /**< Remote key for RDMA access to this buffer. */
    uint32_t flags;  /**< Internal flags (e.g. in-use). */
};

/**
 * @brief GPU Channel Descriptor.
 *
 * Device-side view of a GPU channel. Populated by nvmf_gpu_get_context() from
 * the host nvmf_gpu_channel. Passed to GPU kernels for I/O submission.
 * Contains DOCA buf_arr handles, data buddy allocator, optional external buffers, and
 * request/slot/poll state.
 */
struct nvmf_gpu_channel_desc {
    /* DOCA Native: RDMA and buffer handles */
    struct doca_gpu_dev_rdma *gpu_rdma;

    struct doca_gpu_buf_arr *cmd_buf_arr;
    struct doca_gpu_buf_arr *recv_buf_arr;
    struct doca_gpu_buf_arr *sgl_buf_arr;
    struct nvmf_gpu_buddy_desc data_buddy;

    /**
     * Optional table of external, pre-registered GPU buffers.
     *
     * Each entry describes a GPU memory region that has already been
     * registered for RDMA by user code (e.g. via DOCA or Verbs). GPU
     * kernels can register these buffers with libnvmf at runtime and
     * obtain a small integer handle which is later used for I/O without
     * scanning the table.
     */
    struct nvmf_gpu_ext_buf_desc *ext_bufs; /**< Device pointer to ext buffer table (size = ext_buf_cap). */
    uint32_t ext_buf_cap;                   /**< Number of entries in ext_bufs table. */

    uint32_t qsize;        /**< Queue depth; num elements in buf_arrs */
    uint32_t ns_map_count; /**< Number of entries in ns_map_nsid/ns_map_lba_size arrays */
    uint32_t *ns_map_nsid; /**< Device array of discovered NSIDs; unknown NSID must be rejected. */
    uint32_t *ns_map_lba_size; /**< Device array of per-NS LBA sizes in bytes */

    struct nvmf_gpu_channel_req_desc req_state;   /**< Request binding: slot -> (cid, cb, opaque) */
    struct nvmf_gpu_channel_slot_desc slot_ring;  /**< Slot ring: head/tail for allocate and consume */
    struct nvmf_gpu_channel_poll_desc poll_state; /**< CQ polling indices */

    /** Connect: params from host; dedicated capsule buffer for GPU to build and send */
    struct nvmf_gpu_connect_params connect_params;
    struct doca_gpu_buf_arr *connect_capsule_buf_arr; /**< NVMF_CONNECT_CAPSULE_SIZE bytes */

    /**
     * Optional fine-grained poll timing (device pointers). When non-NULL, nvmf_gpu_poll_and_dispatch
     * accumulates GPU cycles: doca = get_recv + recv_wait_all; loop = for-loop; commit = recv_commit_strong.
     * Sub-breakdown (when non-NULL): doca → get_recv / wait_all; loop → buf / dispatch / recv_strong (per completion).
     */
    unsigned long long *timing_poll_doca_sum;
    unsigned int *timing_poll_doca_count;
    unsigned long long *timing_poll_loop_sum;
    unsigned int *timing_poll_loop_count;
    unsigned long long *timing_poll_commit_sum;
    unsigned int *timing_poll_commit_count;
    /* Sub-breakdown: doca = get_recv + wait_all */
    unsigned long long *timing_poll_doca_get_recv_sum;
    unsigned int *timing_poll_doca_get_recv_count;
    unsigned long long *timing_poll_doca_wait_all_sum;
    unsigned int *timing_poll_doca_wait_all_count;
    /* Sub-breakdown: loop per completion = buf + lookup + callback + recv_strong */
    unsigned long long *timing_poll_loop_buf_sum;
    unsigned int *timing_poll_loop_buf_count;
    unsigned long long *timing_poll_loop_dispatch_sum;
    unsigned int *timing_poll_loop_dispatch_count;
    unsigned long long *timing_poll_loop_lookup_sum;
    unsigned int *timing_poll_loop_lookup_count;
    unsigned long long *timing_poll_loop_callback_sum;
    unsigned int *timing_poll_loop_callback_count;
    unsigned long long *timing_poll_loop_recv_strong_sum;
    unsigned int *timing_poll_loop_recv_strong_count;
};

/**
 * @brief Get the GPU channel descriptor for a channel.
 *
 * Populates the device-side descriptor (gpu_rdma, buf_arrs, data_buddy,
 * req/slot/poll state) from the host channel. The channel must be created
 * with nvmf_channel_create_gpu(). Copy the returned descriptor to GPU
 * memory for use in kernels.
 *
 * @param ch Channel handle.
 * @param desc_out Pointer to the structure to be filled.
 * @return 0 on success, negative errno on failure.
 */
int nvmf_gpu_get_channel_desc(nvmf_channel_t ch, struct nvmf_gpu_channel_desc *desc_out);

#ifdef __CUDACC__
/** GPU Connect kernel: builds capsule from params, uses slot 0, same flow as IO. */
extern __global__ void nvmf_gpu_nvmf_io_qp_connect_kernel(struct nvmf_gpu_channel_desc *ctx,
                                                     volatile uint32_t *flag);
#endif

#ifdef __cplusplus
}
#endif

/* ====================================================================
 * GPU Device API
 * Functions called from the GPU (CUDA Kernel) to submit I/O.
 * ==================================================================== */

/**
 * @brief NVMe Command Capsule for GPU.
 *
 * Represents the NVMe command structure sent over the wire.
 */
struct nvmf_gpu_command_capsule {
    uint8_t data[64];
};

/** Flag for nvmf_gpu_ext_buf_desc::flags indicating entry is in use. */
#define NVMF_GPU_EXT_BUF_IN_USE 0x1U

/** Invalid external buffer handle for APIs that take an optional handle. */
#define NVMF_GPU_EXT_BUF_INVALID_HANDLE (-1)

/** Default capacity for per-channel external GPU buffer table. */
#define NVMF_GPU_EXT_BUF_DEFAULT_CAP 128U
#define NVMF_GPU_MAX_CID_ENTRIES 65536U
#define NVMF_GPU_MAX_CID_ENTRIE NVMF_GPU_MAX_CID_ENTRIES

/**
 * @brief Per-I/O options for GPU NVM read/write.
 *
 * This lets callers choose between the internal buddy-backed data buffer
 * and one or more external, user-registered GPU buffers without adding
 * separate public APIs.
 *
 * Semantics:
 * - When opts is NULL, or opts->ext_handles is NULL, or opts->num_ext_handles <= 0:
 *   all buffers are expected to come from ctx->data_buddy and must pass existing
 *   buddy-alignment/range checks.
 * - For single-buffer I/O (nvmf_gpu_read/write and their async variants):
 *   if opts->ext_handles is non-NULL and opts->num_ext_handles >= 1, the I/O
 *   uses ext_handles[0] as the external buffer handle, and (buf,count) must be
 *   fully contained within that external region.
 * - For vector I/O (readv/writev and their async variants):
 *   if opts->ext_handles is non-NULL, then:
 *     * opts->num_ext_handles must equal iovcnt; and
 *     * for each iov, ext_handles[i] must be a valid external handle and the
 *       iov must be fully contained within the corresponding external region.
 *   If any of these conditions are not met, the call fails with an error.
 */
struct nvmf_gpu_io_opts {
    const int *ext_handles; /**< Per-buffer / per-iov external handles; NULL or num_ext_handles <= 0 uses buddy allocator. */
    int num_ext_handles;    /**< Number of handles in ext_handles; single-buffer I/O uses ext_handles[0]. */
    /**
     * Flags controlling submit/commit behavior for async I/O.
     *
     * Default (flags == 0): async APIs commit immediately (backward compatible).
     * When NVMF_GPU_IO_F_DEFER_COMMIT is set: async APIs only enqueue SEND/WQE and
     * leave COMMIT to the caller (must be a single thread per DOCA constraints).
     */
    uint32_t flags;
    /** Optional submit breakdown timing (when non-NULL, cycles accumulated per phase). */
    unsigned long long *timing_slot_sum;     /**< Cycles: slot alloc (atomic tail/head). */
    unsigned long long *timing_validate_sum;  /**< Cycles: iov/ext/buddy validation + slba. */
    unsigned long long *timing_get_buf_sum; /**< Cycles: get_buf(cmd/recv) + get_recv. */
    unsigned long long *timing_build_sum;    /**< Cycles: get data addr + build cmd/sgl. */
    unsigned long long *timing_send_sum;     /**< Cycles: send_strong. */
    unsigned int *timing_count;              /**< Number of timed submits (one per phase). */
};

/** Async I/O option flag: do not auto-commit inside async submit APIs. */
#define NVMF_GPU_IO_F_DEFER_COMMIT 0x1U

/**
 * @brief Submit a synchronous NVM Read from GPU.
 *
 * Submits the request and polls until completion.
 *
 * If opts is NULL or does not describe an external handle, the I/O uses the
 * internal buddy-backed data buffer. If opts->ext_handles is non-NULL and
 * opts->num_ext_handles >= 1, the I/O uses ext_handles[0] as the external
 * buffer handle and requires that (buf,count) lies entirely within that region.
 *
 * @param ctx GPU context.
 * @param nsid Namespace ID.
 * @param buf Destination buffer.
 * @param count Length in bytes.
 * @param offset Byte offset from the start of the namespace.
 * @param opts Optional per-I/O options (may be NULL).
 * @return 0 on success, non-zero on failure.
 */
extern __device__ int nvmf_gpu_read(
    struct nvmf_gpu_channel_desc *ctx,
    unsigned int nsid,
    void *buf,
    unsigned long count,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts);

/**
 * @brief Submit a synchronous NVM Write from GPU.
 *
 * Submits the request and polls until completion.
 *
 * If opts is NULL or does not describe an external handle, the I/O uses the
 * internal buddy-backed data buffer. If opts->ext_handles is non-NULL and
 * opts->num_ext_handles >= 1, the I/O uses ext_handles[0] as the external
 * buffer handle and requires that (buf,count) lies entirely within that region.
 *
 * @param ctx GPU context.
 * @param nsid Namespace ID.
 * @param buf Source buffer.
 * @param count Length in bytes.
 * @param offset Byte offset from the start of the namespace.
 * @param opts Optional per-I/O options (may be NULL).
 * @return 0 on success, non-zero on failure.
 */
extern __device__ int nvmf_gpu_write(
    struct nvmf_gpu_channel_desc *ctx,
    unsigned int nsid,
    void *buf,
    unsigned long count,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts);

/**
 * @brief Submit an asynchronous single-buffer NVM Read from GPU.
 *
 * Populates the command capsule and submits it to the submission queue.
 *
 * If opts is NULL or does not describe an external handle, the I/O uses the
 * internal buddy-backed data buffer. If opts->ext_handles is non-NULL and
 * opts->num_ext_handles >= 1, the I/O uses ext_handles[0] as the external
 * buffer handle and requires that (buf,count) lies entirely within that region.
 *
 * @param ctx   GPU context.
 * @param nsid  Namespace ID.
 * @param buf   Data buffer (read destination).
 * @param count Length in bytes to transfer.
 * @param offset Byte offset from the start of the namespace.
 * @param opts  Optional per-I/O options (may be NULL).
 * @param cb    Completion callback invoked on the GPU when the I/O finishes.
 * @param opaque Opaque user pointer passed to the callback.
 * @return Request handle on success; NULL on failure.
 */
extern __device__ struct nvmf_gpu_req *nvmf_gpu_read_async(
    struct nvmf_gpu_channel_desc *ctx,
    uint32_t nsid,
    void *buf,
    unsigned long count,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts,
    void (*cb)(unsigned short status, void *opaque),
    void *opaque);

/**
 * @brief Submit an asynchronous single-buffer NVM Write from GPU.
 *
 * Populates the command capsule and submits it to the submission queue.
 *
 * If opts is NULL or does not describe an external handle, the I/O uses the
 * internal buddy-backed data buffer. If opts->ext_handles is non-NULL and
 * opts->num_ext_handles >= 1, the I/O uses ext_handles[0] as the external
 * buffer handle and requires that (buf,count) lies entirely within that region.
 *
 * @param ctx   GPU context.
 * @param nsid  Namespace ID.
 * @param buf   Data buffer (write source).
 * @param count Length in bytes to transfer.
 * @param offset Byte offset from the start of the namespace.
 * @param opts  Optional per-I/O options (may be NULL).
 * @param cb    Completion callback invoked on the GPU when the I/O finishes.
 * @param opaque Opaque user pointer passed to the callback.
 * @return Request handle on success; NULL on failure.
 */
extern __device__ struct nvmf_gpu_req *nvmf_gpu_write_async(
    struct nvmf_gpu_channel_desc *ctx,
    uint32_t nsid,
    void *buf,
    unsigned long count,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts,
    void (*cb)(unsigned short status, void *opaque),
    void *opaque);

/**
 * @brief Submit a synchronous NVM Read with Scatter-Gather List from GPU.
 *
 * Semantics are the same as nvmf_gpu_readv_async().
 *
 * @param ctx GPU context.
 * @param nsid Namespace ID.
 * @param iovs Array of I/O vectors (scatter-gather list).
 * @param iovcnt Number of entries in iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param opts Optional per-I/O options (may be NULL).
 * @return 0 on success, non-zero on failure.
 */
 extern __device__ int nvmf_gpu_readv(
    struct nvmf_gpu_channel_desc *ctx,
    uint32_t nsid,
    struct iovec *iovs,
    int iovcnt,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts);

 /**
 * @brief Submit a synchronous NVM Write with Scatter-Gather List from GPU.
 *
 * Semantics are the same as nvmf_gpu_writev_async().
 *
 * @param ctx GPU context.
 * @param nsid Namespace ID.
 * @param iovs Array of I/O vectors (scatter-gather list).
 * @param iovcnt Number of entries in iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param opts Optional per-I/O options (may be NULL).
 * @return 0 on success, non-zero on failure.
 */
 extern __device__ int nvmf_gpu_writev(
    struct nvmf_gpu_channel_desc *ctx,
    uint32_t nsid,
    struct iovec *iovs,
    int iovcnt,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts);

/**
 * @brief Submit an asynchronous NVM Read with Scatter-Gather List from GPU.
 *
 * If opts is NULL or opts->ext_handles is NULL / num_ext_handles <= 0:
 *   all iovs must come from ctx->data_buddy and pass buddy-alignment/range checks.
 * If opts->ext_handles is non-NULL:
 *   - opts->num_ext_handles must equal iovcnt; and
 *   - each ext_handles[i] must describe an external region that fully covers iovs[i].
 *
 * @param ctx GPU context.
 * @param nsid Namespace ID.
 * @param iovs Array of I/O vectors (scatter-gather list).
 * @param iovcnt Number of entries in iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param opts Optional per-I/O options (may be NULL).
 * @return Request handle on success; NULL on failure.
 */
extern __device__ struct nvmf_gpu_req *nvmf_gpu_readv_async(
    struct nvmf_gpu_channel_desc *ctx,
    uint32_t nsid,
    struct iovec *iovs,
    int iovcnt,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts,
    void (*cb)(unsigned short status, void *opaque),
    void *opaque);



/**
 * @brief Submit an asynchronous NVM Write with Scatter-Gather List from GPU.
 *
 * Semantics are the same as nvmf_gpu_readv_async(), but for WRITE.
 *
 * @param ctx GPU context.
 * @param nsid Namespace ID.
 * @param iovs Array of I/O vectors (scatter-gather list).
 * @param iovcnt Number of entries in iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param opts Optional per-I/O options (may be NULL).
 * @return Request handle on success; NULL on failure.
 */
extern __device__ struct nvmf_gpu_req *nvmf_gpu_writev_async(
    struct nvmf_gpu_channel_desc *ctx,
    uint32_t nsid,
    struct iovec *iovs,
    int iovcnt,
    unsigned long offset,
    const struct nvmf_gpu_io_opts *opts,
    void (*cb)(unsigned short status, void *opaque),
    void *opaque);

/**
 * @brief Allocate GPU channel memory backing for NVMe-oF I/O.
 *
 * This is the unified allocation entry point for GPU kernels. It allocates
 * @p size bytes of data buffer from the channel's internal buddy allocator and
 * describes the allocation as one or more iovecs in @p iovs.
 *
 * @param ctx   GPU channel descriptor.
 * @param size  Total size in bytes to allocate.
 * @param iovs  Output array for allocated iov entries.
 * @param max_iov Maximum number of entries in @p iovs.
 * @return Number of iovs on success (>0); negative errno on error.
 */
extern __device__ int nvmf_gpu_channel_mem_alloc(struct nvmf_gpu_channel_desc *ctx,
                                                 uint32_t size,
                                                 struct iovec *iovs,
                                                 uint32_t max_iov);

/**
 * @brief Free GPU channel memory previously allocated for NVMe-oF I/O.
 *
 * Releases a list of iovecs back to the channel's internal buddy allocator. The
 * iovecs must come from a prior successful call to nvmf_gpu_channel_mem_alloc.
 *
 * @param ctx    GPU channel descriptor.
 * @param iovs   Array of iov entries to free.
 * @param iovcnt Number of entries in @p iovs.
 */
extern __device__ void nvmf_gpu_channel_mem_free(struct nvmf_gpu_channel_desc *ctx,
                                                 struct iovec *iovs,
                                                 uint32_t iovcnt);


/**
 * @brief Register an external, pre-RDMA-registered GPU buffer on the device.
 *
 * This API is intended to be called from GPU kernels. It records the tuple
 * (base, len, rkey) into the channel's ext_bufs table and returns a small
 * integer handle that can be used in subsequent *_ext I/O calls.
 *
 * @param ctx GPU context.
 * @param base Base address of the GPU buffer.
 * @param len Length in bytes of the buffer.
 * @param rkey RDMA rkey that grants remote access to [base, base+len).
 * @param handle_out Output: handle index into ctx->ext_bufs on success.
 * @return 0 on success, negative errno on failure.
 */
extern __device__ int nvmf_gpu_register_ext_buf(
    struct nvmf_gpu_channel_desc *ctx,
    void *base,
    uint64_t len,
    uint32_t rkey,
    uint32_t *handle_out);

/**
 * @brief Unregister a previously registered external GPU buffer.
 *
 * Clears the entry from the channel's ext_bufs table. No RDMA or DOCA
 * deregistration is performed; the caller is responsible for the lifetime
 * of the underlying MR.
 *
 * @param ctx GPU context.
 * @param handle External buffer handle previously returned by register.
 * @return 0 on success, negative errno on failure.
 */
extern __device__ int nvmf_gpu_unregister_ext_buf(
    struct nvmf_gpu_channel_desc *ctx,
    uint32_t handle);

/** Status passed to async callback when completion cid does not match request (consistency anomaly). */
#define NVMF_GPU_STATUS_CID_MISMATCH 0xFFFE  /**< completion cid does not match request (consistency check) */
#define NVMF_GPU_STATUS_STALE_CQE    0xFFFD

/**
 * @brief Poll for completion and dispatch the async callback on the GPU.
 *
 * Resolves each completion via comp->command_id (cid = slot). Validates cid matches request.
 * On cid mismatch, invokes callback with NVMF_GPU_STATUS_CID_MISMATCH
 * and returns -EPROTO.
 *
 * @param ctx GPU context.
 * @param cons_index Pointer to the consumer index (updated on success).
 * @return 0 on success, -EBUSY if no completion, -EPROTO on cid mismatch, negative errno otherwise.
 */
extern __device__ int nvmf_gpu_poll_and_dispatch(
    struct nvmf_gpu_channel_desc *ctx,
    uint64_t *cons_index);
extern __device__ int nvmf_gpu_force_complete_if_unbound(
    struct nvmf_gpu_channel_desc *ctx,
    uint16_t cid,
    uint16_t status);

/**
 * @brief Parallel poll state (e.g. in __shared__ memory).
 * Used with nvmf_gpu_poll_begin / nvmf_gpu_poll_dispatch_one / nvmf_gpu_poll_commit.
 */
struct nvmf_gpu_poll_parallel_state {
    uint32_t num_ops;
    uint32_t h0;
    uint32_t reposted;
    struct doca_gpu_dev_rdma_r *rdma_r;
    int first_err;
    int *proto_mismatch;  /**< Optional: if non-NULL, set to 1 on cid mismatch (e.g. &shared_proto) */
};

/**
 * @brief Poll for completions (thread 0 only). Fills parallel state for dispatch.
 * Call __syncthreads() after, then have all threads call nvmf_gpu_poll_dispatch_one for their indices.
 *
 * @param ctx GPU context.
 * @param state Parallel state (e.g. __shared__); written by this call.
 * @return 0 if num_ops > 0, -EBUSY if no completion, negative errno otherwise.
 */
extern __device__ int nvmf_gpu_poll_begin(
    struct nvmf_gpu_channel_desc *ctx,
    struct nvmf_gpu_poll_parallel_state *state);

/**
 * @brief Process one completion (any thread). Call for i = thread_idx, thread_idx + block_dim, ...
 * Must be preceded by nvmf_gpu_poll_begin and __syncthreads(); followed by __syncthreads() and nvmf_gpu_poll_commit (thread 0).
 *
 * @param ctx GPU context.
 * @param state Same state filled by nvmf_gpu_poll_begin.
 * @param i Completion index in [0, state->num_ops).
 */
extern __device__ void nvmf_gpu_poll_dispatch_one(
    struct nvmf_gpu_channel_desc *ctx,
    struct nvmf_gpu_poll_parallel_state *state,
    uint32_t i);

/**
 * @brief Commit recv batch (thread 0 only). DOCA requires a single thread for recv_commit_strong.
 * Call after all threads have finished nvmf_gpu_poll_dispatch_one and __syncthreads().
 *
 * @param ctx GPU context.
 * @param state Same state from nvmf_gpu_poll_begin.
 * @return 0 on success, -EPROTO if proto_mismatch was set, negative errno otherwise.
 */
extern __device__ int nvmf_gpu_poll_commit(
    struct nvmf_gpu_channel_desc *ctx,
    struct nvmf_gpu_poll_parallel_state *state);

/**
 * @brief Commit pending async sends on a GPU channel.
 *
 * This must be called by a single GPU thread per channel (e.g. thread 0 in the block),
 * matching DOCA GPUNetIO constraints for commit_* APIs.
 *
 * Intended usage for Phase 1+:
 * - Many threads call *_async() with opts->flags |= NVMF_GPU_IO_F_DEFER_COMMIT.
 * - One thread calls nvmf_gpu_channel_io_commit() once after the submits.
 *
 * @param ctx GPU context.
 * @return 0 on success, negative errno on failure.
 */
extern __device__ int nvmf_gpu_channel_io_commit(struct nvmf_gpu_channel_desc *ctx);

#endif /* _LIBNVMF_GPU_CUH_ */
