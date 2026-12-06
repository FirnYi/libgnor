#ifndef LIBGNOR_GPU_CHANNEL_HOST_H
#define LIBGNOR_GPU_CHANNEL_HOST_H

#include "internal/util/types.h"
#include <stddef.h>

struct gnor_channel;
struct gnor_queue;

/*
 * GPU Channel Private Data (DOCA Native).
 */
struct doca_gpu;
struct gnor_gpu_req;

struct doca_mmap;
struct doca_buf_arr;

/**
 * Host-side buddy allocator state for GPU I/O buffers.
 * Aggregates allocation handles and Verbs registration for unified lifecycle management.
 * GPU view is assembled in gnor_gpu_get_channel_desc() as gnor_gpu_buddy_desc.
 */
struct gnor_gpu_buddy_host {
    void *mem;           /**< GPU memory from doca_gpu_mem_alloc */
    void *bitmap_l0;     /**< GPU bitmap for L0 (1 block) allocator units */
    void *bitmap_l1;     /**< GPU bitmap for L1 (GNOR_GPU_BUDDY_L1_BLOCKS blocks) allocator units */
    void *bitmap_l2;     /**< GPU bitmap for L2 (GNOR_GPU_BUDDY_L2_BLOCKS blocks) allocator units */
    void *alloc_order;   /**< GPU per-block allocation order metadata */
    void *alloc_span_blocks; /**< GPU per-block allocation span metadata */
    uint32_t block_size;
    uint32_t l0_units;
    uint32_t l1_units;
    uint32_t l2_units;
    void *mr;            /**< ibv_mr * for Verbs registration (rkey for SPDK target) */
    uint32_t lkey;
    uint32_t rkey;
};

/**
 * Host-side handle for an external, DOCA-allocated and Verbs-registered GPU buffer.
 * Used to simulate application-managed GPU memory that is later registered on
 * the device via gnor_gpu_register_ext_buf().
 */
struct gnor_gpu_ext_buf_host {
    void *doca_gpu;   /**< DOCA GPU handle used for allocation (struct doca_gpu *). */
    void *mem;        /**< GPU memory from doca_gpu_mem_alloc. */
    void *mr;         /**< ibv_mr * for Verbs registration. */
    size_t size;      /**< Size in bytes of the allocation. */
    uint32_t rkey;    /**< Verbs rkey for RDMA access. */
    bool owns_mem;
};

/** DOCA buf pool: mem + mmap + buf_arr (host) + buf_arr_gpu (device handle). */
struct gnor_gpu_doca_buf_pool {
    struct doca_mmap *mmap;
    struct doca_buf_arr *buf_arr;
    void *buf_arr_gpu;   /**< doca_gpu_buf_arr * for device-side API */
    void *mem;           /**< doca_gpu_mem * from doca_gpu_mem_alloc */
};

/** Host-side: request state (allocation handles for cid metadata). */
struct gnor_gpu_channel_req_host {
    struct gnor_gpu_req *req_by_cid;
    uint32_t *slot_bind_cid;
    uint32_t slot_count;
};

/** Host-side: slot ring (allocation handles for head, tail, etc.). */
struct gnor_gpu_channel_slot_host {
    void *slot_bitmap;         /**< GPU: per-slot in-use bitmap (reserved) */
    uint32_t *recv_slot_ring;  /**< GPU: FIFO of slot indices (reserved) */
    uint32_t *recv_ring_head;  /**< GPU: consumer index */
    uint32_t *recv_ring_tail;  /**< GPU: producer index */
};

/** Host-side: poll state (allocation handle for cq_idx). */
struct gnor_gpu_channel_poll_host {
    void *cq_idx;   /**< GPU: CQ consumer index */
    uint32_t cq_depth;
};

/** Connect params: host fills, GPU reads to build capsule. Must match gnor_gpu.cuh. */
struct gnor_gpu_connect_params_host {
    uint8_t  hostid[16];
    uint16_t cntlid;
    uint16_t qid;
    uint16_t sqsize;
    uint32_t kato;
    char     subnqn[256];
    char     hostnqn[256];
};

/** Host-side GPU channel private data (DOCA Native). */
struct gnor_gpu_channel {
    void *gpu_rdma;  /* DOCA Native: struct doca_gpu_dev_rdma * */

    /* DOCA Native: cmd, recv, sgl pools (data uses buddy allocator) */
    struct gnor_gpu_doca_buf_pool cmd_pool;
    struct gnor_gpu_doca_buf_pool recv_pool;
    struct gnor_gpu_doca_buf_pool sgl_pool;

    /** Connect: dedicated capsule buffer (GNOR_CONNECT_CAPSULE_SIZE bytes); GPU builds capsule here */
    struct gnor_gpu_doca_buf_pool connect_capsule;

    /* DOCA Native: aggregated buddy allocator (mem, bitmap, mr, etc.) */
    struct gnor_gpu_buddy_host data_buddy;

    /* Optional table of external, pre-registered GPU buffers (device memory). */
    void *ext_bufs;      /**< GPU pointer to array of struct gnor_gpu_ext_buf_desc. */
    uint32_t ext_buf_cap;/**< Capacity (number of entries) in ext_bufs array. */
    uint32_t *ns_map_nsid;
    uint32_t *ns_map_lba_size;
    uint32_t ns_map_cap;
    uint32_t ns_map_count;

    struct gnor_gpu_connect_params_host connect_params;

    struct gnor_gpu_channel_req_host req_state;
    struct gnor_gpu_channel_slot_host slot_ring;
    struct gnor_gpu_channel_poll_host poll_state;
};

int gnor_gpu_channel_init(struct gnor_channel *ch);
void gnor_gpu_channel_deinit(struct gnor_channel *ch);
int gnor_doca_connect_io_queue(struct gnor_queue *queue, struct gnor_channel *ch);

#endif /* LIBGNOR_GPU_CHANNEL_HOST_H */
