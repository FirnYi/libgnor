#ifndef LIBGNOR_CORE_LIMITS_H
#define LIBGNOR_CORE_LIMITS_H

#include <stdbool.h>

#define GNOR_MIN_QUEUE_SIZE 16
#define GNOR_GPU_MAX_SGL_DESCS 16
#define GNOR_MAX_QUEUE_SIZE 1024
#define GNOR_DEF_QUEUE_SIZE 128
#define GNOR_DEF_MAX_CHANNELS 128
#define NVME_DEF_KATO 5000
#define NVME_KATO_GRACE 1000
#define GNOR_MAX_IOV 128
#define GNOR_DEF_MDTS 8
#define GNOR_DEF_PAGE_SHIFT 12
#define GNOR_SECTOR_SIZE 512
#define GNOR_SECTOR_SHIFT 9
#define GNOR_GPU_DATA_BUDDY_BLOCK_SIZE_DEFAULT (1U << GNOR_DEF_PAGE_SHIFT)
#define GNOR_GPU_DATA_BUDDY_MIN_BLOCK_SIZE (1U << GNOR_DEF_PAGE_SHIFT)
/*
 * GPU Data Slab Blocks Default:
 * - 0: Enable runtime sizing per GPU channel. The library estimates total
 *      bytes as (1U << mdts) * 512B * queue_size, applies
 *      GNOR_RDMA_BUDDY_PREALLOC_DIV if >1, then divides by block_size,
 *      rounds up, enforces minimum 2 blocks, and rounds up to the nearest
 *      power of two.
 * - 1: Invalid value. The library rejects 1 to avoid a degenerate slab.
 * - N (>1): Use a fixed number of blocks per GPU channel. No runtime
 *      estimation or rounding is applied; the exact value is used.
 *
 * Users can override per-controller via gnor_options_set_gpu_data_buddy_blocks()
 * with the same semantics.
 */
#define GNOR_GPU_DATA_SLAB_BLOCKS_DEFAULT 0
/* Default I/O queue poll timeout in milliseconds. 0 means tight polling. */
#define GNOR_DEF_QUEUE_POLL_TIMEOUT_MS 0
/* Default RDMA CQ processing mode. true enables busy-poll for lower latency. */
#define GNOR_DEF_RDMA_BUSY_POLL true

#endif /* LIBGNOR_CORE_LIMITS_H */
