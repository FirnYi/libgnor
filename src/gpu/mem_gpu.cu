#include <errno.h>
#include <stddef.h>
#include <assert.h>
#include <cuda_runtime.h>

#include "libgnor/gnor_gpu.cuh"
#include "internal/gpu_internal.cuh"

/* Validate that [addr, addr+len) is within the buddy allocator range. */
__device__ int gnor_gpu_check_buddy(struct gnor_gpu_buddy_desc *buddy,
                                    const void *addr,
                                    uint64_t len)
{
    if (!buddy || !buddy->base_addr || buddy->block_size == 0 || buddy->l0_units == 0) {
        return -EINVAL;
    }
    if (!addr || len == 0) {
        return -EINVAL;
    }
    uint64_t total = (uint64_t)buddy->block_size * (uint64_t)buddy->l0_units;
    uint64_t base = (uint64_t)(uintptr_t)buddy->base_addr;
    uint64_t start = (uint64_t)(uintptr_t)addr;
    if (start < base || (start + len) > (base + total)) {
        return -EINVAL;
    }
    if (((start - base) % buddy->block_size) != 0) {
        return -EINVAL;
    }
    if ((len % buddy->block_size) != 0) {
        return -EINVAL;
    }
    return 0;
}

enum {
    GNOR_GPU_BUDDY_ORDER_INVALID = 0U,
    GNOR_GPU_BUDDY_ORDER_L0 = 1U,
    GNOR_GPU_BUDDY_ORDER_L1 = 2U,
    GNOR_GPU_BUDDY_ORDER_L2 = 3U,
};

#define GNOR_GPU_BUDDY_L1_BLOCKS 16U
#define GNOR_GPU_BUDDY_L2_BLOCKS 256U

__device__ __forceinline__ uint32_t gnor_gpu_bitmap_valid_mask(unsigned int word, unsigned int units)
{
    unsigned int start = word * 32U;
    if (start >= units) {
        return 0U;
    }
    unsigned int remaining = units - start;
    if (remaining >= 32U) {
        return 0xFFFFFFFFU;
    }
    return (1U << remaining) - 1U;
}

__device__ __forceinline__ void gnor_gpu_bitmap_clear_one(uint32_t *bitmap, uint32_t index)
{
    uint32_t word = index / 32U;
    uint32_t bit = index % 32U;
    atomicAnd(&bitmap[word], ~(1U << bit));
}

__device__ __forceinline__ void gnor_gpu_bitmap_set_one(uint32_t *bitmap, uint32_t index)
{
    uint32_t word = index / 32U;
    uint32_t bit = index % 32U;
    atomicOr(&bitmap[word], (1U << bit));
}

__device__ void gnor_gpu_bitmap_set_range(uint32_t *bitmap, uint32_t start, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++) {
        gnor_gpu_bitmap_set_one(bitmap, start + i);
    }
}

__device__ void gnor_gpu_bitmap_clear_range(uint32_t *bitmap, uint32_t start, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++) {
        gnor_gpu_bitmap_clear_one(bitmap, start + i);
    }
}

__device__ int gnor_gpu_bitmap_alloc_range(uint32_t *bitmap,
                                           uint32_t units,
                                           uint32_t units_needed,
                                           uint32_t *start_out)
{
    if (!bitmap || !start_out || units == 0 || units_needed == 0 || units_needed > 32U || units_needed > units) {
        return -EINVAL;
    }

    uint32_t words = (units + 31U) / 32U;
    for (uint32_t word = 0; word < words; word++) {
        uint32_t valid_mask = gnor_gpu_bitmap_valid_mask(word, units);
        if (valid_mask == 0U) {
            continue;
        }

        while (true) {
            uint32_t current = atomicOr(&bitmap[word], 0U);
            uint32_t free_mask = (~current) & valid_mask;
            if (free_mask == 0U) {
                break;
            }

            bool found = false;
            uint32_t start_bit = 0U;
            uint32_t max_start = 32U - units_needed + 1U;
            for (uint32_t bit = 0; bit < max_start; bit++) {
                uint32_t run_mask = (units_needed == 32U) ? 0xFFFFFFFFU :
                                    (((1U << units_needed) - 1U) << bit);
                if ((run_mask & valid_mask) != run_mask) {
                    continue;
                }
                if ((free_mask & run_mask) == run_mask) {
                    found = true;
                    start_bit = bit;
                    break;
                }
            }

            if (!found) {
                break;
            }

            uint32_t run_mask = (units_needed == 32U) ? 0xFFFFFFFFU :
                                (((1U << units_needed) - 1U) << start_bit);
            uint32_t desired = current | run_mask;
            uint32_t old = atomicCAS(&bitmap[word], current, desired);
            if (old == current) {
                uint32_t start = word * 32U + start_bit;
                if (start + units_needed > units) {
                    atomicAnd(&bitmap[word], ~run_mask);
                    return -EINVAL;
                }
                *start_out = start;
                return 0;
            }
        }
    }

    return -ENOMEM;
}

__device__ __forceinline__ void gnor_gpu_record_alloc_meta(struct gnor_gpu_buddy_desc *buddy,
                                                            uint32_t first_block,
                                                            uint8_t order,
                                                            uint32_t span_blocks)
{
    if (!buddy->alloc_order || !buddy->alloc_span_blocks || first_block >= buddy->l0_units) {
        return;
    }
    buddy->alloc_order[first_block] = order;
    buddy->alloc_span_blocks[first_block] = span_blocks;
}

__device__ __forceinline__ void gnor_gpu_clear_alloc_meta(struct gnor_gpu_buddy_desc *buddy,
                                                           uint32_t first_block)
{
    if (!buddy->alloc_order || !buddy->alloc_span_blocks || first_block >= buddy->l0_units) {
        return;
    }
    buddy->alloc_order[first_block] = GNOR_GPU_BUDDY_ORDER_INVALID;
    buddy->alloc_span_blocks[first_block] = 0U;
}

__device__ int gnor_gpu_split_l2_to_l1(struct gnor_gpu_buddy_desc *buddy)
{
    if (!buddy || !buddy->bitmap_l2 || !buddy->bitmap_l1 || buddy->l2_units == 0 || buddy->l1_units == 0) {
        return -ENOMEM;
    }
    uint32_t l2_unit = 0;
    int rc = gnor_gpu_bitmap_alloc_range(buddy->bitmap_l2, buddy->l2_units, 1U, &l2_unit);
    if (rc != 0) {
        return rc;
    }
    uint32_t l1_start = l2_unit * GNOR_GPU_BUDDY_L1_BLOCKS;
    if (l1_start >= buddy->l1_units) {
        return -EINVAL;
    }
    uint32_t l1_count = GNOR_GPU_BUDDY_L1_BLOCKS;
    if (l1_start + l1_count > buddy->l1_units) {
        l1_count = buddy->l1_units - l1_start;
    }
    gnor_gpu_bitmap_clear_range(buddy->bitmap_l1, l1_start, l1_count);
    return 0;
}

__device__ int gnor_gpu_split_l1_to_l0(struct gnor_gpu_buddy_desc *buddy)
{
    if (!buddy || !buddy->bitmap_l0 || !buddy->bitmap_l1 || buddy->l0_units == 0 || buddy->l1_units == 0) {
        return -ENOMEM;
    }
    uint32_t l1_unit = 0;
    int rc = gnor_gpu_bitmap_alloc_range(buddy->bitmap_l1, buddy->l1_units, 1U, &l1_unit);
    if (rc != 0) {
        return rc;
    }
    uint32_t block_start = l1_unit * GNOR_GPU_BUDDY_L1_BLOCKS;
    if (block_start >= buddy->l0_units) {
        return -EINVAL;
    }
    uint32_t block_count = GNOR_GPU_BUDDY_L1_BLOCKS;
    if (block_start + block_count > buddy->l0_units) {
        block_count = buddy->l0_units - block_start;
    }
    gnor_gpu_bitmap_clear_range(buddy->bitmap_l0, block_start, block_count);
    return 0;
}

__device__ int gnor_gpu_bitmap_claim_free_range(uint32_t *bitmap, uint32_t units, uint32_t start, uint32_t count)
{
    if (!bitmap || count == 0 || start >= units || start + count > units) {
        return -EINVAL;
    }

    uint32_t changed_words[8];
    uint32_t changed_masks[8];
    uint32_t changed_count = 0;

    for (uint32_t i = 0; i < count; i++) {
        uint32_t index = start + i;
        uint32_t word = index / 32U;
        uint32_t bit = index % 32U;
        uint32_t mask = 1U << bit;
        uint32_t old = atomicOr(&bitmap[word], mask);
        if ((old & mask) != 0U) {
            for (uint32_t c = 0; c < changed_count; c++) {
                atomicAnd(&bitmap[changed_words[c]], ~changed_masks[c]);
            }
            return -EAGAIN;
        }

        bool merged = false;
        for (uint32_t c = 0; c < changed_count; c++) {
            if (changed_words[c] == word) {
                changed_masks[c] |= mask;
                merged = true;
                break;
            }
        }
        if (!merged) {
            if (changed_count >= 8U) {
                for (uint32_t c = 0; c < changed_count; c++) {
                    atomicAnd(&bitmap[changed_words[c]], ~changed_masks[c]);
                }
                return -E2BIG;
            }
            changed_words[changed_count] = word;
            changed_masks[changed_count] = mask;
            changed_count++;
        }
    }

    return 0;
}

__device__ void gnor_gpu_try_merge_l1_to_l2(struct gnor_gpu_buddy_desc *buddy, uint32_t l1_unit)
{
    if (!buddy || !buddy->bitmap_l1 || !buddy->bitmap_l2 || buddy->l1_units < GNOR_GPU_BUDDY_L1_BLOCKS || buddy->l2_units == 0) {
        return;
    }

    uint32_t group_start = (l1_unit / GNOR_GPU_BUDDY_L1_BLOCKS) * GNOR_GPU_BUDDY_L1_BLOCKS;
    if (group_start + GNOR_GPU_BUDDY_L1_BLOCKS > buddy->l1_units) {
        return;
    }

    int rc = gnor_gpu_bitmap_claim_free_range(buddy->bitmap_l1,
                                              buddy->l1_units,
                                              group_start,
                                              GNOR_GPU_BUDDY_L1_BLOCKS);
    if (rc != 0) {
        return;
    }

    uint32_t l2_unit = group_start / GNOR_GPU_BUDDY_L1_BLOCKS;
    if (l2_unit >= buddy->l2_units) {
        gnor_gpu_bitmap_clear_range(buddy->bitmap_l1, group_start, GNOR_GPU_BUDDY_L1_BLOCKS);
        return;
    }

    gnor_gpu_bitmap_clear_one(buddy->bitmap_l2, l2_unit);
}

__device__ void gnor_gpu_try_merge_l0_to_l1(struct gnor_gpu_buddy_desc *buddy, uint32_t first_block)
{
    if (!buddy || !buddy->bitmap_l0 || !buddy->bitmap_l1 || buddy->l0_units < GNOR_GPU_BUDDY_L1_BLOCKS || buddy->l1_units == 0) {
        return;
    }

    uint32_t group_start = (first_block / GNOR_GPU_BUDDY_L1_BLOCKS) * GNOR_GPU_BUDDY_L1_BLOCKS;
    if (group_start + GNOR_GPU_BUDDY_L1_BLOCKS > buddy->l0_units) {
        return;
    }

    int rc = gnor_gpu_bitmap_claim_free_range(buddy->bitmap_l0,
                                              buddy->l0_units,
                                              group_start,
                                              GNOR_GPU_BUDDY_L1_BLOCKS);
    if (rc != 0) {
        return;
    }

    uint32_t l1_unit = group_start / GNOR_GPU_BUDDY_L1_BLOCKS;
    if (l1_unit >= buddy->l1_units) {
        gnor_gpu_bitmap_clear_range(buddy->bitmap_l0, group_start, GNOR_GPU_BUDDY_L1_BLOCKS);
        return;
    }

    gnor_gpu_bitmap_clear_one(buddy->bitmap_l1, l1_unit);
    gnor_gpu_try_merge_l1_to_l2(buddy, l1_unit);
}

__device__ int gnor_gpu_alloc_from_l0(struct gnor_gpu_buddy_desc *buddy,
                                      uint32_t blocks_needed,
                                      uint32_t size_bytes,
                                      struct iovec *iov)
{
    if (!buddy || !iov || !buddy->bitmap_l0 || blocks_needed == 0 || blocks_needed > GNOR_GPU_BUDDY_L1_BLOCKS) {
        return -EINVAL;
    }
    uint32_t first_block = 0;
    int rc = gnor_gpu_bitmap_alloc_range(buddy->bitmap_l0, buddy->l0_units, blocks_needed, &first_block);
    while (rc != 0) {
        if (gnor_gpu_split_l1_to_l0(buddy) == 0) {
            rc = gnor_gpu_bitmap_alloc_range(buddy->bitmap_l0, buddy->l0_units, blocks_needed, &first_block);
            continue;
        }
        if (gnor_gpu_split_l2_to_l1(buddy) == 0) {
            rc = gnor_gpu_bitmap_alloc_range(buddy->bitmap_l0, buddy->l0_units, blocks_needed, &first_block);
            continue;
        }
        return -ENOMEM;
    }

    iov->iov_base = buddy->base_addr + ((size_t)first_block * buddy->block_size);
    iov->iov_len = size_bytes;
    gnor_gpu_record_alloc_meta(buddy, first_block, GNOR_GPU_BUDDY_ORDER_L0, blocks_needed);
    return 0;
}

__device__ int gnor_gpu_alloc_from_l1(struct gnor_gpu_buddy_desc *buddy,
                                      uint32_t blocks_needed,
                                      uint32_t size_bytes,
                                      struct iovec *iov)
{
    if (!buddy || !iov || !buddy->bitmap_l1 || blocks_needed <= GNOR_GPU_BUDDY_L1_BLOCKS ||
        blocks_needed > GNOR_GPU_BUDDY_L2_BLOCKS) {
        return -EINVAL;
    }

    uint32_t l1_needed = (blocks_needed + (GNOR_GPU_BUDDY_L1_BLOCKS - 1U)) / GNOR_GPU_BUDDY_L1_BLOCKS;
    if (l1_needed == 0 || l1_needed > GNOR_GPU_BUDDY_L1_BLOCKS) {
        return -EINVAL;
    }

    uint32_t l1_start = 0;
    int rc = gnor_gpu_bitmap_alloc_range(buddy->bitmap_l1, buddy->l1_units, l1_needed, &l1_start);
    while (rc != 0) {
        if (gnor_gpu_split_l2_to_l1(buddy) != 0) {
            return -ENOMEM;
        }
        rc = gnor_gpu_bitmap_alloc_range(buddy->bitmap_l1, buddy->l1_units, l1_needed, &l1_start);
    }

    uint32_t first_block = l1_start * GNOR_GPU_BUDDY_L1_BLOCKS;
    uint32_t span_blocks = l1_needed * GNOR_GPU_BUDDY_L1_BLOCKS;
    if (first_block + span_blocks > buddy->l0_units) {
        span_blocks = buddy->l0_units - first_block;
    }

    iov->iov_base = buddy->base_addr + ((size_t)first_block * buddy->block_size);
    iov->iov_len = size_bytes;
    gnor_gpu_record_alloc_meta(buddy, first_block, GNOR_GPU_BUDDY_ORDER_L1, span_blocks);
    return 0;
}

__device__ int gnor_gpu_alloc_one_segment_iov(struct gnor_gpu_buddy_desc *buddy,
                                         uint32_t blocks_needed,
                                         uint32_t size_bytes,
                                         struct iovec *iov)
{
    if (!buddy || !iov || blocks_needed == 0 || size_bytes == 0) {
        return -EINVAL;
    }
    if (blocks_needed <= GNOR_GPU_BUDDY_L1_BLOCKS) {
        return gnor_gpu_alloc_from_l0(buddy, blocks_needed, size_bytes, iov);
    }
    if (blocks_needed <= GNOR_GPU_BUDDY_L2_BLOCKS) {
        return gnor_gpu_alloc_from_l1(buddy, blocks_needed, size_bytes, iov);
    }
    return -EINVAL;
}

__device__ void gnor_gpu_buddy_free_iov(struct gnor_gpu_buddy_desc *buddy,
                                       struct iovec *iovs,
                                       uint32_t iovcnt)
{
    if (!buddy || !iovs || !buddy->base_addr || buddy->block_size == 0 || buddy->l0_units == 0 ||
        !buddy->alloc_order || !buddy->alloc_span_blocks) {
        return;
    }

    uintptr_t base = (uintptr_t)buddy->base_addr;
    for (uint32_t i = 0; i < iovcnt; i++) {
        if (!iovs[i].iov_base || iovs[i].iov_len == 0) {
            continue;
        }

        uintptr_t start = (uintptr_t)iovs[i].iov_base;
        if (start < base) {
            continue;
        }
        uintptr_t offset = start - base;
        if ((offset % buddy->block_size) != 0) {
            continue;
        }

        uint32_t first_block = (uint32_t)(offset / buddy->block_size);
        if (first_block >= buddy->l0_units) {
            continue;
        }

        uint8_t order = buddy->alloc_order[first_block];
        uint32_t span_blocks = buddy->alloc_span_blocks[first_block];
        if (order == GNOR_GPU_BUDDY_ORDER_INVALID || span_blocks == 0U) {
            assert(0 && "gnor_gpu_buddy_free_iov: missing or invalid allocation metadata");
            continue;
        }
        if (first_block + span_blocks > buddy->l0_units) {
            span_blocks = buddy->l0_units - first_block;
        }

        if (order == GNOR_GPU_BUDDY_ORDER_L1) {
            uint32_t l1_start = first_block / GNOR_GPU_BUDDY_L1_BLOCKS;
            uint32_t l1_count = (span_blocks + (GNOR_GPU_BUDDY_L1_BLOCKS - 1U)) / GNOR_GPU_BUDDY_L1_BLOCKS;
            gnor_gpu_bitmap_clear_range(buddy->bitmap_l1, l1_start, l1_count);
            for (uint32_t l1 = 0; l1 < l1_count; l1++) {
                gnor_gpu_try_merge_l1_to_l2(buddy, l1_start + l1);
            }
        } else if (order == GNOR_GPU_BUDDY_ORDER_L2) {
            uint32_t l2_start = first_block / GNOR_GPU_BUDDY_L2_BLOCKS;
            uint32_t l2_count = (span_blocks + (GNOR_GPU_BUDDY_L2_BLOCKS - 1U)) / GNOR_GPU_BUDDY_L2_BLOCKS;
            gnor_gpu_bitmap_clear_range(buddy->bitmap_l2, l2_start, l2_count);
        } else {
            gnor_gpu_bitmap_clear_range(buddy->bitmap_l0, first_block, span_blocks);
            uint32_t merge_start = first_block / GNOR_GPU_BUDDY_L1_BLOCKS;
            uint32_t merge_end = (first_block + span_blocks - 1U) / GNOR_GPU_BUDDY_L1_BLOCKS;
            for (uint32_t l1 = merge_start; l1 <= merge_end; l1++) {
                uint32_t group_block = l1 * GNOR_GPU_BUDDY_L1_BLOCKS;
                gnor_gpu_try_merge_l0_to_l1(buddy, group_block);
            }
        }

        gnor_gpu_clear_alloc_meta(buddy, first_block);
    }
}

__device__ void gnor_gpu_channel_mem_free(struct gnor_gpu_channel_desc *ctx,
                                          struct iovec *iovs,
                                          uint32_t iovcnt)
{
    if (!ctx || !iovs || iovcnt == 0) {
        return;
    }
    gnor_gpu_buddy_free_iov(&ctx->data_buddy, iovs, iovcnt);
}

__device__ int gnor_gpu_channel_mem_alloc(struct gnor_gpu_channel_desc *ctx,
                                          uint32_t size,
                                          struct iovec *iovs,
                                          uint32_t max_iov)
{
    if (!ctx || !iovs || max_iov == 0 || size == 0) {
        return -EINVAL;
    }

    struct gnor_gpu_buddy_desc *buddy = &ctx->data_buddy;
    if (!buddy || buddy->block_size == 0 || buddy->l0_units == 0 ||
        !buddy->base_addr || !buddy->bitmap_l0 || !buddy->bitmap_l1 || !buddy->bitmap_l2 ||
        !buddy->alloc_order || !buddy->alloc_span_blocks) {
        return -EINVAL;
    }

    uint32_t block_size = buddy->block_size;
    if (size < block_size || (size % block_size) != 0U) {
        return -EINVAL;
    }
    uint32_t blocks_needed = size / block_size;

    if (blocks_needed <= GNOR_GPU_BUDDY_L2_BLOCKS) {
        if (max_iov < 1U) {
            return -ENOMEM;
        }
        int rc = gnor_gpu_alloc_one_segment_iov(buddy, blocks_needed, size, &iovs[0]);
        if (rc != 0) {
            return rc;
        }
        return 1;
    }

    uint32_t remaining_blocks = blocks_needed;
    uint32_t remaining_bytes = size;
    uint32_t iovcnt = 0;
    while (remaining_blocks > 0) {
        uint32_t seg_blocks = remaining_blocks > GNOR_GPU_BUDDY_L2_BLOCKS ?
                              GNOR_GPU_BUDDY_L2_BLOCKS : remaining_blocks;
        uint32_t seg_bytes = seg_blocks * block_size;
        if (seg_bytes > remaining_bytes) {
            seg_bytes = remaining_bytes;
        }
        if (iovcnt >= max_iov) {
            gnor_gpu_buddy_free_iov(buddy, iovs, iovcnt);
            return -ENOMEM;
        }
        int rc = gnor_gpu_alloc_one_segment_iov(buddy, seg_blocks, seg_bytes, &iovs[iovcnt]);
        if (rc != 0) {
            gnor_gpu_buddy_free_iov(buddy, iovs, iovcnt);
            return rc;
        }
        iovcnt++;
        remaining_blocks -= seg_blocks;
        remaining_bytes -= seg_bytes;
    }
    return (int)iovcnt;
}

/* Register and use external, user-provided GPU buffers. */
__device__ int gnor_gpu_register_ext_buf(struct gnor_gpu_channel_desc *ctx,
                                         void *base,
                                         uint64_t len,
                                         uint32_t rkey,
                                         uint32_t *handle_out)
{
    if (!ctx || !ctx->ext_bufs || ctx->ext_buf_cap == 0 || !base || len == 0 || !handle_out) {
        return -EINVAL;
    }

    for (uint32_t i = 0; i < ctx->ext_buf_cap; ++i) {
        struct gnor_gpu_ext_buf_desc *d = &ctx->ext_bufs[i];
        uint32_t old = atomicCAS(&d->flags, 0U, GNOR_GPU_EXT_BUF_IN_USE);
        if (old == 0U) {
            d->base = (uint8_t *)base;
            d->len = len;
            d->rkey = rkey;
            *handle_out = i;
            return 0;
        }
    }

    return -ENOMEM;
}

__device__ int gnor_gpu_unregister_ext_buf(struct gnor_gpu_channel_desc *ctx,
                                           uint32_t handle)
{
    if (!ctx || !ctx->ext_bufs || ctx->ext_buf_cap == 0) {
        return -EINVAL;
    }
    if (handle >= ctx->ext_buf_cap) {
        return -EINVAL;
    }

    struct gnor_gpu_ext_buf_desc *d = &ctx->ext_bufs[handle];
    d->base = NULL;
    d->len = 0;
    d->rkey = 0;
    atomicExch(&d->flags, 0U);
    return 0;
}

/* Data is Verbs-registered GPU memory (single rkey for SPDK target RDMA). */
__device__ void gnor_gpu_get_buddy_addr_rkey(struct gnor_gpu_channel_desc *ctx,
                                            void *buf,
                                            uint64_t *addr_out,
                                            uint32_t *rkey_out)
{
    *addr_out = (uint64_t)(uintptr_t)buf;
    *rkey_out = ctx->data_buddy.rkey;
}

/* Resolve external buffer handle + sub-range into RDMA address and rkey. */
__device__ int gnor_gpu_get_ext_addr_rkey(struct gnor_gpu_channel_desc *ctx,
                                          void *buf,
                                          unsigned long count,
                                          int ext_handle,
                                          uint64_t *addr_out,
                                          uint32_t *rkey_out)
{
    if (!ctx || !ctx->ext_bufs || ctx->ext_buf_cap == 0 || !buf || count == 0 ||
        !addr_out || !rkey_out) {
        return -EINVAL;
    }
    if (ext_handle < 0) {
        return -EINVAL;
    }
    uint32_t idx = (uint32_t)ext_handle;
    if (idx >= ctx->ext_buf_cap) {
        return -EINVAL;
    }

    struct gnor_gpu_ext_buf_desc *d = &ctx->ext_bufs[idx];
    if ((d->flags & GNOR_GPU_EXT_BUF_IN_USE) == 0U) {
        return -EINVAL;
    }

    uint64_t base = (uint64_t)(uintptr_t)d->base;
    uint64_t start = (uint64_t)(uintptr_t)buf;
    uint64_t len = (uint64_t)count;

    if (start < base || (start + len) > (base + d->len)) {
        return -EINVAL;
    }

    *addr_out = start;
    *rkey_out = d->rkey;
    return 0;
}
