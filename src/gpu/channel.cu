#include <errno.h>
#include <stddef.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <doca_gpunetio.h>
#include <doca_dev.h>
#include <doca_mmap.h>
#include <doca_rdma_bridge.h>
#include <doca_buf_array.h>
#include <doca_error.h>
#include <doca_gpunetio_dev_rdma.cuh>
#include <doca_gpunetio_dev_buf.cuh>

#include "libgnor/gnor_gpu.cuh"
#include "internal/gpu/connect.cuh"

/* NVMe Connect capsule: 64 (cmd) + 1024 (data) = 1088 bytes */
#define GNOR_CONNECT_CAPSULE_SIZE (sizeof(struct nvme_command) + sizeof(struct nvmf_connect_data))
#define GNOR_GPU_MAX_SGL_DESCS 16
#define GNOR_GPU_SGL_DESC_SIZE 16
#define GNOR_GPU_BUDDY_L1_BLOCKS 16U
#define GNOR_GPU_BUDDY_L2_BLOCKS 256U
/* In-capsule SGL: 64B cmd + SGL descriptors. SPDK expects SGL list in recv buffer. */
#define GNOR_GPU_CAPSULE_CMD_SIZE 64
#define GNOR_GPU_SGL_BUF_SIZE (GNOR_GPU_CAPSULE_CMD_SIZE + GNOR_GPU_MAX_SGL_DESCS * GNOR_GPU_SGL_DESC_SIZE)

extern "C" {
#include "internal/gpu/channel_host.h"
#include "internal/core/channel.h"
#include "internal/core/ctrl.h"
#include "internal/core/options.h"
#include "internal/core/queue.h"
#include "internal/core/limits.h"
#include "internal/transport/rdma.h"
#include "internal/protocol/nvme.h"
#include "internal/util/utils.h"
#include "internal/util/log.h"
#include "libgnor/gnor_host.h"
}

extern "C" int gnor_get_gpu_pcie_addr_from_cuda(char *pci_addr, size_t size)
{
    int device;
    struct cudaDeviceProp prop;
    cudaError_t cerr;

    if (cudaGetDevice(&device) != cudaSuccess) {
        return -1;
    }

    cerr = cudaGetDeviceProperties(&prop, device);
    if (cerr != cudaSuccess) {
        return -1;
    }

    snprintf(pci_addr, size, "%04x:%02x:%02x.0", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
    return 0;
}

static unsigned int gnor_gpu_roundup_pow2(unsigned int v)
{
    if (v <= 1) {
        return 1;
    }

    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

/*
 * DOCA Native: Setup data buddy allocator (GPU mem + ibv_reg_mr for Verbs rkey).
 * Used by standard SPDK target for remote RDMA READ/WRITE.
 */
static int gnor_gpu_setup_data_buddy(struct gnor_channel *ch, struct gnor_gpu_channel *gch,
                                     void *doca_device, void *doca_gpu,
                                     uint32_t block_size, uint32_t blocks)
{
    size_t data_bytes = (size_t)blocks * block_size;
    doca_error_t res;

    res = doca_gpu_mem_alloc((struct doca_gpu *)doca_gpu, data_bytes, 4096,
                             DOCA_GPU_MEM_TYPE_GPU, &gch->data_buddy.mem, NULL);
    if (res != DOCA_SUCCESS) {
        log_error("doca_gpu_mem_alloc data (buddy) failed: %s\n", doca_error_get_descr(res));
        return -ENOMEM;
    }
    gch->data_buddy.bitmap_l0 = NULL;
    gch->data_buddy.bitmap_l1 = NULL;
    gch->data_buddy.bitmap_l2 = NULL;
    gch->data_buddy.alloc_order = NULL;
    gch->data_buddy.alloc_span_blocks = NULL;
    gch->data_buddy.block_size = block_size;
    gch->data_buddy.l0_units = blocks;
    gch->data_buddy.l1_units = (blocks + (GNOR_GPU_BUDDY_L1_BLOCKS - 1U)) / GNOR_GPU_BUDDY_L1_BLOCKS;
    gch->data_buddy.l2_units = (blocks + (GNOR_GPU_BUDDY_L2_BLOCKS - 1U)) / GNOR_GPU_BUDDY_L2_BLOCKS;

    struct ibv_pd *pd = NULL;
    res = doca_rdma_bridge_get_dev_pd((struct doca_dev *)doca_device, &pd);
    if (res != DOCA_SUCCESS || !pd) {
        log_error("doca_rdma_bridge_get_dev_pd failed: %s\n",
                  res == DOCA_SUCCESS ? "pd is NULL" : doca_error_get_descr(res));
        doca_gpu_mem_free((struct doca_gpu *)doca_gpu, gch->data_buddy.mem);
        gch->data_buddy.mem = NULL;
        return -EIO;
    }
    gch->data_buddy.mr = ibv_reg_mr(pd, gch->data_buddy.mem, data_bytes,
                                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                    IBV_ACCESS_REMOTE_READ);
    if (!gch->data_buddy.mr) {
        log_error("ibv_reg_mr data (GPU, %zu bytes) failed\n", (size_t)data_bytes);
        doca_gpu_mem_free((struct doca_gpu *)doca_gpu, gch->data_buddy.mem);
        gch->data_buddy.mem = NULL;
        return -ENOMEM;
    }
    gch->data_buddy.rkey = ((struct ibv_mr *)gch->data_buddy.mr)->rkey;
    gch->data_buddy.lkey = ((struct ibv_mr *)gch->data_buddy.mr)->lkey;
    return 0;
}

static void gnor_gpu_teardown_data_buddy(struct gnor_gpu_channel *gch, void *doca_gpu)
{
    if (gch->data_buddy.mr) {
        ibv_dereg_mr((struct ibv_mr *)gch->data_buddy.mr);
        gch->data_buddy.mr = NULL;
    }
    if (gch->data_buddy.mem) {
        doca_gpu_mem_free((struct doca_gpu *)doca_gpu, gch->data_buddy.mem);
        gch->data_buddy.mem = NULL;
    }
}

/*
 * Host-side helper: allocate and RDMA-register an external GPU buffer using
 * the same DOCA + Verbs flow as the internal buddy allocator. Intended for tests
 * and examples that want to simulate application-managed GPU buffers which
 * are later registered on the device via gnor_gpu_register_ext_buf().
 */
extern "C" int gnor_gpu_ext_buf_create(gnor_channel_t ch_handle,
                                       size_t bytes,
                                       size_t alignment,
                                       void **device_addr_out,
                                       uint32_t *rkey_out,
                                       gnor_gpu_ext_buf_t *buf_out)
{
    struct gnor_channel *ch = (struct gnor_channel *)ch_handle;
    struct gnor_gpu_ext_buf_host *h = NULL;
    void *doca_device = NULL;
    void *doca_gpu = NULL;
    struct ibv_pd *pd = NULL;
    doca_error_t res;

    if (!ch || !ch->queue || !device_addr_out || !rkey_out || !buf_out || bytes == 0) {
        return -EINVAL;
    }
    if (!ch->queue->gpu_only) {
        /* Only GPU channels expose DOCA GPU context. */
        return -EINVAL;
    }

    int ret = gnor_rdma_get_doca_devices(ch->queue, &doca_device, &doca_gpu);
    if (ret != 0 || !doca_device || !doca_gpu) {
        log_error("gnor_gpu_ext_buf_create: gnor_rdma_get_doca_devices failed: %d\n", ret);
        return -EIO;
    }

    h = (struct gnor_gpu_ext_buf_host *)gnor_calloc(1, sizeof(*h));
    if (!h) {
        return -ENOMEM;
    }

    size_t align = alignment ? alignment : 4096;
    res = doca_gpu_mem_alloc((struct doca_gpu *)doca_gpu, bytes, align,
                             DOCA_GPU_MEM_TYPE_GPU, &h->mem, NULL);
    if (res != DOCA_SUCCESS) {
        log_error("gnor_gpu_ext_buf_create: doca_gpu_mem_alloc failed: %s\n",
                  doca_error_get_descr(res));
        gnor_free(h);
        return -ENOMEM;
    }

    res = doca_rdma_bridge_get_dev_pd((struct doca_dev *)doca_device, &pd);
    if (res != DOCA_SUCCESS || !pd) {
        log_error("gnor_gpu_ext_buf_create: doca_rdma_bridge_get_dev_pd failed: %s\n",
                  res == DOCA_SUCCESS ? "pd is NULL" : doca_error_get_descr(res));
        doca_gpu_mem_free((struct doca_gpu *)doca_gpu, h->mem);
        h->mem = NULL;
        gnor_free(h);
        return -EIO;
    }

    h->mr = ibv_reg_mr(pd, h->mem, bytes,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                       IBV_ACCESS_REMOTE_READ);
    if (!h->mr) {
        log_error("gnor_gpu_ext_buf_create: ibv_reg_mr(GPU, %zu bytes) failed\n", bytes);
        doca_gpu_mem_free((struct doca_gpu *)doca_gpu, h->mem);
        h->mem = NULL;
        gnor_free(h);
        return -ENOMEM;
    }

    h->doca_gpu = doca_gpu;
    h->size = bytes;
    h->rkey = ((struct ibv_mr *)h->mr)->rkey;
    h->owns_mem = true;

    *device_addr_out = h->mem;
    *rkey_out = h->rkey;
    *buf_out = (gnor_gpu_ext_buf_t)h;
    return 0;
}

extern "C" int gnor_gpu_ext_buf_destroy(gnor_gpu_ext_buf_t buf_handle)
{
    struct gnor_gpu_ext_buf_host *h = (struct gnor_gpu_ext_buf_host *)buf_handle;

    if (!h) {
        return -EINVAL;
    }

    if (h->mr) {
        ibv_dereg_mr((struct ibv_mr *)h->mr);
        h->mr = NULL;
    }
    if (h->owns_mem && h->mem && h->doca_gpu) {
        doca_gpu_mem_free((struct doca_gpu *)h->doca_gpu, h->mem);
        h->mem = NULL;
    }

    gnor_free(h);
    return 0;
}

extern "C" int gnor_gpu_ext_buf_register_ptr(gnor_channel_t ch_handle,
                                              void *device_addr,
                                              size_t bytes,
                                              uint32_t *rkey_out,
                                              gnor_gpu_ext_buf_t *buf_out)
{
    struct gnor_channel *ch = (struct gnor_channel *)ch_handle;
    struct gnor_gpu_ext_buf_host *h = NULL;
    void *doca_device = NULL;
    void *doca_gpu = NULL;
    struct ibv_pd *pd = NULL;
    doca_error_t res;
    int ret;

    if (!ch || !ch->queue || !device_addr || bytes == 0 || !rkey_out || !buf_out) {
        return -EINVAL;
    }
    if (!ch->queue->gpu_only) {
        return -EINVAL;
    }
    ret = gnor_rdma_get_doca_devices(ch->queue, &doca_device, &doca_gpu);
    if (ret != 0 || !doca_device || !doca_gpu) {
        return -EIO;
    }
    res = doca_rdma_bridge_get_dev_pd((struct doca_dev *)doca_device, &pd);
    if (res != DOCA_SUCCESS || !pd) {
        return -EIO;
    }

    h = (struct gnor_gpu_ext_buf_host *)gnor_calloc(1, sizeof(*h));
    if (!h) {
        return -ENOMEM;
    }
    h->mr = ibv_reg_mr(pd, device_addr, bytes,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                       IBV_ACCESS_REMOTE_READ);
    if (!h->mr) {
        gnor_free(h);
        return -ENOMEM;
    }
    h->doca_gpu = doca_gpu;
    h->mem = device_addr;
    h->size = bytes;
    h->rkey = ((struct ibv_mr *)h->mr)->rkey;
    h->owns_mem = false;
    *rkey_out = h->rkey;
    *buf_out = (gnor_gpu_ext_buf_t)h;
    return 0;
}

/*
 * DOCA Native: Setup one buf pool (mem + mmap + buf_arr).
 */
static int gnor_gpu_setup_doca_buf_pool(void *doca_device, void *doca_gpu,
                                        size_t mem_bytes, size_t elem_size,
                                        uint32_t num_elems,
                                        struct gnor_gpu_doca_buf_pool *pool)
{
    const uint32_t access_flags = DOCA_ACCESS_FLAG_LOCAL_READ_WRITE |
                                  DOCA_ACCESS_FLAG_RDMA_READ |
                                  DOCA_ACCESS_FLAG_RDMA_WRITE;
    doca_error_t res;

    res = doca_gpu_mem_alloc((struct doca_gpu *)doca_gpu, mem_bytes, 4096,
                             DOCA_GPU_MEM_TYPE_GPU, &pool->mem, NULL);
    if (res != DOCA_SUCCESS) {
        return -ENOMEM;
    }

    res = doca_mmap_create((struct doca_mmap **)&pool->mmap);
    if (res != DOCA_SUCCESS) goto err_mmap;
    res = doca_mmap_set_permissions((struct doca_mmap *)pool->mmap, access_flags);
    if (res != DOCA_SUCCESS) goto err_mmap;
    res = doca_mmap_set_memrange((struct doca_mmap *)pool->mmap, pool->mem, mem_bytes);
    if (res != DOCA_SUCCESS) goto err_mmap;
    res = doca_mmap_add_dev((struct doca_mmap *)pool->mmap, (struct doca_dev *)doca_device);
    if (res != DOCA_SUCCESS) goto err_mmap;
    res = doca_mmap_start((struct doca_mmap *)pool->mmap);
    if (res != DOCA_SUCCESS) goto err_mmap;

    res = doca_buf_arr_create(num_elems, (struct doca_buf_arr **)&pool->buf_arr);
    if (res != DOCA_SUCCESS) goto err_buf_arr;
    res = doca_buf_arr_set_params((struct doca_buf_arr *)pool->buf_arr,
                                  (struct doca_mmap *)pool->mmap, elem_size, 0);
    if (res != DOCA_SUCCESS) goto err_buf_arr;
    res = doca_buf_arr_set_target_gpu((struct doca_buf_arr *)pool->buf_arr, (struct doca_gpu *)doca_gpu);
    if (res != DOCA_SUCCESS) goto err_buf_arr;
    res = doca_buf_arr_start((struct doca_buf_arr *)pool->buf_arr);
    if (res != DOCA_SUCCESS) goto err_buf_arr;
    res = doca_buf_arr_get_gpu_handle((struct doca_buf_arr *)pool->buf_arr,
                                      (struct doca_gpu_buf_arr **)&pool->buf_arr_gpu);
    if (res != DOCA_SUCCESS) goto err_buf_arr;

    return 0;

err_buf_arr:
    doca_buf_arr_destroy((struct doca_buf_arr *)pool->buf_arr);
    pool->buf_arr = NULL;
err_mmap:
    if (pool->mmap) {
        doca_mmap_stop((struct doca_mmap *)pool->mmap);
        doca_mmap_destroy((struct doca_mmap *)pool->mmap);
        pool->mmap = NULL;
    }
    doca_gpu_mem_free((struct doca_gpu *)doca_gpu, pool->mem);
    pool->mem = NULL;
    return -EIO;
}

static void gnor_gpu_teardown_doca_buf_pool(struct gnor_gpu_doca_buf_pool *pool, void *doca_gpu)
{
    if (pool->buf_arr) {
        doca_buf_arr_destroy((struct doca_buf_arr *)pool->buf_arr);
        pool->buf_arr = NULL;
    }
    if (pool->mmap) {
        doca_mmap_stop((struct doca_mmap *)pool->mmap);
        doca_mmap_destroy((struct doca_mmap *)pool->mmap);
        pool->mmap = NULL;
    }
    if (pool->mem) {
        doca_gpu_mem_free((struct doca_gpu *)doca_gpu, pool->mem);
        pool->mem = NULL;
    }
    pool->buf_arr_gpu = NULL;
}

/*
 * DOCA Native: Setup cmd, recv, sgl pools (each: mem + mmap + buf_arr).
 */
static int gnor_gpu_setup_doca_pools(struct gnor_channel *ch, struct gnor_gpu_channel *gch,
                                     void *doca_device, void *doca_gpu)
{
    unsigned int qsize = ch->queue->qsize;
    size_t cmd_bytes = (size_t)qsize * sizeof(struct gnor_gpu_command_capsule);
    size_t recv_bytes = (size_t)qsize * sizeof(struct nvme_completion);
    size_t sgl_bytes = (size_t)qsize * GNOR_GPU_SGL_BUF_SIZE;
    int ret;

    ret = gnor_gpu_setup_doca_buf_pool(doca_device, doca_gpu,
                                       cmd_bytes, sizeof(struct gnor_gpu_command_capsule),
                                       qsize, &gch->cmd_pool);
    if (ret != 0) {
        log_error("doca buf pool cmd failed\n");
        return ret;
    }

    ret = gnor_gpu_setup_doca_buf_pool(doca_device, doca_gpu,
                                       recv_bytes, sizeof(struct nvme_completion),
                                       qsize, &gch->recv_pool);
    if (ret != 0) {
        log_error("doca buf pool recv failed\n");
        gnor_gpu_teardown_doca_buf_pool(&gch->cmd_pool, doca_gpu);
        return ret;
    }

    ret = gnor_gpu_setup_doca_buf_pool(doca_device, doca_gpu,
                                       sgl_bytes, GNOR_GPU_SGL_BUF_SIZE,
                                       qsize, &gch->sgl_pool);
    if (ret != 0) {
        log_error("doca buf pool sgl failed\n");
        gnor_gpu_teardown_doca_buf_pool(&gch->recv_pool, doca_gpu);
        gnor_gpu_teardown_doca_buf_pool(&gch->cmd_pool, doca_gpu);
        return ret;
    }

    ret = gnor_gpu_setup_doca_buf_pool(doca_device, doca_gpu,
                                       GNOR_CONNECT_CAPSULE_SIZE,
                                       GNOR_CONNECT_CAPSULE_SIZE,
                                       1, &gch->connect_capsule);
    if (ret != 0) {
        log_error("doca buf pool connect_capsule failed\n");
        gnor_gpu_teardown_doca_buf_pool(&gch->sgl_pool, doca_gpu);
        gnor_gpu_teardown_doca_buf_pool(&gch->recv_pool, doca_gpu);
        gnor_gpu_teardown_doca_buf_pool(&gch->cmd_pool, doca_gpu);
        return ret;
    }

    return 0;
}

static void gnor_gpu_teardown_doca_pools(struct gnor_gpu_channel *gch, void *doca_gpu)
{
    gnor_gpu_teardown_doca_buf_pool(&gch->connect_capsule, doca_gpu);
    gnor_gpu_teardown_doca_buf_pool(&gch->sgl_pool, doca_gpu);
    gnor_gpu_teardown_doca_buf_pool(&gch->recv_pool, doca_gpu);
    gnor_gpu_teardown_doca_buf_pool(&gch->cmd_pool, doca_gpu);
}

/*
 * DOCA Native: Setup all pools (data_buddy + cmd/recv/sgl).
 */
static int gnor_gpu_setup_pools(struct gnor_channel *ch, struct gnor_gpu_channel *gch)
{
    struct gnor_ctrl *ctrl = ch->ctrl;
    void *doca_device = NULL;
    void *doca_gpu = NULL;
    unsigned int qsize = ch->queue->qsize;
    unsigned int block_size = ctrl->opts->gpu_buddy_block_size;
    unsigned int blocks;
    size_t total_bytes;
    int ret;

    if (qsize == 0) {
        return -EINVAL;
    }

    ret = gnor_rdma_get_doca_devices(ch->queue, &doca_device, &doca_gpu);
    if (ret != 0 || !doca_device || !doca_gpu) {
        log_error("gnor_rdma_get_doca_devices failed: %d\n", ret);
        return -EIO;
    }

    block_size = (block_size != 0) ? block_size : GNOR_GPU_DATA_BUDDY_BLOCK_SIZE_DEFAULT;
    if (block_size < GNOR_GPU_DATA_BUDDY_MIN_BLOCK_SIZE ||
        (block_size % GNOR_GPU_DATA_BUDDY_MIN_BLOCK_SIZE) != 0) {
        return -EINVAL;
    }

    blocks = ctrl->opts->gpu_buddy_blocks;
    if (blocks == 0) {
        unsigned int max_xfer = gnor_ctrl_mdts((gnor_ctrl_t)ctrl);

        if (max_xfer == 0) {
            return -EINVAL;
        }

        total_bytes = (size_t)max_xfer * qsize;
        if (GNOR_RDMA_BUDDY_PREALLOC_DIV > 1) {
            total_bytes /= GNOR_RDMA_BUDDY_PREALLOC_DIV;
        }
        blocks = (unsigned int)(total_bytes / block_size);
        if ((total_bytes % block_size) != 0) blocks++;
        if (blocks < 2) blocks = 2;
        blocks = gnor_gpu_roundup_pow2(blocks);
    }
    if (blocks == 1) {
        return -EINVAL;
    }

    ret = gnor_gpu_setup_data_buddy(ch, gch, doca_device, doca_gpu, block_size, blocks);
    if (ret != 0) {
        return ret;
    }

    ret = gnor_gpu_setup_doca_pools(ch, gch, doca_device, doca_gpu);
    if (ret != 0) {
        gnor_gpu_teardown_data_buddy(gch, doca_gpu);
        return ret;
    }

    size_t cmd_elem = sizeof(struct gnor_gpu_command_capsule);
    size_t recv_elem = sizeof(struct nvme_completion);
    size_t cmd_bytes = (size_t)qsize * cmd_elem;
    size_t data_bytes = (size_t)blocks * block_size;
    size_t recv_bytes = (size_t)qsize * recv_elem;
    size_t sgl_bytes = (size_t)qsize * GNOR_GPU_SGL_BUF_SIZE;

    log_info("DOCA pools: cmd: %u qsize * %zu bytes = %zu bytes | data: %u blocks * %u bytes = %zu bytes | "
             "recv: %u qsize * %zu bytes = %zu bytes | sgl: %u qsize * %u bytes = %zu bytes\n",
             (unsigned)qsize, cmd_elem, cmd_bytes,
             (unsigned)blocks, (unsigned)block_size, data_bytes,
             (unsigned)qsize, recv_elem, recv_bytes,
             (unsigned)qsize, (unsigned)GNOR_GPU_SGL_BUF_SIZE, sgl_bytes);
    return 0;
}

/*
 * Pre-post qsize RECV for GPU I/O completion.
 * Must run before Connect (Connect uses slot 0's recv) and before any IO.
 */
__global__ void gnor_gpu_doca_prepost_recv_kernel(struct doca_gpu_dev_rdma *gpu_rdma,
                                                   struct doca_gpu_buf_arr *recv_buf_arr,
                                                   uint32_t qsize)
{
    struct doca_gpu_dev_rdma_r *rdma_r = NULL;
    struct doca_gpu_buf *recv_buf = NULL;
    doca_error_t res;
    uint32_t i;

    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    res = doca_gpu_dev_rdma_get_recv(gpu_rdma, &rdma_r);
    if (res != DOCA_SUCCESS)
        return;

    for (i = 0; i < qsize; i++) {
        doca_gpu_dev_buf_get_buf(recv_buf_arr, i, &recv_buf);
        if (!recv_buf)
            return;
        res = doca_gpu_dev_rdma_recv_strong(rdma_r, recv_buf, sizeof(struct nvme_completion), 0, 0);
        if (res != DOCA_SUCCESS)
            return;
    }
    res = doca_gpu_dev_rdma_recv_commit_strong(rdma_r);
    if (res != DOCA_SUCCESS)
        return;
}

__global__ void gnor_gpu_init_buddy_state_kernel(uint32_t *bitmap_l0,
                                                 uint32_t *bitmap_l1,
                                                 uint32_t *bitmap_l2,
                                                 uint8_t *alloc_order,
                                                 uint32_t *alloc_span_blocks,
                                                 uint32_t blocks,
                                                 uint32_t l1_units,
                                                 uint32_t l2_units)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    for (uint32_t i = 0; i < blocks; i++) {
        alloc_order[i] = 0U;
        alloc_span_blocks[i] = 0U;
    }

    uint32_t full_l2_units = blocks / GNOR_GPU_BUDDY_L2_BLOCKS;
    if (full_l2_units > l2_units) {
        full_l2_units = l2_units;
    }
    for (uint32_t i = 0; i < full_l2_units; i++) {
        uint32_t word = i / 32U;
        uint32_t bit = i % 32U;
        atomicAnd(&bitmap_l2[word], ~(1U << bit));
    }

    uint32_t full_l2_blocks = full_l2_units * GNOR_GPU_BUDDY_L2_BLOCKS;
    uint32_t l1_start = full_l2_blocks / GNOR_GPU_BUDDY_L1_BLOCKS;
    uint32_t full_l1_units = (blocks - full_l2_blocks) / GNOR_GPU_BUDDY_L1_BLOCKS;
    for (uint32_t i = 0; i < full_l1_units; i++) {
        uint32_t unit = l1_start + i;
        if (unit >= l1_units) {
            break;
        }
        uint32_t word = unit / 32U;
        uint32_t bit = unit % 32U;
        atomicAnd(&bitmap_l1[word], ~(1U << bit));
    }

    uint32_t l0_start = full_l2_blocks + full_l1_units * GNOR_GPU_BUDDY_L1_BLOCKS;
    for (uint32_t block = l0_start; block < blocks; block++) {
        uint32_t word = block / 32U;
        uint32_t bit = block % 32U;
        atomicAnd(&bitmap_l0[word], ~(1U << bit));
    }
}

/*
 * Phase 3: GPU Connect - host passes params, GPU builds capsule and uses slot 0 (same as IO).
 */
int gnor_doca_connect_io_queue(struct gnor_queue *queue, struct gnor_channel *ch)
{
    struct gnor_ctrl *ctrl = queue->ctrl;
    struct gnor_gpu_channel *gch;
    struct gnor_gpu_channel_desc h_desc;
    struct gnor_gpu_channel_desc *d_desc = NULL;
    volatile uint32_t *flag = NULL;
    cudaError_t cerr;
    int ret = -EIO;
    size_t nqn_len;

    if (!queue || !queue->gpu_only || !ctrl || !ch || !ch->priv) {
        return -EINVAL;
    }

    gch = (struct gnor_gpu_channel *)ch->priv;
    log_info("[DOCA Connect] gnor_doca_connect_io_queue start qid=%u (GPU builds capsule)\n",
           queue->qid);

    /* Host fills connect_params; GPU reads and builds capsule */
    memcpy(gch->connect_params.hostid, ctrl->opts->uuid.b, UUID_SIZE);
    gch->connect_params.cntlid = ctrl->cntlid;
    gch->connect_params.qid = (uint16_t)queue->qid;
    gch->connect_params.sqsize = (uint16_t)(queue->qsize - 1);
    gch->connect_params.kato = ctrl->opts->kato + NVME_KATO_GRACE;
    nqn_len = strlen(ctrl->opts->trnqn);
    memcpy(gch->connect_params.subnqn, ctrl->opts->trnqn, nqn_len < 256 ? nqn_len + 1 : 256);
    if (nqn_len < 255)
        gch->connect_params.subnqn[nqn_len] = '\0';
    nqn_len = strlen(ctrl->opts->hostnqn);
    memcpy(gch->connect_params.hostnqn, ctrl->opts->hostnqn, nqn_len < 256 ? nqn_len + 1 : 256);
    if (nqn_len < 255)
        gch->connect_params.hostnqn[nqn_len] = '\0';

    ret = gnor_gpu_get_channel_desc((gnor_channel_t)ch, &h_desc);
    if (ret != 0) {
        log_error("gnor_gpu_get_context failed\n");
        return -EIO;
    }

    cerr = cudaMalloc(&d_desc, sizeof(h_desc));
    if (cerr != cudaSuccess) {
        log_error("cudaMalloc d_desc failed: %s\n", cudaGetErrorString(cerr));
        return -ENOMEM;
    }
    cerr = cudaMemcpy(d_desc, &h_desc, sizeof(h_desc), cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        log_error("cudaMemcpy desc H2D failed: %s\n", cudaGetErrorString(cerr));
        cudaFree(d_desc);
        return -EIO;
    }

    cerr = cudaMallocManaged((void **)&flag, sizeof(uint32_t));
    if (cerr != cudaSuccess) {
        log_error("cudaMallocManaged flag failed: %s\n", cudaGetErrorString(cerr));
        cudaFree(d_desc);
        return -ENOMEM;
    }
    *flag = 0;

    gnor_gpu_io_qp_connect_kernel<<<1, 1>>>((struct gnor_gpu_channel_desc *)d_desc,
                                             (volatile uint32_t *)flag);
    cerr = cudaDeviceSynchronize();
    if (cerr != cudaSuccess) {
        log_error("Connect kernel sync failed: %s\n", cudaGetErrorString(cerr));
        cudaFree((void *)flag);
        cudaFree(d_desc);
        return -EIO;
    }

    if (*flag == 1) {
        log_info("DOCA Connect success (qid=%u, GPU-built capsule, slot 0)\n", queue->qid);
        ret = 0;
    } else {
        log_error("DOCA Connect failed (qid=%u, flag=%u)\n", queue->qid, (unsigned)*flag);
    }

    cudaFree((void *)flag);
    cudaFree(d_desc);
    return ret;
}

/*
 * NVMe-oF GPU Channel Implementation
 */

int gnor_gpu_get_channel_desc(gnor_channel_t ch, struct gnor_gpu_channel_desc *desc_out)
{
    struct gnor_channel *__ch = (struct gnor_channel *)ch;
    struct gnor_gpu_channel *gch;
    struct gnor_ctrl *ctrl;
    unsigned int discovered;
    unsigned int idx;
    uint32_t *host_nsid = NULL;
    uint32_t *host_lba = NULL;
    cudaError_t cerr;

    if (!__ch || !__ch->priv || !desc_out) return -EINVAL;
    gch = (struct gnor_gpu_channel *)__ch->priv;

    if (!gch->gpu_rdma) return -ENOTSUP;

    ctrl = __ch->ctrl;
    discovered = (ctrl && ctrl->nslist) ? ctrl->nscount : 0;
    if (discovered > 0) {
        if (!gch->ns_map_nsid || !gch->ns_map_lba_size || gch->ns_map_cap < discovered) {
            if (gch->ns_map_nsid) {
                cudaFree(gch->ns_map_nsid);
                gch->ns_map_nsid = NULL;
            }
            if (gch->ns_map_lba_size) {
                cudaFree(gch->ns_map_lba_size);
                gch->ns_map_lba_size = NULL;
            }
            gch->ns_map_cap = 0;
            if (cudaMalloc(&gch->ns_map_nsid, sizeof(uint32_t) * discovered) != cudaSuccess) {
                return -ENOMEM;
            }
            if (cudaMalloc(&gch->ns_map_lba_size, sizeof(uint32_t) * discovered) != cudaSuccess) {
                cudaFree(gch->ns_map_nsid);
                gch->ns_map_nsid = NULL;
                return -ENOMEM;
            }
            gch->ns_map_cap = discovered;
        }
        host_nsid = (uint32_t *)gnor_calloc(discovered, sizeof(uint32_t));
        host_lba = (uint32_t *)gnor_calloc(discovered, sizeof(uint32_t));
        if (!host_nsid || !host_lba) {
            gnor_free(host_nsid);
            gnor_free(host_lba);
            return -ENOMEM;
        }
        for (idx = 0; idx < discovered; idx++) {
            host_nsid[idx] = ctrl->nslist[idx].nsid;
            host_lba[idx] = ctrl->nslist[idx].lbads ? (uint32_t)(1U << ctrl->nslist[idx].lbads) : 0;
        }
        cerr = cudaMemcpy(gch->ns_map_nsid, host_nsid, sizeof(uint32_t) * discovered, cudaMemcpyHostToDevice);
        if (cerr != cudaSuccess) {
            gnor_free(host_nsid);
            gnor_free(host_lba);
            return -EIO;
        }
        cerr = cudaMemcpy(gch->ns_map_lba_size, host_lba, sizeof(uint32_t) * discovered, cudaMemcpyHostToDevice);
        if (cerr != cudaSuccess) {
            gnor_free(host_nsid);
            gnor_free(host_lba);
            return -EIO;
        }
        gnor_free(host_nsid);
        gnor_free(host_lba);
        gch->ns_map_count = discovered;
    } else {
        gch->ns_map_count = 0;
    }

    desc_out->ns_map_count = gch->ns_map_count;
    desc_out->ns_map_nsid = gch->ns_map_nsid;
    desc_out->ns_map_lba_size = gch->ns_map_lba_size;

    desc_out->gpu_rdma = (struct doca_gpu_dev_rdma *)gch->gpu_rdma;
    desc_out->cmd_buf_arr = (struct doca_gpu_buf_arr *)gch->cmd_pool.buf_arr_gpu;
    desc_out->recv_buf_arr = (struct doca_gpu_buf_arr *)gch->recv_pool.buf_arr_gpu;
    desc_out->sgl_buf_arr = (struct doca_gpu_buf_arr *)gch->sgl_pool.buf_arr_gpu;
    desc_out->qsize = gch->poll_state.cq_depth;
    desc_out->req_state.req_by_cid = gch->req_state.req_by_cid;
    desc_out->req_state.slot_bind_cid = gch->req_state.slot_bind_cid;
    desc_out->req_state.slot_count = gch->req_state.slot_count;
    desc_out->slot_ring.recv_ring_head = gch->slot_ring.recv_ring_head;
    desc_out->slot_ring.recv_ring_tail = gch->slot_ring.recv_ring_tail;
    desc_out->slot_ring.recv_slot_ring = gch->slot_ring.recv_slot_ring;
    desc_out->slot_ring.slot_bitmap = (uint32_t *)gch->slot_ring.slot_bitmap;
    desc_out->poll_state.cq_idx = (uint64_t *)gch->poll_state.cq_idx;
    desc_out->poll_state.cq_depth = gch->poll_state.cq_depth;
    desc_out->data_buddy.base_addr = (uint8_t *)gch->data_buddy.mem;
    desc_out->data_buddy.block_size = gch->data_buddy.block_size;
    desc_out->data_buddy.bitmap_l0 = (uint32_t *)gch->data_buddy.bitmap_l0;
    desc_out->data_buddy.bitmap_l1 = (uint32_t *)gch->data_buddy.bitmap_l1;
    desc_out->data_buddy.bitmap_l2 = (uint32_t *)gch->data_buddy.bitmap_l2;
    desc_out->data_buddy.alloc_order = (uint8_t *)gch->data_buddy.alloc_order;
    desc_out->data_buddy.alloc_span_blocks = (uint32_t *)gch->data_buddy.alloc_span_blocks;
    desc_out->data_buddy.l0_units = gch->data_buddy.l0_units;
    desc_out->data_buddy.l1_units = gch->data_buddy.l1_units;
    desc_out->data_buddy.l2_units = gch->data_buddy.l2_units;
    desc_out->data_buddy.lkey = gch->data_buddy.lkey;
    desc_out->data_buddy.rkey = gch->data_buddy.rkey;

    /* External GPU buffers: optional, may be NULL if not allocated. */
    desc_out->ext_bufs = (struct gnor_gpu_ext_buf_desc *)gch->ext_bufs;
    desc_out->ext_buf_cap = gch->ext_buf_cap;
    memcpy(&desc_out->connect_params, &gch->connect_params, sizeof(desc_out->connect_params));
    desc_out->connect_capsule_buf_arr = (struct doca_gpu_buf_arr *)gch->connect_capsule.buf_arr_gpu;
    desc_out->timing_poll_doca_sum = NULL;
    desc_out->timing_poll_doca_count = NULL;
    desc_out->timing_poll_loop_sum = NULL;
    desc_out->timing_poll_loop_count = NULL;
    desc_out->timing_poll_commit_sum = NULL;
    desc_out->timing_poll_commit_count = NULL;
    desc_out->timing_poll_doca_get_recv_sum = NULL;
    desc_out->timing_poll_doca_get_recv_count = NULL;
    desc_out->timing_poll_doca_wait_all_sum = NULL;
    desc_out->timing_poll_doca_wait_all_count = NULL;
    desc_out->timing_poll_loop_buf_sum = NULL;
    desc_out->timing_poll_loop_buf_count = NULL;
    desc_out->timing_poll_loop_dispatch_sum = NULL;
    desc_out->timing_poll_loop_dispatch_count = NULL;
    desc_out->timing_poll_loop_lookup_sum = NULL;
    desc_out->timing_poll_loop_lookup_count = NULL;
    desc_out->timing_poll_loop_callback_sum = NULL;
    desc_out->timing_poll_loop_callback_count = NULL;
    desc_out->timing_poll_loop_recv_strong_sum = NULL;
    desc_out->timing_poll_loop_recv_strong_count = NULL;
    return 0;
}

extern "C" int gnor_gpu_channel_init(struct gnor_channel *ch)
{
    struct gnor_gpu_channel *gch;
    struct gnor_ctrl *ctrl = ch->ctrl;
    int ret;

    if (!ctrl->transport_ops || ctrl->transport_ops->type != GNOR_TRANSPORT_RDMA) {
        return -ENOTSUP;
    }

    gch = (struct gnor_gpu_channel *)gnor_calloc(1, sizeof(*gch));
    if (!gch) {
        return -ENOMEM;
    }


    ret = gnor_rdma_get_gpu_handle(ch->queue, (void **)&gch->gpu_rdma);
    if (ret == 0) {
        /* DOCA Native: connection and GPU handle ready. Setup DOCA pools. */
        ret = gnor_gpu_setup_pools(ch, gch);
        if (ret < 0) {
            gnor_free(gch);
            return ret;
        }
        gch->req_state.slot_count = ch->queue->qsize;
        gch->poll_state.cq_depth = ch->queue->qsize;
        if (cudaMalloc(&gch->poll_state.cq_idx, sizeof(uint64_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU CQ Index (DOCA path)\n");
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->poll_state.cq_idx, 0, sizeof(uint64_t));
        size_t bitmap_words = (gch->req_state.slot_count + 31U) / 32U;
        if (cudaMalloc(&gch->slot_ring.slot_bitmap, bitmap_words * sizeof(uint32_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU slot bitmap (DOCA path)\n");
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->slot_ring.slot_bitmap, 0, bitmap_words * sizeof(uint32_t));

        if (cudaMalloc(&gch->slot_ring.recv_slot_ring, gch->req_state.slot_count * sizeof(uint32_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU recv_slot_fifo (DOCA path)\n");
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->slot_ring.recv_slot_ring, 0, gch->req_state.slot_count * sizeof(uint32_t));
        if (cudaMalloc(&gch->slot_ring.recv_ring_head, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&gch->slot_ring.recv_ring_tail, sizeof(uint32_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU recv_fifo head/tail (DOCA path)\n");
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->slot_ring.recv_ring_head, 0, sizeof(uint32_t));
        cudaMemset(gch->slot_ring.recv_ring_tail, 0, sizeof(uint32_t));

        /* Data buddy bitmap for gnor_gpu buddy allocator (verify kernel uses data_buddy) */
        size_t l0_bitmap_words = (gch->data_buddy.l0_units + 31U) / 32U;
        size_t l1_bitmap_words = (gch->data_buddy.l1_units + 31U) / 32U;
        size_t l2_bitmap_words = (gch->data_buddy.l2_units + 31U) / 32U;
        if (cudaMalloc((void **)&gch->data_buddy.bitmap_l0, l0_bitmap_words * sizeof(uint32_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU data buddy bitmap (DOCA path)\n");
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        if (cudaMalloc((void **)&gch->data_buddy.bitmap_l1, l1_bitmap_words * sizeof(uint32_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU data buddy L1 bitmap (DOCA path)\n");
            cudaFree(gch->data_buddy.bitmap_l0);
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        if (cudaMalloc((void **)&gch->data_buddy.bitmap_l2, l2_bitmap_words * sizeof(uint32_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU data buddy L2 bitmap (DOCA path)\n");
            cudaFree(gch->data_buddy.bitmap_l1);
            cudaFree(gch->data_buddy.bitmap_l0);
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        if (cudaMalloc((void **)&gch->data_buddy.alloc_order, gch->data_buddy.l0_units * sizeof(uint8_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU data buddy alloc order (DOCA path)\n");
            cudaFree(gch->data_buddy.bitmap_l2);
            cudaFree(gch->data_buddy.bitmap_l1);
            cudaFree(gch->data_buddy.bitmap_l0);
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        if (cudaMalloc((void **)&gch->data_buddy.alloc_span_blocks, gch->data_buddy.l0_units * sizeof(uint32_t)) != cudaSuccess) {
            log_error("Failed to allocate GPU data buddy alloc span metadata (DOCA path)\n");
            cudaFree(gch->data_buddy.alloc_order);
            cudaFree(gch->data_buddy.bitmap_l2);
            cudaFree(gch->data_buddy.bitmap_l1);
            cudaFree(gch->data_buddy.bitmap_l0);
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->data_buddy.bitmap_l0, 0xFF, l0_bitmap_words * sizeof(uint32_t));
        cudaMemset(gch->data_buddy.bitmap_l1, 0xFF, l1_bitmap_words * sizeof(uint32_t));
        cudaMemset(gch->data_buddy.bitmap_l2, 0xFF, l2_bitmap_words * sizeof(uint32_t));
        cudaMemset(gch->data_buddy.alloc_order, 0, gch->data_buddy.l0_units * sizeof(uint8_t));
        cudaMemset(gch->data_buddy.alloc_span_blocks, 0, gch->data_buddy.l0_units * sizeof(uint32_t));
        gnor_gpu_init_buddy_state_kernel<<<1, 1>>>((uint32_t *)gch->data_buddy.bitmap_l0,
                                                  (uint32_t *)gch->data_buddy.bitmap_l1,
                                                  (uint32_t *)gch->data_buddy.bitmap_l2,
                                                  (uint8_t *)gch->data_buddy.alloc_order,
                                                  (uint32_t *)gch->data_buddy.alloc_span_blocks,
                                                  gch->data_buddy.l0_units,
                                                  gch->data_buddy.l1_units,
                                                  gch->data_buddy.l2_units);
        {
            cudaError_t cerr = cudaDeviceSynchronize();
            if (cerr != cudaSuccess) {
                log_error("gnor_gpu_init_buddy_state_kernel failed: %s\n", cudaGetErrorString(cerr));
                cudaFree(gch->data_buddy.alloc_span_blocks);
                cudaFree(gch->data_buddy.alloc_order);
                cudaFree(gch->data_buddy.bitmap_l2);
                cudaFree(gch->data_buddy.bitmap_l1);
                cudaFree(gch->data_buddy.bitmap_l0);
                cudaFree(gch->slot_ring.recv_ring_tail);
                cudaFree(gch->slot_ring.recv_ring_head);
                cudaFree(gch->slot_ring.recv_slot_ring);
                cudaFree(gch->slot_ring.slot_bitmap);
                cudaFree(gch->poll_state.cq_idx);
                gnor_free(gch);
                return -EIO;
            }
        }
        {
            uint32_t init_l2_chunks = gch->data_buddy.l0_units / GNOR_GPU_BUDDY_L2_BLOCKS;
            if (init_l2_chunks > gch->data_buddy.l2_units) {
                init_l2_chunks = gch->data_buddy.l2_units;
            }
            uint32_t used_by_l2 = init_l2_chunks * GNOR_GPU_BUDDY_L2_BLOCKS;
            uint32_t remain_after_l2 = gch->data_buddy.l0_units - used_by_l2;
            uint32_t init_l1_chunks = remain_after_l2 / GNOR_GPU_BUDDY_L1_BLOCKS;
            uint32_t l1_start = used_by_l2 / GNOR_GPU_BUDDY_L1_BLOCKS;
            if (l1_start + init_l1_chunks > gch->data_buddy.l1_units) {
                init_l1_chunks = gch->data_buddy.l1_units - l1_start;
            }
            uint32_t used_by_l1 = init_l1_chunks * GNOR_GPU_BUDDY_L1_BLOCKS;
            uint32_t init_l0_chunks = remain_after_l2 - used_by_l1;

            log_info("GPU buddy init layout: l0: %u x %u blocks, l1: %u x %u blocks, l2: %u x %u blocks\n",
                     init_l0_chunks, 1U,
                     init_l1_chunks, GNOR_GPU_BUDDY_L1_BLOCKS,
                     init_l2_chunks, GNOR_GPU_BUDDY_L2_BLOCKS);
        }

        /* Optional external GPU buffer table (small fixed-size array). */
        gch->ext_buf_cap = GNOR_GPU_EXT_BUF_DEFAULT_CAP;
        if (cudaMalloc(&gch->ext_bufs,
                       gch->ext_buf_cap * sizeof(struct gnor_gpu_ext_buf_desc)) != cudaSuccess) {
            log_error("Failed to allocate GPU external buffer table (DOCA path)\n");
            cudaFree(gch->data_buddy.alloc_span_blocks);
            cudaFree(gch->data_buddy.alloc_order);
            cudaFree(gch->data_buddy.bitmap_l2);
            cudaFree(gch->data_buddy.bitmap_l1);
            cudaFree(gch->data_buddy.bitmap_l0);
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->ext_bufs, 0, gch->ext_buf_cap * sizeof(struct gnor_gpu_ext_buf_desc));

        if (cudaMalloc(&gch->req_state.req_by_cid, sizeof(struct gnor_gpu_req) * GNOR_GPU_MAX_CID_ENTRIES) != cudaSuccess) {
            log_error("Failed to allocate GPU cid meta table (DOCA path)\n");
            cudaFree(gch->ext_bufs);
            cudaFree(gch->data_buddy.alloc_span_blocks);
            cudaFree(gch->data_buddy.alloc_order);
            cudaFree(gch->data_buddy.bitmap_l2);
            cudaFree(gch->data_buddy.bitmap_l1);
            cudaFree(gch->data_buddy.bitmap_l0);
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->req_state.req_by_cid, 0, sizeof(struct gnor_gpu_req) * GNOR_GPU_MAX_CID_ENTRIES);
        if (cudaMalloc(&gch->req_state.slot_bind_cid, sizeof(uint32_t) * gch->req_state.slot_count) != cudaSuccess) {
            log_error("Failed to allocate GPU slot bind table (DOCA path)\n");
            cudaFree(gch->req_state.req_by_cid);
            cudaFree(gch->ext_bufs);
            cudaFree(gch->data_buddy.alloc_span_blocks);
            cudaFree(gch->data_buddy.alloc_order);
            cudaFree(gch->data_buddy.bitmap_l2);
            cudaFree(gch->data_buddy.bitmap_l1);
            cudaFree(gch->data_buddy.bitmap_l0);
            cudaFree(gch->slot_ring.recv_ring_tail);
            cudaFree(gch->slot_ring.recv_ring_head);
            cudaFree(gch->slot_ring.recv_slot_ring);
            cudaFree(gch->slot_ring.slot_bitmap);
            cudaFree(gch->poll_state.cq_idx);
            gnor_free(gch);
            return -ENOMEM;
        }
        cudaMemset(gch->req_state.slot_bind_cid, 0, sizeof(uint32_t) * gch->req_state.slot_count);

        /* Pre-post qsize RECV for GPU I/O */
        gnor_gpu_doca_prepost_recv_kernel<<<1, 1>>>(
            (struct doca_gpu_dev_rdma *)gch->gpu_rdma,
            (struct doca_gpu_buf_arr *)gch->recv_pool.buf_arr_gpu,
            gch->poll_state.cq_depth);
        {
            cudaError_t cerr = cudaDeviceSynchronize();
            if (cerr != cudaSuccess) {
                log_error("gnor_gpu_doca_prepost_recv_kernel failed: %s\n", cudaGetErrorString(cerr));
                cudaFree(gch->data_buddy.alloc_span_blocks);
                cudaFree(gch->data_buddy.alloc_order);
                cudaFree(gch->data_buddy.bitmap_l2);
                cudaFree(gch->data_buddy.bitmap_l1);
                cudaFree(gch->data_buddy.bitmap_l0);
                cudaFree(gch->slot_ring.recv_ring_tail);
                cudaFree(gch->slot_ring.recv_ring_head);
                cudaFree(gch->slot_ring.recv_slot_ring);
                cudaFree(gch->slot_ring.slot_bitmap);
                cudaFree(gch->req_state.req_by_cid);
                cudaFree(gch->req_state.slot_bind_cid);
                cudaFree(gch->poll_state.cq_idx);
                gnor_free(gch);
                return -EIO;
            }
        }

        ch->priv = gch;
        log_info("DOCA Native channel init complete\n");
        return 0;
    }

    /* DOCA Native only: no Verbs fallback */
    gnor_free(gch);
    return ret;
}

extern "C" void gnor_gpu_channel_deinit(struct gnor_channel *ch)
{
    struct gnor_gpu_channel *gch = (struct gnor_gpu_channel *)ch->priv;
    void *doca_gpu = NULL;

    if (!gch) {
        return;
    }

    /* DOCA Native cleanup */
    if (gch->gpu_rdma) {
        void *doca_dev;
        if (gnor_rdma_get_doca_devices(ch->queue, &doca_dev, &doca_gpu) == 0 && doca_gpu) {
            gnor_gpu_teardown_doca_pools(gch, doca_gpu);
            gnor_gpu_teardown_data_buddy(gch, doca_gpu);
        }
        if (gch->slot_ring.recv_ring_head) {
            cudaFree(gch->slot_ring.recv_ring_head);
            gch->slot_ring.recv_ring_head = NULL;
        }
        if (gch->slot_ring.recv_ring_tail) {
            cudaFree(gch->slot_ring.recv_ring_tail);
            gch->slot_ring.recv_ring_tail = NULL;
        }
        if (gch->slot_ring.recv_slot_ring) {
            cudaFree(gch->slot_ring.recv_slot_ring);
            gch->slot_ring.recv_slot_ring = NULL;
        }
        if (gch->slot_ring.slot_bitmap) {
            cudaFree(gch->slot_ring.slot_bitmap);
            gch->slot_ring.slot_bitmap = NULL;
        }
        if (gch->ext_bufs) {
            cudaFree(gch->ext_bufs);
            gch->ext_bufs = NULL;
            gch->ext_buf_cap = 0;
        }
        if (gch->ns_map_nsid) {
            cudaFree(gch->ns_map_nsid);
            gch->ns_map_nsid = NULL;
        }
        if (gch->ns_map_lba_size) {
            cudaFree(gch->ns_map_lba_size);
            gch->ns_map_lba_size = NULL;
        }
        gch->ns_map_cap = 0;
        gch->ns_map_count = 0;
        if (gch->data_buddy.bitmap_l0) {
            cudaFree(gch->data_buddy.bitmap_l0);
            gch->data_buddy.bitmap_l0 = NULL;
        }
        if (gch->data_buddy.bitmap_l1) {
            cudaFree(gch->data_buddy.bitmap_l1);
            gch->data_buddy.bitmap_l1 = NULL;
        }
        if (gch->data_buddy.bitmap_l2) {
            cudaFree(gch->data_buddy.bitmap_l2);
            gch->data_buddy.bitmap_l2 = NULL;
        }
        if (gch->data_buddy.alloc_order) {
            cudaFree(gch->data_buddy.alloc_order);
            gch->data_buddy.alloc_order = NULL;
        }
        if (gch->data_buddy.alloc_span_blocks) {
            cudaFree(gch->data_buddy.alloc_span_blocks);
            gch->data_buddy.alloc_span_blocks = NULL;
        }
        if (gch->req_state.req_by_cid) {
            cudaFree(gch->req_state.req_by_cid);
            gch->req_state.req_by_cid = NULL;
        }
        if (gch->req_state.slot_bind_cid) {
            cudaFree(gch->req_state.slot_bind_cid);
            gch->req_state.slot_bind_cid = NULL;
        }
        if (gch->poll_state.cq_idx) {
            cudaFree(gch->poll_state.cq_idx);
            gch->poll_state.cq_idx = NULL;
        }
        gnor_free(gch);
        ch->priv = NULL;
    }
}
