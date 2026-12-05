/* CPU data queue sizing. Shared Verbs mechanics live in src/common/. */

#include "internal/nvme-rdma-internal.h"

#include <errno.h>

int nvmf_rdma_cpu_create_queue(struct nvmf_queue *queue)
{
    int qsize, pages;

    if (!queue || queue->qid == 0 || queue->gpu_only) {
        return -EINVAL;
    }

    qsize = queue->ctrl->opts->qsize;
    pages = (1 << queue->ctrl->mdts) * NVMF_SECTOR_SIZE * qsize / PAGESIZE /
            NVMF_RDMA_BUDDY_PREALLOC_DIV * NVMF_RDMA_BUDDY_PREALLOC_MUL;

    return nvmf_rdma_verbs_create_queue(queue, queue->ctrl->ioccsz * 16, qsize, pages);
}
