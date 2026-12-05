/* Host admin RDMA entry points. Data I/O queues must not use this path. */

#include "internal/nvme-rdma-internal.h"

#include <errno.h>

int nvmf_rdma_admin_create_queue(struct nvmf_queue *queue)
{
    if (!queue || queue->qid != 0 || queue->gpu_only) {
        return -EINVAL;
    }

    return nvmf_rdma_verbs_create_queue(queue);
}

int nvmf_rdma_admin_release_queue(struct nvmf_queue *queue)
{
    if (!queue || queue->qid != 0 || queue->gpu_only) {
        return -EINVAL;
    }

    return nvmf_rdma_verbs_release_queue(queue);
}

int nvmf_rdma_admin_restart_queue(struct nvmf_queue *queue)
{
    if (!queue || queue->qid != 0 || queue->gpu_only) {
        return -EINVAL;
    }

    return nvmf_rdma_verbs_restart_queue(queue);
}
