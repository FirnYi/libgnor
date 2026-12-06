/* Host admin RDMA entry points. Data I/O queues must not use this path. */

#include "internal/transport/rdma.h"
#include "internal/core/queue.h"

#include <errno.h>

int gnor_rdma_admin_create_queue(struct gnor_queue *queue)
{
    if (!queue || queue->qid != 0 || queue->gpu_only) {
        return -EINVAL;
    }

    return gnor_rdma_verbs_create_queue(queue);
}

int gnor_rdma_admin_release_queue(struct gnor_queue *queue)
{
    if (!queue || queue->qid != 0 || queue->gpu_only) {
        return -EINVAL;
    }

    return gnor_rdma_verbs_release_queue(queue);
}

int gnor_rdma_admin_restart_queue(struct gnor_queue *queue)
{
    if (!queue || queue->qid != 0 || queue->gpu_only) {
        return -EINVAL;
    }

    return gnor_rdma_verbs_restart_queue(queue);
}
