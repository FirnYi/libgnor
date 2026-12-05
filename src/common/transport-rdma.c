/*
 * RDMA transport - common dispatcher.
 * Routes qid 0 to host admin Verbs and data queues exclusively to GPU DOCA.
 */

#include "internal/nvme-rdma-internal.h"
#include "internal/nvmf-private.h"

#include <errno.h>

int nvmf_rdma_get_gpu_handle(struct nvmf_queue *queue, void **gpu_rdma_out)
{
    if (!queue || !queue->priv || !gpu_rdma_out) {
        return -EINVAL;
    }

    if (!queue->gpu_only) {
        return -ENOTSUP;
    }

    return nvmf_rdma_doca_get_gpu_handle(queue->priv, (struct doca_gpu_dev_rdma **)gpu_rdma_out);
}

int nvmf_rdma_get_doca_devices(struct nvmf_queue *queue, void **doca_device_out, void **doca_gpu_out)
{
    if (!queue || !queue->priv || !doca_device_out || !doca_gpu_out) {
        return -EINVAL;
    }

    if (!queue->gpu_only) {
        return -ENOTSUP;
    }

    return nvmf_rdma_doca_get_devices(queue->priv, doca_device_out, doca_gpu_out);
}

static int nvmf_rdma_create_queue(struct nvmf_queue *queue)
{
    if (queue->qid == 0) {
        return nvmf_rdma_admin_create_queue(queue);
    }

    if (queue->gpu_only) {
        return nvmf_rdma_doca_create_queue(queue, &queue->priv);
    }

    return -ENOTSUP;
}

static int nvmf_rdma_release_queue(struct nvmf_queue *queue)
{
    if (queue->qid == 0) {
        return nvmf_rdma_admin_release_queue(queue);
    }

    if (queue->gpu_only) {
        nvmf_rdma_doca_release_queue(queue->priv);
        queue->priv = NULL;
        return 0;
    }

    return -ENOTSUP;
}

static int nvmf_rdma_restart_queue(struct nvmf_queue *queue)
{
    if (queue->qid == 0) {
        return nvmf_rdma_admin_restart_queue(queue);
    }

    /* Recreating a QP would invalidate descriptors still held by GPU kernels. */
    return -ENOTSUP;
}

static struct nvmf_transport_ops nvmf_rdma_ops = {
    .name = "rdma",
    .type = NVMF_TRANSPORT_RDMA,
    .ctrl_process_queue = nvmf_rdma_process_queue,
    .create_queue = nvmf_rdma_create_queue,
    .release_queue = nvmf_rdma_release_queue,
    .restart_queue = nvmf_rdma_restart_queue,
    .alloc_request = nvmf_rdma_alloc_request,
    .free_request = nvmf_rdma_free_request,
    .queue_request = nvmf_rdma_queue_request,
    .queue_event = nvmf_rdma_queue_event,
};

void nvmf_transport_rdma_init(void)
{
    nvmf_transport_register(&nvmf_rdma_ops);
}
