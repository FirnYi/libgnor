/*
 * RDMA transport - common dispatcher.
 * Routes qid 0 to host admin Verbs and data queues exclusively to GPU DOCA.
 */

#include "internal/transport/rdma.h"
#include "internal/transport/transport.h"
#include "internal/core/queue.h"

#include <errno.h>

int gnor_rdma_get_gpu_handle(struct gnor_queue *queue, void **gpu_rdma_out)
{
    if (!queue || !queue->priv || !gpu_rdma_out) {
        return -EINVAL;
    }

    if (!queue->gpu_only) {
        return -ENOTSUP;
    }

    return gnor_rdma_doca_get_gpu_handle(queue->priv, (struct doca_gpu_dev_rdma **)gpu_rdma_out);
}

int gnor_rdma_get_doca_devices(struct gnor_queue *queue, void **doca_device_out, void **doca_gpu_out)
{
    if (!queue || !queue->priv || !doca_device_out || !doca_gpu_out) {
        return -EINVAL;
    }

    if (!queue->gpu_only) {
        return -ENOTSUP;
    }

    return gnor_rdma_doca_get_devices(queue->priv, doca_device_out, doca_gpu_out);
}

static int gnor_rdma_create_queue(struct gnor_queue *queue)
{
    if (queue->qid == 0) {
        return gnor_rdma_admin_create_queue(queue);
    }

    if (queue->gpu_only) {
        return gnor_rdma_doca_create_queue(queue, &queue->priv);
    }

    return -ENOTSUP;
}

static int gnor_rdma_release_queue(struct gnor_queue *queue)
{
    if (queue->qid == 0) {
        return gnor_rdma_admin_release_queue(queue);
    }

    if (queue->gpu_only) {
        gnor_rdma_doca_release_queue(queue->priv);
        queue->priv = NULL;
        return 0;
    }

    return -ENOTSUP;
}

static int gnor_rdma_restart_queue(struct gnor_queue *queue)
{
    if (queue->qid == 0) {
        return gnor_rdma_admin_restart_queue(queue);
    }

    /* Recreating a QP would invalidate descriptors still held by GPU kernels. */
    return -ENOTSUP;
}

static struct gnor_transport_ops gnor_rdma_ops = {
    .name = "rdma",
    .type = GNOR_TRANSPORT_RDMA,
    .ctrl_process_queue = gnor_rdma_process_queue,
    .create_queue = gnor_rdma_create_queue,
    .release_queue = gnor_rdma_release_queue,
    .restart_queue = gnor_rdma_restart_queue,
    .alloc_request = gnor_rdma_alloc_request,
    .free_request = gnor_rdma_free_request,
    .queue_request = gnor_rdma_queue_request,
    .queue_event = gnor_rdma_queue_event,
};

void gnor_transport_rdma_init(void)
{
    gnor_transport_register(&gnor_rdma_ops);
}
