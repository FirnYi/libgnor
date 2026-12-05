/*
 * RDMA transport - common dispatcher.
 * Routes qid 0 to host admin Verbs, and data queues to CPU Verbs or GPU DOCA.
 */

#include "internal/nvme-rdma-internal.h"
#include "internal/nvmf-private.h"

#include <errno.h>

int nvmf_rdma_get_qp_cq(struct nvmf_queue *queue, void **qp, void **cq)
{
    struct nvmf_rdma_queue *rdma_queue;

    if (!queue || !queue->priv || !qp || !cq) {
        return -EINVAL;
    }

    /* DOCA/GPU path has no Verbs QP/CQ */
    if (queue->gpu_only) {
        return -ENOTSUP;
    }

    rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    *qp = rdma_queue->qp;
    *cq = rdma_queue->cq;

    return 0;
}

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

int nvmf_rdma_get_pd(struct nvmf_queue *queue, void **pd)
{
    struct nvmf_rdma_queue *rdma_queue;

    if (!queue || !queue->priv || !pd) {
        return -EINVAL;
    }

    if (queue->gpu_only) {
        return -ENOTSUP;
    }

    rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    *pd = rdma_queue->pd;

    return 0;
}

static int nvmf_rdma_create_queue(struct nvmf_queue *queue)
{
    if (queue->qid == 0) {
        return nvmf_rdma_admin_create_queue(queue);
    }

    if (queue->gpu_only) {
        return nvmf_rdma_doca_create_queue(queue, &queue->priv);
    }

    return nvmf_rdma_cpu_create_queue(queue);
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

    return nvmf_rdma_verbs_release_queue(queue);
}

static int nvmf_rdma_restart_queue(struct nvmf_queue *queue)
{
    if (queue->qid == 0) {
        return nvmf_rdma_admin_restart_queue(queue);
    }

    if (queue->gpu_only) {
        nvmf_rdma_doca_release_queue(queue->priv);
        queue->priv = NULL;
        return nvmf_rdma_doca_create_queue(queue, &queue->priv);
    }

    return nvmf_rdma_verbs_restart_queue(queue);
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
