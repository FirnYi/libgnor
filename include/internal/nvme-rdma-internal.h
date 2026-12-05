#ifndef _TRANSPORT_RDMA_INTERNAL_H_
#define _TRANSPORT_RDMA_INTERNAL_H_

#include "internal/nvmf-private.h"
#include "internal/nvme.h"
#include "internal/nvme-rdma.h"
#include "internal/buddy.h"
#include "internal/slab.h"

#include <rdma/rdma_cma.h>
#include <infiniband/verbs.h>

#define COALESCED_CQE 4096
#define PAGESIZE 4096
#define NVMF_RDMA_BUDDY_PREALLOC_DIV 1

struct nvmf_rdma_queue {
    struct nvmf_queue *queue;
    struct rdma_cm_id *cm_id;
    struct rdma_event_channel *cma_channel;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_comp_channel *comp_channel;
    unsigned int cq_events;
    struct ibv_mr *cqe_mr;
    struct nvme_completion *cqes;

    slab_t slab_priv;
    struct ibv_mr *cmd_mr;

    buddy_t buddy;
    struct ibv_mr *data_mr;
};

struct nvmf_rdma_priv {
    struct nvme_command cmd;
    struct nvme_completion cqe;
    size_t data_size;
    char *data;
    /*
     * try to alloc data buffer from nvmf_rdma_queue->buddy firstly.
     * if allocating fails, malloc a new buffer and setup a MR
     */
    struct ibv_mr *data_mr;
};

/* GPU path (transport-rdma_gpu.c) - used when queue->gpu_only */
struct doca_gpu_dev_rdma;
int nvmf_rdma_doca_create_queue(struct nvmf_queue *queue, void **priv_out);
void nvmf_rdma_doca_release_queue(void *priv);
int nvmf_rdma_doca_get_gpu_handle(void *priv, struct doca_gpu_dev_rdma **gpu_rdma_out);
int nvmf_rdma_doca_get_devices(void *priv, void **doca_device_out, void **doca_gpu_out);

/* Get DOCA devices from queue (returns -ENOTSUP for Verbs path) */
int nvmf_rdma_get_doca_devices(struct nvmf_queue *queue, void **doca_device_out, void **doca_gpu_out);

/* Admin Verbs helpers (src/common/transport-rdma_verbs.c). */
int nvmf_rdma_recv_cqe(struct nvmf_rdma_queue *rdma_queue, struct nvme_completion *cqe);

/* Host admin entry points (qid 0 only; src/host/transport-rdma_admin.c). */
int nvmf_rdma_admin_create_queue(struct nvmf_queue *queue);
int nvmf_rdma_admin_release_queue(struct nvmf_queue *queue);
int nvmf_rdma_admin_restart_queue(struct nvmf_queue *queue);

/* Verbs lifecycle, restricted to the host admin queue. */
int nvmf_rdma_verbs_create_queue(struct nvmf_queue *queue);
int nvmf_rdma_verbs_release_queue(struct nvmf_queue *queue);
int nvmf_rdma_verbs_restart_queue(struct nvmf_queue *queue);

/* Admin request/completion handling (src/common/transport-rdma_verbs.c). */
struct nvmf_request *nvmf_rdma_alloc_request(struct nvmf_queue *queue);
void nvmf_rdma_free_request(struct nvmf_request *req);
int nvmf_rdma_queue_request(struct nvmf_request *req, struct iovec *iovs, int iovcnt);
int nvmf_rdma_queue_event(struct nvmf_queue *queue);
int nvmf_rdma_cq_event_handler(struct nvmf_queue *queue, struct nvmf_rdma_queue *rdma_queue);
int nvmf_rdma_cq_event(struct nvmf_queue *queue, short revents);
int nvmf_rdma_process_queue(struct nvmf_queue *queue, short revents);

#endif /* _TRANSPORT_RDMA_INTERNAL_H_ */
