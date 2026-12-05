#ifndef _TRANSPORT_RDMA_INTERNAL_H_
#define _TRANSPORT_RDMA_INTERNAL_H_

#include "internal/gnor-private.h"
#include "internal/nvme.h"
#include "internal/nvme-rdma.h"
#include "internal/buddy.h"
#include "internal/slab.h"

#include <rdma/rdma_cma.h>
#include <infiniband/verbs.h>

#define COALESCED_CQE 4096
#define PAGESIZE 4096
#define GNOR_RDMA_BUDDY_PREALLOC_DIV 1

struct gnor_rdma_queue {
    struct gnor_queue *queue;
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

struct gnor_rdma_priv {
    struct nvme_command cmd;
    struct nvme_completion cqe;
    size_t data_size;
    char *data;
    /*
     * try to alloc data buffer from gnor_rdma_queue->buddy firstly.
     * if allocating fails, malloc a new buffer and setup a MR
     */
    struct ibv_mr *data_mr;
};

/* GPU path (transport-rdma_gpu.c) - used when queue->gpu_only */
struct doca_gpu_dev_rdma;
int gnor_rdma_doca_create_queue(struct gnor_queue *queue, void **priv_out);
void gnor_rdma_doca_release_queue(void *priv);
int gnor_rdma_doca_get_gpu_handle(void *priv, struct doca_gpu_dev_rdma **gpu_rdma_out);
int gnor_rdma_doca_get_devices(void *priv, void **doca_device_out, void **doca_gpu_out);

/* Get DOCA devices from queue (returns -ENOTSUP for Verbs path) */
int gnor_rdma_get_doca_devices(struct gnor_queue *queue, void **doca_device_out, void **doca_gpu_out);

/* Admin Verbs helpers (src/common/transport-rdma_verbs.c). */
int gnor_rdma_recv_cqe(struct gnor_rdma_queue *rdma_queue, struct nvme_completion *cqe);

/* Host admin entry points (qid 0 only; src/host/transport-rdma_admin.c). */
int gnor_rdma_admin_create_queue(struct gnor_queue *queue);
int gnor_rdma_admin_release_queue(struct gnor_queue *queue);
int gnor_rdma_admin_restart_queue(struct gnor_queue *queue);

/* Verbs lifecycle, restricted to the host admin queue. */
int gnor_rdma_verbs_create_queue(struct gnor_queue *queue);
int gnor_rdma_verbs_release_queue(struct gnor_queue *queue);
int gnor_rdma_verbs_restart_queue(struct gnor_queue *queue);

/* Admin request/completion handling (src/common/transport-rdma_verbs.c). */
struct gnor_request *gnor_rdma_alloc_request(struct gnor_queue *queue);
void gnor_rdma_free_request(struct gnor_request *req);
int gnor_rdma_queue_request(struct gnor_request *req, struct iovec *iovs, int iovcnt);
int gnor_rdma_queue_event(struct gnor_queue *queue);
int gnor_rdma_cq_event_handler(struct gnor_queue *queue, struct gnor_rdma_queue *rdma_queue);
int gnor_rdma_cq_event(struct gnor_queue *queue, short revents);
int gnor_rdma_process_queue(struct gnor_queue *queue, short revents);

#endif /* _TRANSPORT_RDMA_INTERNAL_H_ */
