#ifndef LIBGNOR_TRANSPORT_RDMA_VERBS_H
#define LIBGNOR_TRANSPORT_RDMA_VERBS_H

#include "internal/transport/rdma.h"
#include "internal/protocol/nvme.h"
#include "internal/protocol/nvme_rdma.h"
#include "internal/util/buddy.h"
#include "internal/util/slab.h"
#include <rdma/rdma_cma.h>
#include <infiniband/verbs.h>

#define COALESCED_CQE 4096
#define PAGESIZE 4096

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

#endif /* LIBGNOR_TRANSPORT_RDMA_VERBS_H */
