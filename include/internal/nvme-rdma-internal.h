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
#define NVMF_RDMA_BUDDY_PREALLOC_MUL 4

static inline unsigned int nvmf_roundup_pow2(unsigned int v)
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

    size_t cmnd_capsule_len;

    slab_t slab_priv;
    struct ibv_mr *cmd_mr;

    buddy_t buddy;
    struct ibv_mr *data_mr;

    /* Track externally allocated registered buffers for zero-copy I/O. */
    struct list_head mem_list;
    pthread_mutex_t mem_lock;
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
    /*
     * data_external indicates the buffer comes from nvmf_mem_alloc() and is
     * already registered, so the transport must not allocate/free or copy it.
     */
    bool data_external;
};

struct nvmf_rdma_mem {
    struct list_head node;
    void *addr;
    size_t len;
    struct ibv_mr *mr;
    bool externally_registered;
};

/* GPU path (transport-rdma_gpu.c) - used when queue->gpu_only */
struct doca_gpu_dev_rdma;
int nvmf_rdma_doca_create_queue(struct nvmf_queue *queue, void **priv_out);
void nvmf_rdma_doca_release_queue(void *priv);
int nvmf_rdma_doca_get_gpu_handle(void *priv, struct doca_gpu_dev_rdma **gpu_rdma_out);
int nvmf_rdma_doca_get_devices(void *priv, void **doca_device_out, void **doca_gpu_out);

/* Get DOCA devices from queue (returns -ENOTSUP for Verbs path) */
int nvmf_rdma_get_doca_devices(struct nvmf_queue *queue, void **doca_device_out, void **doca_gpu_out);

/* Shared Verbs helpers (src/common/transport-rdma_verbs.c). */
int nvmf_rdma_recv_cqe(struct nvmf_rdma_queue *rdma_queue, struct nvme_completion *cqe);
void *nvmf_rdma_mem_alloc(struct nvmf_queue *queue, size_t size);
int nvmf_rdma_mem_free(struct nvmf_queue *queue, void *addr);
bool nvmf_rdma_mem_matches(struct nvmf_queue *queue, void *addr, size_t len);
int nvmf_rdma_mem_register_ptr(struct nvmf_queue *queue, void *addr, size_t len, void **handle_out);
int nvmf_rdma_mem_unregister_ptr(struct nvmf_queue *queue, void *handle);
bool nvmf_rdma_mem_lookup(struct nvmf_queue *queue, void *addr, size_t len, void **mr_out);
int nvmf_rdma_get_qp_cq(struct nvmf_queue *queue, void **qp, void **cq);
int nvmf_rdma_get_pd(struct nvmf_queue *queue, void **pd);
int nvmf_rdma_shrink_for_gpu(struct nvmf_queue *queue);

/* Host admin entry points (qid 0 only; src/host/transport-rdma_admin.c). */
int nvmf_rdma_admin_create_queue(struct nvmf_queue *queue);
int nvmf_rdma_admin_release_queue(struct nvmf_queue *queue);
int nvmf_rdma_admin_restart_queue(struct nvmf_queue *queue);

/* CPU data queue entry point (qid >= 1; src/cpu/transport-rdma_cpu.c). */
int nvmf_rdma_cpu_create_queue(struct nvmf_queue *queue);

/* Shared Verbs lifecycle. Callers select capsule size, depth and buffer pages. */
int nvmf_rdma_verbs_create_queue(struct nvmf_queue *queue, size_t capsule_len,
                                int qsize, int pages);
int nvmf_rdma_verbs_release_queue(struct nvmf_queue *queue);
int nvmf_rdma_verbs_restart_queue(struct nvmf_queue *queue);

/* Shared host request/completion handling (src/common/transport-rdma_verbs.c). */
struct nvmf_request *nvmf_rdma_alloc_request(struct nvmf_queue *queue);
void nvmf_rdma_free_request(struct nvmf_request *req);
int nvmf_rdma_queue_request(struct nvmf_request *req, struct iovec *iovs, int iovcnt);
int nvmf_rdma_queue_fd(struct nvmf_queue *queue);
int nvmf_rdma_queue_event(struct nvmf_queue *queue);
int nvmf_rdma_cq_event_handler(struct nvmf_queue *queue, struct nvmf_rdma_queue *rdma_queue);
int nvmf_rdma_cq_event(struct nvmf_queue *queue, short revents);
int nvmf_rdma_process_queue(struct nvmf_queue *queue, short revents);

#endif /* _TRANSPORT_RDMA_INTERNAL_H_ */
