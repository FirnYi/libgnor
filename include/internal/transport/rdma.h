#ifndef LIBGNOR_TRANSPORT_RDMA_H
#define LIBGNOR_TRANSPORT_RDMA_H

#include <sys/uio.h>

struct gnor_queue;
struct gnor_request;
struct gnor_rdma_queue;
struct nvme_completion;

#define GNOR_RDMA_BUDDY_PREALLOC_DIV 1

void gnor_transport_rdma_init(void);
int gnor_rdma_get_gpu_handle(struct gnor_queue *queue, void **gpu_rdma_out);

/* GPU path (doca.c) - used when queue->gpu_only */
struct doca_gpu_dev_rdma;
int gnor_rdma_doca_create_queue(struct gnor_queue *queue, void **priv_out);
void gnor_rdma_doca_release_queue(void *priv);
int gnor_rdma_doca_get_gpu_handle(void *priv, struct doca_gpu_dev_rdma **gpu_rdma_out);
int gnor_rdma_doca_get_devices(void *priv, void **doca_device_out, void **doca_gpu_out);

/* Get DOCA devices from queue (returns -ENOTSUP for Verbs path) */
int gnor_rdma_get_doca_devices(struct gnor_queue *queue, void **doca_device_out, void **doca_gpu_out);

/* Admin Verbs helpers (src/transport/rdma/verbs.c). */
int gnor_rdma_recv_cqe(struct gnor_rdma_queue *rdma_queue, struct nvme_completion *cqe);

/* Host admin entry points (qid 0 only; src/transport/rdma/admin.c). */
int gnor_rdma_admin_create_queue(struct gnor_queue *queue);
int gnor_rdma_admin_release_queue(struct gnor_queue *queue);
int gnor_rdma_admin_restart_queue(struct gnor_queue *queue);

/* Verbs lifecycle, restricted to the host admin queue. */
int gnor_rdma_verbs_create_queue(struct gnor_queue *queue);
int gnor_rdma_verbs_release_queue(struct gnor_queue *queue);
int gnor_rdma_verbs_restart_queue(struct gnor_queue *queue);

/* Admin request/completion handling (src/transport/rdma/verbs.c). */
struct gnor_request *gnor_rdma_alloc_request(struct gnor_queue *queue);
void gnor_rdma_free_request(struct gnor_request *req);
int gnor_rdma_queue_request(struct gnor_request *req, struct iovec *iovs, int iovcnt);
int gnor_rdma_queue_event(struct gnor_queue *queue);
int gnor_rdma_cq_event_handler(struct gnor_queue *queue, struct gnor_rdma_queue *rdma_queue);
int gnor_rdma_cq_event(struct gnor_queue *queue, short revents);
int gnor_rdma_process_queue(struct gnor_queue *queue, short revents);

#endif /* LIBGNOR_TRANSPORT_RDMA_H */
