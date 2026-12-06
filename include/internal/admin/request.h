#ifndef LIBGNOR_ADMIN_REQUEST_H
#define LIBGNOR_ADMIN_REQUEST_H

#include "internal/core/ctrl.h"
#include "internal/core/queue.h"
#include "internal/transport/transport.h"
#include "internal/util/utils.h"
#include <sys/uio.h>

struct nvme_command;
struct nvme_completion;

#define REQ_ALLOCATED 0
#define REQ_QUEUED 1
#define REQ_GRABED 2
#define REQ_POST_SEND 3
#define REQ_WC_RECV 4
#define REQ_COMPLETE 5
#define REQ_DONE 6
#define REQ_STATE_MAX 7

struct gnor_request {
    /* Host admin request; data I/O requests live on the GPU. */
    struct gnor_queue *queue;

    /* nvme cmd & cqe */
    struct nvme_command *cmd;
    struct nvme_completion *cqe;

    int timeout;

    __u16 tag;

    /* does request finish? */
    bool done;

    /* for queueing/pending/complete state */
    struct llist_node llist;

    /* for inflight/retransfer state */
    struct list_head node;

    /* cb: callback function used by libgnor */
    void (*cb)(struct gnor_request *req, void *opaque);
    void *opaque;
    /* Internal admin completion callback (keep-alive). */
    void (*ucb)(__u16 status, void *opaque);
    void *uopaque;

    /* private data used by transport */
    void *priv;

    /* io vectors for user */
    int iovcnt; /* total iov count */
    struct iovec *iovs;

#ifdef LAT_DEBUG
    unsigned long lat_debug[REQ_STATE_MAX];
#endif
};

#ifdef LAT_DEBUG
static inline void gnor_request_set_lat(struct gnor_request *req, int state)
{
    req->lat_debug[state] = gnor_now_us();
}
#else
static inline void gnor_request_set_lat(struct gnor_request *req, int state)
{
}
#endif

static inline void gnor_req_set_done(struct gnor_request *req, bool done)
{
    __atomic_store_n(&req->done, done, __ATOMIC_SEQ_CST);
}

static inline struct gnor_request *gnor_ctrl_alloc_request(struct gnor_ctrl *ctrl,
                                                           struct gnor_queue *queue)
{
    struct gnor_request *req = ctrl->transport_ops->alloc_request(queue);

    if (req) {
        queue->nr_inflight++;
        gnor_request_set_lat(req, REQ_ALLOCATED);
    }

    return req;
}

static inline void gnor_ctrl_free_request(struct gnor_ctrl *ctrl, struct gnor_request *req)
{
    --req->queue->nr_inflight;
    ctrl->transport_ops->free_request(req);
}

#endif /* LIBGNOR_ADMIN_REQUEST_H */
