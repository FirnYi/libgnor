#ifndef LIBGNOR_TRANSPORT_TRANSPORT_H
#define LIBGNOR_TRANSPORT_TRANSPORT_H

#include "internal/util/list.h"
#include <sys/uio.h>

struct gnor_queue;
struct gnor_request;

/*
 * Internal transport identifiers used for fast selection without string
 * comparisons. These are separate from NVMe discovery TRTYPE values.
 */
enum gnor_transport_type {
    GNOR_TRANSPORT_INVALID = 0,
    GNOR_TRANSPORT_RDMA = 1,
    GNOR_TRANSPORT_MAX,
};

typedef void *gnor_transport_ctrl_t;

struct gnor_transport_ops {
    struct list_head entry;
    const char *name;
    /* Enum identifier used for fast transport selection. */
    enum gnor_transport_type type;

    int (*ctrl_process_queue)(struct gnor_queue *queue, short revents);
    int (*create_queue)(struct gnor_queue *queue);
    int (*release_queue)(struct gnor_queue *queue);
    int (*restart_queue)(struct gnor_queue *queue);
    struct gnor_request *(*alloc_request)(struct gnor_queue *queue);
    void (*free_request)(struct gnor_request *req);
    int (*queue_request)(struct gnor_request *req, struct iovec *iovs, int iovcnt);
    int (*queue_fd)(struct gnor_queue *queue);
    int (*queue_event)(struct gnor_queue *queue);
};

int gnor_transport_register(struct gnor_transport_ops *ops);
void gnor_transport_unregister(struct gnor_transport_ops *ops);
struct gnor_transport_ops *gnor_transport_lookup(enum gnor_transport_type type);

#endif /* LIBGNOR_TRANSPORT_TRANSPORT_H */
