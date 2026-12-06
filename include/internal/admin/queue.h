#ifndef LIBGNOR_ADMIN_QUEUE_H
#define LIBGNOR_ADMIN_QUEUE_H

#include "internal/core/queue.h"
#include "internal/admin/request.h"
#include <poll.h>

struct gnor_queue_work {
    struct llist_node node;
    int (*func)(void *arg);
    void *arg;
    int retval;
    bool done;
    pthread_cond_t wait;
    pthread_mutex_t mutex;
};

struct gnor_queue_timer {
    struct list_head node;
    void (*func)(struct gnor_queue_timer *timer, void *arg);
    void *arg;
    __u64 expired;
};

struct gnor_pfd {
    struct list_head node;
    struct pollfd pfd;
    int (*pollin_cb)(struct gnor_queue *queue, short event);
    int (*pollout_cb)(struct gnor_queue *queue, short event);
};

#define PFDMAX 3

void gnor_admin_queue_init(struct gnor_queue *queue);
int gnor_queue_thread_start(struct gnor_queue *queue);
int gnor_queue_timer_new(struct gnor_queue *queue,
                         void (*func)(struct gnor_queue_timer *timer, void *arg), void *arg,
                         uint64_t timeout_ms);
void gnor_queue_timer_mod(struct gnor_queue_timer *timer, uint64_t timeout_ms);
int gnor_queue_call_function(struct gnor_queue *queue, int (*func)(void *arg), void *arg);
__u16 gnor_queue_req_get_tag(struct gnor_request *req);
struct gnor_request *gnor_queue_req_by_tag(struct gnor_queue *queue, __u16 tag);
struct gnor_request *gnor_queue_grab_req(struct gnor_queue *queue);
int gnor_queue_req(struct gnor_queue *queue, struct gnor_request *req);
int gnor_queue_do_req(struct gnor_request *req);
int gnor_queue_wait_state(struct gnor_queue *queue, int state, int timeout_ms);
int gnor_queue_set_event(struct gnor_queue *queue, int fd,
                         int (*pollin_cb)(struct gnor_queue *queue, short event),
                         int (*pollout_cb)(struct gnor_queue *queue, short event));
int gnor_queue_set_error(void *arg);
void gnor_queue_retransfer_save(struct gnor_queue *queue);
void gnor_queue_retransfer_restore(struct gnor_queue *queue);

/* Release timer state during queue teardown, including partial initialization. */
void gnor_admin_queue_clear_timers(struct gnor_queue *queue);

static inline bool gnor_queue_is_idle(struct gnor_queue *queue)
{
    return llist_empty(&queue->queueing) && (!__atomic_load_n(&queue->pending, __ATOMIC_SEQ_CST));
}

static inline void gnor_queue_req_inflight(struct gnor_request *req)
{
    list_add_tail(&req->node, &req->queue->inflight);
}

static inline void gnor_queue_req_finish(struct gnor_request *req)
{
    /* to make sure delete from inflight list */
    list_del_init(&req->node);
}

#endif /* LIBGNOR_ADMIN_QUEUE_H */
