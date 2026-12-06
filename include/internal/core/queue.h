#ifndef LIBGNOR_CORE_QUEUE_H
#define LIBGNOR_CORE_QUEUE_H

#include "internal/util/types.h"
#include "internal/util/list.h"
#include "internal/util/llist.h"
#include "internal/util/slab.h"
#include <pthread.h>

struct gnor_ctrl;

#define QUEUE_STATE_UNINITIALIZED 0
#define QUEUE_STATE_READY 1
#define QUEUE_STATE_IDLE 2
#define QUEUE_STATE_RUNNING 3
#define QUEUE_STATE_DYING 4
#define QUEUE_STATE_EXIT 5
#define QUEUE_STATE_ERROR 99

struct gnor_queue {
    struct gnor_ctrl *ctrl;
    void *priv;
    __u32 qsize;
    __u16 qid;
    bool gpu_only;
    int nr_inflight;
    /* maintained by queue thread */
    unsigned char state;
    /* Stop the host admin worker. */
    bool should_stop;

    /* list for pfds */
    struct list_head pfds;

    /* Only qid 0 has a host worker; GPU I/O queues are device-driven. */
    pthread_t thread;
    bool thread_started;
    /* eventfd to kick queue */
    int eventfd;
    /* double linked list for timer events */
    struct list_head timers;
    /* lockless list for pending works, thread call function */
    struct llist_head works;

    /* lockless list for queueing requests, insert request to queue */
    struct llist_head queueing;
    /* prepare to process */
    struct llist_node *pending;
    /* double linked list for inflight request */
    struct list_head inflight;
    /* double linked list for retransfer request during re-connect */
    struct list_head retransfer;

    /* gnor_request slab */
    slab_t slab_req;
};

int gnor_queue_init(struct gnor_queue *queue, struct gnor_ctrl *ctrl, unsigned int qid);
int gnor_queue_release(struct gnor_queue *queue);
int gnor_queue_teardown(struct gnor_queue *queue);
int gnor_queue_restart(struct gnor_queue *queue);

static inline int gnor_queue_state_get(struct gnor_queue *queue)
{
    return __atomic_load_n(&queue->state, __ATOMIC_SEQ_CST);
}

static inline void gnor_queue_state_set(struct gnor_queue *queue, int val)
{
    __atomic_store_n(&queue->state, val, __ATOMIC_SEQ_CST);
}

#endif /* LIBGNOR_CORE_QUEUE_H */
