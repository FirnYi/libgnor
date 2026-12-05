/* Shared queue lifecycle, host event loop and request scheduling. */

#include "internal/gnor-private.h"
#include "internal/utils.h"
#include "internal/log.h"

#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

__u16 gnor_queue_req_get_tag(struct gnor_request *req)
{
    struct gnor_queue *queue = req->queue;
    __u16 index = slab_index(queue->slab_req, req);

    return queue->qid * GNOR_MAX_QUEUE_SIZE + index;
}

struct gnor_request *gnor_queue_req_by_tag(struct gnor_queue *queue, __u16 tag)
{
    struct gnor_request *req = NULL;

    list_for_each_entry (req, &queue->inflight, node) {
        if (req->tag == tag) {
            return req;
        }
    }

    return NULL;
}

static inline void gnor_queue_kick(struct gnor_queue *queue)
{
    uint64_t u = 1;

    if (!queue->thread_started) {
        return;
    }

    /* kick queue thread if running in idle state */
    if (gnor_queue_state_get(queue) == QUEUE_STATE_RUNNING) {
        return;
    }

    if (write(queue->eventfd, &u, sizeof(u)) < 0) {
        log_error("queue[%d]kick failed, %m\n", queue->qid);
    }
}

int gnor_queue_req(struct gnor_queue *queue, struct gnor_request *req)
{
    bool queued = !!llist_add(&req->llist, &queue->queueing);

    gnor_request_set_lat(req, REQ_QUEUED);
    if (queued) {
        return 0;
    }

    gnor_queue_kick(queue);

    return 0;
}

struct gnor_request *gnor_queue_grab_req(struct gnor_queue *queue)
{
    struct llist_node *node;
    struct gnor_request *req;

retry:
    if (queue->pending) {
        node = queue->pending;
        queue->pending = llist_next(queue->pending);
        llist_node_init(node);
        req = container_of(node, struct gnor_request, llist);
        gnor_request_set_lat(req, REQ_GRABED);
        return req;
    }

    /* fetch batch requests from queueing list */
    if (!llist_empty(&queue->queueing)) {
        queue->pending = llist_del_all(&queue->queueing);
        goto retry;
    }

    return NULL;
}

static int gnor_queue_handle_event(struct gnor_queue *queue, short event)
{
    struct llist_node *works;
    struct gnor_queue_work *work, *tmp;
    uint64_t u = 0;

    log_trace();
    /* clear eventfd */
    read(queue->eventfd, &u, sizeof(u));

    works = llist_del_all(&queue->works);
    llist_for_each_entry_safe (work, tmp, works, node) {
        work->retval = work->func(work->arg);

        pthread_mutex_lock(&work->mutex);
        work->done = true;
        pthread_mutex_unlock(&work->mutex);
        pthread_cond_signal(&work->wait);
    }

    return 0;
}

static int gnor_queue_handle_io(struct gnor_queue *queue, short revents)
{
    return queue->ctrl->transport_ops->ctrl_process_queue(queue, revents);
}

int gnor_queue_timer_new(struct gnor_queue *queue,
                         void (*func)(struct gnor_queue_timer *timer, void *arg), void *arg,
                         uint64_t timeout_ms)
{
    uint64_t now = gnor_now_ms();
    struct gnor_queue_timer *timer;

    log_trace();
    timer = (struct gnor_queue_timer *)gnor_calloc(1, sizeof(*timer));
    assert(timer);

    timer->func = func;
    timer->arg = arg;
    timer->expired = now + timeout_ms;

    list_add_tail(&timer->node, &queue->timers);

    return 0;
}

void gnor_queue_timer_mod(struct gnor_queue_timer *timer, uint64_t timeout_ms)
{
    uint64_t now = gnor_now_ms();

    timer->expired = now + timeout_ms;
}

static void gnor_queue_handle_timer(struct gnor_queue *queue)
{
    struct gnor_queue_timer *timer, *tmp;
    uint64_t now = gnor_now_ms();

    log_trace();
    list_for_each_entry_safe (timer, tmp, &queue->timers, node) {
        if (now <= timer->expired) {
            continue;
        }

        timer->func(timer, timer->arg);

        if (now >= timer->expired) {
            list_del(&timer->node);
            gnor_free(timer);
        }
    }
}

static void gnor_queue_clear_timer(struct gnor_queue *queue)
{
    struct gnor_queue_timer *timer, *tmp;

    log_trace();
    list_for_each_entry_safe (timer, tmp, &queue->timers, node) {
        list_del(&timer->node);
        gnor_free(timer);
    }
}

int gnor_queue_set_error(void *arg)
{
    struct gnor_queue *queue = (struct gnor_queue *)arg;
    struct gnor_pfd *pfd, *tmp;

    log_debug("queue[%d]set error state\n", queue->qid);
    gnor_queue_state_set(queue, QUEUE_STATE_ERROR);

    /* clear all pfds, re-set control event */
    list_for_each_entry_safe (pfd, tmp, &queue->pfds, node) {
        if (pfd->pfd.fd == queue->eventfd) {
            continue;
        }

        log_debug("queue[%d]remove pfd fd[%d]\n", queue->qid, pfd->pfd.fd);
        list_del(&pfd->node);
        gnor_free(pfd);
    }

    return 0;
}

void gnor_queue_retransfer_save(struct gnor_queue *queue)
{
    struct gnor_request *req, *tmp;

    log_debug("queue[%d]save request, nr_inflight %d\n", queue->qid, queue->nr_inflight);
    list_for_each_entry_safe (req, tmp, &queue->inflight, node) {
        list_del(&req->node);
        list_add_tail(&req->node, &queue->retransfer);
        req->tag = 0;
    }

    while ((req = gnor_queue_grab_req(queue)) != NULL) {
        list_add_tail(&req->node, &queue->retransfer);
        req->tag = 0;
    }
}

void gnor_queue_retransfer_restore(struct gnor_queue *queue)
{
    struct gnor_request *req, *tmp;

    log_debug("queue[%d]restore request, nr_inflight %d\n", queue->qid, queue->nr_inflight);
    list_for_each_entry_safe (req, tmp, &queue->retransfer, node) {
        list_del(&req->node);
        llist_add(&req->llist, &queue->queueing);
    }
}

int gnor_queue_init(struct gnor_queue *queue, struct gnor_ctrl *ctrl, unsigned int qid)
{
    int efd;

    queue->ctrl = ctrl;
    queue->qid = qid;
    queue->gpu_only = (qid != 0);
    queue->state = QUEUE_STATE_UNINITIALIZED;
    queue->thread_started = false;
    queue->should_stop = false;

    efd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (efd < 0) {
        return efd;
    }

    queue->eventfd = efd;
    INIT_LIST_HEAD(&queue->pfds);
    INIT_LIST_HEAD(&queue->timers);
    llist_head_init(&queue->works);
    llist_head_init(&queue->queueing);
    queue->pending = NULL;
    INIT_LIST_HEAD(&queue->inflight);
    INIT_LIST_HEAD(&queue->retransfer);

    /* start kato timer on admin queue */
    if (qid == 0) {
        gnor_admin_queue_init(queue);
    }

    return 0;
}

int gnor_queue_release(struct gnor_queue *queue)
{
    if (queue->thread_started) {
        pthread_join(queue->thread, NULL);
    } else if (queue->eventfd >= 0) {
        close(queue->eventfd);
        queue->eventfd = -1;
    }
    return 0;
}

static void gnor_queue_thread_setname(struct gnor_queue *queue)
{
    struct gnor_ctrl *ctrl = queue->ctrl;
    char name[16] = {0};
    int len, offset = 0;

    /*
     * set thread name
     * gnor-SHORTNQN[last 7 bytes of NQN]-QID[2 bytes]
     */
#define SHORTNQNLEN 7
    len = strlen(ctrl->opts->trnqn);
    if (len >= SHORTNQNLEN) {
        offset = len - SHORTNQNLEN;
    }

    snprintf(name, sizeof(name) - 1, "gnor-%7s-%d", ctrl->opts->trnqn + offset, queue->qid);
    pthread_setname_np(pthread_self(), name);
}

int gnor_queue_teardown(struct gnor_queue *queue)
{
    /* stop IO firstly */
    queue->ctrl->transport_ops->release_queue(queue);

    gnor_queue_clear_timer(queue);
    queue->should_stop = true;

    return 0;
}

int gnor_queue_restart(struct gnor_queue *queue)
{
    queue->should_stop = false;
    gnor_queue_state_set(queue, QUEUE_STATE_UNINITIALIZED);

    return queue->ctrl->transport_ops->restart_queue(queue);
}

int gnor_queue_set_event(struct gnor_queue *queue, int fd,
                         int (*pollin_cb)(struct gnor_queue *queue, short event),
                         int (*pollout_cb)(struct gnor_queue *queue, short event))
{
    struct gnor_pfd *pfd;
    short events = POLLHUP | POLLERR;
    bool set = pollin_cb || pollout_cb;

    list_for_each_entry (pfd, &queue->pfds, node) {
        if (pfd->pfd.fd == fd) {
            break;
        }
    }

    events = pollin_cb ? POLLIN : 0;
    events |= pollout_cb ? POLLOUT : 0;

    /* not found */
    if (&pfd->node == &queue->pfds) {
        if (!set) {
            return -ENODEV;
        }

        pfd = gnor_calloc(1, sizeof(*pfd));
        pfd->pfd.fd = fd;
        pfd->pfd.events = events;
        pfd->pfd.revents = 0;
        pfd->pollin_cb = pollin_cb;
        pfd->pollout_cb = pollout_cb;

        list_add_tail(&pfd->node, &queue->pfds);
    } else {
        if (!set) {
            list_del(&pfd->node);
            gnor_free(pfd);

            return 0;
        }

        pfd->pfd.events = events;
        pfd->pfd.revents = 0;
        pfd->pollin_cb = pollin_cb;
        pfd->pollout_cb = pollout_cb;
    }

    return 0;
}

static bool gnor_queue_should_stop(struct gnor_queue *queue)
{
    return queue->should_stop;
}

static void gnor_queue_pollfds(struct gnor_queue *queue)
{
    struct gnor_pfd *pfd;
    struct pollfd pfds[PFDMAX], *dstpfd;
    struct gnor_ctrl *ctrl = queue->ctrl;
    int timeout_ms = (int)ctrl->opts->queue_poll_timeout_ms;
    int ret, i, nr_pfds;

    log_trace();

    /* try to send all pending requests */
    if (!gnor_queue_is_idle(queue)) {
        gnor_queue_handle_io(queue, POLLOUT);
    }
    if (ctrl->opts->rdma_busy_poll && timeout_ms > 0) {
        timeout_ms = 0;
    }
    if (ctrl->opts->rdma_busy_poll && ctrl->transport_ops->queue_event) {
        ctrl->transport_ops->queue_event(queue);
    }

    nr_pfds = 0;
    memset(pfds, 0x00, sizeof(pfds));
    list_for_each_entry (pfd, &queue->pfds, node) {
        dstpfd = &pfds[nr_pfds++];
        *dstpfd = pfd->pfd;
    }

    gnor_queue_state_set(queue, QUEUE_STATE_IDLE);
    ret = poll(pfds, nr_pfds, timeout_ms);
    if (ret < 0) {
        assert(errno == EINTR);
        log_error("queue[%d] poll error: %m", queue->qid);
        gnor_queue_state_set(queue, QUEUE_STATE_RUNNING);
        gnor_queue_handle_timer(queue);
        return;
    }

    /* let's run! */
    gnor_queue_state_set(queue, QUEUE_STATE_RUNNING);

    for (i = 0; i < nr_pfds; i++) {
        dstpfd = &pfds[i];

        if ((dstpfd->revents & POLLHUP) || (dstpfd->revents & POLLERR)) {
            gnor_queue_set_error(queue);
            break;
        }

        list_for_each_entry (pfd, &queue->pfds, node) {
            if (pfd->pfd.fd == dstpfd->fd) {
                break;
            }
        }

        /* always check POLLIN event */
        if (pfd->pollin_cb) {
            pfd->pollin_cb(queue, POLLIN);
        }

        if (unlikely(gnor_queue_should_stop(queue))) {
            break;
        }

        if ((dstpfd->revents & POLLOUT) && pfd->pollout_cb) {
            pfd->pollout_cb(queue, POLLOUT);
        }

        if (unlikely(gnor_queue_state_get(queue) == QUEUE_STATE_ERROR)) {
            break;
        }
    }

    gnor_queue_handle_timer(queue);
}

/* sync API, this API can be called only from queue thread context */
int gnor_queue_do_req(struct gnor_request *req)
{
    struct gnor_queue *queue = req->queue;
    unsigned long start = gnor_now_ms(), now;
    unsigned long timeout = req->timeout;

    log_trace();
    while (true) {
        gnor_queue_pollfds(queue);
        if (req->done) {
            return 0;
        }

        if (!req->timeout) {
            continue;
        }

        now = gnor_now_ms();
        if (now - start < timeout) {
            continue;
        } else {
            return -ETIME;
        }
    };

    return 0;
}

/* sync API, this API can be called only from queue thread context */
int gnor_queue_wait_state(struct gnor_queue *queue, int state, int timeout_ms)
{
    unsigned long start = gnor_now_ms(), now;

    log_trace();
    while (true) {
        gnor_queue_pollfds(queue);
        if (queue->state == state) {
            return 0;
        }

        now = gnor_now_ms();
        if (now - start < timeout_ms) {
            continue;
        } else {
            return -ETIME;
        }
    };

    return 0;
}

static void *gnor_queue_thread(void *arg)
{
    struct gnor_queue *queue = (struct gnor_queue *)arg;
    gnor_queue_thread_setname(queue);

    log_trace();
    /* always initilize event controll fd */
    gnor_queue_set_event(queue, queue->eventfd, gnor_queue_handle_event, NULL);

    do {
        gnor_queue_pollfds(queue);

        log_trace();
    } while (!gnor_queue_should_stop(queue));

    log_debug("queue[%d]dying\n", queue->qid);
    gnor_queue_set_event(queue, queue->eventfd, NULL, NULL);
    close(queue->eventfd);

    return NULL;
}

int gnor_queue_thread_start(struct gnor_queue *queue)
{
    int ret;

    if (!queue || queue->qid != 0 || queue->gpu_only) {
        return -ENOTSUP;
    }
    ret = pthread_create(&queue->thread, NULL, gnor_queue_thread, queue);
    if (ret == 0) {
        queue->thread_started = true;
    }
    return ret;
}

int gnor_queue_call_function(struct gnor_queue *queue, int (*func)(void *arg), void *arg)
{
    struct gnor_queue_work work;

    if (!queue->thread_started) {
        return func(arg);
    }

    llist_node_init(&work.node);
    work.func = func;
    work.arg = arg;
    work.retval = 0;
    work.done = false;
    pthread_cond_init(&work.wait, NULL);
    pthread_mutex_init(&work.mutex, NULL);

    /* queue a work and try to kick target queue thread */
    llist_add(&work.node, &queue->works);
    gnor_queue_kick(queue);

    pthread_mutex_lock(&work.mutex);
    while (!work.done) {
        pthread_cond_wait(&work.wait, &work.mutex);
    }
    pthread_mutex_unlock(&work.mutex);

    return work.retval;
}
