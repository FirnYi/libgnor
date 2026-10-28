#include "internal/log.h"
#include "internal/nvmf-private.h"
#include "internal/utils.h"
#include "libnvmf/nvmf.h"

#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

int nvmf_cpu_channel_init(struct nvmf_channel *ch)
{
    struct nvmf_cpu_channel *cch;

    cch = nvmf_calloc(1, sizeof(*cch));
    if (!cch) {
        return -ENOMEM;
    }

    /* CPU channels expose an eventfd for user-space polling. */
    cch->eventfd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (cch->eventfd < 0) {
        nvmf_free(cch);
        return -errno;
    }

    if (pthread_mutex_init(&cch->process_lock, NULL) != 0) {
        close(cch->eventfd);
        nvmf_free(cch);
        return -errno;
    }

    llist_head_init(&cch->complete);

    ch->priv = cch;
    return 0;
}

void nvmf_cpu_channel_deinit(struct nvmf_channel *ch)
{
    struct nvmf_cpu_channel *cch = (struct nvmf_cpu_channel *)ch->priv;

    if (!cch) {
        return;
    }

    if (cch->eventfd >= 0) {
        close(cch->eventfd);
    }
    pthread_mutex_destroy(&cch->process_lock);
    nvmf_free(cch);
    ch->priv = NULL;
}

#ifdef LAT_DEBUG
static void nvmf_channel_dump_lat(struct nvmf_request *req)
{
    unsigned long t_alloc = req->lat_debug[REQ_ALLOCATED];
    unsigned long t_queued = req->lat_debug[REQ_QUEUED];
    unsigned long t_grab = req->lat_debug[REQ_GRABED];
    unsigned long t_post = req->lat_debug[REQ_POST_SEND];
    unsigned long t_wc = req->lat_debug[REQ_WC_RECV];
    unsigned long t_complete = req->lat_debug[REQ_COMPLETE];
    unsigned long t_done = nvmf_now_us();
    unsigned long d_alloc_queue;
    unsigned long d_queue_grab;
    unsigned long d_grab_post;
    unsigned long d_post_wc;
    unsigned long d_wc_complete;
    unsigned long d_complete_done;
    unsigned long d_total;
    size_t len = 0;
    unsigned int qid = 0;
    unsigned int opcode = 0;

    req->lat_debug[REQ_DONE] = t_done;

    d_alloc_queue = (t_queued > t_alloc) ? (t_queued - t_alloc) : 0;
    d_queue_grab = (t_grab > t_queued) ? (t_grab - t_queued) : 0;
    d_grab_post = (t_post > t_grab) ? (t_post - t_grab) : 0;
    d_post_wc = (t_wc > t_post) ? (t_wc - t_post) : 0;
    d_wc_complete = (t_complete > t_wc) ? (t_complete - t_wc) : 0;
    d_complete_done = (t_done > t_complete) ? (t_done - t_complete) : 0;
    d_total = (t_done > t_alloc) ? (t_done - t_alloc) : 0;

    if (req->queue) {
        qid = req->queue->qid;
    }
    if (req->cmd) {
        opcode = req->cmd->common.opcode;
    }
    if (req->iovs && req->iovcnt > 0) {
        len = nvmf_iov_datalen(req->iovs, req->iovcnt);
    }

    log_warn("lat qid %u tag 0x%x opcode 0x%x len %lu alloc->queue %lu us queue->grab %lu us grab->post %lu us post->wc %lu us wc->complete %lu us complete->cb %lu us total %lu us\n",
             qid, req->tag, opcode, (unsigned long)len, d_alloc_queue, d_queue_grab, d_grab_post,
             d_post_wc, d_wc_complete, d_complete_done, d_total);
}
#endif

void nvmf_channel_process(nvmf_channel_t ch)
{
    struct nvmf_channel *__ch = (struct nvmf_channel *)ch;
    struct nvmf_cpu_channel *cch;
    struct llist_node *head, *node;
    uint64_t u = 0;

    if (!__ch || __ch->type != NVMF_CHANNEL_CPU || !__ch->priv) {
        return;
    }
    cch = (struct nvmf_cpu_channel *)__ch->priv;

    /*
     * This is the only place user callbacks (req->ucb) are invoked.
     * Keep it serialized per-channel to provide a single-threaded callback
     * execution model to the application.
     */
    pthread_mutex_lock(&cch->process_lock);
    (void)read(cch->eventfd, &u, sizeof(u));

    head = llist_del_all(&cch->complete);
    node = head;
    while (node) {
        struct nvmf_request *req = container_of(node, struct nvmf_request, llist);
        node = llist_next(node);
        llist_node_init(&req->llist);

#ifdef LAT_DEBUG
        nvmf_channel_dump_lat(req);
#endif
        if (req->ucb) {
            req->ucb(req->cqe->status, req->uopaque);
        }
    }
    pthread_mutex_unlock(&cch->process_lock);
}

int nvmf_channel_do_req(struct nvmf_request *req)
{
    struct pollfd pfd;
    unsigned long start, now;
    unsigned long total_timeout, remaining;
    struct nvmf_cpu_channel *cch;
    int ret;

    if (!req || !req->channel) {
        return -EINVAL;
    }
    if (req->channel->type != NVMF_CHANNEL_CPU || !req->channel->priv) {
        return -ENOTSUP;
    }
    cch = (struct nvmf_cpu_channel *)req->channel->priv;

    total_timeout = req->timeout;
    remaining = total_timeout;
    start = nvmf_now_ms();
    while (true) {
        pfd.fd = cch->eventfd;
        pfd.events = POLLIN;
        pfd.revents = 0;

        if (req->timeout) {
            int poll_timeout = (remaining > (unsigned long)INT_MAX) ? INT_MAX : (int)remaining;
            ret = poll(&pfd, 1, poll_timeout);
        } else {
            ret = poll(&pfd, 1, 1000);
        }
        if (ret < 0) {
            log_error("poll channel error");
            return -errno;
        }

        if (pfd.revents) {
            nvmf_channel_process((nvmf_channel_t)req->channel);
            if (nvmf_req_get_done(req)) {
                return 0;
            }
        }

        if (!req->timeout) {
            continue;
        }

        now = nvmf_now_ms();
        if (now - start < total_timeout) {
            remaining = total_timeout - (now - start);
        } else {
            return -ETIME;
        }
    };

    return 0;
}

void nvmf_channel_kick(struct nvmf_channel *ch)
{
    uint64_t u = 1;
    struct nvmf_cpu_channel *cch;

    if (!ch || ch->type != NVMF_CHANNEL_CPU || !ch->priv) {
        return;
    }
    cch = (struct nvmf_cpu_channel *)ch->priv;
    if (cch->eventfd < 0) {
        return;
    }

    /*
     * eventfd is a counter; writing any value makes it readable.
     * We intentionally ignore errors here: a single readable state is enough
     * to wake a poll/epoll loop.
     */
    (void)write(cch->eventfd, &u, sizeof(u));
}

int nvmf_channel_fd(nvmf_channel_t ch)
{
    struct nvmf_channel *__ch = (struct nvmf_channel *)ch;
    struct nvmf_cpu_channel *cch;

    if (!__ch) {
        return -EINVAL;
    }

    if (__ch->type != NVMF_CHANNEL_CPU || !__ch->priv) {
        return -ENOTSUP;
    }
    cch = (struct nvmf_cpu_channel *)__ch->priv;

    return cch->eventfd;
}

void nvmf_channel_complete_req(struct nvmf_request *req)
{
    struct nvmf_channel *ch = req->channel;
    struct nvmf_cpu_channel *cch;

    if (!ch || ch->type != NVMF_CHANNEL_CPU || !ch->priv) {
        return;
    }
    cch = (struct nvmf_cpu_channel *)ch->priv;

    llist_add(&req->llist, &cch->complete);
    nvmf_channel_kick(ch);
}
