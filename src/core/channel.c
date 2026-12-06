#include "internal/util/log.h"
#include "internal/core/channel.h"
#include "internal/core/ctrl.h"
#include "internal/core/options.h"
#include "internal/core/queue.h"
#include "internal/gpu/channel_host.h"
#include "internal/transport/transport.h"
#include "internal/util/utils.h"
#include "internal/util/utils.h"
#include "libgnor/gnor_host.h"

#include <errno.h>
#include <unistd.h>

/* Each channel owns a GPU-driven I/O queue; qid 0 is host-managed. */

static int gnor_channel_alloc_io_qid(struct gnor_ctrl *ctrl)
{
    struct gnor_channel *ch;
    unsigned int qid;

    /*
     * qid 0 is reserved for the admin queue. Channels only allocate I/O qids.
     *
     * Allocation is serialized by ctrl->channel_lock (caller holds it), so
     * scanning the channel list is sufficient to find a free qid.
     */
    for (qid = 1; qid <= ctrl->opts->max_channels; qid++) {
        bool used = false;

        list_for_each_entry (ch, &ctrl->channels, node) {
            if (ch->queue && ch->queue->qid == qid) {
                used = true;
                break;
            }
        }

        if (!used) {
            return (int)qid;
        }
    }

    return -EBUSY;
}

gnor_channel_t gnor_channel_create_gpu(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;
    struct gnor_channel *ch;
    struct gnor_queue *queue;
    int qid, ret;

    if (!__ctrl || !__ctrl->opts) {
        return NULL;
    }
    ch = gnor_calloc(1, sizeof(*ch));
    if (!ch) {
        return NULL;
    }
    ch->ctrl = __ctrl;
    INIT_LIST_HEAD(&ch->node);

    pthread_mutex_lock(&__ctrl->channel_lock);
    /* A controller awaiting recovery cannot accept new I/O channels. */
    if (__atomic_load_n(&__ctrl->reset, __ATOMIC_SEQ_CST)) {
        goto free_channel;
    }
    qid = gnor_channel_alloc_io_qid(__ctrl);
    if (qid < 0) {
        goto free_channel;
    }
    queue = __ctrl->queues + qid;
    ret = gnor_queue_init(queue, __ctrl, (unsigned int)qid);
    if (ret < 0) {
        goto free_channel;
    }
    ch->queue = queue;

    ret = __ctrl->transport_ops->create_queue(queue);
    if (ret < 0) {
        goto stop_queue;
    }
    ret = gnor_gpu_channel_init(ch);
    if (ret < 0) {
        goto stop_queue;
    }
    ret = gnor_doca_connect_io_queue(queue, ch);
    if (ret < 0) {
        goto stop_queue;
    }

    list_add_tail(&ch->node, &__ctrl->channels);
    pthread_mutex_unlock(&__ctrl->channel_lock);
    return (gnor_channel_t)ch;

stop_queue:
    /* GPU pools need the DOCA device until their cleanup is complete. */
    gnor_gpu_channel_deinit(ch);
    gnor_queue_teardown(queue);
    gnor_queue_release(queue);
free_channel:
    pthread_mutex_unlock(&__ctrl->channel_lock);
    gnor_free(ch);
    return NULL;
}

void gnor_channel_destroy(gnor_channel_t ch)
{
    struct gnor_channel *__ch = (struct gnor_channel *)ch;
    struct gnor_ctrl *ctrl;

    if (!__ch) {
        return;
    }
    ctrl = __ch->ctrl;
    pthread_mutex_lock(&ctrl->channel_lock);
    /* Keep the qid reserved until all resources have been released. */
    gnor_gpu_channel_deinit(__ch);
    if (__ch->queue) {
        gnor_queue_teardown(__ch->queue);
        gnor_queue_release(__ch->queue);
    }
    list_del_init(&__ch->node);
    pthread_mutex_unlock(&ctrl->channel_lock);
    gnor_free(__ch);
}

int gnor_channel_depth(gnor_channel_t ch)
{
    struct gnor_channel *_ch = (struct gnor_channel *)ch;

    if (!_ch || !_ch->queue) {
        return -EINVAL;
    }

    return _ch->queue->qsize;
}
