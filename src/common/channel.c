#include "internal/log.h"
#include "internal/nvmf-private.h"
#include "internal/utils.h"
#include "libnvmf/nvmf.h"

#include <errno.h>
#include <unistd.h>

/* Each channel owns a GPU-driven I/O queue; qid 0 is host-managed. */

static int nvmf_channel_alloc_io_qid(struct nvmf_ctrl *ctrl)
{
    struct nvmf_channel *ch;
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

nvmf_channel_t nvmf_channel_create_gpu(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;
    struct nvmf_channel *ch;
    struct nvmf_queue *queue;
    int qid, ret;

    if (!__ctrl || !__ctrl->opts) {
        return NULL;
    }
    ch = nvmf_calloc(1, sizeof(*ch));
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
    qid = nvmf_channel_alloc_io_qid(__ctrl);
    if (qid < 0) {
        goto free_channel;
    }
    queue = __ctrl->queues + qid;
    ret = nvmf_queue_init(queue, __ctrl, (unsigned int)qid);
    if (ret < 0) {
        goto free_channel;
    }
    ch->queue = queue;

    ret = __ctrl->transport_ops->create_queue(queue);
    if (ret < 0) {
        goto stop_queue;
    }
    ret = nvmf_gpu_channel_init(ch);
    if (ret < 0) {
        goto stop_queue;
    }
    ret = nvmf_doca_connect_io_queue(queue, ch);
    if (ret < 0) {
        goto stop_queue;
    }

    list_add_tail(&ch->node, &__ctrl->channels);
    pthread_mutex_unlock(&__ctrl->channel_lock);
    return (nvmf_channel_t)ch;

stop_queue:
    /* GPU pools need the DOCA device until their cleanup is complete. */
    nvmf_gpu_channel_deinit(ch);
    nvmf_queue_teardown(queue);
    nvmf_queue_release(queue);
free_channel:
    pthread_mutex_unlock(&__ctrl->channel_lock);
    nvmf_free(ch);
    return NULL;
}

void nvmf_channel_destroy(nvmf_channel_t ch)
{
    struct nvmf_channel *__ch = (struct nvmf_channel *)ch;
    struct nvmf_ctrl *ctrl;

    if (!__ch) {
        return;
    }
    ctrl = __ch->ctrl;
    pthread_mutex_lock(&ctrl->channel_lock);
    /* Keep the qid reserved until all resources have been released. */
    nvmf_gpu_channel_deinit(__ch);
    if (__ch->queue) {
        nvmf_queue_teardown(__ch->queue);
        nvmf_queue_release(__ch->queue);
    }
    list_del_init(&__ch->node);
    pthread_mutex_unlock(&ctrl->channel_lock);
    nvmf_free(__ch);
}
