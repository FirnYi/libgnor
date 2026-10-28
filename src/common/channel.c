#include "internal/log.h"
#include "internal/nvmf-private.h"
#include "internal/utils.h"
#include "libnvmf/nvmf.h"

#include <errno.h>
#include <unistd.h>

/*
 * Channel overview
 * ---------------
 * A channel is a per-user completion context layered on top of the existing
 * queue threads:
 *
 * - Every channel is bound to exactly one NVMe I/O queue (qid >= 1).
 * - Transport completions are handled in the queue thread; for I/O requests the
 *   internal completion callback (req->cb) enqueues the request onto the
 *   channel completion list and "kicks" channel->eventfd.
 * - User callbacks (req->ucb) are invoked only from nvmf_channel_process(),
 *   which runs in the user thread/event loop context.
 *
 * This split keeps the queue thread focused on transport progress while giving
 * each user/thread an independent completion stream and wakeup fd.
 */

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

static int nvmf_channel_setup_io_queue(void *arg)
{
    struct nvmf_channel *ch = (struct nvmf_channel *)arg;
    struct nvmf_queue *queue = ch->queue;
    struct nvmf_ctrl *ctrl = queue->ctrl;
    int ret;

    /*
     * Runs in the queue thread context (CPU) or main thread (GPU).
     *
     * 1) create transport resources (QP/CQ, etc)
     * 2) for GPU: init channel (pools, prepost) then Connect
     * 3) for CPU: issue Fabrics Connect
     */
    ret = ctrl->transport_ops->create_queue(queue);
    if (ret < 0) {
        return ret;
    }

    if (queue->gpu_only) {
        ret = nvmf_gpu_channel_init(ch);
        if (ret < 0) {
            return ret;
        }
        ret = nvmf_doca_connect_io_queue(queue, ch);
    } else {
        ret = nvmf_connect_io_queue(queue);
    }
    if (ret < 0) {
        return ret;
    }

    return 0;
}

static int nvmf_channel_stop_queue(void *arg)
{
    struct nvmf_queue *queue = (struct nvmf_queue *)arg;

    /* Runs in the queue thread context to safely teardown pollfds/timers. */
    nvmf_queue_teardown(queue);
    return 0;
}

static nvmf_channel_t nvmf_channel_create_with_type(nvmf_ctrl_t ctrl, enum nvmf_channel_type type)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;
    struct nvmf_channel *ch = NULL;
    struct nvmf_queue *queue;
    int qid;
    int ret;

    if (!__ctrl || !__ctrl->opts) {
        return NULL;
    }

    ch = nvmf_calloc(1, sizeof(*ch));
    if (!ch) {
        return NULL;
    }

    ch->ctrl = __ctrl;
    ch->type = type;
    ch->priv = NULL;
    INIT_LIST_HEAD(&ch->node);

    /*
     * Serialize channel allocation against other channel create/destroy.
     * This protects:
     * - ctrl->channels list
     * - qid allocation and reuse of ctrl->queues[qid]
     */
    pthread_mutex_lock(&__ctrl->channel_lock);

    if (__ctrl->opts->max_channels == 0) {
        pthread_mutex_unlock(&__ctrl->channel_lock);
        nvmf_free(ch);
        return NULL;
    }

    qid = nvmf_channel_alloc_io_qid(__ctrl);
    if (qid < 0) {
        pthread_mutex_unlock(&__ctrl->channel_lock);
        nvmf_free(ch);
        return NULL;
    }

    queue = __ctrl->queues + qid;
    ret = nvmf_queue_init(queue, __ctrl, (unsigned int)qid);
    if (ret < 0) {
        pthread_mutex_unlock(&__ctrl->channel_lock);
        nvmf_free(ch);
        return NULL;
    }
    queue->gpu_only = (type == NVMF_CHANNEL_GPU);
    ch->queue = queue;

    if (type == NVMF_CHANNEL_CPU) {
        ret = nvmf_queue_thread_start(queue);
        if (ret < 0) {
            pthread_mutex_unlock(&__ctrl->channel_lock);
            nvmf_free(ch);
            return NULL;
        }
    }

    if (type == NVMF_CHANNEL_GPU) {
        ret = nvmf_channel_setup_io_queue(ch);
        if (ret < 0) {
            nvmf_channel_stop_queue(queue);
            pthread_mutex_unlock(&__ctrl->channel_lock);
            nvmf_queue_release(queue);
            nvmf_free(ch);
            return NULL;
        }
    } else {
        ret = nvmf_queue_call_function(queue, nvmf_channel_setup_io_queue, ch);
        if (ret < 0) {
            nvmf_queue_call_function(queue, nvmf_channel_stop_queue, queue);
            pthread_mutex_unlock(&__ctrl->channel_lock);
            nvmf_queue_release(queue);
            nvmf_free(ch);
            return NULL;
        }
    }

    /* Initialize type-specific resources (CPU only; GPU init done in setup) */
    if (type == NVMF_CHANNEL_CPU) {
        ret = nvmf_cpu_channel_init(ch);
    } else if (type == NVMF_CHANNEL_GPU) {
        ret = 0; /* GPU channel already initialized in setup */
    } else {
        ret = -EINVAL;
    }

    if (ret < 0) {
        if (type == NVMF_CHANNEL_GPU) {
            nvmf_channel_stop_queue(queue);
            pthread_mutex_unlock(&__ctrl->channel_lock);
            nvmf_queue_release(queue);
            nvmf_free(ch);
            return NULL;
        } else {
            nvmf_queue_call_function(queue, nvmf_channel_stop_queue, queue);
            pthread_mutex_unlock(&__ctrl->channel_lock);
            nvmf_queue_release(queue);
            nvmf_free(ch);
            return NULL;
        }
    }

    list_add_tail(&ch->node, &__ctrl->channels);
    pthread_mutex_unlock(&__ctrl->channel_lock);

    return (nvmf_channel_t)ch;
}

nvmf_channel_t nvmf_channel_create_cpu(nvmf_ctrl_t ctrl)
{
    return nvmf_channel_create_with_type(ctrl, NVMF_CHANNEL_CPU);
}

nvmf_channel_t nvmf_channel_create(nvmf_ctrl_t ctrl)
{
    /* Backward-compatible default: create a CPU channel. */
    return nvmf_channel_create_cpu(ctrl);
}

nvmf_channel_t nvmf_channel_create_gpu(nvmf_ctrl_t ctrl)
{
    return nvmf_channel_create_with_type(ctrl, NVMF_CHANNEL_GPU);
}

void nvmf_channel_destroy(nvmf_channel_t ch)
{
    struct nvmf_channel *__ch = (struct nvmf_channel *)ch;
    struct nvmf_ctrl *ctrl;
    struct nvmf_queue *queue;

    if (!__ch) {
        return;
    }

    ctrl = __ch->ctrl;
    queue = __ch->queue;

    if (ctrl) {
        pthread_mutex_lock(&ctrl->channel_lock);
        if (!list_empty(&__ch->node)) {
            list_del_init(&__ch->node);
        }
        pthread_mutex_unlock(&ctrl->channel_lock);
    }

    if (queue) {
        if (__ch->type == NVMF_CHANNEL_GPU) {
            nvmf_channel_stop_queue(queue);
            nvmf_queue_release(queue);
        } else {
            nvmf_queue_call_function(queue, nvmf_channel_stop_queue, queue);
            nvmf_queue_release(queue);
        }
    }

    if (__ch->type == NVMF_CHANNEL_CPU) {
        nvmf_cpu_channel_deinit(__ch);
    } else if (__ch->type == NVMF_CHANNEL_GPU) {
        nvmf_gpu_channel_deinit(__ch);
    }

    nvmf_free(__ch);
}
