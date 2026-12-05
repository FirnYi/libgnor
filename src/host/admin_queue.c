/* Host admin queue maintenance, also required by GPU I/O controllers. */

#include "internal/nvmf-private.h"
#include "internal/log.h"

#include <assert.h>

static void nvmf_kato_cb(unsigned short status, void *opaque)
{
    struct nvmf_queue *queue = (struct nvmf_queue *)opaque;
    struct nvmf_ctrl *ctrl = queue->ctrl;

    log_debug("kato cb status %d\n", status);

    nvmf_ctrl_free_request(ctrl, ctrl->kato_req);
    ctrl->kato_req = NULL;
}

static void nvmf_ctrl_kato_work(struct nvmf_queue_timer *timer, void *arg)
{
    struct nvmf_queue *queue = (struct nvmf_queue *)arg;
    struct nvmf_ctrl *ctrl = queue->ctrl;
    struct nvmf_request *req;

    log_trace();
    if (ctrl->kato_req) {
        /* don't free kato_req, to retry again */
        log_error("previous KATO expired\n");
        nvmf_ctrl_set_reset(ctrl, true);
        nvmf_ctrl_kick(ctrl);
        nvmf_queue_timer_mod(timer, ctrl->opts->kato);

        return;
    }

    req = nvmf_keepalive_async(queue, nvmf_kato_cb, queue);
    if (!req) {
        /* TODO teardown */
        return;
    }

    ctrl->kato_req = req;

    nvmf_queue_timer_mod(timer, ctrl->opts->kato);
}

void nvmf_admin_queue_init(struct nvmf_queue *queue)
{
    assert(queue->qid == 0);
    nvmf_queue_timer_new(queue, nvmf_ctrl_kato_work, queue, queue->ctrl->opts->kato);
}
