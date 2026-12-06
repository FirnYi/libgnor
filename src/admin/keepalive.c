/* Host admin queue maintenance, also required by GPU I/O controllers. */

#include "internal/admin/commands.h"
#include "internal/admin/queue.h"
#include "internal/core/options.h"
#include "internal/util/log.h"

#include <assert.h>

static void gnor_kato_cb(unsigned short status, void *opaque)
{
    struct gnor_queue *queue = (struct gnor_queue *)opaque;
    struct gnor_ctrl *ctrl = queue->ctrl;

    log_debug("kato cb status %d\n", status);

    gnor_ctrl_free_request(ctrl, ctrl->kato_req);
    ctrl->kato_req = NULL;
}

static void gnor_ctrl_kato_work(struct gnor_queue_timer *timer, void *arg)
{
    struct gnor_queue *queue = (struct gnor_queue *)arg;
    struct gnor_ctrl *ctrl = queue->ctrl;
    struct gnor_request *req;

    log_trace();
    if (ctrl->kato_req) {
        /* don't free kato_req, to retry again */
        log_error("previous KATO expired\n");
        gnor_ctrl_set_reset(ctrl, true);
        gnor_ctrl_kick(ctrl);
        gnor_queue_timer_mod(timer, ctrl->opts->kato);

        return;
    }

    req = gnor_keepalive_async(queue, gnor_kato_cb, queue);
    if (!req) {
        /* TODO teardown */
        return;
    }

    ctrl->kato_req = req;

    gnor_queue_timer_mod(timer, ctrl->opts->kato);
}

void gnor_admin_queue_init(struct gnor_queue *queue)
{
    assert(queue->qid == 0);
    gnor_queue_timer_new(queue, gnor_ctrl_kato_work, queue, queue->ctrl->opts->kato);
}
