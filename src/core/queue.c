/* Queue lifecycle shared by admin and GPU data queues. */
#include "internal/core/queue.h"
#include "internal/core/ctrl.h"
#include "internal/transport/transport.h"
#include "internal/admin/queue.h"
#include <sys/eventfd.h>
#include <unistd.h>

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

int gnor_queue_teardown(struct gnor_queue *queue)
{
    /* stop IO firstly */
    queue->ctrl->transport_ops->release_queue(queue);

    gnor_admin_queue_clear_timers(queue);
    queue->should_stop = true;

    return 0;
}

int gnor_queue_restart(struct gnor_queue *queue)
{
    queue->should_stop = false;
    gnor_queue_state_set(queue, QUEUE_STATE_UNINITIALIZED);

    return queue->ctrl->transport_ops->restart_queue(queue);
}
