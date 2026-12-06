#ifndef LIBGNOR_CORE_CHANNEL_H
#define LIBGNOR_CORE_CHANNEL_H

#include "internal/util/list.h"

struct gnor_ctrl;
struct gnor_queue;

struct gnor_channel {
    /*
     * A channel is a per-user io context.
     *
     * - node links the channel into ctrl->channels for lifecycle management.
     * - queue points to the NVMe I/O queue (qid >= 1) bound to this channel.
     * - priv points to the GPU channel resources.
     */
    struct list_head node;
    struct gnor_ctrl *ctrl;
    struct gnor_queue *queue;
    /*
     * GPU channel private data.
     */
    void *priv;
};

#endif /* LIBGNOR_CORE_CHANNEL_H */
