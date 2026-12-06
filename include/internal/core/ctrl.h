#ifndef LIBGNOR_CORE_CTRL_H
#define LIBGNOR_CORE_CTRL_H

#include "internal/util/types.h"
#include "internal/util/list.h"
#include <pthread.h>

struct gnor_transport_ops;
struct gnor_ctrl_options;
struct gnor_queue;
struct gnor_request;

struct nvme_ns {
    __u32 nsid;

    __u8 lbads; /* LBA data size */
    __u64 nsze;
    __u64 ncap;
};

struct gnor_ctrl {
    struct gnor_transport_ops *transport_ops;
    struct gnor_ctrl_options *opts;

    __u16 cntlid;

    /* ctrl regs */
    __u64 reg_cap;
    __u32 reg_vs;
    __u32 reg_cc;
    __u32 reg_csts;

    /* ctrl identify */
    char sn[20 + 1];
    char mn[40 + 1];
    __u32 nn;
    __u8 mdts;
    __u8 vwc;

    __u32 ioccsz;
    __u32 iorcsz;
    __u16 icdoff;
    __u16 maxcmd;
    __u16 oncs;

    /* ns identify */
    __u32 nscount;
    struct nvme_ns *nslist; /* all the namespaces */

    /* queues */
    struct gnor_queue *queues;
    pthread_mutex_t channel_lock;
    struct list_head channels;

    /* if ctrl is running or idle */
    bool running;
    /* if ctrl need reset */
    bool reset;
    /* eventfd to kick ctrl */
    int eventfd;
    pthread_mutex_t process_lock;
    /* kato request */
    struct gnor_request *kato_req;
};

int gnor_ctrl_enable(struct gnor_ctrl *ctrl);
int gnor_ctrl_identify(struct gnor_ctrl *ctrl);
int gnor_ctrl_set_io_queues(struct gnor_ctrl *ctrl, int queues);
void gnor_ctrl_kick(struct gnor_ctrl *ctrl);
void gnor_ctrl_set_reset(struct gnor_ctrl *ctrl, bool reset);
struct nvme_ns *gnor_ctrl_find_ns(struct gnor_ctrl *ctrl, unsigned int nsid);

#endif /* LIBGNOR_CORE_CTRL_H */
