#include "internal/util/log.h"
#include "internal/core/ctrl.h"
#include "internal/core/options.h"
#include "internal/core/queue.h"
#include "internal/core/channel.h"
#include "internal/core/limits.h"
#include "internal/admin/commands.h"
#include "internal/admin/queue.h"
#include "internal/protocol/nvme.h"
#include "libgnor/gnor_host.h"
#include "internal/util/types.h"
#include "internal/util/utils.h"

#include <assert.h>
#include <errno.h>
#include <string.h>
#include <stdlib.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <limits.h>

static int gnor_ctrl_wait_ready(struct gnor_ctrl *ctrl, bool enable);

static inline void gnor_ctrl_set_running(struct gnor_ctrl *ctrl, bool running)
{
    __atomic_store_n(&ctrl->running, running, __ATOMIC_SEQ_CST);
}

static inline bool gnor_ctrl_get_running(struct gnor_ctrl *ctrl)
{
    return __atomic_load_n(&ctrl->running, __ATOMIC_SEQ_CST);
}

void gnor_ctrl_set_reset(struct gnor_ctrl *ctrl, bool reset)
{
    __atomic_store_n(&ctrl->reset, reset, __ATOMIC_SEQ_CST);
}

static inline bool gnor_ctrl_get_reset(struct gnor_ctrl *ctrl)
{
    return __atomic_load_n(&ctrl->reset, __ATOMIC_SEQ_CST);
}

void gnor_ctrl_kick(struct gnor_ctrl *ctrl)
{
    uint64_t u = 1;

    if (!gnor_ctrl_get_running(ctrl))
        if (write(ctrl->eventfd, &u, sizeof(u)) < 0) {
            log_error("write eventfd failed, %m");
        }
}

int gnor_ctrl_identify(struct gnor_ctrl *ctrl)
{
    return gnor_identify(ctrl, NVME_ID_CNS_CTRL, NULL);
}

int gnor_ctrl_enable(struct gnor_ctrl *ctrl)
{
    unsigned int host_page_shift = GNOR_DEF_PAGE_SHIFT;
    unsigned int cap_mqes, cap_stride, cap_mpsmin;
    int ret = 0;
    __u64 reg_cap;
    __u32 reg_vs;

    log_trace();
    /* read reg_vs from controller */
    ret = gnor_reg_read32(ctrl, NVME_REG_VS, &reg_vs);
    if (ret < 0) {
        return ret;
    }

    ctrl->reg_vs = reg_vs;
    log_debug("read cap NVME_REG_VS: 0x%x\n", ctrl->reg_vs);

    /* read reg_cap from controller */
    ret = gnor_reg_read64(ctrl, NVME_REG_CAP, &reg_cap);
    if (ret < 0) {
        return ret;
    }

    ctrl->reg_cap = reg_cap;
    log_debug("read cap NVME_REG_CAP: 0x%llx\n", ctrl->reg_cap);

    /* check cap */
    cap_mpsmin = NVME_CAP_MPSMIN(reg_cap) + GNOR_DEF_PAGE_SHIFT;
    if (host_page_shift < cap_mpsmin) {
        log_error("MPSMIN check failed, host %d, controller %d\n", host_page_shift, cap_mpsmin);
        return -ENODEV;
    }

    cap_stride = NVME_CAP_STRIDE(reg_cap);
    if (cap_stride) {
        log_warn("unexpected cap stride: %d\n", cap_stride);
    }

    cap_mqes = NVME_CAP_MQES(ctrl->reg_cap);
    if ((cap_mqes + 1) < ctrl->opts->qsize) {
        log_warn("cap mqes %d < opt queue entries %d, set entries to %d\n", cap_mqes,
                 ctrl->opts->qsize, cap_mqes + 1);
        ctrl->opts->qsize = cap_mqes + 1;
    }

    /* set ctrl reg_cc & enable ctrl */
    ctrl->reg_cc = NVME_CC_CSS_NVM;
    ctrl->reg_cc |= (host_page_shift - GNOR_DEF_PAGE_SHIFT) << NVME_CC_MPS_SHIFT;
    ctrl->reg_cc |= NVME_CC_AMS_RR | NVME_CC_SHN_NONE;
    ctrl->reg_cc |= NVME_CC_IOSQES | NVME_CC_IOCQES;
    ctrl->reg_cc |= NVME_CC_ENABLE;

    ret = gnor_reg_write32(ctrl, NVME_REG_CC, ctrl->reg_cc);
    if (ret != 0) {
        return ret;
    }

    ret = gnor_ctrl_wait_ready(ctrl, true);
    if (ret != 0) {
        return ret;
    }

    return ret;
}

static int gnor_config_admin_queue(struct gnor_queue *queue)
{
    struct gnor_ctrl *ctrl = queue->ctrl;
    int ret;

    ret = gnor_connect_admin_queue(queue);
    if (ret < 0) {
        return ret;
    }

    ret = gnor_ctrl_enable(ctrl);
    if (ret) {
        return ret;
    }

    ret = gnor_ctrl_identify(ctrl);
    if (ret) {
        return ret;
    }

    ret = gnor_ns_active_list_identify(ctrl);
    if (ret) {
        return ret;
    }

    ret = gnor_ns_identify(ctrl);
    if (ret) {
        return ret;
    }

    ret = gnor_ctrl_set_io_queues(ctrl, (int)(ctrl->opts->max_channels + 1));
    if (ret) {
        return ret;
    }

    return 0;
}

static int gnor_setup_admin_queue(void *arg)
{
    int ret;
    struct gnor_queue *queue = (struct gnor_queue *)arg;
    struct gnor_ctrl *ctrl = queue->ctrl;

    log_trace();
    assert(queue->qid == 0);

    ret = ctrl->transport_ops->create_queue(queue);
    if (ret) {
        log_error("create queue[%d] failed, %s\n", 0, strerror(ret));
        return ret;
    }

    return gnor_config_admin_queue(queue);
}

static int gnor_stop_queue(void *arg)
{
    struct gnor_queue *queue = (struct gnor_queue *)arg;

    gnor_queue_teardown(queue);

    return 0;
}

static int gnor_ctrl_setup(struct gnor_ctrl *ctrl)
{
    int ret;
    struct gnor_queue *queue;

    log_trace();
    /* setup admin queue */
    queue = ctrl->queues;
    gnor_queue_thread_start(queue);
    ret = gnor_queue_call_function(queue, gnor_setup_admin_queue, queue);
    if (ret < 0) {
        return ret;
    }

    return 0;
}

static int gnor_restart_admin_queue(void *arg)
{
    struct gnor_queue *queue = (struct gnor_queue *)arg;
    int ret;

    log_trace();
    assert(queue->qid == 0);

    /* save all inflight request to retransfer queue */
    gnor_queue_retransfer_save(queue);

    ret = gnor_queue_restart(queue);
    if (ret) {
        log_error("restart queue[%d] failed, %s\n", 0, strerror(ret));
        return ret;
    }

    ret = gnor_config_admin_queue(queue);
    if (ret) {
        return ret;
    }

    gnor_queue_retransfer_restore(queue);

    return 0;
}

static int gnor_ctrl_reset(struct gnor_ctrl *ctrl)
{
    struct gnor_queue *queue = ctrl->queues;
    int ret;

    pthread_mutex_lock(&ctrl->channel_lock);
    if (!list_empty(&ctrl->channels)) {
        /* Do not tear down resources referenced by running GPU kernels. */
        log_error("GPU channel recovery requires stopping GPU I/O and recreating the controller\n");
        pthread_mutex_unlock(&ctrl->channel_lock);
        return -ENOTSUP;
    }

    ret = gnor_queue_call_function(queue, gnor_queue_set_error, queue);
    if (ret == 0) {
        ret = gnor_queue_call_function(queue, gnor_restart_admin_queue, queue);
    }
    if (ret == 0) {
        gnor_ctrl_set_reset(ctrl, false);
    }
    pthread_mutex_unlock(&ctrl->channel_lock);
    return ret;
}

gnor_ctrl_t gnor_ctrl_create(gnor_options_t options)
{
    struct gnor_ctrl *ctrl = NULL;
    struct gnor_transport_ops *ops;
    struct gnor_ctrl_options *opts = (struct gnor_ctrl_options *)options;
    struct gnor_queue *queue;
    bool lock_inited = false;

    /* Transport type must be resolved during options setup. */
    if (!opts || opts->transport_type == GNOR_TRANSPORT_INVALID || !opts->traddr ||
        !opts->trsvcid || !opts->trnqn) {
        goto out;
    }

    ops = gnor_transport_lookup(opts->transport_type);
    if (!ops) {
        goto out;
    }

    ctrl = (struct gnor_ctrl *)gnor_calloc(1, sizeof(*ctrl));
    if (!ctrl) {
        return NULL;
    }

    ctrl->transport_ops = ops;
    ctrl->opts = options;
    if (pthread_mutex_init(&ctrl->process_lock, NULL) != 0) {
        gnor_free(ctrl);
        return NULL;
    }
    lock_inited = true;
    if (pthread_mutex_init(&ctrl->channel_lock, NULL) != 0) {
        pthread_mutex_destroy(&ctrl->process_lock);
        gnor_free(ctrl);
        return NULL;
    }
    ctrl->eventfd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    INIT_LIST_HEAD(&ctrl->channels);
    ctrl->queues = (struct gnor_queue *)gnor_calloc(opts->max_channels + 1, sizeof(struct gnor_queue));
    if (!ctrl->queues) {
        goto out;
    }

    queue = ctrl->queues;
    gnor_queue_init(queue, ctrl, 0);

    if (gnor_ctrl_setup(ctrl)) {
        goto out;
    }

    return ctrl;

out:
    if (ctrl) {
        if (lock_inited) {
            pthread_mutex_destroy(&ctrl->process_lock);
        }
        pthread_mutex_destroy(&ctrl->channel_lock);
        gnor_free(ctrl->queues);
        gnor_free(ctrl);
    }

    return NULL;
}

void gnor_ctrl_release(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;
    struct gnor_queue *queue;
    struct gnor_channel *ch, *tmp;

    pthread_mutex_lock(&__ctrl->process_lock);
    pthread_mutex_lock(&__ctrl->channel_lock);
    list_for_each_entry_safe (ch, tmp, &__ctrl->channels, node) {
        list_del_init(&ch->node);
        pthread_mutex_unlock(&__ctrl->channel_lock);
        pthread_mutex_unlock(&__ctrl->process_lock);
        gnor_channel_destroy((gnor_channel_t)ch);
        pthread_mutex_lock(&__ctrl->process_lock);
        pthread_mutex_lock(&__ctrl->channel_lock);
    }
    pthread_mutex_unlock(&__ctrl->channel_lock);
    pthread_mutex_unlock(&__ctrl->process_lock);

    queue = __ctrl->queues;
    gnor_queue_call_function(queue, gnor_stop_queue, queue);
    gnor_queue_release(queue);

    gnor_free(__ctrl->nslist);
    gnor_free(__ctrl->queues);
    pthread_mutex_destroy(&__ctrl->process_lock);
    pthread_mutex_destroy(&__ctrl->channel_lock);
    gnor_free(__ctrl);
}

static int gnor_ctrl_wait_ready(struct gnor_ctrl *ctrl, bool enable)
{
    int ret = -ENODEV;
    int retry = 0;
    __u32 reg_csts;
    __u32 bit = enable ? NVME_CSTS_RDY : 0;

    do {
        ret = gnor_reg_read32(ctrl, NVME_REG_CSTS, &reg_csts);
        if (ret < 0) {
            return -ENODEV;
        }

        log_debug("read cap NVME_REG_CSTS: 0x%x\n", reg_csts);
        if ((reg_csts & NVME_CSTS_RDY) == bit) {
            return 0;
        }

        usleep(1000);
        /* TODO should check timeout by NVME_CAP_TIMEOUT(reg_cap) */
    } while (++retry < 10);

    return ret;
}

int gnor_ctrl_set_io_queues(struct gnor_ctrl *ctrl, int queues)
{
    int ret = 0;
    __u32 qcount = (queues - 1) | ((queues - 1) << 16);

    ret = gnor_set_features(ctrl, NVME_FEAT_NUM_QUEUES, qcount);

    return ret;
}

int gnor_ctrl_process(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;
    uint64_t u = 0;
    int ret = 0;

    if (!__ctrl) {
        return -EINVAL;
    }

    log_trace();
    pthread_mutex_lock(&__ctrl->process_lock);
    gnor_ctrl_set_running(ctrl, true);

    /* consume all events */
    read(__ctrl->eventfd, &u, sizeof(u));

    if (unlikely(gnor_ctrl_get_reset(ctrl))) {
        ret = gnor_ctrl_reset(ctrl);
    }

    gnor_ctrl_set_running(ctrl, false);
    pthread_mutex_unlock(&__ctrl->process_lock);
    return ret;
}

int gnor_ctrl_fd(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->eventfd;
}

unsigned int gnor_ctrl_cntlid(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->cntlid;
}

const char *gnor_ctrl_sn(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->sn;
}

const char *gnor_ctrl_mn(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->mn;
}

unsigned int gnor_ctrl_nn(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->nn;
}

unsigned int gnor_ctrl_vwc(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->vwc;
}

unsigned int gnor_ctrl_oncs(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->oncs;
}

struct nvme_ns *gnor_ctrl_find_ns(struct gnor_ctrl *ctrl, unsigned int nsid)
{
    struct nvme_ns *ns = NULL;
    unsigned int idx;

    for (idx = 0; idx < ctrl->nscount; idx++) {
        if (ctrl->nslist[idx].nsid == nsid) {
            ns = &ctrl->nslist[idx];
            log_debug("find nsid %d\n", nsid);
            return ns;
        }
    }

    log_warn("can not find nsid %d\n", nsid);

    return NULL;
}

int gnor_ns_active_list_identify(struct gnor_ctrl *ctrl)
{
    int ret = 0;

    ret = gnor_identify(ctrl, NVME_ID_CNS_NS_ACTIVE_LIST, NULL);
    if (ret < 0) {
        log_warn("gnor_identify NVME_ID_CNS_NS_ACTIVE_LIST failed, ret %d\n", ret);
        return ret;
    }

    return ret;
}

unsigned int gnor_ctrl_mdts(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;
    uint64_t page_shift;
    uint64_t page_size;
    uint64_t mdts_bytes;

    if (!__ctrl) {
        return 0;
    }

    /*
     * MDTS is reported in units of the controller's minimum memory page size
     * (CAP.MPSMIN). The minimum page size is 2^(12 + CAP.MPSMIN) bytes.
     *
     * Identify may report mdts = 0. The existing code normalizes this to a
     * default GNOR_DEF_MDTS in admin/commands.c; keep that behavior by falling back
     * to the same sector-based estimate if mdts is still 0 here.
     */
    if (!__ctrl->mdts) {
        return (1U << GNOR_DEF_MDTS) * GNOR_SECTOR_SIZE;
    }

    page_shift = (uint64_t)GNOR_DEF_PAGE_SHIFT + NVME_CAP_MPSMIN(__ctrl->reg_cap);
    page_size = 1ULL << page_shift;
    mdts_bytes = (1ULL << __ctrl->mdts) * page_size;

    if (mdts_bytes > UINT_MAX) {
        return UINT_MAX;
    }

    return (unsigned int)mdts_bytes;
}

unsigned int gnor_ctrl_dsm_segments(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    if (!(__ctrl->oncs & NVME_CTRL_ONCS_DSM)) {
        return 0;
    } else {
        return NVME_DSM_MAX_RANGES;
    }
}

unsigned int gnor_ns_count(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->nscount;
}

unsigned int gnor_ns_nsid(gnor_ctrl_t ctrl, unsigned int index)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    if (index >= __ctrl->nscount || !__ctrl->nslist) {
        return 0;
    }

    return __ctrl->nslist[index].nsid;
}

unsigned int gnor_ns_id(gnor_ctrl_t ctrl)
{
    struct gnor_ctrl *__ctrl = (struct gnor_ctrl *)ctrl;

    return __ctrl->opts->nsid;
}

unsigned char gnor_ns_lbads(gnor_ctrl_t ctrl, unsigned int nsid)
{
    struct nvme_ns *ns;

    ns = gnor_ctrl_find_ns(ctrl, nsid);
    if (!ns) {
        log_warn("scan controller without nsid %d\n", nsid);
        return 0;
    }

    return ns->lbads;
}

unsigned long gnor_ns_nsze(gnor_ctrl_t ctrl, unsigned int nsid)
{
    struct nvme_ns *ns;

    ns = gnor_ctrl_find_ns(ctrl, nsid);
    if (!ns) {
        log_warn("scan controller without nsid %d\n", nsid);
        return 0;
    }

    return ns->nsze;
}
