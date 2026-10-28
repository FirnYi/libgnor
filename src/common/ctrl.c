#include "internal/log.h"
#include "internal/nvmf-private.h"
#include "internal/nvme.h"
#include "libnvmf/nvmf.h"
#include "internal/types.h"
#include "internal/utils.h"

#include <assert.h>
#include <errno.h>
#include <string.h>
#include <stdlib.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <limits.h>

static int nvmf_ctrl_wait_ready(struct nvmf_ctrl *ctrl, bool enable);

static inline void nvmf_ctrl_set_running(struct nvmf_ctrl *ctrl, bool running)
{
    __atomic_store_n(&ctrl->running, running, __ATOMIC_SEQ_CST);
}

static inline bool nvmf_ctrl_get_running(struct nvmf_ctrl *ctrl)
{
    return __atomic_load_n(&ctrl->running, __ATOMIC_SEQ_CST);
}

void nvmf_ctrl_set_reset(struct nvmf_ctrl *ctrl, bool reset)
{
    __atomic_store_n(&ctrl->reset, reset, __ATOMIC_SEQ_CST);
}

static inline bool nvmf_ctrl_get_reset(struct nvmf_ctrl *ctrl)
{
    return __atomic_load_n(&ctrl->reset, __ATOMIC_SEQ_CST);
}

void nvmf_ctrl_kick(struct nvmf_ctrl *ctrl)
{
    uint64_t u = 1;

    if (!nvmf_ctrl_get_running(ctrl))
        if (write(ctrl->eventfd, &u, sizeof(u)) < 0) {
            log_error("write eventfd failed, %m");
        }
}

int nvmf_ctrl_identify(struct nvmf_ctrl *ctrl)
{
    return nvmf_identify(ctrl, NVME_ID_CNS_CTRL, NULL);
}

int nvmf_ctrl_enable(struct nvmf_ctrl *ctrl)
{
    unsigned int host_page_shift = NVMF_DEF_PAGE_SHIFT;
    unsigned int cap_mqes, cap_stride, cap_mpsmin;
    int ret = 0;
    __u64 reg_cap;
    __u32 reg_vs;

    log_trace();
    /* read reg_vs from controller */
    ret = nvmf_reg_read32(ctrl, NVME_REG_VS, &reg_vs);
    if (ret < 0) {
        return ret;
    }

    ctrl->reg_vs = reg_vs;
    log_debug("read cap NVME_REG_VS: 0x%x\n", ctrl->reg_vs);

    /* read reg_cap from controller */
    ret = nvmf_reg_read64(ctrl, NVME_REG_CAP, &reg_cap);
    if (ret < 0) {
        return ret;
    }

    ctrl->reg_cap = reg_cap;
    log_debug("read cap NVME_REG_CAP: 0x%llx\n", ctrl->reg_cap);

    /* check cap */
    cap_mpsmin = NVME_CAP_MPSMIN(reg_cap) + NVMF_DEF_PAGE_SHIFT;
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
    ctrl->reg_cc |= (host_page_shift - NVMF_DEF_PAGE_SHIFT) << NVME_CC_MPS_SHIFT;
    ctrl->reg_cc |= NVME_CC_AMS_RR | NVME_CC_SHN_NONE;
    ctrl->reg_cc |= NVME_CC_IOSQES | NVME_CC_IOCQES;
    ctrl->reg_cc |= NVME_CC_ENABLE;

    ret = nvmf_reg_write32(ctrl, NVME_REG_CC, ctrl->reg_cc);
    if (ret != 0) {
        return ret;
    }

    ret = nvmf_ctrl_wait_ready(ctrl, true);
    if (ret != 0) {
        return ret;
    }

    return ret;
}

static int nvmf_config_admin_queue(struct nvmf_queue *queue)
{
    struct nvmf_ctrl *ctrl = queue->ctrl;
    int ret;

    ret = nvmf_connect_admin_queue(queue);
    if (ret < 0) {
        return ret;
    }

    ret = nvmf_ctrl_enable(ctrl);
    if (ret) {
        return ret;
    }

    ret = nvmf_ctrl_identify(ctrl);
    if (ret) {
        return ret;
    }

    ret = nvmf_ns_active_list_identify(ctrl);
    if (ret) {
        return ret;
    }

    ret = nvmf_ns_identify(ctrl);
    if (ret) {
        return ret;
    }

    ret = nvmf_ctrl_set_io_queues(ctrl, (int)(ctrl->opts->max_channels + 1));
    if (ret) {
        return ret;
    }

    return 0;
}

static int nvmf_setup_admin_queue(void *arg)
{
    int ret;
    struct nvmf_queue *queue = (struct nvmf_queue *)arg;
    struct nvmf_ctrl *ctrl = queue->ctrl;

    log_trace();
    assert(queue->qid == 0);

    ret = ctrl->transport_ops->create_queue(queue);
    if (ret) {
        log_error("create queue[%d] failed, %s\n", 0, strerror(ret));
        return ret;
    }

    return nvmf_config_admin_queue(queue);
}

static int nvmf_stop_queue(void *arg)
{
    struct nvmf_queue *queue = (struct nvmf_queue *)arg;

    nvmf_queue_teardown(queue);

    return 0;
}

static int nvmf_ctrl_setup(struct nvmf_ctrl *ctrl)
{
    int ret;
    struct nvmf_queue *queue;

    log_trace();
    /* setup admin queue */
    queue = ctrl->queues;
    nvmf_queue_thread_start(queue);
    ret = nvmf_queue_call_function(queue, nvmf_setup_admin_queue, queue);
    if (ret < 0) {
        return ret;
    }

    return 0;
}

static int nvmf_restart_admin_queue(void *arg)
{
    struct nvmf_queue *queue = (struct nvmf_queue *)arg;
    int ret;

    log_trace();
    assert(queue->qid == 0);

    /* save all inflight request to retransfer queue */
    nvmf_queue_retransfer_save(queue);

    ret = nvmf_queue_restart(queue);
    if (ret) {
        log_error("restart queue[%d] failed, %s\n", 0, strerror(ret));
        return ret;
    }

    ret = nvmf_config_admin_queue(queue);
    if (ret) {
        return ret;
    }

    nvmf_queue_retransfer_restore(queue);

    return 0;
}

static int nvmf_restart_io_queue(void *arg)
{
    struct nvmf_queue *queue = (struct nvmf_queue *)arg;
    int ret;

    /* save all inflight request to retransfer queue */
    nvmf_queue_retransfer_save(queue);

    ret = nvmf_queue_restart(queue);
    if (ret < 0) {
        return ret; /* TODO stop all started queues */
    }

    ret = nvmf_connect_io_queue(queue);
    if (ret < 0) {
        return ret; /* TODO stop all started queues */
    }

    nvmf_queue_retransfer_restore(queue);

    return ret;
}

static int nvmf_ctrl_reset(struct nvmf_ctrl *ctrl)
{
    struct nvmf_queue *queue, **ioqs = NULL;
    struct nvmf_channel *ch;
    unsigned int nr_ioq = 0, idx = 0;
    int ret;

    log_error("ctrl reset\n");
    /* mark all the queue into ERROR state to stop IO processing */
    queue = ctrl->queues;
    ret = nvmf_queue_call_function(queue, nvmf_queue_set_error, queue);
    if (ret < 0) {
        return ret;
    }

    pthread_mutex_lock(&ctrl->channel_lock);
    list_for_each_entry (ch, &ctrl->channels, node) {
        nr_ioq++;
    }
    if (nr_ioq) {
        ioqs = nvmf_calloc(nr_ioq, sizeof(*ioqs));
        if (!ioqs) {
            pthread_mutex_unlock(&ctrl->channel_lock);
            return -ENOMEM;
        }

        list_for_each_entry (ch, &ctrl->channels, node) {
            ioqs[idx++] = ch->queue;
        }
    }
    pthread_mutex_unlock(&ctrl->channel_lock);

    for (idx = 0; idx < nr_ioq; idx++) {
        queue = ioqs[idx];
        ret = nvmf_queue_call_function(queue, nvmf_queue_set_error, queue);
        if (ret < 0) {
            nvmf_free(ioqs);
            return ret;
        }
    }

    /* restart cntl */
    queue = ctrl->queues;
    ret = nvmf_queue_call_function(queue, nvmf_restart_admin_queue, queue);
    if (ret < 0) {
        nvmf_free(ioqs);
        return ret;
    }

    for (idx = 0; idx < nr_ioq; idx++) {
        queue = ioqs[idx];
        ret = nvmf_queue_call_function(queue, nvmf_restart_io_queue, queue);
        if (ret) {
            nvmf_free(ioqs);
            return -1;
        }
    }

    nvmf_ctrl_set_reset(ctrl, false);
    nvmf_free(ioqs);

    return 0;
}

nvmf_ctrl_t nvmf_ctrl_create(nvmf_options_t options)
{
    struct nvmf_ctrl *ctrl = NULL;
    struct nvmf_transport_ops *ops;
    struct nvmf_ctrl_options *opts = (struct nvmf_ctrl_options *)options;
    struct nvmf_queue *queue;
    bool lock_inited = false;

    /* Transport type must be resolved during options setup. */
    if (!opts || opts->transport_type == NVMF_TRANSPORT_INVALID || !opts->traddr ||
        !opts->trsvcid || !opts->trnqn) {
        goto out;
    }

    ops = nvmf_transport_lookup(opts->transport_type);
    if (!ops) {
        goto out;
    }

    ctrl = (struct nvmf_ctrl *)nvmf_calloc(1, sizeof(*ctrl));
    if (!ctrl) {
        return NULL;
    }

    ctrl->transport_ops = ops;
    ctrl->opts = options;
    if (pthread_mutex_init(&ctrl->process_lock, NULL) != 0) {
        nvmf_free(ctrl);
        return NULL;
    }
    lock_inited = true;
    if (pthread_mutex_init(&ctrl->channel_lock, NULL) != 0) {
        pthread_mutex_destroy(&ctrl->process_lock);
        nvmf_free(ctrl);
        return NULL;
    }
    ctrl->eventfd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    INIT_LIST_HEAD(&ctrl->channels);
    ctrl->queues = (struct nvmf_queue *)nvmf_calloc(opts->max_channels + 1, sizeof(struct nvmf_queue));
    if (!ctrl->queues) {
        goto out;
    }

    queue = ctrl->queues;
    nvmf_queue_init(queue, ctrl, 0);

    if (nvmf_ctrl_setup(ctrl)) {
        goto out;
    }

    return ctrl;

out:
    if (ctrl) {
        if (lock_inited) {
            pthread_mutex_destroy(&ctrl->process_lock);
        }
        pthread_mutex_destroy(&ctrl->channel_lock);
        nvmf_free(ctrl->queues);
        nvmf_free(ctrl);
    }

    return NULL;
}

void nvmf_ctrl_release(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;
    struct nvmf_queue *queue;
    struct nvmf_channel *ch, *tmp;

    pthread_mutex_lock(&__ctrl->process_lock);
    pthread_mutex_lock(&__ctrl->channel_lock);
    list_for_each_entry_safe (ch, tmp, &__ctrl->channels, node) {
        list_del_init(&ch->node);
        pthread_mutex_unlock(&__ctrl->channel_lock);
        pthread_mutex_unlock(&__ctrl->process_lock);
        nvmf_channel_destroy((nvmf_channel_t)ch);
        pthread_mutex_lock(&__ctrl->process_lock);
        pthread_mutex_lock(&__ctrl->channel_lock);
    }
    pthread_mutex_unlock(&__ctrl->channel_lock);
    pthread_mutex_unlock(&__ctrl->process_lock);

    queue = __ctrl->queues;
    nvmf_queue_call_function(queue, nvmf_stop_queue, queue);
    nvmf_queue_release(queue);

    nvmf_free(__ctrl->nslist);
    nvmf_free(__ctrl->queues);
    pthread_mutex_destroy(&__ctrl->process_lock);
    pthread_mutex_destroy(&__ctrl->channel_lock);
    nvmf_free(__ctrl);
}

static int nvmf_ctrl_wait_ready(struct nvmf_ctrl *ctrl, bool enable)
{
    int ret = -ENODEV;
    int retry = 0;
    __u32 reg_csts;
    __u32 bit = enable ? NVME_CSTS_RDY : 0;

    do {
        ret = nvmf_reg_read32(ctrl, NVME_REG_CSTS, &reg_csts);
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

int nvmf_ctrl_set_io_queues(struct nvmf_ctrl *ctrl, int queues)
{
    int ret = 0;
    __u32 qcount = (queues - 1) | ((queues - 1) << 16);

    ret = nvmf_set_features(ctrl, NVME_FEAT_NUM_QUEUES, qcount);

    return ret;
}

void nvmf_ctrl_process(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;
    uint64_t u = 0;

    log_trace();
    pthread_mutex_lock(&__ctrl->process_lock);
    nvmf_ctrl_set_running(ctrl, true);

    /* consume all events */
    read(__ctrl->eventfd, &u, sizeof(u));

    if (unlikely(nvmf_ctrl_get_reset(ctrl))) {
        nvmf_ctrl_reset(ctrl);
    }

    nvmf_ctrl_set_running(ctrl, false);
    pthread_mutex_unlock(&__ctrl->process_lock);
}

int nvmf_ctrl_fd(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->eventfd;
}

unsigned int nvmf_ctrl_cntlid(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->cntlid;
}

const char *nvmf_ctrl_sn(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->sn;
}

const char *nvmf_ctrl_mn(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->mn;
}

unsigned int nvmf_ctrl_nn(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->nn;
}

unsigned int nvmf_ctrl_vwc(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->vwc;
}

unsigned int nvmf_ctrl_oncs(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->oncs;
}

struct nvme_ns *nvmf_ctrl_find_ns(struct nvmf_ctrl *ctrl, unsigned int nsid)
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

int nvmf_ns_active_list_identify(struct nvmf_ctrl *ctrl)
{
    int ret = 0;

    ret = nvmf_identify(ctrl, NVME_ID_CNS_NS_ACTIVE_LIST, NULL);
    if (ret < 0) {
        log_warn("nvmf_identify NVME_ID_CNS_NS_ACTIVE_LIST failed, ret %d\n", ret);
        return ret;
    }

    return ret;
}

unsigned int nvmf_ctrl_mdts(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;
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
     * default NVMF_DEF_MDTS in fabrics.c; keep that behavior by falling back
     * to the same sector-based estimate if mdts is still 0 here.
     */
    if (!__ctrl->mdts) {
        return (1U << NVMF_DEF_MDTS) * NVMF_SECTOR_SIZE;
    }

    page_shift = (uint64_t)NVMF_DEF_PAGE_SHIFT + NVME_CAP_MPSMIN(__ctrl->reg_cap);
    page_size = 1ULL << page_shift;
    mdts_bytes = (1ULL << __ctrl->mdts) * page_size;

    if (mdts_bytes > UINT_MAX) {
        return UINT_MAX;
    }

    return (unsigned int)mdts_bytes;
}

unsigned int nvmf_ctrl_dsm_segments(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    if (!(__ctrl->oncs & NVME_CTRL_ONCS_DSM)) {
        return 0;
    } else {
        return NVME_DSM_MAX_RANGES;
    }
}

unsigned int nvmf_ns_count(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->nscount;
}

unsigned int nvmf_ns_nsid(nvmf_ctrl_t ctrl, unsigned int index)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    if (index >= __ctrl->nscount || !__ctrl->nslist) {
        return 0;
    }

    return __ctrl->nslist[index].nsid;
}

unsigned int nvmf_ns_id(nvmf_ctrl_t ctrl)
{
    struct nvmf_ctrl *__ctrl = (struct nvmf_ctrl *)ctrl;

    return __ctrl->opts->nsid;
}

unsigned char nvmf_ns_lbads(nvmf_ctrl_t ctrl, unsigned int nsid)
{
    struct nvme_ns *ns;

    ns = nvmf_ctrl_find_ns(ctrl, nsid);
    if (!ns) {
        log_warn("scan controller without nsid %d\n", nsid);
        return 0;
    }

    return ns->lbads;
}

unsigned long nvmf_ns_nsze(nvmf_ctrl_t ctrl, unsigned int nsid)
{
    struct nvme_ns *ns;

    ns = nvmf_ctrl_find_ns(ctrl, nsid);
    if (!ns) {
        log_warn("scan controller without nsid %d\n", nsid);
        return 0;
    }

    return ns->nsze;
}
