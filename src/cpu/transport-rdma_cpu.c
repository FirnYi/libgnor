/*
 * CPU path RDMA transport - Verbs implementation.
 * Queue creation, connection management, CQ completion handling, I/O submission.
 */

#include "internal/nvme-rdma-internal.h"
#include "internal/nvmf-private.h"
#include "internal/log.h"
#include "internal/utils.h"

#include <arpa/inet.h>
#include <assert.h>
#include <endian.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#include <rdma/rdma_cma.h>

/* ========== Verbs memory / QP helpers (CPU path only) ========== */

static void nvmf_rdma_mem_release_entry(struct nvmf_rdma_queue *rdma_queue,
                                        struct nvmf_rdma_mem *mem)
{
    if (!rdma_queue || !mem) {
        return;
    }
    if (mem->mr) {
        ibv_dereg_mr(mem->mr);
        mem->mr = NULL;
    }
    if (!mem->externally_registered && rdma_queue->buddy && mem->addr) {
        buddy_free(rdma_queue->buddy, mem->addr);
    }
    nvmf_free(mem);
}

void *nvmf_rdma_mem_alloc(struct nvmf_queue *queue, size_t size)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    struct nvmf_rdma_mem *mem;
    void *addr;

    if (queue->gpu_only) {
        return NULL;
    }
    if (!rdma_queue || !rdma_queue->buddy || size == 0) {
        log_warn("queue[%d] rdma_mem_alloc invalid, rdma_queue %p buddy %p size %zu\n",
                 queue ? queue->qid : -1, rdma_queue, rdma_queue ? rdma_queue->buddy : NULL, size);
        return NULL;
    }

    addr = buddy_alloc(rdma_queue->buddy, (int)size);
    if (!addr) {
        log_warn("queue[%d] buddy_alloc failed, size %zu\n", rdma_queue->queue->qid, size);
        return NULL;
    }

    mem = nvmf_calloc(1, sizeof(*mem));
    if (!mem) {
        buddy_free(rdma_queue->buddy, addr);
        return NULL;
    }

    mem->addr = addr;
    mem->len = size;
    mem->mr = NULL;
    mem->externally_registered = false;

    pthread_mutex_lock(&rdma_queue->mem_lock);
    list_add_tail(&mem->node, &rdma_queue->mem_list);
    pthread_mutex_unlock(&rdma_queue->mem_lock);

    return addr;
}

int nvmf_rdma_mem_free(struct nvmf_queue *queue, void *addr)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    struct nvmf_rdma_mem *mem, *tmp;
    int ret = -EINVAL;

    if (queue->gpu_only) {
        return -ENOTSUP;
    }
    if (!rdma_queue || !addr) {
        return -EINVAL;
    }

    pthread_mutex_lock(&rdma_queue->mem_lock);
    list_for_each_entry_safe (mem, tmp, &rdma_queue->mem_list, node) {
        if (mem->addr == addr) {
            list_del(&mem->node);
            ret = 0;
            break;
        }
    }
    pthread_mutex_unlock(&rdma_queue->mem_lock);

    if (ret == 0) {
        nvmf_rdma_mem_release_entry(rdma_queue, mem);
    }

    return ret;
}

bool nvmf_rdma_mem_lookup(struct nvmf_queue *queue, void *addr, size_t len, void **mr_out)
{
    struct nvmf_rdma_queue *rdma_queue;
    struct nvmf_rdma_mem *mem;
    bool matched = false;

    if (queue->gpu_only) {
        return false;
    }
    if (!queue || !queue->priv || !addr || len == 0) {
        return false;
    }
    if (mr_out) {
        *mr_out = NULL;
    }

    rdma_queue = (struct nvmf_rdma_queue *)queue->priv;

    pthread_mutex_lock(&rdma_queue->mem_lock);
    list_for_each_entry (mem, &rdma_queue->mem_list, node) {
        /*
         * Match if this iov lies entirely inside a registered region. Exact base match
         * (mem->addr == addr) is insufficient: a single MR for a large GPU buffer must
         * satisfy iovs with iov_base at offsets inside that buffer (e.g. 4KiB chunks).
         */
        uintptr_t p = (uintptr_t)addr;
        uintptr_t b = (uintptr_t)mem->addr;
        if (p >= b && len <= mem->len && p + len <= b + mem->len) {
            matched = true;
            if (mr_out) {
                *mr_out = mem->mr ? (void *)mem->mr : (void *)rdma_queue->data_mr;
            }
            break;
        }
    }
    pthread_mutex_unlock(&rdma_queue->mem_lock);

    return matched;
}

bool nvmf_rdma_mem_matches(struct nvmf_queue *queue, void *addr, size_t len)
{
    return nvmf_rdma_mem_lookup(queue, addr, len, NULL);
}

int nvmf_rdma_mem_register_ptr(struct nvmf_queue *queue, void *addr, size_t len, void **handle_out)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    struct nvmf_rdma_mem *mem;
    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;

    if (!queue || !queue->priv || !addr || len == 0 || !handle_out || queue->gpu_only) {
        return -EINVAL;
    }
    if (!rdma_queue->pd) {
        return -EIO;
    }

    mem = nvmf_calloc(1, sizeof(*mem));
    if (!mem) {
        return -ENOMEM;
    }
    mem->addr = addr;
    mem->len = len;
    mem->externally_registered = true;
    mem->mr = ibv_reg_mr(rdma_queue->pd, addr, len, access);
    if (!mem->mr) {
        nvmf_free(mem);
        return -ENOMEM;
    }

    pthread_mutex_lock(&rdma_queue->mem_lock);
    list_add_tail(&mem->node, &rdma_queue->mem_list);
    pthread_mutex_unlock(&rdma_queue->mem_lock);

    *handle_out = mem;
    return 0;
}

int nvmf_rdma_mem_unregister_ptr(struct nvmf_queue *queue, void *handle)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    struct nvmf_rdma_mem *mem = (struct nvmf_rdma_mem *)handle;
    struct nvmf_rdma_mem *iter;
    int ret = -EINVAL;

    if (!queue || !queue->priv || !handle || queue->gpu_only) {
        return -EINVAL;
    }

    pthread_mutex_lock(&rdma_queue->mem_lock);
    list_for_each_entry (iter, &rdma_queue->mem_list, node) {
        if (iter == mem) {
            list_del(&iter->node);
            ret = 0;
            break;
        }
    }
    pthread_mutex_unlock(&rdma_queue->mem_lock);

    if (ret == 0) {
        nvmf_rdma_mem_release_entry(rdma_queue, mem);
    }
    return ret;
}

int nvmf_rdma_recv_cqe(struct nvmf_rdma_queue *rdma_queue, struct nvme_completion *cqe)
{
    struct ibv_recv_wr recv_wr = {0}, *bad_wr;
    struct ibv_sge sge;

    sge.addr = (uint64_t)cqe;
    sge.length = sizeof(struct nvme_completion);
    sge.lkey = rdma_queue->cqe_mr->lkey;

    recv_wr.next = NULL;
    recv_wr.wr_id = (uintptr_t)cqe;
    recv_wr.sg_list = &sge;
    recv_wr.num_sge = 1;

    return ibv_post_recv(rdma_queue->qp, &recv_wr, &bad_wr);
}

int nvmf_rdma_shrink_for_gpu(struct nvmf_queue *queue)
{
    struct nvmf_rdma_queue *rdma_queue;
    struct nvmf_rdma_mem *mem, *tmp;

    if (queue->gpu_only || !queue->priv) {
        return -EINVAL;
    }

    rdma_queue = (struct nvmf_rdma_queue *)queue->priv;

    pthread_mutex_lock(&rdma_queue->mem_lock);
    list_for_each_entry_safe (mem, tmp, &rdma_queue->mem_list, node) {
        list_del(&mem->node);
        nvmf_rdma_mem_release_entry(rdma_queue, mem);
    }
    INIT_LIST_HEAD(&rdma_queue->mem_list);
    pthread_mutex_unlock(&rdma_queue->mem_lock);

    if (rdma_queue->data_mr) {
        ibv_dereg_mr(rdma_queue->data_mr);
        rdma_queue->data_mr = NULL;
    }

    if (rdma_queue->cmd_mr) {
        ibv_dereg_mr(rdma_queue->cmd_mr);
        rdma_queue->cmd_mr = NULL;
    }

    if (rdma_queue->buddy) {
        buddy_destroy(rdma_queue->buddy);
        rdma_queue->buddy = NULL;
    }

    if (rdma_queue->slab_priv) {
        slab_destroy(rdma_queue->slab_priv);
        rdma_queue->slab_priv = NULL;
    }

    return 0;
}

/* ========== Verbs queue creation / connection (CPU path) ========== */

static int nvmf_rdma_queue_addr_handler(struct nvmf_rdma_queue *rdma_queue,
                                        struct rdma_cm_id *cm_id)
{
    bool busy_poll = rdma_queue->queue->ctrl->opts->rdma_busy_poll;

    if (rdma_resolve_route(cm_id, 1000)) {
        log_error("queue[%d] rdma_resolve_route failed, %m\n", rdma_queue->queue->qid);
        return -errno;
    }

    rdma_queue->pd = ibv_alloc_pd(cm_id->verbs);
    if (!rdma_queue->pd) {
        log_error("queue[%d] ibv_alloc_pd failed, %m\n", rdma_queue->queue->qid);
        return -errno;
    }

    if (!busy_poll) {
        rdma_queue->comp_channel = ibv_create_comp_channel(cm_id->verbs);
        if (!rdma_queue->comp_channel) {
            log_error("queue[%d] ibv_create_comp_channel failed, %m\n", rdma_queue->queue->qid);
            goto pd_error;
        }
        nvmf_set_nonblock(rdma_queue->comp_channel->fd);
    }

    rdma_queue->cq = ibv_create_cq(cm_id->verbs, rdma_queue->queue->qsize * 2, rdma_queue,
                                   rdma_queue->comp_channel, 0);
    if (!rdma_queue->cq) {
        log_error("queue[%d] ibv_create_cq failed, %m\n", rdma_queue->queue->qid);
        goto pd_error;
    }

    if (!busy_poll) {
        if (ibv_req_notify_cq(rdma_queue->cq, 0)) {
            log_error("queue[%d] ibv_req_notify_cq failed, %m\n", rdma_queue->queue->qid);
            goto cq_error;
        }
    }

    rdma_queue->cq_events = 0;
    return 0;

cq_error:
    ibv_destroy_cq(rdma_queue->cq);
pd_error:
    ibv_dealloc_pd(rdma_queue->pd);
    return -EIO;
}

static int nvmf_rdma_queue_route_handler(struct nvmf_rdma_queue *rdma_queue,
                                         struct rdma_cm_id *cm_id)
{
    struct ibv_qp_init_attr init_attr = {0};
    struct rdma_conn_param param = {0};
    struct nvme_rdma_cm_req req = {0};
    struct ibv_device_attr dev_attr = {0};
    int ret;

    log_trace();
    ret = ibv_query_device(cm_id->verbs, &dev_attr);
    if (ret) {
        log_error("queue[%d] ibv_query_device failed, %m\n", rdma_queue->queue->qid);
        return -errno;
    }

    init_attr.qp_context = (void *)rdma_queue->cm_id->context;
    init_attr.send_cq = rdma_queue->cq;
    init_attr.recv_cq = rdma_queue->cq;
    init_attr.cap.max_send_wr = 2 * rdma_queue->queue->qsize + 1;
    init_attr.cap.max_recv_wr = rdma_queue->queue->qsize + 1;
    init_attr.cap.max_send_sge = 2;
    init_attr.cap.max_recv_sge = 2;
    init_attr.qp_type = IBV_QPT_RC;

    ret = rdma_create_qp(rdma_queue->cm_id, rdma_queue->pd, &init_attr);
    if (ret) {
        log_error("queue[%d] rdma_create_qp failed, %m\n", rdma_queue->queue->qid);
        return -errno;
    }

    rdma_queue->qp = rdma_queue->cm_id->qp;

    req.recfmt = htole16(NVME_RDMA_CM_FMT_1_0);
    req.qid = htole16(rdma_queue->queue->qid);
    req.hrqsize = htole16(rdma_queue->queue->qsize);
    req.hsqsize = htole16(rdma_queue->queue->qsize - 1);

    param.responder_resources = dev_attr.max_qp_rd_atom;
    param.retry_count = 7;
    param.rnr_retry_count = 7;
    param.private_data = &req;
    param.private_data_len = sizeof(struct nvme_rdma_cm_req);

    ret = rdma_connect(cm_id, &param);
    if (ret) {
        log_error("queue[%d] rdma_connect failed, %m\n", rdma_queue->queue->qid);
        return -errno;
    }

    return 0;
}

static int nvmf_rdma_queue_established_handler(struct nvmf_rdma_queue *rdma_queue,
                                               struct rdma_cm_id *cm_id)
{
    (void)cm_id;
    rdma_queue->queue->state = QUEUE_STATE_READY;
    return 0;
}

static int nvmf_rdma_cma_handler(struct nvmf_rdma_queue *rdma_queue, struct rdma_cm_id *cm_id,
                                 struct rdma_cm_event *event)
{
    int ret = 0;

    log_debug("queue[%d] handle cma event %d (%s), status %d\n", rdma_queue->queue->qid,
              event->event, rdma_event_str(event->event), event->status);
    switch (event->event) {
    case RDMA_CM_EVENT_ADDR_RESOLVED:
        ret = nvmf_rdma_queue_addr_handler(rdma_queue, cm_id);
        break;
    case RDMA_CM_EVENT_ROUTE_RESOLVED:
        ret = nvmf_rdma_queue_route_handler(rdma_queue, cm_id);
        break;
    case RDMA_CM_EVENT_ESTABLISHED:
        ret = nvmf_rdma_queue_established_handler(rdma_queue, cm_id);
        break;
    case RDMA_CM_EVENT_ADDR_ERROR:
    case RDMA_CM_EVENT_ROUTE_ERROR:
    case RDMA_CM_EVENT_CONNECT_ERROR:
    case RDMA_CM_EVENT_UNREACHABLE:
    case RDMA_CM_EVENT_REJECTED:
        log_error("queue[%d] handle cma event %d (%s), status %d\n", rdma_queue->queue->qid,
                  event->event, rdma_event_str(event->event), event->status);
        ret = -1;
        break;
    case RDMA_CM_EVENT_DISCONNECTED:
    case RDMA_CM_EVENT_ADDR_CHANGE:
    case RDMA_CM_EVENT_TIMEWAIT_EXIT:
        rdma_queue->queue->state = QUEUE_STATE_DYING;
        log_debug("queue[%d] handle cma event %d (%s), status %d\n", rdma_queue->queue->qid,
                  event->event, rdma_event_str(event->event), event->status);
        ret = -1;
        break;
    default:
        ret = -1;
        break;
    }

    return ret;
}

static int nvmf_rdma_cm_event(struct nvmf_queue *queue, short revents)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    struct rdma_event_channel *channel = rdma_queue->cma_channel;
    struct rdma_cm_event *event;
    int ret = 0;

    (void)revents;
    log_trace();
    while (rdma_get_cm_event(channel, &event) == 0) {
        ret = nvmf_rdma_cma_handler(rdma_queue, rdma_queue->cm_id, event);
        rdma_ack_cm_event(event);

        if (ret) {
            break;
        }
    }

    if (errno != EAGAIN && errno != EWOULDBLOCK) {
        log_error("rdma_get_cm_event failed, %m\n");
        return -1;
    }

    return ret;
}

static int nvmf_rdma_initialize_connection(struct nvmf_rdma_queue *rdma_queue)
{
    struct nvmf_queue *queue = rdma_queue->queue;
    struct nvmf_ctrl_options *opts;
    struct sockaddr_storage taddr;
    struct addrinfo *res = NULL;
    int ret;

    rdma_queue->cma_channel = rdma_create_event_channel();
    if (!rdma_queue->cma_channel) {
        log_error("queue[%d] rdma_create_event_channel failed, %m\n", rdma_queue->queue->qid);
        return -errno;
    }

    nvmf_set_nonblock(rdma_queue->cma_channel->fd);

    nvmf_queue_set_event(rdma_queue->queue, rdma_queue->cma_channel->fd, nvmf_rdma_cm_event, NULL);

    if (rdma_create_id(rdma_queue->cma_channel, &rdma_queue->cm_id, (void *)rdma_queue,
                       RDMA_PS_TCP)) {
        log_error("queue[%d] rdma_create_id failed, %m\n", rdma_queue->queue->qid);
        return -errno;
    }

    opts = queue->ctrl->opts;
    if (getaddrinfo(opts->traddr, NULL, NULL, &res)) {
        log_error("getaddrinfo failed: %s, %m\n", opts->traddr);
        ret = -EINVAL;
        goto fail;
    }

    if (res->ai_family == PF_INET) {
        memcpy(&taddr, res->ai_addr, sizeof(struct sockaddr_in));
        ((struct sockaddr_in *)&taddr)->sin_port = htons((uint16_t)atoi(opts->trsvcid));
    } else if (res->ai_family == PF_INET6) {
        memcpy(&taddr, res->ai_addr, sizeof(struct sockaddr_in6));
        ((struct sockaddr_in6 *)&taddr)->sin6_port = htons((uint16_t)atoi(opts->trsvcid));
    }

    if (res) {
        freeaddrinfo(res);
    }

    if (rdma_resolve_addr(rdma_queue->cm_id, NULL, (struct sockaddr *)&taddr, 2000)) {
        log_error("queue[%d] rdma_resolve_addr failed, %m\n", rdma_queue->queue->qid);
        ret = -errno;
        goto fail;
    }

    return nvmf_queue_wait_state(rdma_queue->queue, QUEUE_STATE_READY, 5000);

fail:
    if (rdma_queue->cm_id) {
        rdma_destroy_id(rdma_queue->cm_id);
        rdma_queue->cm_id = NULL;
    }
    if (rdma_queue->cma_channel) {
        rdma_destroy_event_channel(rdma_queue->cma_channel);
        rdma_queue->cma_channel = NULL;
    }
    return ret;
}

static int nvmf_rdma_queue_buffer_setup(struct nvmf_rdma_queue *rdma_queue)
{
    struct nvmf_queue *queue = rdma_queue->queue;
    struct nvme_completion *cqe;
    void *addr;
    size_t length;
    int access;
    int i;

    addr = slab_base(rdma_queue->slab_priv);
    length = slab_size(rdma_queue->slab_priv) * slab_objects(rdma_queue->slab_priv);
    access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ;
    rdma_queue->cmd_mr = ibv_reg_mr(rdma_queue->pd, addr, length, access);
    if (!rdma_queue->cmd_mr) {
        log_error("queue[%d] ibv_reg_mr for cmd_mr failed, %m\n", queue->qid);
        return -errno;
    }
    log_debug("queue[%d] cmd mr LKEY[%x], RKEY[%x], base %p, size %zu\n", queue->qid,
              rdma_queue->cmd_mr->lkey, rdma_queue->cmd_mr->rkey, addr, length);

    addr = buddy_base(rdma_queue->buddy);
    length = buddy_size(rdma_queue->buddy) * buddy_nmemb(rdma_queue->buddy);
    access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    rdma_queue->data_mr = ibv_reg_mr(rdma_queue->pd, addr, length, access);
    if (!rdma_queue->data_mr) {
        log_error("queue[%d] ibv_reg_mr for data_mr failed, %m\n", queue->qid);
        return -errno;
    }
    log_debug("queue[%d] data mr LKEY[%x], RKEY[%x], base %p, size %zu\n",
              queue->qid, rdma_queue->data_mr->lkey, rdma_queue->data_mr->rkey, addr, length);

    rdma_queue->cqes =
        (struct nvme_completion *)nvmf_calloc(sizeof(struct nvme_completion), queue->qsize);
    addr = rdma_queue->cqes;
    length = sizeof(struct nvme_completion) * queue->qsize;
    access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    rdma_queue->cqe_mr = ibv_reg_mr(rdma_queue->pd, addr, length, access);
    if (!rdma_queue->cqe_mr) {
        log_error("queue[%d] ibv_reg_mr for cqe_mr failed, %m\n", queue->qid);
        return -errno;
    }
    log_debug("queue[%d] cqe mr LKEY[%x], RKEY[%x], base %p, size %zu\n", queue->qid,
              rdma_queue->cqe_mr->lkey, rdma_queue->cqe_mr->rkey, addr, length);

    for (i = 0; i < rdma_queue->queue->qsize; i++) {
        cqe = rdma_queue->cqes + i;
        if (nvmf_rdma_recv_cqe(rdma_queue, cqe)) {
            log_error("queue[%d] ibv_post_recv failed, %m\n", rdma_queue->queue->qid);
            return -errno;
        }
    }

    if (rdma_queue->comp_channel) {
        nvmf_queue_set_event(rdma_queue->queue, rdma_queue->comp_channel->fd, nvmf_rdma_cq_event,
                             NULL);
    }

    return 0;
}

static int nvmf_rdma_free_resource(struct nvmf_rdma_queue *rdma_queue)
{
    struct rdma_cm_id *cm_id;
    struct rdma_event_channel *cma_channel;

    log_trace();

    if (rdma_queue->cq) {
        if (rdma_queue->comp_channel) {
            nvmf_rdma_cq_event(rdma_queue->queue, POLLIN);
            ibv_ack_cq_events(rdma_queue->cq, rdma_queue->cq_events);
            nvmf_queue_set_event(rdma_queue->queue, rdma_queue->comp_channel->fd, NULL, NULL);
        }
        ibv_destroy_cq(rdma_queue->cq);
        rdma_queue->cq = NULL;
    }

    cm_id = rdma_queue->cm_id;
    cma_channel = rdma_queue->cma_channel;

    if (cm_id) {
        rdma_disconnect(cm_id);
        nvmf_queue_wait_state(rdma_queue->queue, QUEUE_STATE_DYING, 2000);
        if (cma_channel) {
            nvmf_queue_set_event(rdma_queue->queue, cma_channel->fd, NULL, NULL);
        }
        rdma_destroy_qp(cm_id);
        rdma_queue->cm_id = NULL;
    }

    if (rdma_queue->cmd_mr) {
        ibv_dereg_mr(rdma_queue->cmd_mr);
        rdma_queue->cmd_mr = NULL;
    }

    if (rdma_queue->data_mr) {
        ibv_dereg_mr(rdma_queue->data_mr);
        rdma_queue->data_mr = NULL;
    }

    if (rdma_queue->cqe_mr) {
        ibv_dereg_mr(rdma_queue->cqe_mr);
        rdma_queue->cqe_mr = NULL;
    }

    if (rdma_queue->comp_channel) {
        ibv_destroy_comp_channel(rdma_queue->comp_channel);
        rdma_queue->comp_channel = NULL;
    }

    if (rdma_queue->pd) {
        ibv_dealloc_pd(rdma_queue->pd);
        rdma_queue->pd = NULL;
    }

    if (cm_id) {
        rdma_destroy_id(cm_id);
    }

    if (cma_channel) {
        rdma_destroy_event_channel(cma_channel);
    }

    return 0;
}

int nvmf_rdma_verbs_create_queue(struct nvmf_queue *queue)
{
    struct nvmf_rdma_queue *rdma_queue;
    int ret = 0, qsize, pages;

    log_trace();
    rdma_queue = nvmf_calloc(1, sizeof(*rdma_queue));
    if (!rdma_queue) {
        return -ENOMEM;
    }

    rdma_queue->queue = queue;
    queue->priv = rdma_queue;
    INIT_LIST_HEAD(&rdma_queue->mem_list);
    if (pthread_mutex_init(&rdma_queue->mem_lock, NULL) != 0) {
        queue->priv = NULL;
        nvmf_free(rdma_queue);
        return -ENOMEM;
    }

    if (queue->qid == 0) {
        rdma_queue->cmnd_capsule_len = sizeof(struct nvme_command);
        qsize = NVME_AQ_DEPTH;
        pages = 2;
    } else {
        rdma_queue->cmnd_capsule_len = queue->ctrl->ioccsz * 16;
        qsize = queue->ctrl->opts->qsize;
        pages = (1 << queue->ctrl->mdts) * NVMF_SECTOR_SIZE * qsize / PAGESIZE /
                NVMF_RDMA_BUDDY_PREALLOC_DIV * NVMF_RDMA_BUDDY_PREALLOC_MUL;
    }

    if (pages < 2) {
        pages = 2;
    }
    pages = nvmf_roundup_pow2((unsigned int)pages);

    log_debug("queue[%d] qsize %d, pages %d\n", queue->qid, qsize, pages);
    queue->qsize = qsize;
    queue->slab_req = slab_create("", sizeof(struct nvmf_request), qsize);
    if (!queue->slab_req) {
        log_error("queue[%d] slab_create for request failed, %m\n", queue->qid);
        ret = -ENOMEM;
        goto free_queue;
    }

    rdma_queue->slab_priv = slab_create("", sizeof(struct nvmf_rdma_priv), qsize);
    if (!rdma_queue->slab_priv) {
        log_error("queue[%d] slab_create for private data failed, %m\n", queue->qid);
        ret = -ENOMEM;
        goto free_slab;
    }

    rdma_queue->buddy = buddy_create(pages, PAGESIZE);
    if (!rdma_queue->buddy) {
        log_error("queue[%d] buddy_create for data failed, %m\n", queue->qid);
        ret = -ENOMEM;
        goto free_priv;
    }
    log_info("queue[%d] buddy pool base %p, page_size %u, pages %u, total_bytes %zu\n",
             queue->qid,
             buddy_base(rdma_queue->buddy),
             buddy_size(rdma_queue->buddy),
             buddy_nmemb(rdma_queue->buddy),
             (size_t)buddy_size(rdma_queue->buddy) * buddy_nmemb(rdma_queue->buddy));

    ret = nvmf_rdma_initialize_connection(rdma_queue);
    if (ret < 0) {
        goto free_priv;
    }

    ret = nvmf_rdma_queue_buffer_setup(rdma_queue);
    if (ret < 0) {
        nvmf_rdma_free_resource(rdma_queue);
        goto free_priv;
    }

    return 0;

free_priv:
    slab_destroy(rdma_queue->slab_priv);
free_slab:
    slab_destroy(queue->slab_req);
free_queue:
    pthread_mutex_destroy(&rdma_queue->mem_lock);
    nvmf_free(rdma_queue);
    queue->priv = NULL;
    return ret;
}

int nvmf_rdma_verbs_release_queue(struct nvmf_queue *queue)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    int ret = 0;

    log_trace();

    nvmf_rdma_free_resource(rdma_queue);

    if (rdma_queue->cqes) {
        nvmf_free(rdma_queue->cqes);
        rdma_queue->cqes = NULL;
    }

    if (rdma_queue->slab_priv) {
        slab_destroy(rdma_queue->slab_priv);
        rdma_queue->slab_priv = NULL;
    }

    if (queue->slab_req) {
        slab_destroy(queue->slab_req);
        queue->slab_req = NULL;
    }

    if (rdma_queue->mem_list.next != NULL) {
        struct nvmf_rdma_mem *mem, *tmp;

        pthread_mutex_lock(&rdma_queue->mem_lock);
        list_for_each_entry_safe (mem, tmp, &rdma_queue->mem_list, node) {
            list_del(&mem->node);
            nvmf_rdma_mem_release_entry(rdma_queue, mem);
        }
        pthread_mutex_unlock(&rdma_queue->mem_lock);
    }

    if (rdma_queue->buddy) {
        buddy_destroy(rdma_queue->buddy);
        rdma_queue->buddy = NULL;
    }

    pthread_mutex_destroy(&rdma_queue->mem_lock);

    nvmf_free(rdma_queue);
    queue->priv = NULL;

    return ret;
}

int nvmf_rdma_verbs_restart_queue(struct nvmf_queue *queue)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    int ret;

    log_debug("queue[%d] restart rdma queue\n", queue->qid);
    nvmf_rdma_free_resource(rdma_queue);

    ret = nvmf_rdma_initialize_connection(rdma_queue);
    if (ret < 0) {
        return ret;
    }

    ret = nvmf_rdma_queue_buffer_setup(rdma_queue);
    if (ret < 0) {
        return ret;
    }

    return 0;
}

/* ========== CQ completion handling ========== */

int nvmf_rdma_cq_handle_recv(struct nvmf_queue *queue, struct nvmf_rdma_queue *rdma_queue,
                                    struct nvme_completion *cqe)
{
    struct nvmf_request *req;
    struct nvmf_rdma_priv *priv;
    __u16 tag = cqe->command_id;

    log_debug("queue[%d] handle rsp, result: 0x%lx, tag[0x%x] sq_head: %d, sq_id: %d, "
              "command_id: 0x%x, status: 0x%x\n",
              queue->qid, (unsigned long)le64toh(cqe->result.u64), cqe->command_id,
              le16toh(cqe->sq_head), le16toh(cqe->sq_id), cqe->command_id, le16toh(cqe->status));

    req = nvmf_queue_req_by_tag(queue, tag);
    if (!req) {
        /* TODO need reset controller */
        log_error("queue[%d] tag[0x%x] invalid tag from controller\n", queue->qid, tag);

        return 0;
    }

    nvmf_request_set_lat(req, REQ_WC_RECV);
    /* copy pdu to request body */
    priv = (struct nvmf_rdma_priv *)req->priv;
    priv->cqe = *cqe;

    /*
     * For reads, only copy into user iovs when the data buffer is an internal
     * bounce buffer. External registered buffers are already the final target.
     */
    if (!nvme_is_write(req->cmd) && !priv->data_external) {
        nvmf_buf_to_iov(req->iovs, req->iovcnt, priv->data);
    }

    nvmf_request_set_lat(req, REQ_COMPLETE);
    nvmf_queue_req_finish(req);

    if (req->cb) {
        req->cb(req, req->opaque);
    }

    nvmf_req_set_done(req, true);

    return 0;
}

int nvmf_rdma_cq_event_handler(struct nvmf_queue *queue, struct nvmf_rdma_queue *rdma_queue)
{
    struct ibv_wc wc;
    struct nvme_completion *cqe;
    const char *opcode_str;

    log_trace();
    while ((ibv_poll_cq(rdma_queue->cq, 1, &wc)) > 0) {
        switch (wc.opcode) {
        case IBV_WC_SEND:
            opcode_str = "SEND";
            break;
        case IBV_WC_RECV:
            opcode_str = "RECV";
            break;
        default:
            opcode_str = "OTHER";
            break;
        }

        log_debug("queue[%d] status = 0x%x (%s), opcode = 0x%x (%s)\n", queue->qid, wc.status,
                  ibv_wc_status_str(wc.status), wc.opcode, opcode_str);
        if (wc.status == IBV_WC_WR_FLUSH_ERR) {
            continue;
        } else if (wc.status != IBV_WC_SUCCESS) {
            log_error("queue[%d] status = 0x%x (%s), opcode = 0x%x (%s), wr_id = %p, vendor_err = 0x%x, qp_num = 0x%x\n",
                      queue->qid, wc.status, ibv_wc_status_str(wc.status), wc.opcode, opcode_str,
                      (void *)wc.wr_id, wc.vendor_err, wc.qp_num);
            nvmf_queue_set_error(queue);
            nvmf_ctrl_set_reset(queue->ctrl, true);
            nvmf_ctrl_kick(queue->ctrl);
            return -1;
        }

        switch (wc.opcode) {
        case IBV_WC_SEND:
            log_debug("send completion\n");
            break;
        case IBV_WC_RECV:
            cqe = (struct nvme_completion *)wc.wr_id;
            nvmf_rdma_cq_handle_recv(queue, rdma_queue, cqe);
            if (nvmf_rdma_recv_cqe(rdma_queue, cqe)) {
                log_error("queue[%d] ibv_post_recv failed, %m\n", rdma_queue->queue->qid);
                return -errno;
            }
            break;
        default:
            break;
        }
    }

    return 0;
}

int nvmf_rdma_cq_event(struct nvmf_queue *queue, short revents)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    struct ibv_cq *ev_cq;
    void *ev_ctx;

    log_trace();

    if (ibv_get_cq_event(rdma_queue->comp_channel, &ev_cq, &ev_ctx)) {
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            /* TODO reconnect */
            log_error("queue[%d] ibv_get_cq_event fatal, %m\n", rdma_queue->queue->qid);
        }
    }

    if (rdma_queue->cq != ev_cq) {
        /*
         * TODO reconnect
         * log_error(ctrl, "queue[%d] ibv_get_cq_event mismatched cq\n",
         *           rdma_queue->queue->qid);
         */
    }

    if (ibv_req_notify_cq(rdma_queue->cq, 0)) {
        log_error("queue[%d] ibv_req_notify_cq failed, %m\n", rdma_queue->queue->qid);
    }

    rdma_queue->cq_events++;
    if (rdma_queue->cq_events >= COALESCED_CQE) {
        ibv_ack_cq_events(rdma_queue->cq, rdma_queue->cq_events);
        rdma_queue->cq_events = 0;
    }

    nvmf_rdma_cq_event_handler(queue, rdma_queue);

    return 0;
}

int nvmf_rdma_queue_event(struct nvmf_queue *queue)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;

    if (!rdma_queue || !rdma_queue->cq) {
        return 0;
    }

    return nvmf_rdma_cq_event_handler(queue, rdma_queue);
}

struct nvmf_request *nvmf_rdma_alloc_request(struct nvmf_queue *queue)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    struct nvmf_request *req;
    struct nvmf_rdma_priv *priv;

    req = (struct nvmf_request *)slab_alloc(queue->slab_req);
    if (!req) {
        return NULL;
    }

    priv = (struct nvmf_rdma_priv *)slab_alloc(rdma_queue->slab_priv);
    assert(priv); /* it should not happen */

    memset(req, 0x00, sizeof(*req));
    memset(priv, 0x00, sizeof(*priv));

    req->priv = priv;
    req->cmd = &priv->cmd;
    req->cqe = &priv->cqe;

    return req;
}

void nvmf_rdma_free_request(struct nvmf_request *req)
{
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)req->queue->priv;
    struct nvmf_rdma_priv *priv = (struct nvmf_rdma_priv *)req->priv;
    log_trace();

    if (priv->data_size && !priv->data_external) {
        if (priv->data_mr) {
            ibv_dereg_mr(priv->data_mr);
            nvmf_free(priv->data);
        } else {
            buddy_free(rdma_queue->buddy, priv->data);
        }
    }

    slab_free(rdma_queue->slab_priv, req->priv);
    slab_free(req->queue->slab_req, req);
}

static inline size_t nvme_rdma_incapsule_size(struct nvmf_rdma_queue *queue)
{
    return queue->cmnd_capsule_len - sizeof(struct nvme_command);
}

static inline int nvme_rdma_set_sg_null(struct nvmf_ctrl *ctrl, struct nvme_command *cmd)
{
    struct nvme_keyed_sgl_desc *sg = &cmd->common.dptr.ksgl;

    sg->addr = 0;
    set_unaligned_le24((__u8 *)&sg->length, 0);
    set_unaligned_le32((__u8 *)&sg->key, 0);
    sg->type = (NVME_KEY_SGL_FMT_DATA_DESC << 4);

    log_debug("cmd = 0x%x, addr = 0x%llx\n", cmd->common.opcode, sg->addr);
    return 0;
}

static inline int nvme_rdma_set_sg_incapsule(struct nvmf_ctrl *ctrl, struct nvmf_request *req,
                                             struct nvmf_rdma_queue *rdma_queue,
                                             struct nvme_command *cmd, __u32 bufflen,
                                             struct ibv_sge *sge)
{
    struct nvme_sgl_desc *sg = &cmd->common.dptr.sgl;
    struct nvmf_rdma_priv *priv = (struct nvmf_rdma_priv *)req->priv;
    struct ibv_mr *data_mr = rdma_queue->data_mr;

    if (priv->data_mr) {
        data_mr = priv->data_mr;
    }

    /* sgl in cmd */
    sg->addr = htole64(rdma_queue->queue->ctrl->icdoff);
    sg->length = htole32(bufflen);
    sg->type = (NVME_SGL_FMT_DATA_DESC << 4) | NVME_SGL_FMT_OFFSET;

    /* sge for incapsule data */
    sge->addr = (uint64_t)priv->data;
    sge->length = priv->data_size;
    sge->lkey = data_mr->lkey;

    log_debug("cmd = 0x%x, addr = 0x%llx, length = %d, incapsule sge addr = 0x%lx, "
              "length = %d, lkey = 0x%x\n",
              cmd->common.opcode, sg->addr, le32toh(sg->length), sge->addr, sge->length, sge->lkey);

    return 1;
}

static inline int nvme_rdma_set_sg_host_data(struct nvmf_ctrl *ctrl, struct nvmf_request *req,
                                             struct nvmf_rdma_queue *rdma_queue,
                                             struct nvme_command *cmd)
{
    struct nvme_keyed_sgl_desc *sg = &cmd->common.dptr.ksgl;
    struct nvmf_rdma_priv *priv = (struct nvmf_rdma_priv *)req->priv;
    struct ibv_mr *data_mr = rdma_queue->data_mr;

    if (priv->data_mr) {
        data_mr = priv->data_mr;
    }

    sg->addr = (__le64)priv->data;
    set_unaligned_le24((__u8 *)&sg->length, priv->data_size);
    set_unaligned_le32((__u8 *)&sg->key, data_mr->rkey);
    sg->type = (NVME_KEY_SGL_FMT_DATA_DESC << 4) | NVME_SGL_FMT_ADDRESS;

    log_debug("cmd = 0x%x, length = %ld, addr = %p, key = 0x%x\n", cmd->common.opcode,
              priv->data_size, data_mr->addr, data_mr->rkey);

    return 0;
}

static inline int nvmf_rdma_map_data(struct nvmf_request *req, struct nvmf_rdma_queue *rdma_queue,
                                     size_t data_len, struct ibv_sge *sge)
{
    struct nvmf_ctrl *ctrl = rdma_queue->queue->ctrl;
    struct nvme_command *cmd = req->cmd;
    bool is_write = nvme_is_write(cmd);
    int ret;

    cmd->common.flags |= NVME_CMD_SGL_METABUF;

    if (!data_len) {
        ret = nvme_rdma_set_sg_null(ctrl, cmd);
    } else if (is_write && data_len <= nvme_rdma_incapsule_size(rdma_queue)) {
        ret = nvme_rdma_set_sg_incapsule(ctrl, req, rdma_queue, cmd, data_len, sge);
    } else {
        ret = nvme_rdma_set_sg_host_data(ctrl, req, rdma_queue, cmd);
    }

    return ret;
}

int nvmf_rdma_queue_request(struct nvmf_request *req, struct iovec *iovs, int iovcnt)
{
    log_trace();

    assert(iovcnt < NVMF_MAX_IOV);
    req->iovcnt = iovcnt;
    req->iovs = iovs;

    nvmf_queue_req(req->queue, req);

    return 0;
}

#define SGE_CMD 0
#define SGE_INCAPSULE 1

static inline bool nvmf_rdma_is_connect_cmd(const struct nvme_command *cmd)
{
    if (!cmd) {
        return false;
    }

    return cmd->connect.opcode == nvme_fabrics_command &&
           cmd->connect.fctype == nvme_fabrics_type_connect;
}

/* sges[0] for cmd, sges[1] for incapsule data */
static int nvmf_rdma_queue_send(struct nvmf_queue *queue)
{
    struct nvmf_request *req;
    struct nvmf_rdma_priv *priv;
    struct ibv_sge *sge, sges[2];
    struct ibv_send_wr send_wr, *bad_wr;
    struct nvmf_rdma_queue *rdma_queue = (struct nvmf_rdma_queue *)queue->priv;
    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    int another_sge;

    while (1) {
        req = nvmf_queue_grab_req(queue);
        if (!req) {
            return 0;
        }

        req->tag = nvmf_queue_req_get_tag(req);
        req->cmd->common.command_id = req->tag;
        nvmf_queue_req_inflight(req);
        log_debug("queue[%d] sending req %p\n", rdma_queue->queue->qid, req);
        priv = (struct nvmf_rdma_priv *)req->priv;

        /* build cmd sge */
        sge = &sges[SGE_CMD];
        sge->addr = (uint64_t)&priv->cmd;
        sge->length = sizeof(priv->cmd);
        sge->lkey = rdma_queue->cmd_mr->lkey;

        /* build data sge */
        priv->data_size = nvmf_iov_datalen(req->iovs, req->iovcnt);
        priv->data_external = false;
        priv->data_mr = NULL;
        if (priv->data_size) {
            void *ext_mr = NULL;
            if (req->iovcnt == 1 &&
                nvmf_rdma_mem_lookup(queue, req->iovs[0].iov_base, req->iovs[0].iov_len, &ext_mr)) {
                /*
                 * Use user-provided registered memory directly to avoid extra
                 * copies and avoid allocating per-request MRs.
                 */
                priv->data = req->iovs[0].iov_base;
                priv->data_external = true;
                priv->data_mr = (struct ibv_mr *)ext_mr;
            } else {
                if (queue->qid != 0 && !nvmf_rdma_is_connect_cmd(req->cmd)) {
                    const char *reason =
                        (req->iovcnt == 1) ? "buffer not from nvmf_mem_alloc" : "iovcnt != 1";
                    log_warn("queue[%d] non-zero-copy I/O, %s\n", rdma_queue->queue->qid, reason);
                    log_warn("queue[%d] non-zero-copy addr %p len %zu\n",
                             rdma_queue->queue->qid,
                             req->iovcnt ? req->iovs[0].iov_base : NULL,
                             req->iovcnt ? req->iovs[0].iov_len : 0);
                }
                /*
                 * Fall back to internal buffers: try the buddy pool first,
                 * otherwise allocate and register a temporary MR.
                 */
                priv->data = buddy_alloc(rdma_queue->buddy, priv->data_size);
                if (!priv->data) {
                    priv->data = nvmf_calloc(1, priv->data_size);
                    if (!priv->data) {
                        log_error("queue[%d] data alloc failed, size %ld\n",
                                  rdma_queue->queue->qid, priv->data_size);
                        return -ENOMEM;
                    }
                    priv->data_mr = ibv_reg_mr(rdma_queue->pd, priv->data, priv->data_size, access);
                    if (!priv->data_mr) {
                        log_error("queue[%d] ibv_reg_mr for data failed, %m\n",
                                  rdma_queue->queue->qid);
                        nvmf_free(priv->data);
                        priv->data = NULL;
                        return -ENOMEM;
                    }
                }
            }
        }

        if (nvme_is_write(req->cmd) && !priv->data_external) {
            nvmf_iov_to_buf(req->iovs, req->iovcnt, priv->data);
        }

        sge = &sges[SGE_INCAPSULE];
        another_sge = nvmf_rdma_map_data(req, rdma_queue, priv->data_size, sge);

        memset(&send_wr, 0, sizeof(send_wr));
        send_wr.next = NULL;
        send_wr.wr_id = (uintptr_t)req;
        send_wr.sg_list = sges;
        send_wr.num_sge = 1 + another_sge;
        send_wr.opcode = IBV_WR_SEND;
        send_wr.send_flags = IBV_SEND_SIGNALED;
        if (ibv_post_send(rdma_queue->qp, &send_wr, &bad_wr)) {
            log_error("queue[%d] ibv_post_send failed, %m\n", rdma_queue->queue->qid);
            return -1;
        }
        nvmf_request_set_lat(req, REQ_POST_SEND);
    }

    return 0;
}

int nvmf_rdma_process_queue(struct nvmf_queue *queue, short revents)
{
    struct nvmf_ctrl *ctrl = queue->ctrl;
    unsigned int max_channels = ctrl->opts->max_channels;
    int ret = 0;

    log_trace();
    if (queue->qid > max_channels) {
        return -EINVAL;
    }

    /* DOCA Native gpu_only: CPU does not send/poll, GPU kernel handles IO */
    if (queue->gpu_only) {
        return 0;
    }

    /* try to send pending requests */
    nvmf_rdma_queue_send(queue);

    return ret;
}
