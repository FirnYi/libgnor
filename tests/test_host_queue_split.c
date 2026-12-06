/* Run with: python3 -m unittest discover -s tests -p test_host_queue_split.py -v */
#include "internal/transport/rdma_verbs.h"
#include "internal/admin/queue.h"
#include "internal/core/options.h"
#include "internal/core/channel.h"
#include "internal/gpu/channel_host.h"
#include "libgnor/gnor_host.h"
#include <sys/eventfd.h>

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>

/* Replace hardware/Fabrics endpoints; exercise the real queue and dispatch code. */
static struct gnor_transport_ops *transport;
static int verbs_creates, verbs_releases, verbs_restarts;
static int doca_creates, doca_releases;
static int backend_result;
static struct gnor_request keepalive_req;
static void (*keepalive_cb)(unsigned short, void *);
static void *keepalive_arg;
static int keepalive_submits, keepalive_frees;
static bool fail_keepalive;
static int doca_token[4];
static bool gpu_pools_live[4];
static int gpu_init_result, gpu_connect_result, last_channel_fd;

int gnor_transport_register(struct gnor_transport_ops *ops)
{
    transport = ops;
    return 0;
}

int gnor_rdma_verbs_create_queue(struct gnor_queue *queue)
{
    assert(queue->qid == 0 && !queue->gpu_only);
    verbs_creates++;
    return backend_result;
}

int gnor_rdma_verbs_release_queue(struct gnor_queue *queue)
{
    verbs_releases++;
    return backend_result;
}

int gnor_rdma_verbs_restart_queue(struct gnor_queue *queue)
{
    verbs_restarts++;
    return backend_result;
}

int gnor_rdma_doca_create_queue(struct gnor_queue *queue, void **priv_out)
{
    doca_creates++;
    last_channel_fd = queue->eventfd;
    if (backend_result == 0) {
        *priv_out = &doca_token[queue->qid];
    }
    return backend_result;
}

void gnor_rdma_doca_release_queue(void *priv)
{
    if (priv) {
        size_t qid = (int *)priv - doca_token;
        assert(qid < ARRAY_SIZE(doca_token) && !gpu_pools_live[qid]);
        doca_releases++;
    }
}

int gnor_rdma_doca_get_gpu_handle(void *priv, struct doca_gpu_dev_rdma **out)
{
    return -ENOTSUP;
}

int gnor_rdma_doca_get_devices(void *priv, void **dev, void **gpu)
{
    return -ENOTSUP;
}

int gnor_rdma_process_queue(struct gnor_queue *queue, short revents) { return 0; }
int gnor_rdma_queue_event(struct gnor_queue *queue) { return 0; }
struct gnor_request *gnor_rdma_alloc_request(struct gnor_queue *queue) { return NULL; }
int gnor_rdma_queue_request(struct gnor_request *req, struct iovec *iovs, int iovcnt)
{
    return 0;
}

void gnor_rdma_free_request(struct gnor_request *req)
{
    assert(req == &keepalive_req);
    keepalive_frees++;
}

struct gnor_request *gnor_keepalive_async(struct gnor_queue *queue,
                                         void (*cb)(unsigned short, void *), void *arg)
{
    keepalive_submits++;
    if (fail_keepalive) {
        return NULL;
    }
    keepalive_req.queue = queue;
    queue->nr_inflight++;
    keepalive_cb = cb;
    keepalive_arg = arg;
    return &keepalive_req;
}

struct gnor_transport_ops *gnor_transport_lookup(enum gnor_transport_type type)
{
    return transport;
}

/* Recovery without GPU channels reaches admin Connect; inject an error there. */
int gnor_connect_admin_queue(struct gnor_queue *queue) { return -EIO; }
int gnor_identify(struct gnor_ctrl *ctrl, __u8 cns, struct nvme_ns *ns) { return -EIO; }
int gnor_ns_identify(struct gnor_ctrl *ctrl) { return -EIO; }
int gnor_reg_read32(struct gnor_ctrl *ctrl, __u32 offset, __u32 *val) { return -EIO; }
int gnor_reg_read64(struct gnor_ctrl *ctrl, __u32 offset, __u64 *val) { return -EIO; }
int gnor_reg_write32(struct gnor_ctrl *ctrl, __u64 offset, __u64 val) { return -EIO; }
int gnor_set_features(struct gnor_ctrl *ctrl, __u32 feature, __u32 val) { return -EIO; }

int gnor_gpu_channel_init(struct gnor_channel *ch)
{
    assert(ch->queue->gpu_only && !ch->queue->thread_started);
    if (gpu_init_result == 0) {
        ch->priv = &doca_token[ch->queue->qid];
        gpu_pools_live[ch->queue->qid] = true;
    }
    return gpu_init_result;
}

void gnor_gpu_channel_deinit(struct gnor_channel *ch)
{
    if (ch->priv) {
        /* Pool cleanup must happen before releasing the DOCA device. */
        assert(ch->queue->priv == ch->priv);
        gpu_pools_live[ch->queue->qid] = false;
        ch->priv = NULL;
    }
}

int gnor_doca_connect_io_queue(struct gnor_queue *queue, struct gnor_channel *ch)
{
    assert(queue->gpu_only && gpu_pools_live[queue->qid]);
    return gpu_connect_result;
}

static void test_admin_boundary(void)
{
    struct gnor_queue cpu = {.qid = 1};
    struct gnor_queue gpu = {.qid = 1, .gpu_only = true};
    struct gnor_queue invalid_admin = {.qid = 0, .gpu_only = true};
    struct gnor_queue *invalid[] = {NULL, &cpu, &gpu, &invalid_admin};

    for (size_t i = 0; i < ARRAY_SIZE(invalid); i++) {
        assert(gnor_rdma_admin_create_queue(invalid[i]) == -EINVAL);
        assert(gnor_rdma_admin_release_queue(invalid[i]) == -EINVAL);
        assert(gnor_rdma_admin_restart_queue(invalid[i]) == -EINVAL);
    }
    assert(verbs_creates == 0 && verbs_releases == 0 && verbs_restarts == 0);
}

static void test_transport_routing(void)
{
    struct gnor_queue admin = {.qid = 0};
    struct gnor_queue invalid_data = {.qid = 1};
    struct gnor_queue gpu = {.qid = 2, .gpu_only = true};

    assert(transport->create_queue(&invalid_data) == -ENOTSUP);
    assert(transport->release_queue(&invalid_data) == -ENOTSUP);
    assert(transport->restart_queue(&invalid_data) == -ENOTSUP);
    assert(verbs_creates == 0 && verbs_releases == 0 && verbs_restarts == 0);
    assert(transport->create_queue(&admin) == 0);
    assert(verbs_creates == 1 && doca_creates == 0);
    assert(transport->create_queue(&gpu) == 0);
    assert(verbs_creates == 1 && doca_creates == 1);

    assert(transport->restart_queue(&admin) == 0);
    assert(verbs_restarts == 1);
    void *gpu_priv = gpu.priv;
    assert(transport->restart_queue(&gpu) == -ENOTSUP);
    assert(doca_creates == 1 && doca_releases == 0 && gpu.priv == gpu_priv);
    assert(transport->release_queue(&admin) == 0);
    assert(verbs_releases == 1);
    assert(transport->release_queue(&gpu) == 0);
    assert(doca_releases == 1 && gpu.priv == NULL);

    backend_result = -EIO;
    assert(transport->create_queue(&admin) == -EIO);
    assert(transport->restart_queue(&admin) == -EIO);
    assert(transport->release_queue(&admin) == -EIO);
    backend_result = 0;
}

static void test_keepalive(void)
{
    struct gnor_ctrl_options opts = {.kato = 60000};
    struct gnor_ctrl ctrl = {.opts = &opts, .transport_ops = transport};
    struct gnor_queue admin = {0}, data = {0};
    struct gnor_queue_timer *timer;
    int fd;

    ctrl.eventfd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    assert(ctrl.eventfd >= 0);
    assert(gnor_queue_init(&admin, &ctrl, 0) == 0);
    assert(gnor_queue_init(&data, &ctrl, 1) == 0);
    assert(data.gpu_only && list_empty(&data.timers));
    assert(gnor_queue_thread_start(&data) == -ENOTSUP);
    assert(!list_empty(&admin.timers));
    timer = list_first_entry(&admin.timers, struct gnor_queue_timer, node);
    assert(timer->node.next == &admin.timers); /* Exactly one admin timer. */

    timer->func(timer, timer->arg);
    assert(keepalive_submits == 1 && ctrl.kato_req == &keepalive_req);
    timer->func(timer, timer->arg); /* A pending keep-alive triggers reset, not a duplicate. */
    assert(keepalive_submits == 1 && ctrl.reset);
    uint64_t kicks = 0;
    assert(read(ctrl.eventfd, &kicks, sizeof(kicks)) == sizeof(kicks) && kicks == 1);
    keepalive_cb(0, keepalive_arg);
    assert(ctrl.kato_req == NULL && keepalive_frees == 1 && admin.nr_inflight == 0);
    fail_keepalive = true;
    timer->func(timer, timer->arg);
    assert(keepalive_submits == 2 && ctrl.kato_req == NULL);
    fail_keepalive = false;

    fd = admin.eventfd;
    assert(gnor_queue_teardown(&admin) == 0);
    assert(list_empty(&admin.timers));
    assert(gnor_queue_release(&admin) == 0);
    assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
    assert(gnor_queue_teardown(&data) == 0);
    assert(gnor_queue_release(&data) == 0);
    close(ctrl.eventfd);
}

static int check_worker(void *arg)
{
    pthread_t *caller = arg;
    assert(!pthread_equal(*caller, pthread_self()));
    return 42;
}

static int stop_worker(void *arg) { return gnor_queue_teardown(arg); }

static void test_queue_worker(void)
{
    struct gnor_ctrl_options opts = {
        .kato = 60000, .queue_poll_timeout_ms = 10, .trnqn = "nqn.test:host-split"
    };
    struct gnor_ctrl ctrl = {.opts = &opts, .transport_ops = transport};
    pthread_t caller = pthread_self();

    /* Only the admin queue owns a host worker. */
    {
        struct gnor_queue queue = {0};
        int fd;
        assert(gnor_queue_init(&queue, &ctrl, 0) == 0);
        fd = queue.eventfd;
        assert(gnor_queue_thread_start(&queue) == 0);
        assert(gnor_queue_call_function(&queue, check_worker, &caller) == 42);
        assert(gnor_queue_call_function(&queue, stop_worker, &queue) == 0);
        assert(gnor_queue_release(&queue) == 0);
        assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
    }
}

static void test_gpu_channel_lifecycle_and_recovery(void)
{
    struct gnor_ctrl_options opts = {.max_channels = 1, .kato = 60000};
    struct gnor_queue queues[2] = {0};
    struct gnor_ctrl ctrl = {.opts = &opts, .transport_ops = transport, .queues = queues};
    gnor_channel_t ch;
    int before_restarts, before_releases;

    INIT_LIST_HEAD(&ctrl.channels);
    assert(pthread_mutex_init(&ctrl.channel_lock, NULL) == 0);
    assert(pthread_mutex_init(&ctrl.process_lock, NULL) == 0);
    ctrl.eventfd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    assert(ctrl.eventfd >= 0);
    assert(gnor_queue_init(&queues[0], &ctrl, 0) == 0);
    assert(gnor_ctrl_process(NULL) == -EINVAL);
    assert(gnor_ctrl_process(&ctrl) == 0);

    /* Creation failure at each stage must release the qid and eventfd. */
    for (int stage = 0; stage < 3; stage++) {
        backend_result = stage == 0 ? -EIO : 0;
        gpu_init_result = stage == 1 ? -ENOMEM : 0;
        gpu_connect_result = stage == 2 ? -EIO : 0;
        assert(gnor_channel_create_gpu(&ctrl) == NULL);
        assert(list_empty(&ctrl.channels) && !gpu_pools_live[1]);
        assert(queues[1].priv == NULL && !queues[1].thread_started);
        assert(fcntl(last_channel_fd, F_GETFD) == -1 && errno == EBADF);
    }
    backend_result = gpu_init_result = gpu_connect_result = 0;
    ch = gnor_channel_create_gpu(&ctrl);
    assert(ch != NULL && gpu_pools_live[1]);
    assert(gnor_channel_create_gpu(&ctrl) == NULL); /* Channel limit. */
    gnor_channel_destroy(ch);
    ch = gnor_channel_create_gpu(&ctrl); /* Reuse the released qid. */
    assert(ch != NULL && !queues[1].should_stop);

    before_restarts = verbs_restarts;
    before_releases = doca_releases;
    gnor_ctrl_set_reset(&ctrl, true);
    gnor_ctrl_kick(&ctrl);
    assert(gnor_ctrl_process(&ctrl) == -ENOTSUP);
    assert(ctrl.reset && gpu_pools_live[1] && queues[1].priv != NULL);
    assert(verbs_restarts == before_restarts && doca_releases == before_releases);
    assert(gnor_channel_create_gpu(&ctrl) == NULL);
    gnor_channel_destroy(ch);

    /* With no GPU descriptor alive, admin-only recovery still propagates errors. */
    assert(gnor_ctrl_process(&ctrl) == -EIO);
    assert(verbs_restarts == before_restarts + 1 && ctrl.reset);
    assert(gnor_queue_teardown(&queues[0]) == 0);
    assert(gnor_queue_release(&queues[0]) == 0);
    close(ctrl.eventfd);
    pthread_mutex_destroy(&ctrl.process_lock);
    pthread_mutex_destroy(&ctrl.channel_lock);
}

int main(void)
{
    gnor_transport_rdma_init();
    assert(transport != NULL);
    test_admin_boundary();
    test_transport_routing();
    test_keepalive();
    test_queue_worker();
    test_gpu_channel_lifecycle_and_recovery();
    puts("host queue split: boundary, routing, keep-alive and worker tests passed");
    return 0;
}
