/* Run with: python3 -m unittest discover -s tests -p test_host_queue_split.py -v */
#include "internal/nvme-rdma-internal.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>

/* Replace hardware/Fabrics endpoints; exercise the real queue and dispatch code. */
static struct nvmf_transport_ops *transport;
static int verbs_creates, verbs_releases, verbs_restarts;
static int doca_creates, doca_releases;
static int backend_result;
static size_t last_capsule_len;
static int last_qsize, last_pages;
static struct nvmf_request keepalive_req;
static void (*keepalive_cb)(unsigned short, void *);
static void *keepalive_arg;
static int keepalive_submits, keepalive_frees, ctrl_kicks;
static bool fail_keepalive;
static int doca_token;

int nvmf_transport_register(struct nvmf_transport_ops *ops)
{
    transport = ops;
    return 0;
}

int nvmf_rdma_verbs_create_queue(struct nvmf_queue *queue, size_t capsule_len,
                                int qsize, int pages)
{
    verbs_creates++;
    last_capsule_len = capsule_len;
    last_qsize = qsize;
    last_pages = pages;
    return backend_result;
}

int nvmf_rdma_verbs_release_queue(struct nvmf_queue *queue)
{
    verbs_releases++;
    return backend_result;
}

int nvmf_rdma_verbs_restart_queue(struct nvmf_queue *queue)
{
    verbs_restarts++;
    return backend_result;
}

int nvmf_rdma_doca_create_queue(struct nvmf_queue *queue, void **priv_out)
{
    doca_creates++;
    *priv_out = &doca_token;
    return backend_result;
}

void nvmf_rdma_doca_release_queue(void *priv)
{
    assert(priv == &doca_token);
    doca_releases++;
}

int nvmf_rdma_doca_get_gpu_handle(void *priv, struct doca_gpu_dev_rdma **out)
{
    return -ENOTSUP;
}

int nvmf_rdma_doca_get_devices(void *priv, void **dev, void **gpu)
{
    return -ENOTSUP;
}

int nvmf_rdma_process_queue(struct nvmf_queue *queue, short revents) { return 0; }
int nvmf_rdma_queue_event(struct nvmf_queue *queue) { return 0; }
struct nvmf_request *nvmf_rdma_alloc_request(struct nvmf_queue *queue) { return NULL; }
int nvmf_rdma_queue_request(struct nvmf_request *req, struct iovec *iovs, int iovcnt)
{
    return 0;
}

void nvmf_rdma_free_request(struct nvmf_request *req)
{
    assert(req == &keepalive_req);
    keepalive_frees++;
}

struct nvmf_request *nvmf_keepalive_async(struct nvmf_queue *queue,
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

void nvmf_ctrl_set_reset(struct nvmf_ctrl *ctrl, bool reset) { ctrl->reset = reset; }
void nvmf_ctrl_kick(struct nvmf_ctrl *ctrl) { ctrl_kicks++; }

static void test_admin_boundary(void)
{
    struct nvmf_queue cpu = {.qid = 1};
    struct nvmf_queue gpu = {.qid = 1, .gpu_only = true};
    struct nvmf_queue invalid_admin = {.qid = 0, .gpu_only = true};
    struct nvmf_queue *invalid[] = {NULL, &cpu, &gpu, &invalid_admin};

    for (size_t i = 0; i < ARRAY_SIZE(invalid); i++) {
        assert(nvmf_rdma_admin_create_queue(invalid[i]) == -EINVAL);
        assert(nvmf_rdma_admin_release_queue(invalid[i]) == -EINVAL);
        assert(nvmf_rdma_admin_restart_queue(invalid[i]) == -EINVAL);
    }
    assert(verbs_creates == 0 && verbs_releases == 0 && verbs_restarts == 0);
    assert(nvmf_rdma_cpu_create_queue(NULL) == -EINVAL);
    assert(nvmf_rdma_cpu_create_queue(&gpu) == -EINVAL);
    assert(nvmf_rdma_cpu_create_queue(&invalid_admin) == -EINVAL);
}

static void test_transport_routing(void)
{
    struct nvmf_ctrl_options opts = {.qsize = 128};
    struct nvmf_ctrl ctrl = {.opts = &opts, .mdts = 8, .ioccsz = 256};
    struct nvmf_queue admin = {.ctrl = &ctrl, .qid = 0};
    struct nvmf_queue cpu = {.ctrl = &ctrl, .qid = 1};
    struct nvmf_queue gpu = {.ctrl = &ctrl, .qid = 2, .gpu_only = true};

    assert(nvmf_rdma_cpu_create_queue(&admin) == -EINVAL);
    assert(transport->create_queue(&admin) == 0);
    assert(verbs_creates == 1 && doca_creates == 0);
    assert(last_capsule_len == 64 && last_qsize == NVME_AQ_DEPTH && last_pages == 2);
    assert(transport->create_queue(&cpu) == 0);
    assert(verbs_creates == 2 && doca_creates == 0);
    assert(last_capsule_len == 4096 && last_qsize == 128 && last_pages == 16384);
    assert(transport->create_queue(&gpu) == 0);
    assert(verbs_creates == 2 && doca_creates == 1);

    assert(transport->restart_queue(&admin) == 0);
    assert(transport->restart_queue(&cpu) == 0);
    assert(verbs_restarts == 2);
    assert(transport->restart_queue(&gpu) == 0);
    assert(doca_creates == 2 && doca_releases == 1);
    assert(transport->release_queue(&admin) == 0);
    assert(transport->release_queue(&cpu) == 0);
    assert(verbs_releases == 2);
    assert(transport->release_queue(&gpu) == 0);
    assert(doca_releases == 2 && gpu.priv == NULL);

    backend_result = -EIO;
    assert(transport->create_queue(&admin) == -EIO);
    assert(transport->restart_queue(&admin) == -EIO);
    assert(transport->release_queue(&admin) == -EIO);
    assert(transport->create_queue(&cpu) == -EIO);
    backend_result = 0;
}

static void test_keepalive(void)
{
    struct nvmf_ctrl_options opts = {.kato = 60000};
    struct nvmf_ctrl ctrl = {.opts = &opts, .transport_ops = transport};
    struct nvmf_queue admin = {0}, data = {0};
    struct nvmf_queue_timer *timer;
    int fd;

    assert(nvmf_queue_init(&admin, &ctrl, 0) == 0);
    assert(nvmf_queue_init(&data, &ctrl, 1) == 0);
    assert(list_empty(&data.timers));
    assert(!list_empty(&admin.timers));
    timer = list_first_entry(&admin.timers, struct nvmf_queue_timer, node);
    assert(timer->node.next == &admin.timers); /* Exactly one admin timer. */

    timer->func(timer, timer->arg);
    assert(keepalive_submits == 1 && ctrl.kato_req == &keepalive_req);
    timer->func(timer, timer->arg); /* A pending keep-alive triggers reset, not a duplicate. */
    assert(keepalive_submits == 1 && ctrl.reset && ctrl_kicks == 1);
    keepalive_cb(0, keepalive_arg);
    assert(ctrl.kato_req == NULL && keepalive_frees == 1 && admin.nr_inflight == 0);
    fail_keepalive = true;
    timer->func(timer, timer->arg);
    assert(keepalive_submits == 2 && ctrl.kato_req == NULL);
    fail_keepalive = false;

    fd = admin.eventfd;
    assert(nvmf_queue_teardown(&admin) == 0);
    assert(list_empty(&admin.timers));
    assert(nvmf_queue_release(&admin) == 0);
    assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
    assert(nvmf_queue_teardown(&data) == 0);
    assert(nvmf_queue_release(&data) == 0);
}

static int check_worker(void *arg)
{
    pthread_t *caller = arg;
    assert(!pthread_equal(*caller, pthread_self()));
    return 42;
}

static int stop_worker(void *arg) { return nvmf_queue_teardown(arg); }

static void test_queue_worker(void)
{
    struct nvmf_ctrl_options opts = {
        .kato = 60000, .queue_poll_timeout_ms = 10, .trnqn = "nqn.test:host-split"
    };
    struct nvmf_ctrl ctrl = {.opts = &opts, .transport_ops = transport};
    pthread_t caller = pthread_self();

    /* Both the admin queue and the existing CPU data queue still use this worker. */
    for (unsigned int qid = 0; qid < 2; qid++) {
        struct nvmf_queue queue = {0};
        int fd;
        assert(nvmf_queue_init(&queue, &ctrl, qid) == 0);
        fd = queue.eventfd;
        assert(nvmf_queue_thread_start(&queue) == 0);
        assert(nvmf_queue_call_function(&queue, check_worker, &caller) == 42);
        assert(nvmf_queue_call_function(&queue, stop_worker, &queue) == 0);
        assert(nvmf_queue_release(&queue) == 0);
        assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
    }
}

int main(void)
{
    nvmf_transport_rdma_init();
    assert(transport != NULL);
    test_admin_boundary();
    test_transport_routing();
    test_keepalive();
    test_queue_worker();
    puts("host queue split: boundary, routing, keep-alive and worker tests passed");
    return 0;
}
