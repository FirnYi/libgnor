/* Exercise the real admin transport with an in-memory Verbs QP/CQ. */
#include "internal/transport/rdma_verbs.h"
#include "internal/admin/queue.h"
#include "internal/core/options.h"
#include "internal/core/channel.h"
#include "internal/gpu/channel_host.h"

#include <assert.h>
#include <errno.h>
#include <stdio.h>

static struct ibv_wc pending_wc;
static bool have_completion;
static int sends, reposts, completions;
static struct nvme_command sent_command;

static uint32_t get_le(const unsigned char *bytes, unsigned int size)
{
    uint32_t value = 0;
    for (unsigned int i = 0; i < size; i++) {
        value |= (uint32_t)bytes[i] << (i * 8);
    }
    return value;
}

void gnor_admin_queue_init(struct gnor_queue *queue) {}
void gnor_ctrl_set_reset(struct gnor_ctrl *ctrl, bool reset) { assert(false); }
void gnor_ctrl_kick(struct gnor_ctrl *ctrl) { assert(false); }

static int post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad)
{
    assert(wr->opcode == IBV_WR_SEND && wr->num_sge == 1);
    assert(wr->sg_list[0].length == sizeof(sent_command));
    assert(wr->sg_list[0].lkey == 11);
    memcpy(&sent_command, (void *)(uintptr_t)wr->sg_list[0].addr, sizeof(sent_command));
    sends++;
    return 0;
}

static int poll_cq(struct ibv_cq *cq, int count, struct ibv_wc *wc)
{
    if (!have_completion) {
        return 0;
    }
    assert(count > 0);
    *wc = pending_wc;
    have_completion = false;
    return 1;
}

static int post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad)
{
    assert(wr->num_sge == 1 && wr->sg_list[0].length == sizeof(struct nvme_completion));
    assert(wr->sg_list[0].lkey == 33);
    reposts++;
    return 0;
}

static void complete(struct gnor_request *req, void *opaque)
{
    assert(req->cqe->status == 0);
    completions++;
}

static void test_reject_data_queues(void)
{
    struct gnor_queue queues[] = {
        {.qid = 1, .gpu_only = true}, {.qid = 1}, {.qid = 0, .gpu_only = true}
    };
    for (size_t i = 0; i < ARRAY_SIZE(queues); i++) {
        struct gnor_request req = {.queue = &queues[i]};
        /* Invalid queues must be rejected before accessing their private state. */
        queues[i].priv = (void *)(uintptr_t)1;
        assert(gnor_rdma_verbs_create_queue(&queues[i]) == -EINVAL);
        assert(gnor_rdma_verbs_release_queue(&queues[i]) == -EINVAL);
        assert(gnor_rdma_verbs_restart_queue(&queues[i]) == -EINVAL);
        assert(gnor_rdma_alloc_request(&queues[i]) == NULL);
        assert(gnor_rdma_queue_request(&req, NULL, 0) == -ENOTSUP);
        assert(gnor_rdma_process_queue(&queues[i], POLLOUT) == -ENOTSUP);
        assert(gnor_rdma_queue_event(&queues[i]) == -EINVAL);
    }
}

static void test_admin_commands(void)
{
    struct gnor_ctrl_options opts = {0};
    struct gnor_ctrl ctrl = {.opts = &opts};
    struct gnor_queue queue = {0};
    struct ibv_context context = {0};
    struct ibv_qp qp = {.context = &context};
    struct ibv_cq cq = {.context = &context};
    struct ibv_mr cmd_mr = {.lkey = 11}, data_mr = {.rkey = 22}, cqe_mr = {.lkey = 33};
    struct gnor_rdma_queue rdma = {
        .queue = &queue, .qp = &qp, .cq = &cq,
        .cmd_mr = &cmd_mr, .data_mr = &data_mr, .cqe_mr = &cqe_mr
    };
    const unsigned char opcodes[] = {
        nvme_fabrics_command, nvme_admin_identify, nvme_admin_keep_alive
    };

    context.ops.post_send = post_send;
    context.ops.post_recv = post_recv;
    context.ops.poll_cq = poll_cq;
    assert(gnor_queue_init(&queue, &ctrl, 0) == 0);
    queue.priv = &rdma;
    queue.slab_req = slab_create("test requests", sizeof(struct gnor_request), NVME_AQ_DEPTH);
    rdma.slab_priv = slab_create("test capsules", sizeof(struct gnor_rdma_priv), NVME_AQ_DEPTH);
    rdma.buddy = buddy_create(2, PAGESIZE);
    assert(queue.slab_req && rdma.slab_priv && rdma.buddy);
    data_mr.addr = buddy_base(rdma.buddy);

    for (size_t i = 0; i < ARRAY_SIZE(opcodes); i++) {
        unsigned char buffer[4096], expected[4096];
        size_t bytes = i == 0 ? sizeof(struct nvmf_connect_data) : (i == 1 ? 4096 : 0);
        struct iovec iov = {.iov_base = buffer, .iov_len = bytes};
        struct nvme_completion cqe = {0};
        struct gnor_request *req = gnor_rdma_alloc_request(&queue);
        struct gnor_rdma_priv *priv;
        assert(req != NULL);
        req->queue = &queue;
        req->cb = complete;
        req->cmd->common.opcode = opcodes[i];
        if (i == 0) {
            req->cmd->connect.fctype = nvme_fabrics_type_connect;
        }
        memset(buffer, 0x5a, sizeof(buffer));
        assert(gnor_rdma_queue_request(req, bytes ? &iov : NULL, bytes ? 1 : 0) == 0);
        assert(gnor_rdma_process_queue(&queue, POLLOUT) == 0);
        assert(sends == (int)i + 1);
        assert(sent_command.common.opcode == opcodes[i]);
        assert(sent_command.common.flags & NVME_CMD_SGL_METABUF);
        priv = req->priv;
        if (bytes) {
            assert(sent_command.common.dptr.ksgl.addr == (uintptr_t)priv->data);
            assert(get_le(sent_command.common.dptr.ksgl.length, 3) == bytes);
            assert(get_le(sent_command.common.dptr.ksgl.key, 4) == 22);
            if (i == 0) {
                assert(memcmp(priv->data, buffer, bytes) == 0); /* Connect host data. */
            } else {
                memset(priv->data, 0xa5, bytes); /* Simulate target RDMA-write for Identify. */
            }
        } else {
            assert(sent_command.common.dptr.ksgl.addr == 0);
            assert(get_le(sent_command.common.dptr.ksgl.length, 3) == 0);
            assert(get_le(sent_command.common.dptr.ksgl.key, 4) == 0);
        }
        cqe.command_id = req->tag;
        pending_wc = (struct ibv_wc){
            .status = IBV_WC_SUCCESS, .opcode = IBV_WC_RECV, .wr_id = (uintptr_t)&cqe
        };
        have_completion = true;
        assert(gnor_rdma_cq_event_handler(&queue, &rdma) == 0);
        assert(completions == sends && reposts == sends && req->done);
        if (i == 1) {
            memset(expected, 0xa5, bytes);
            assert(memcmp(buffer, expected, bytes) == 0);
        }
        assert(list_empty(&queue.inflight));
        gnor_rdma_free_request(req);
    }
    buddy_destroy(rdma.buddy);
    slab_destroy(rdma.slab_priv);
    slab_destroy(queue.slab_req);
    assert(gnor_queue_release(&queue) == 0);
}

int main(void)
{
    test_reject_data_queues();
    test_admin_commands();
    puts("admin Verbs: data queues rejected; Connect, Identify and keep-alive passed");
    return 0;
}
