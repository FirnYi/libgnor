#include "internal/log.h"
#include "internal/nvmf-private.h"
#include "internal/nvme.h"
#include "libnvmf/nvmf.h"
#include "libnvmf/nvmf_cpu.h"
#include "internal/types.h"
#include "internal/utils.h"

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

static inline bool nvmf_channel_is_cpu(const struct nvmf_channel *ch)
{
    return ch && ch->type == NVMF_CHANNEL_CPU;
}

static void nvmf_ns_io_cb(struct nvmf_request *req, void *opaque)
{
    struct nvme_completion *cqe = req->cqe;
    struct nvme_command *cmd = req->cmd;
    __u8 opcode = cmd->common.opcode;
    __u16 status = le16toh(cqe->status);
    __u32 nsid = le32toh(cmd->common.nsid);
    const char *op = "io";

    log_trace();
    switch (opcode) {
    case nvme_cmd_read:
        op = "read";
        break;
    case nvme_cmd_write:
        op = "write";
        break;
    case nvme_cmd_dsm:
        op = "dsm";
        break;
    case nvme_cmd_write_zeroes:
        op = "write_zeroes";
        break;
    default:
        op = "io";
        break;
    }

    if (status != NVME_SC_SUCCESS) {
        if (opcode == nvme_cmd_read || opcode == nvme_cmd_write) {
            log_error("queue[%d]tag[0x%x] nsid %u %s error, opcode 0x%x, status 0x%x, slba %lu, nlb %u\n",
                      req->queue->qid, req->tag, nsid, op, opcode, status, le64toh(cmd->rw.slba),
                      (unsigned int)le16toh(cmd->rw.length) + 1);
        } else if (opcode == nvme_cmd_write_zeroes) {
            log_error("queue[%d]tag[0x%x] nsid %u %s error, opcode 0x%x, status 0x%x, slba %lu, nlb %u\n",
                      req->queue->qid, req->tag, nsid, op, opcode, status,
                      le64toh(cmd->write_zeroes.slba),
                      (unsigned int)le16toh(cmd->write_zeroes.length) + 1);
        } else {
            log_error("queue[%d]tag[0x%x] nsid %u %s error, opcode 0x%x, status 0x%x\n", req->queue->qid,
                      req->tag, nsid, op, opcode, status);
        }
    } else {
        log_debug("queue[%d]tag[0x%x] nsid %u %s succeed, opcode 0x%x\n", req->queue->qid, req->tag, nsid,
                  op, opcode);
    }

    if (!req->channel) {
        log_error("queue[%d]tag[0x%x] nsid %u %s completion without channel\n",
                  req->queue->qid, req->tag, nsid, op);
        return;
    }

    nvmf_channel_complete_req(req);
}

static int nvmf_ns_rw_req(struct nvmf_request *req, unsigned int nsid, off_t offset, size_t length,
                          int flags, bool is_write)
{
    struct nvme_command *cmd = req->cmd;
    struct nvmf_ctrl *ctrl = req->queue->ctrl;
    struct nvme_ns *ns = nvmf_ctrl_find_ns(ctrl, nsid);
    int ret = 0;
    unsigned int lbads;
    uint64_t block_bytes;
    uint64_t num_blocks;

    log_trace();
    if (!ns) {
        return -EINVAL;
    }
    if (length == 0) {
        log_error("nsid %u rw length is zero\n", nsid);
        return -EINVAL;
    }

    lbads = ns->lbads;
    if (lbads > 31) {
        log_error("nsid %u invalid lbads %u\n", nsid, lbads);
        return -EINVAL;
    }
    block_bytes = 1ULL << lbads;
    if ((uint64_t)offset % block_bytes) {
        log_error("nsid %u rw offset %" PRId64 " not LBA-aligned (LBA size %" PRIu64 " B)\n", nsid,
                  (int64_t)offset, block_bytes);
        return -EINVAL;
    }
    if (length % block_bytes) {
        log_error("nsid %u rw length %zu not multiple of LBA size %" PRIu64 " B\n", nsid, length,
                  block_bytes);
        return -EINVAL;
    }
    num_blocks = (uint64_t)length >> lbads;
    if (num_blocks == 0 || num_blocks > 65536) {
        log_error("nsid %u rw num_blocks %" PRIu64 " out of range [1,65536] (length %zu)\n", nsid,
                  num_blocks, length);
        return -EINVAL;
    }

    memset(cmd, 0, sizeof(*cmd));
    cmd->rw.opcode = is_write ? nvme_cmd_write : nvme_cmd_read;
    cmd->rw.nsid = htole32(nsid);
    cmd->rw.slba = htole64((uint64_t)offset >> lbads);
    cmd->rw.length = htole16((__u16)(num_blocks - 1));
    cmd->rw.control = htole16(0); /* TODO FUA support */
    cmd->rw.dsmgmt = htole32(0);  /* TODO dsmgmt supporte */

    return ret;
}

static nvmf_req_t nvmf_ns_rw_async(struct nvmf_channel *ch, unsigned int nsid, struct iovec *iovs,
                                   int iovcnt, off_t offset, int flags, bool is_write,
                                   void (*cb)(__u16 status, void *opaque), void *opaque)
{
    struct nvmf_request *req;
    struct nvmf_queue *queue;
    struct nvmf_ctrl *ctrl;
    size_t length = nvmf_iov_datalen(iovs, iovcnt);
    int ret;

    log_trace();
    if (!nvmf_channel_is_cpu(ch) || !ch->queue) {
        return NULL;
    }
    queue = ch->queue;
    ctrl = queue->ctrl;

    req = nvmf_ctrl_alloc_request(ctrl, queue);
    if (!req) {
        return NULL;
    }

    req->queue = queue;
    req->channel = ch;
    req->cb = nvmf_ns_io_cb;
    req->opaque = NULL;
    req->ucb = cb;
    req->uopaque = opaque;

    if (flags & NVMF_MEM_REGISTERED) {
        /*
         * External buffers require RDMA-registered memory (from nvmf_mem_alloc
         * or nvmf_mem_register) and a single contiguous iov entry so the
         * transport can use the address directly without copying into an
         * internal bounce buffer.
         */
        if (!ctrl || !ctrl->transport_ops || ctrl->transport_ops->type != NVMF_TRANSPORT_RDMA) {
            nvmf_ctrl_free_request(ctrl, req);
            return NULL;
        }
        if (iovcnt != 1) {
            log_error("RDMA registered I/O requires iovcnt==1 (got %d)\n", iovcnt);
            nvmf_ctrl_free_request(ctrl, req);
            return NULL;
        }
        if (!nvmf_rdma_mem_matches(queue, iovs[0].iov_base, iovs[0].iov_len)) {
            log_error("RDMA buffer %p len %zu not in registered MR for queue[%d]\n", iovs[0].iov_base,
                      iovs[0].iov_len, queue->qid);
            nvmf_ctrl_free_request(ctrl, req);
            return NULL;
        }
    }

    ret = nvmf_ns_rw_req(req, nsid, offset, length, flags, is_write);
    if (ret) {
        nvmf_ctrl_free_request(ctrl, req);
        return NULL;
    }

    if (ctrl->transport_ops->queue_request(req, iovs, iovcnt)) {
        assert(0);
        nvmf_ctrl_free_request(ctrl, req);
        return NULL;
    }

    return req;
}

static int nvmf_ns_rw_sync(struct nvmf_channel *ch, unsigned int nsid, struct iovec *iovs, int iovcnt,
                           off_t offset, int flags, bool is_write)
{
    int ret;
    struct nvmf_request *req;
    struct nvme_completion *cqe;

    if (!nvmf_channel_is_cpu(ch)) {
        return -ENOTSUP;
    }

    req = nvmf_ns_rw_async(ch, nsid, iovs, iovcnt, offset, flags, is_write, NULL, NULL);
    if (!req) {
        return -EINVAL;
    }
    ret = nvmf_channel_do_req(req);
    if (ret < 0) {
        return ret;
    }

    cqe = req->cqe;
    if (cqe->status != NVME_SC_SUCCESS) {
        log_error("ns %s error, status 0x%x\n", is_write ? "write" : "read", le16toh(cqe->status));
        ret = -EIO;
    }

    nvmf_ctrl_free_request(ch->ctrl, req);

    return ret;
}

int nvmf_max_iov(nvmf_ctrl_t ctrl)
{
    return NVMF_MAX_IOV;
}

void *nvmf_mem_alloc(nvmf_channel_t ch, size_t size)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    struct nvmf_ctrl *ctrl;

    /*
     * Allocate from the transport-specific registered memory pool so the
     * returned buffer can be used for zero-copy RDMA I/O.
     */
    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue || size == 0) {
        log_warn("nvmf_mem_alloc invalid, ch %p queue %p size %zu\n", _ch, _ch ? _ch->queue : NULL, size);
        return NULL;
    }

    ctrl = _ch->queue->ctrl;
    if (!ctrl || !ctrl->transport_ops) {
        log_warn("nvmf_mem_alloc missing ctrl/ops, ctrl %p ops %p\n", ctrl, ctrl ? ctrl->transport_ops : NULL);
        return NULL;
    }

    if (ctrl->transport_ops->type != NVMF_TRANSPORT_RDMA) {
        log_warn("nvmf_mem_alloc non-rdma transport, type %d\n", ctrl->transport_ops->type);
        return NULL;
    }

    return nvmf_rdma_mem_alloc(_ch->queue, size);
}

int nvmf_mem_free(nvmf_channel_t ch, void *ptr)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    struct nvmf_ctrl *ctrl;

    /*
     * Free a buffer previously allocated by nvmf_mem_alloc().
     */
    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue || !ptr) {
        return -ENOTSUP;
    }

    ctrl = _ch->queue->ctrl;
    if (!ctrl || !ctrl->transport_ops) {
        return -EINVAL;
    }

    if (ctrl->transport_ops->type != NVMF_TRANSPORT_RDMA) {
        return -EINVAL;
    }

    return nvmf_rdma_mem_free(_ch->queue, ptr);
}

int nvmf_mem_register(nvmf_channel_t ch, void *ptr, size_t size, nvmf_mem_handle_t *handle_out)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    struct nvmf_ctrl *ctrl;

    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue || !ptr || size == 0 || !handle_out) {
        return -EINVAL;
    }

    ctrl = _ch->queue->ctrl;
    if (!ctrl || !ctrl->transport_ops) {
        return -EINVAL;
    }
    if (ctrl->transport_ops->type != NVMF_TRANSPORT_RDMA) {
        return -EINVAL;
    }

    return nvmf_rdma_mem_register_ptr(_ch->queue, ptr, size, handle_out);
}

int nvmf_mem_unregister(nvmf_channel_t ch, nvmf_mem_handle_t handle)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    struct nvmf_ctrl *ctrl;

    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue || !handle) {
        return -EINVAL;
    }

    ctrl = _ch->queue->ctrl;
    if (!ctrl || !ctrl->transport_ops) {
        return -EINVAL;
    }
    if (ctrl->transport_ops->type != NVMF_TRANSPORT_RDMA) {
        return -EINVAL;
    }

    return nvmf_rdma_mem_unregister_ptr(_ch->queue, handle);
}

int nvmf_cpu_read(nvmf_channel_t ch, unsigned int nsid, void *buf, unsigned long count,
              unsigned long offset, int flags)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    struct iovec iov;

    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue) {
        return -ENOTSUP;
    }

    iov.iov_base = buf;
    iov.iov_len = count;

    return nvmf_ns_rw_sync(_ch, nsid, &iov, 1, offset, flags, 0);
}

int nvmf_cpu_write(nvmf_channel_t ch, unsigned int nsid, void *buf, unsigned long count,
               unsigned long offset, int flags)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    struct iovec iov;

    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue) {
        return -ENOTSUP;
    }

    iov.iov_base = buf;
    iov.iov_len = count;
    return nvmf_ns_rw_sync(_ch, nsid, &iov, 1, offset, flags, 1);
}

int nvmf_cpu_readv(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs, int iovcnt,
               unsigned long offset, int flags)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue) {
        return -ENOTSUP;
    }
    return nvmf_ns_rw_sync(_ch, nsid, iovs, iovcnt, offset, flags, 0);
}

int nvmf_cpu_writev(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs, int iovcnt,
                unsigned long offset, int flags)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue) {
        return -ENOTSUP;
    }
    return nvmf_ns_rw_sync(_ch, nsid, iovs, iovcnt, offset, flags, 1);
}

nvmf_req_t nvmf_cpu_read_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                           int iovcnt,
                           unsigned long offset, int flags,
                           void (*cb)(unsigned short status, void *opaque), void *opaque)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue) {
        return NULL;
    }

    return nvmf_ns_rw_async(_ch, nsid, iovs, iovcnt, offset, flags, 0, cb, opaque);
}

nvmf_req_t nvmf_cpu_write_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                            int iovcnt,
                            unsigned long offset, int flags,
                            void (*cb)(unsigned short status, void *opaque), void *opaque)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue) {
        return NULL;
    }

    return nvmf_ns_rw_async(_ch, nsid, iovs, iovcnt, offset, flags, 1, cb, opaque);
}

static int nvmf_ns_discard_req(struct nvmf_request *req, unsigned int nsid, unsigned int segments)
{
    struct nvme_command *cmd = req->cmd;
    struct nvmf_ctrl *ctrl = req->queue->ctrl;
    struct nvme_ns *ns = nvmf_ctrl_find_ns(ctrl, nsid);
    int ret = 0;

    log_trace();
    if (!ns) {
        return -EINVAL;
    }

    memset(cmd, 0, sizeof(*cmd));
    cmd->dsm.opcode = nvme_cmd_dsm;
    cmd->dsm.nsid = htole32(nsid);
    cmd->dsm.nr = htole32(segments - 1);
    cmd->dsm.attributes = htole32(NVME_DSMGMT_AD);

    return ret;
}

static void nvmf_ns_discard_cb(struct nvmf_request *req, void *opaque)
{
    struct nvme_completion *cqe = req->cqe;
    struct iovec *dsmiovec = (struct iovec *)opaque;
    struct nvme_dsm_range *range = (struct nvme_dsm_range *)dsmiovec->iov_base;

    log_trace();
    if (cqe->status != NVME_SC_SUCCESS) {
        log_error("discard failed, queue[%d]tag[0x%x], discard error, status 0x%x, lba"
                  "[%lu, %u]\n",
                  req->queue->qid, req->tag, le16toh(cqe->status), le64toh(range->slba),
                  le32toh(range->nlb));
    } else {
        log_debug("discard succeed, queue[%d]tag[0x%x], discard succeed, lba[%lu, %u]\n",
                  req->queue->qid, req->tag, le64toh(range->slba), le32toh(range->nlb));
    }

    nvmf_free(dsmiovec->iov_base);
    nvmf_free(dsmiovec);

    if (!req->channel) {
        log_error("queue[%d]tag[0x%x] nsid %u discard completion without channel\n",
                  req->queue->qid, req->tag, le32toh(req->cmd->common.nsid));
        return;
    }

    nvmf_channel_complete_req(req);
}

static nvmf_req_t nvmf_ns_discard_async(struct nvmf_channel *ch, unsigned int nsid,
                                        struct iovec *iovs, int iovcnt,
                                        off_t offset, int flags,
                                        void (*cb)(__u16 status, void *opaque), void *opaque)
{
    struct nvmf_request *req;
    struct nvmf_queue *queue = ch->queue;
    struct nvmf_ctrl *ctrl = queue->ctrl;
    size_t length = 4096;
    struct iovec *dsmiovec, *useriovec;
    struct nvme_dsm_range *range;
    off_t _offset = offset;
    struct nvme_ns *ns = nvmf_ctrl_find_ns(ctrl, nsid);
    int lbads;
    int i;

    log_trace();
    if (!ns) {
        return NULL;
    }

    lbads = ns->lbads;
    req = nvmf_ctrl_alloc_request(ctrl, queue);
    if (!req) {
        return NULL;
    }

    dsmiovec = (struct iovec *)nvmf_calloc(1, sizeof(*dsmiovec));
    dsmiovec->iov_len = length;
    dsmiovec->iov_base = nvmf_calloc(1, length);
    for (i = 0; i < iovcnt; i++) {
        useriovec = iovs + i;
        range = (struct nvme_dsm_range *)dsmiovec->iov_base + i;

        range->cattr = htole32(0);
        range->nlb = htole32(useriovec->iov_len >> lbads);
        range->slba = htole64(_offset >> lbads);

        _offset += useriovec->iov_len;
    }

    req->queue = queue;
    req->channel = ch;
    req->cb = nvmf_ns_discard_cb;
    req->opaque = dsmiovec;
    req->ucb = cb;
    req->uopaque = opaque;

    if (nvmf_ns_discard_req(req, nsid, iovcnt)) {
        nvmf_free(dsmiovec->iov_base);
        nvmf_free(dsmiovec);
        nvmf_ctrl_free_request(ctrl, req);
        return NULL;
    }

    if (ctrl->transport_ops->queue_request(req, dsmiovec, 1)) {
        assert(0);
        nvmf_ctrl_free_request(ctrl, req);
        return NULL;
    }

    return req;
}

nvmf_req_t nvmf_cpu_discard_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                              int iovcnt,
                              unsigned long offset, int flags,
                              void (*cb)(unsigned short status, void *opaque), void *opaque)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    if (!nvmf_channel_is_cpu(_ch) || !_ch->queue) {
        return NULL;
    }

    if (nvmf_ctrl_dsm_segments((nvmf_ctrl_t)_ch->ctrl) < (unsigned int)iovcnt) {
        return NULL;
    }

    return nvmf_ns_discard_async(_ch, nsid, iovs, iovcnt, offset, flags, cb, opaque);
}

static int nvmf_ns_writezeroes_req(struct nvmf_request *req, unsigned int nsid, off_t offset,
                                   size_t length)
{
    struct nvme_command *cmd = req->cmd;
    struct nvmf_ctrl *ctrl = req->queue->ctrl;
    struct nvme_ns *ns = nvmf_ctrl_find_ns(ctrl, nsid);
    int lbads;
    int ret = 0;

    log_trace();
    if (!ns) {
        return -EINVAL;
    }

    lbads = ns->lbads;
    memset(cmd, 0, sizeof(*cmd));
    cmd->write_zeroes.opcode = nvme_cmd_write_zeroes;
    cmd->write_zeroes.nsid = htole32(nsid);
    cmd->write_zeroes.slba = htole64(offset >> lbads);
    cmd->write_zeroes.length = htole16((length >> lbads) - 1);
    cmd->write_zeroes.control = 0;

    return ret;
}

nvmf_req_t nvmf_cpu_writezeroes_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                                  int iovcnt,
                                  unsigned long offset, int flags,
                                  void (*cb)(unsigned short status, void *opaque), void *opaque)
{
    struct nvmf_channel *_ch = (struct nvmf_channel *)ch;
    struct nvmf_ctrl *ctrl;
    struct nvmf_queue *queue;
    struct nvmf_request *req;
    size_t length = nvmf_iov_datalen(iovs, iovcnt);

    log_trace();
    if (!_ch || !_ch->queue) {
        return NULL;
    }

    ctrl = _ch->ctrl;
    queue = _ch->queue;
    req = nvmf_ctrl_alloc_request(ctrl, queue);
    if (!req) {
        return NULL;
    }

    req->queue = queue;
    req->channel = _ch;
    req->cb = nvmf_ns_io_cb;
    req->opaque = NULL;
    req->ucb = cb;
    req->uopaque = opaque;

    if (nvmf_ns_writezeroes_req(req, nsid, offset, length)) {
        nvmf_ctrl_free_request(ctrl, req);
        return NULL;
    }

    /* no input/output data required */
    if (ctrl->transport_ops->queue_request(req, NULL, 0)) {
        assert(0);
        nvmf_ctrl_free_request(ctrl, req);
        return NULL;
    }

    return req;
}
