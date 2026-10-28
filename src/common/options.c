#include "internal/nvmf-private.h"
#include "internal/nvme.h"
#include "libnvmf/nvmf.h"
#include "internal/utils.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int nvmf_options_set_str(char **dst, const char *src)
{
    char *tmp;
    size_t len;

    if (!src || !src[0]) {
        return -EINVAL;
    }

    len = strlen(src);
    tmp = nvmf_strndup(src, len);
    if (!tmp) {
        return -ENOMEM;
    }

    if (*dst) {
        nvmf_free(*dst);
    }
    *dst = tmp;

    return 0;
}

static void nvmf_options_init_defaults(struct nvmf_ctrl_options *options)
{
    __u8 *b;
    int idx;

    srandom(time(NULL) * getpid());
    for (idx = 0; idx < (int)(sizeof(options->uuid) / sizeof(__u8)); idx++) {
        options->uuid.b[idx] = random() % 0xff;
    }

    b = options->uuid.b;
    if (!options->hostnqn) {
        options->hostnqn = nvmf_calloc(1, NVMF_NQN_SIZE);
        snprintf(options->hostnqn, NVMF_NQN_SIZE,
                 "nqn.2014-08.org.nvmexpress:libnvmf:"
                 "uuid:%x%x%x%x-%x%x-%x%x-%x%x-%x%x%x%x%x%x",
                 b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                 b[13], b[14], b[15]);
    }

    options->kato = NVME_DEF_KATO;
    options->max_channels = NVMF_DEF_MAX_CHANNELS;
    options->qsize = NVMF_DEF_QUEUE_SIZE;
    options->transport_type = NVMF_TRANSPORT_INVALID;
    options->queue_poll_timeout_ms = NVMF_DEF_QUEUE_POLL_TIMEOUT_MS;
    options->rdma_busy_poll = NVMF_DEF_RDMA_BUSY_POLL;
    options->gpu_buddy_block_size = NVMF_GPU_DATA_BUDDY_BLOCK_SIZE_DEFAULT;
    options->gpu_buddy_blocks = NVMF_GPU_DATA_SLAB_BLOCKS_DEFAULT;
}

nvmf_options_t nvmf_options_init(void)
{
    struct nvmf_ctrl_options *options;

    nvmf_malloc_init();
    nvmf_transport_rdma_init();

    options = (struct nvmf_ctrl_options *)nvmf_calloc(1, sizeof(*options));
    if (!options) {
        return NULL;
    }

    nvmf_options_init_defaults(options);

    return options;
}

int nvmf_options_set_transport(nvmf_options_t opts, const char *transport)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;
    int ret;
    enum nvmf_transport_type type;

    nvmf_transport_rdma_init();

    if (!transport || strcmp(transport, "rdma") != 0) {
        return -EINVAL;
    }

    /* Resolve string to enum once to avoid repeated name comparisons later. */
    type = NVMF_TRANSPORT_RDMA;
    if (!nvmf_transport_lookup(type)) {
        return -EINVAL;
    }

    ret = nvmf_options_set_str(&options->transport, transport);
    if (ret) {
        return ret;
    }

    options->transport_type = type;

    return 0;
}

int nvmf_options_set_traddr(nvmf_options_t opts, const char *traddr)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    return nvmf_options_set_str(&options->traddr, traddr);
}

int nvmf_options_set_trsvcid(nvmf_options_t opts, const char *trsvcid)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    return nvmf_options_set_str(&options->trsvcid, trsvcid);
}

int nvmf_options_set_trnqn(nvmf_options_t opts, const char *trnqn)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    return nvmf_options_set_str(&options->trnqn, trnqn);
}

int nvmf_options_set_nsid(nvmf_options_t opts, unsigned int nsid)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    if (!nsid) {
        return -EINVAL;
    }

    options->nsid = nsid;

    return 0;
}

void nvmf_options_free(nvmf_options_t options)
{
    struct nvmf_ctrl_options *_options = (struct nvmf_ctrl_options *)options;

    nvmf_free(_options->transport);
    nvmf_free(_options->traddr);
    nvmf_free(_options->trsvcid);
    nvmf_free(_options->trnqn);
    nvmf_free(_options->hostnqn);
    nvmf_free(_options->host_traddr);
    nvmf_free(_options->gpu_pcie_addr);
    nvmf_free(_options->ib_dev_name);

    nvmf_free(options);
}

void nvmf_options_set_kato(nvmf_options_t opts, unsigned int milliseconds)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    options->kato = milliseconds;
}

void nvmf_options_set_max_channels(nvmf_options_t opts, unsigned int max_channels)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    options->max_channels = max_channels;
}

int nvmf_options_set_gpu_data_buddy_block_size(nvmf_options_t opts, unsigned int block_size)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    if (block_size < NVMF_GPU_DATA_BUDDY_MIN_BLOCK_SIZE ||
        (block_size % NVMF_GPU_DATA_BUDDY_MIN_BLOCK_SIZE) != 0) {
        return -EINVAL;
    }

    options->gpu_buddy_block_size = block_size;
    return 0;
}

int nvmf_options_set_gpu_data_buddy_blocks(nvmf_options_t opts, unsigned int blocks)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    if (blocks == 1) {
        return -EINVAL;
    }

    options->gpu_buddy_blocks = blocks;
    return 0;
}

int nvmf_options_set_gpu_pcie_addr(nvmf_options_t opts, const char *gpu_pcie_addr)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    return nvmf_options_set_str(&options->gpu_pcie_addr, gpu_pcie_addr);
}

int nvmf_options_set_ib_dev_name(nvmf_options_t opts, const char *ib_dev_name)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    return nvmf_options_set_str(&options->ib_dev_name, ib_dev_name);
}

int nvmf_options_set_hostnqn(nvmf_options_t opts, const char *hostnqn, size_t length)
{
    struct nvmf_ctrl_options *options = (struct nvmf_ctrl_options *)opts;

    if (length > NVMF_NQN_SIZE) {
        return -EINVAL;
    }

    if (options->hostnqn) {
        nvmf_free(options->hostnqn);
    }

    options->hostnqn = nvmf_calloc(1, NVMF_NQN_SIZE);
    memcpy(options->hostnqn, hostnqn, length);

    return 0;
}
