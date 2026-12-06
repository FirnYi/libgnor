#include "internal/core/options.h"
#include "internal/core/limits.h"
#include "internal/transport/rdma.h"
#include "internal/protocol/nvme.h"
#include "libgnor/gnor_host.h"
#include "internal/util/utils.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int gnor_options_set_str(char **dst, const char *src)
{
    char *tmp;
    size_t len;

    if (!src || !src[0]) {
        return -EINVAL;
    }

    len = strlen(src);
    tmp = gnor_strndup(src, len);
    if (!tmp) {
        return -ENOMEM;
    }

    if (*dst) {
        gnor_free(*dst);
    }
    *dst = tmp;

    return 0;
}

static void gnor_options_init_defaults(struct gnor_ctrl_options *options)
{
    __u8 *b;
    int idx;

    srandom(time(NULL) * getpid());
    for (idx = 0; idx < (int)(sizeof(options->uuid) / sizeof(__u8)); idx++) {
        options->uuid.b[idx] = random() % 0xff;
    }

    b = options->uuid.b;
    if (!options->hostnqn) {
        options->hostnqn = gnor_calloc(1, NVMF_NQN_SIZE);
        snprintf(options->hostnqn, NVMF_NQN_SIZE,
                 "nqn.2014-08.org.nvmexpress:libgnor:"
                 "uuid:%x%x%x%x-%x%x-%x%x-%x%x-%x%x%x%x%x%x",
                 b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                 b[13], b[14], b[15]);
    }

    options->kato = NVME_DEF_KATO;
    options->max_channels = GNOR_DEF_MAX_CHANNELS;
    options->qsize = GNOR_DEF_QUEUE_SIZE;
    options->transport_type = GNOR_TRANSPORT_INVALID;
    options->queue_poll_timeout_ms = GNOR_DEF_QUEUE_POLL_TIMEOUT_MS;
    options->rdma_busy_poll = GNOR_DEF_RDMA_BUSY_POLL;
    options->gpu_buddy_block_size = GNOR_GPU_DATA_BUDDY_BLOCK_SIZE_DEFAULT;
    options->gpu_buddy_blocks = GNOR_GPU_DATA_SLAB_BLOCKS_DEFAULT;
}

gnor_options_t gnor_options_init(void)
{
    struct gnor_ctrl_options *options;

    gnor_malloc_init();
    gnor_transport_rdma_init();

    options = (struct gnor_ctrl_options *)gnor_calloc(1, sizeof(*options));
    if (!options) {
        return NULL;
    }

    gnor_options_init_defaults(options);

    return options;
}

int gnor_options_set_transport(gnor_options_t opts, const char *transport)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;
    int ret;
    enum gnor_transport_type type;

    gnor_transport_rdma_init();

    if (!transport || strcmp(transport, "rdma") != 0) {
        return -EINVAL;
    }

    /* Resolve string to enum once to avoid repeated name comparisons later. */
    type = GNOR_TRANSPORT_RDMA;
    if (!gnor_transport_lookup(type)) {
        return -EINVAL;
    }

    ret = gnor_options_set_str(&options->transport, transport);
    if (ret) {
        return ret;
    }

    options->transport_type = type;

    return 0;
}

int gnor_options_set_traddr(gnor_options_t opts, const char *traddr)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    return gnor_options_set_str(&options->traddr, traddr);
}

int gnor_options_set_trsvcid(gnor_options_t opts, const char *trsvcid)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    return gnor_options_set_str(&options->trsvcid, trsvcid);
}

int gnor_options_set_trnqn(gnor_options_t opts, const char *trnqn)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    return gnor_options_set_str(&options->trnqn, trnqn);
}

int gnor_options_set_nsid(gnor_options_t opts, unsigned int nsid)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    if (!nsid) {
        return -EINVAL;
    }

    options->nsid = nsid;

    return 0;
}

void gnor_options_free(gnor_options_t options)
{
    struct gnor_ctrl_options *_options = (struct gnor_ctrl_options *)options;

    gnor_free(_options->transport);
    gnor_free(_options->traddr);
    gnor_free(_options->trsvcid);
    gnor_free(_options->trnqn);
    gnor_free(_options->hostnqn);
    gnor_free(_options->host_traddr);
    gnor_free(_options->gpu_pcie_addr);
    gnor_free(_options->ib_dev_name);

    gnor_free(options);
}

void gnor_options_set_kato(gnor_options_t opts, unsigned int milliseconds)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    options->kato = milliseconds;
}

void gnor_options_set_max_channels(gnor_options_t opts, unsigned int max_channels)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    options->max_channels = max_channels;
}

int gnor_options_set_gpu_data_buddy_block_size(gnor_options_t opts, unsigned int block_size)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    if (block_size < GNOR_GPU_DATA_BUDDY_MIN_BLOCK_SIZE ||
        (block_size % GNOR_GPU_DATA_BUDDY_MIN_BLOCK_SIZE) != 0) {
        return -EINVAL;
    }

    options->gpu_buddy_block_size = block_size;
    return 0;
}

int gnor_options_set_gpu_data_buddy_blocks(gnor_options_t opts, unsigned int blocks)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    if (blocks == 1) {
        return -EINVAL;
    }

    options->gpu_buddy_blocks = blocks;
    return 0;
}

int gnor_options_set_gpu_pcie_addr(gnor_options_t opts, const char *gpu_pcie_addr)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    return gnor_options_set_str(&options->gpu_pcie_addr, gpu_pcie_addr);
}

int gnor_options_set_ib_dev_name(gnor_options_t opts, const char *ib_dev_name)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    return gnor_options_set_str(&options->ib_dev_name, ib_dev_name);
}

int gnor_options_set_hostnqn(gnor_options_t opts, const char *hostnqn, size_t length)
{
    struct gnor_ctrl_options *options = (struct gnor_ctrl_options *)opts;

    if (length > NVMF_NQN_SIZE) {
        return -EINVAL;
    }

    if (options->hostnqn) {
        gnor_free(options->hostnqn);
    }

    options->hostnqn = gnor_calloc(1, NVMF_NQN_SIZE);
    memcpy(options->hostnqn, hostnqn, length);

    return 0;
}
