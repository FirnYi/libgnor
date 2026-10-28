#include "libnvmf/nvmf.h"

#include <assert.h>
#include <errno.h>
#include <getopt.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

static inline unsigned long now_us(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }

    return (unsigned long)ts.tv_sec * 1000 * 1000 + (unsigned long)ts.tv_nsec / 1000;
}

static void print_usage(void)
{
    printf("Usage:\n");
    printf("\t--transport=\n");
    printf("\t--traddr=\n");
    printf("\t--trsvcid=\n");
    printf("\t--nqn=\n");
    printf("\t--nsid=\n");
    printf("\t--kato=\n");
    printf("\t--bs=\n");
}

struct async_ctx {
    volatile bool done;
    unsigned short status;
};

static void async_cb(unsigned short status, void *opaque)
{
    struct async_ctx *ctx = (struct async_ctx *)opaque;
    ctx->status = status;
    ctx->done = true;
}

static int wait_async_done(nvmf_channel_t ch, struct async_ctx *ctx, unsigned int timeout_ms)
{
    struct pollfd pfd;
    unsigned long start = now_us();

    /*
     * poll() waits until the channel eventfd becomes readable (POLLIN).
     *
     * The library writes to this eventfd when an async request completes.
     * After poll() wakes up, nvmf_channel_process() drains the completion list
     * and invokes user callbacks (async_cb), which sets ctx->done = true.
     */
    pfd.fd = nvmf_channel_fd(ch);
    pfd.events = POLLIN;

    while (!ctx->done) {
        int ret = poll(&pfd, 1, 100);
        if (ret < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }

        nvmf_channel_process(ch);

        if (timeout_ms) {
            unsigned long elapsed_ms = (now_us() - start) / 1000;
            if (elapsed_ms > timeout_ms) {
                return -ETIMEDOUT;
            }
        }
    }

    return 0;
}

static int do_sync_io(nvmf_channel_t ch, unsigned int nsid, void *buf, size_t len,
                      unsigned long offset, int flags)
{
    int ret;

    memset(buf, 0x5a, len);
    ret = nvmf_cpu_write(ch, nsid, buf, len, offset, flags);
    if (ret) {
        printf("sync write failed: %d\n", ret);
        return ret;
    }
    printf("sync write ok\n");

    memset(buf, 0x00, len);
    ret = nvmf_cpu_read(ch, nsid, buf, len, offset, flags);
    if (ret) {
        printf("sync read failed: %d\n", ret);
        return ret;
    }
    printf("sync read ok\n");

    if (len >= 2) {
        struct iovec iovs[2];
        size_t half = len / 2;
        iovs[0].iov_base = buf;
        iovs[0].iov_len = half;
        iovs[1].iov_base = (unsigned char *)buf + half;
        iovs[1].iov_len = len - half;

        memset(buf, 0xa5, len);
        ret = nvmf_cpu_writev(ch, nsid, iovs, 2, offset, 0);
        if (ret) {
            printf("sync writev failed: %d\n", ret);
            return ret;
        }
        printf("sync writev ok\n");

        memset(buf, 0x00, len);
        ret = nvmf_cpu_readv(ch, nsid, iovs, 2, offset, 0);
        if (ret) {
            printf("sync readv failed: %d\n", ret);
            return ret;
        }
        printf("sync readv ok\n");
    }

    return 0;
}

static int do_async_io(nvmf_channel_t ch, unsigned int nsid, void *buf, size_t len,
                       unsigned long offset, int flags)
{
    struct iovec iov;
    struct async_ctx ctx;
    nvmf_req_t req;
    int ret;

    iov.iov_base = buf;
    iov.iov_len = len;

    memset(buf, 0x3c, len);
    ctx.done = false;
    ctx.status = 0;
    req = nvmf_cpu_write_async(ch, nsid, &iov, 1, offset, flags, async_cb, &ctx);
    if (!req) {
        return -ENOMEM;
    }
    ret = wait_async_done(ch, &ctx, 5000);
    if (ret) {
        nvmf_req_free(req);
        printf("async write timeout/error: %d\n", ret);
        return ret;
    }
    ret = ctx.status ? -EIO : 0;
    nvmf_req_free(req);
    if (ret) {
        printf("async write failed, status 0x%x\n", ctx.status);
        return ret;
    }
    printf("async write ok\n");

    memset(buf, 0x00, len);
    ctx.done = false;
    ctx.status = 0;
    req = nvmf_cpu_read_async(ch, nsid, &iov, 1, offset, flags, async_cb, &ctx);
    if (!req) {
        return -ENOMEM;
    }
    ret = wait_async_done(ch, &ctx, 5000);
    if (ret) {
        nvmf_req_free(req);
        printf("async read timeout/error: %d\n", ret);
        return ret;
    }
    ret = ctx.status ? -EIO : 0;
    nvmf_req_free(req);
    if (ret) {
        printf("async read failed, status 0x%x\n", ctx.status);
        return ret;
    }
    printf("async read ok\n");

    ctx.done = false;
    ctx.status = 0;
    req = nvmf_cpu_discard_async(ch, nsid, &iov, 1, offset, 0, async_cb, &ctx);
    if (!req) {
        printf("async discard not submitted\n");
        return -ENOMEM;
    }
    ret = wait_async_done(ch, &ctx, 5000);
    if (ret) {
        nvmf_req_free(req);
        printf("async discard timeout/error: %d\n", ret);
        return ret;
    }
    ret = ctx.status ? -EIO : 0;
    nvmf_req_free(req);
    if (ret) {
        printf("async discard failed, status 0x%x\n", ctx.status);
        return ret;
    }
    printf("async discard ok\n");

    memset(buf, 0x00, len);
    ctx.done = false;
    ctx.status = 0;
    req = nvmf_cpu_writezeroes_async(ch, nsid, &iov, 1, offset, 0, async_cb, &ctx);
    if (!req) {
        printf("async writezeroes not submitted\n");
        return 0;
    }
    ret = wait_async_done(ch, &ctx, 5000);
    if (ret) {
        nvmf_req_free(req);
        printf("async writezeroes timeout/error: %d\n", ret);
        return ret;
    }
    ret = ctx.status ? -EIO : 0;
    nvmf_req_free(req);
    if (ret) {
        printf("async writezeroes failed, status 0x%x (continue)\n", ctx.status);
        return 0;
    }
    printf("async writezeroes ok\n");

    return 0;
}

static int test_nsid(nvmf_ctrl_t ctrl, nvmf_channel_t ch, unsigned int nsid, size_t bs)
{
    unsigned long long blksize;
    unsigned long offset;
    size_t reqsize;
    void *buf = NULL;
    int flags = 0;

    blksize = (1ULL << nvmf_ns_lbads(ctrl, nsid)) * (unsigned long long)nvmf_ns_nsze(ctrl, nsid);
    reqsize = (bs + 4095) & ~4095UL;
    if (reqsize > blksize) {
        reqsize = (size_t)blksize;
    }

    if (reqsize == 0) {
        printf("nsid %u namespace size is 0\n", nsid);
        return -EINVAL;
    }

    buf = nvmf_mem_alloc(ch, reqsize);
    if (buf) {
        flags = NVMF_MEM_REGISTERED;
    } else {
        if (posix_memalign(&buf, 4096, reqsize) != 0) {
            printf("posix_memalign failed\n");
            return -ENOMEM;
        }
    }

    offset = 0;
    if ((unsigned long long)offset + (unsigned long long)reqsize > blksize) {
        offset = (unsigned long)(blksize - reqsize);
    }
    offset &= ~4095UL;

    printf("nsid %u, size %llu, reqsize %zu, offset %lu\n", nsid, blksize, reqsize, offset);

    if (do_sync_io(ch, nsid, buf, reqsize, offset, flags) != 0) {
        printf("sync io failed\n");
        if (flags & NVMF_MEM_REGISTERED) {
            nvmf_mem_free(ch, buf);
        } else {
            free(buf);
        }
        return -EIO;
    }
    printf("sync io ok\n");

    if (do_async_io(ch, nsid, buf, reqsize, offset, flags) != 0) {
        printf("async io failed\n");
        if (flags & NVMF_MEM_REGISTERED) {
            nvmf_mem_free(ch, buf);
        } else {
            free(buf);
        }
        return -EIO;
    }
    printf("async io ok\n");

    if (flags & NVMF_MEM_REGISTERED) {
        nvmf_mem_free(ch, buf);
    } else {
        free(buf);
    }
    return 0;
}

int main(int argc, char *argv[])
{
    nvmf_ctrl_t ctrl;
    nvmf_channel_t ch;
    nvmf_options_t options;
    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    unsigned int nsid_input = 0;
    unsigned int kato_ms = 0;
    bool kato_set = false;
    size_t bs = 4096;
    int long_index = 0, opt;
    int ret;

    static struct option long_options[] = {{"transport", required_argument, 0, 'T'},
                                           {"traddr", required_argument, 0, 'a'},
                                           {"trsvcid", required_argument, 0, 's'},
                                           {"nqn", required_argument, 0, 'n'},
                                           {"nsid", required_argument, 0, 'i'},
                                           {"kato", required_argument, 0, 'k'},
                                           {"bs", required_argument, 0, 'b'},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:i:k:b:h", long_options, &long_index)) != -1) {
        switch (opt) {
        case 'T':
            transport = optarg;
            break;
        case 'a':
            traddr = optarg;
            break;
        case 's':
            trsvcid = optarg;
            break;
        case 'n':
            nqn = optarg;
            break;
        case 'i':
            nsid_input = (unsigned int)atoi(optarg);
            break;
        case 'k':
            kato_ms = (unsigned int)atoi(optarg);
            kato_set = true;
            break;
        case 'b':
            bs = (size_t)atol(optarg);
            break;
        case 'h':
        default:
            print_usage();
            return 0;
        }
    }

    if (!traddr || !trsvcid || !nqn) {
        printf("Missing traddr/trsvcid/nqn\n");
        return 1;
    }

    if (bs == 0) {
        printf("bs must be > 0\n");
        return 1;
    }

    options = nvmf_options_init();
    if (!options) {
        printf("nvmf_options_init failed\n");
        return 1;
    }

    ret = nvmf_options_set_transport(options, transport);
    ret |= nvmf_options_set_traddr(options, traddr);
    ret |= nvmf_options_set_trsvcid(options, trsvcid);
    ret |= nvmf_options_set_trnqn(options, nqn);
    if (nsid_input) {
        ret |= nvmf_options_set_nsid(options, nsid_input);
    }
    if (ret) {
        printf("nvmf_options_set_xxx failed\n");
        nvmf_options_free(options);
        return 1;
    }

    if (kato_set) {
        nvmf_options_set_kato(options, kato_ms);
    }
    nvmf_options_set_max_channels(options, 1);

    ctrl = nvmf_ctrl_create(options);
    if (!ctrl) {
        printf("nvmf_ctrl_create failed\n");
        nvmf_options_free(options);
        return 1;
    }

    ch = nvmf_channel_create_cpu(ctrl);
    if (!ch) {
        printf("nvmf_channel_create_cpu failed\n");
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return 1;
    }

    ret = 0;
    if (nsid_input) {
        ret = test_nsid(ctrl, ch, nsid_input, bs);
    } else {
        unsigned int count = nvmf_ns_count(ctrl);
        if (count == 0) {
            printf("no namespace discovered\n");
            ret = -ENODEV;
        }
        for (unsigned int idx = 0; idx < count; idx++) {
            unsigned int nsid = nvmf_ns_nsid(ctrl, idx);
            if (!nsid) {
                continue;
            }
            printf("==== test ns[%u] nsid %u ====\n", idx, nsid);
            if (test_nsid(ctrl, ch, nsid, bs) != 0) {
                ret = -EIO;
            }
        }
    }

    nvmf_channel_destroy(ch);
    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);
    return ret ? 1 : 0;
}
