#include "libnvmf/nvmf.h"

#include <assert.h>
#include <fcntl.h>
#include <getopt.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/poll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <cuda_runtime.h>

#define DEBUG
#ifdef DEBUG
#define show_result(fmt, args...) printf(fmt, ##args)
#else
#define show_result(fmt, args...)                                                                  \
    do {                                                                                           \
    } while (0)
#endif

#define CHANNELS 2
#define REQS 64
#define REQSIZE 4096
#define REQIOVS 16
#define MAGIC 0xfee1c001

#define RUNTIME 60

static unsigned int bs = 4096;
static unsigned int iodepth = REQS;
static unsigned int runtime = RUNTIME;
static unsigned int etatime;
static unsigned int channels = CHANNELS;
static const char *gpu_pcie = NULL;
static bool use_direct = false;
static bool direct_per_io_buf = false;
static bool direct_per_batch_buf = false;
static unsigned int direct_batch_io_count = 0;

/* IO type (access pattern + operation) */
#define RANDREAD 0x1
#define RANDWRITE 0x2
#define RANDRW 0x4
#define RANDDISCARD 0x8
#define RANDWRITEZEROES 0x10
#define SEQREAD 0x20
#define SEQWRITE 0x40

static unsigned int iotype;

static nvmf_channel_t *fio_channels;
static unsigned int fio_channel_count;

struct fio_stats {
    volatile uint64_t sec_reqdone;
    volatile uint64_t sec_iodone;
    volatile uint64_t sec_reqtime;
    volatile uint64_t sec_memcpy_time;
    volatile uint64_t sec_nvmf_time;
    volatile uint64_t total_reqdone;
    volatile uint64_t total_iodone;
    volatile uint64_t total_reqtime;
    volatile uint64_t total_memcpy_time;
    volatile uint64_t total_nvmf_time;
};

struct fio_ns_ctx {
    unsigned int nsid;
    off_t blksize;
    off_t next_offset;
    struct fio_stats stats;
};

static struct fio_ns_ctx *fio_ns_ctxs;
static unsigned int fio_ns_count;

static inline void cuda_check(cudaError_t err, const char *what)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        abort();
    }
}

static void select_gpu_by_pcie_or_default(const char *pcie)
{
    int dev = 0;
    if (pcie && pcie[0]) {
        cuda_check(cudaDeviceGetByPCIBusId(&dev, pcie), "cudaDeviceGetByPCIBusId");
    }
    cuda_check(cudaSetDevice(dev), "cudaSetDevice");

    char busid[32] = {0};
    if (cudaDeviceGetPCIBusId(busid, (int)sizeof(busid), dev) == cudaSuccess) {
        printf("Using CUDA device %d (PCIe %s)\n", dev, busid);
    } else {
        printf("Using CUDA device %d\n", dev);
    }
}

static inline uint64_t stat_xchg(volatile uint64_t *p, uint64_t v)
{
    return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
}

static inline void stat_add(volatile uint64_t *p, uint64_t v)
{
    __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}

static inline uint64_t now_ns(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }

    return (uint64_t)ts.tv_sec * 1000ULL * 1000ULL * 1000ULL + (uint64_t)ts.tv_nsec;
}

struct fio_req {
    nvmf_req_t req;
    int magic;
    int iovcnt;
    struct iovec iovs[REQIOVS];
    off_t offset;
    uint64_t startus;
    uint64_t submit_ns;
    bool done;
    unsigned int ns_index;
    nvmf_channel_t ch;
    int flags;
    void *gpu_buf;
    size_t gpu_len;
    nvmf_mem_handle_t gpu_mem_handle;
    bool gpu_registered;
    bool is_write;
    uint64_t direct_slot_io_count;
};

static inline size_t fio_req_data_len(struct fio_req *req)
{
    size_t datalen = 0;
    int index;

    for (index = 0; index < req->iovcnt; index++) {
        datalen += req->iovs[index].iov_len;
    }

    return datalen;
}

static void fio_release_direct_buf(struct fio_req *req)
{
    if (req->gpu_registered) {
        if (nvmf_mem_unregister(req->ch, req->gpu_mem_handle) != 0) {
            assert(0);
        }
        req->gpu_registered = false;
        req->gpu_mem_handle = NULL;
    }
    if (req->gpu_buf) {
        cuda_check(cudaFree(req->gpu_buf), "cudaFree");
        req->gpu_buf = NULL;
        req->gpu_len = 0;
    }
}

void fio_rw_cb(unsigned short status, void *opaque)
{
    struct fio_req *req = (struct fio_req *)opaque;
    struct fio_ns_ctx *ns;
    uint64_t lat_ns;
    uint64_t len;
    uint64_t cb_enter_ns;
    uint64_t nvmf_lat_ns = 0;
    uint64_t memcpy_lat_ns = 0;

    if (status) {
        printf("req failed, status 0x%x\n", status);
    }

    assert(req->magic == MAGIC);

    if (req->ns_index >= fio_ns_count || !fio_ns_ctxs) {
        return;
    }
    ns = &fio_ns_ctxs[req->ns_index];

    cb_enter_ns = now_ns();
    if (req->submit_ns) {
        nvmf_lat_ns = cb_enter_ns - req->submit_ns;
    } else {
        nvmf_lat_ns = cb_enter_ns - req->startus;
    }

    /*
     * Simulate a real GPU + remote NVMf I/O path:
     * - READ completes only after host->device copy finishes.
     * - WRITE issues only after device->host copy finishes.
     * Copy time is accounted into req latency by delaying 'done' until after memcpy.
     */
    if (!use_direct && (iotype != RANDDISCARD) && (iotype != RANDWRITEZEROES)) {
        size_t len_bytes = fio_req_data_len(req);
        if (req->gpu_buf && req->gpu_len >= len_bytes && len_bytes) {
            if (req->is_write) {
                /* For writes, D2H is done before submit (see fio_build_req_op). */
            } else {
                uint64_t t0 = now_ns();
                cuda_check(cudaMemcpy(req->gpu_buf, req->iovs[0].iov_base, len_bytes,
                                      cudaMemcpyHostToDevice),
                           "cudaMemcpy H2D");
                memcpy_lat_ns = now_ns() - t0;
            }
        }
    }

    req->done = true;

    lat_ns = now_ns() - req->startus;
    len = (uint64_t)fio_req_data_len(req);

    stat_add(&ns->stats.sec_reqtime, lat_ns);
    stat_add(&ns->stats.sec_memcpy_time, memcpy_lat_ns);
    stat_add(&ns->stats.sec_nvmf_time, nvmf_lat_ns);
    stat_add(&ns->stats.sec_reqdone, 1);
    stat_add(&ns->stats.sec_iodone, len);

    stat_add(&ns->stats.total_reqtime, lat_ns);
    stat_add(&ns->stats.total_memcpy_time, memcpy_lat_ns);
    stat_add(&ns->stats.total_nvmf_time, nvmf_lat_ns);
    stat_add(&ns->stats.total_reqdone, 1);
    stat_add(&ns->stats.total_iodone, len);
}

void fio_build_req_op(struct fio_req *req)
{
    unsigned int nsid;

    req->magic = MAGIC;
    nsid = fio_ns_ctxs[req->ns_index].nsid;
    req->submit_ns = req->startus;

    if (iotype == RANDDISCARD) {
        req->is_write = false;
        req->req = nvmf_cpu_discard_async(req->ch, nsid, req->iovs, req->iovcnt, req->offset, 0,
                                      fio_rw_cb, req);
    } else if (iotype == RANDWRITEZEROES) {
        req->is_write = true;
        req->req = nvmf_cpu_writezeroes_async(req->ch, nsid, req->iovs, req->iovcnt, req->offset, 0,
                                          fio_rw_cb, req);
    } else if ((iotype == RANDREAD) || (iotype == SEQREAD) ||
               ((iotype == RANDRW) && ((random() % 2)))) {
        req->is_write = false;
        req->req = nvmf_cpu_read_async(req->ch, nsid, req->iovs, req->iovcnt, req->offset, req->flags,
                                   fio_rw_cb, req);
    } else {
        req->is_write = true;
        /*
         * For writes, we must first pull data from GPU memory into host memory,
         * and only then submit the NVMf write. The copy time is included into
         * request latency because startus is set before fio_build_req_op().
         */
        size_t len_bytes = fio_req_data_len(req);
        if (!use_direct && req->gpu_buf && req->gpu_len >= len_bytes && len_bytes) {
            uint64_t t0 = now_ns();
            cuda_check(cudaMemcpy(req->iovs[0].iov_base, req->gpu_buf, len_bytes,
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy D2H");
            {
                uint64_t memcpy_lat_ns = now_ns() - t0;
                if (req->ns_index < fio_ns_count && fio_ns_ctxs) {
                    struct fio_ns_ctx *ns = &fio_ns_ctxs[req->ns_index];
                    stat_add(&ns->stats.sec_memcpy_time, memcpy_lat_ns);
                    stat_add(&ns->stats.total_memcpy_time, memcpy_lat_ns);
                }
            }
        }
        req->submit_ns = now_ns();
        req->req = nvmf_cpu_write_async(req->ch, nsid, req->iovs, req->iovcnt, req->offset, req->flags,
                                    fio_rw_cb, req);
    }

    if (!req->req) {
        assert(0);
    }
}

static bool fio_any_inflight(const struct fio_req *reqs, unsigned int count)
{
    for (unsigned int i = 0; i < count; i++) {
        if (reqs[i].req && !reqs[i].done) {
            return true;
        }
    }
    return false;
}

void fio_loop(nvmf_ctrl_t ctrl)
{
    struct pollfd *pfds;
    struct fio_req *reqs;
    struct fio_req *req;
    size_t reqsize;
    off_t offset;
    int idx;
    unsigned int total_reqs;

    total_reqs = iodepth * fio_ns_count;
    reqs = (struct fio_req *)calloc(total_reqs, sizeof(struct fio_req));
    pfds = (struct pollfd *)calloc(fio_channel_count + 1, sizeof(*pfds));
    if (!pfds) {
        assert(0);
    }
    for (unsigned int i = 0; i < fio_channel_count; i++) {
        pfds[i].fd = nvmf_channel_fd(fio_channels[i]);
        pfds[i].events = POLLIN;
    }
    pfds[fio_channel_count].fd = nvmf_ctrl_fd(ctrl);
    pfds[fio_channel_count].events = POLLIN;

    alarm(1);

    while (etatime < runtime) {
        for (idx = 0; idx < (int)total_reqs; idx++) {
            req = reqs + idx;
            if (req->req && req->done) {
                nvmf_req_free(req->req);
                req->req = NULL;
                req->done = false;
                if (use_direct && direct_per_io_buf) {
                    fio_release_direct_buf(req);
                }
            }

            if (!req->req) {
                off_t blksize;
                off_t max_offset;

                req->ns_index = (unsigned int)idx % fio_ns_count;
                reqsize = (bs + 4095) & ~4095;
                blksize = fio_ns_ctxs[req->ns_index].blksize;
                if (blksize <= 0) {
                    continue;
                }
                if ((off_t)reqsize > blksize) {
                    reqsize = (size_t)blksize;
                }
                reqsize &= ~4095UL;
                if (!reqsize) {
                    continue;
                }
                req->iovcnt = 1;
                req->iovs[0].iov_len = reqsize;
                if (!req->ch) {
                    req->ch = fio_channels[(unsigned int)idx % fio_channel_count];
                }
                if (use_direct) {
                    bool need_new_direct_buf;
                    req->flags = NVMF_MEM_REGISTERED;
                    need_new_direct_buf = direct_per_io_buf || !req->gpu_buf || req->gpu_len < reqsize;
                    if (direct_per_batch_buf) {
                        if (req->gpu_buf && req->direct_slot_io_count &&
                            (req->direct_slot_io_count % direct_batch_io_count == 0)) {
                            need_new_direct_buf = true;
                        }
                    }
                    if (need_new_direct_buf) {
                        fio_release_direct_buf(req);
                        cuda_check(cudaMalloc(&req->gpu_buf, reqsize), "cudaMalloc");
                        req->gpu_len = reqsize;
                        cuda_check(cudaMemset(req->gpu_buf, 0, reqsize), "cudaMemset");
                        if (nvmf_mem_register(req->ch, req->gpu_buf, reqsize, &req->gpu_mem_handle) != 0) {
                            assert(0);
                        }
                        req->gpu_registered = true;
                    }
                    req->iovs[0].iov_base = req->gpu_buf;
                } else {
                    if (!req->iovs[0].iov_base) {
                        req->iovs[0].iov_base = nvmf_mem_alloc(req->ch, reqsize);
                        req->flags = req->iovs[0].iov_base ? NVMF_MEM_REGISTERED : 0;
                        if (!req->iovs[0].iov_base) {
                            req->iovs[0].iov_base = malloc(reqsize);
                            req->flags = 0;
                        }
                        if (!req->iovs[0].iov_base) {
                            assert(0);
                        }
                    } else if (!(req->flags & NVMF_MEM_REGISTERED)) {
                        void *buf = nvmf_mem_alloc(req->ch, reqsize);
                        if (buf) {
                            free(req->iovs[0].iov_base);
                            req->iovs[0].iov_base = buf;
                            req->flags = NVMF_MEM_REGISTERED;
                        }
                    }

                    if (!req->gpu_buf || req->gpu_len < reqsize) {
                        if (req->gpu_buf) {
                            cuda_check(cudaFree(req->gpu_buf), "cudaFree");
                            req->gpu_buf = NULL;
                            req->gpu_len = 0;
                        }
                        cuda_check(cudaMalloc(&req->gpu_buf, reqsize), "cudaMalloc");
                        req->gpu_len = reqsize;
                        cuda_check(cudaMemset(req->gpu_buf, 0, reqsize), "cudaMemset");
                    }
                }

                max_offset = blksize - (off_t)reqsize;
                if (max_offset <= 0) {
                    offset = 0;
                } else if (iotype == SEQREAD || iotype == SEQWRITE) {
                    struct fio_ns_ctx *ns = &fio_ns_ctxs[req->ns_index];
                    if (ns->next_offset > max_offset) {
                        ns->next_offset = 0;
                    }
                    offset = ns->next_offset & ~4095UL;
                    ns->next_offset += (off_t)reqsize;
                } else {
                    offset = (off_t)(random() % (unsigned long)max_offset);
                    offset &= ~4095UL;
                    if (offset > max_offset) {
                        offset = max_offset & ~4095UL;
                    }
                }
                req->offset = offset;
                req->startus = now_ns();
                fio_build_req_op(req);
                if (use_direct && direct_per_batch_buf) {
                    req->direct_slot_io_count++;
                }
            }
        }

        /*
         * poll() waits for either:
         * - any channel eventfd to become readable (I/O completion), then we call
         *   nvmf_channel_process() to drain completions and invoke callbacks.
         * - the controller eventfd to become readable (control events like reset),
         *   then we call nvmf_ctrl_process().
         */
        for (unsigned int i = 0; i < fio_channel_count + 1; i++) {
            pfds[i].revents = 0;
        }

        poll(pfds, fio_channel_count + 1, 100);

        for (unsigned int i = 0; i < fio_channel_count; i++) {
            if (pfds[i].revents & POLLIN) {
                nvmf_channel_process(fio_channels[i]);
            }
        }
        if (pfds[fio_channel_count].revents & POLLIN) {
            nvmf_ctrl_process(ctrl);
        }
    }

    alarm(0);

    while (fio_any_inflight(reqs, total_reqs)) {
        for (idx = 0; idx < (int)total_reqs; idx++) {
            req = reqs + idx;
            if (req->req && req->done) {
                nvmf_req_free(req->req);
                req->req = NULL;
                req->done = false;
                if (use_direct && direct_per_io_buf) {
                    fio_release_direct_buf(req);
                }
            }
        }

        for (unsigned int i = 0; i < fio_channel_count + 1; i++) {
            pfds[i].revents = 0;
        }

        poll(pfds, fio_channel_count + 1, 100);

        for (unsigned int i = 0; i < fio_channel_count; i++) {
            if (pfds[i].revents & POLLIN) {
                nvmf_channel_process(fio_channels[i]);
            }
        }
        if (pfds[fio_channel_count].revents & POLLIN) {
            nvmf_ctrl_process(ctrl);
        }
    }

    for (idx = 0; idx < (int)total_reqs; idx++) {
        req = reqs + idx;
        if (req->req && req->done) {
            nvmf_req_free(req->req);
        }
        if (req->gpu_registered) {
            fio_release_direct_buf(req);
        }
        if (req->iovs[0].iov_base && req->iovs[0].iov_base != req->gpu_buf) {
            if (req->flags & NVMF_MEM_REGISTERED) {
                nvmf_mem_free(req->ch, req->iovs[0].iov_base);
            } else {
                free(req->iovs[0].iov_base);
            }
        }
        if (req->gpu_buf) {
            fio_release_direct_buf(req);
        }
    }

    free(pfds);
    free(reqs);
}

static void alarm_handler(int signal)
{
    uint64_t total_reqdone = 0;
    uint64_t total_iodone = 0;
    uint64_t total_reqtime = 0;
    uint64_t total_memcpy_time = 0;
    uint64_t total_nvmf_time = 0;

    etatime++;

    if (!fio_ns_ctxs || fio_ns_count == 0) {
        alarm(1);
        return;
    }

    for (unsigned int i = 0; i < fio_ns_count; i++) {
        struct fio_ns_ctx *ns = &fio_ns_ctxs[i];
        uint64_t reqdone = stat_xchg(&ns->stats.sec_reqdone, 0);
        uint64_t iodone = stat_xchg(&ns->stats.sec_iodone, 0);
        uint64_t reqtime = stat_xchg(&ns->stats.sec_reqtime, 0);
        uint64_t memcpy_time = stat_xchg(&ns->stats.sec_memcpy_time, 0);
        uint64_t nvmf_time = stat_xchg(&ns->stats.sec_nvmf_time, 0);

        total_reqdone += reqdone;
        total_iodone += iodone;
        total_reqtime += reqtime;
        total_memcpy_time += memcpy_time;
        total_nvmf_time += nvmf_time;

        if (reqdone) {
            double bw_mib_s = (double)iodone / (1024.0 * 1024.0);
            double avg_us = ((double)reqtime / (double)reqdone) / 1000.0;
            double avg_memcpy_us = ((double)memcpy_time / (double)reqdone) / 1000.0;
            double avg_nvmf_us = ((double)nvmf_time / (double)reqdone) / 1000.0;
            printf("[%04d]nsid %u IOPS %llu, BW %.2fMiB/s, AVG %.3fus (nvmf %.3fus, memcpy %.3fus)\n",
                   etatime, ns->nsid, (unsigned long long)reqdone, bw_mib_s, avg_us, avg_nvmf_us,
                   avg_memcpy_us);
        } else {
            printf("[%04d]nsid %u IOPS --, BW --MiB/s, AVG --us (nvmf --us, memcpy --us)\n", etatime,
                   ns->nsid);
        }
    }

    if (total_reqdone) {
        double bw_mib_s = (double)total_iodone / (1024.0 * 1024.0);
        double avg_us = ((double)total_reqtime / (double)total_reqdone) / 1000.0;
        double avg_memcpy_us = ((double)total_memcpy_time / (double)total_reqdone) / 1000.0;
        double avg_nvmf_us = ((double)total_nvmf_time / (double)total_reqdone) / 1000.0;
        printf("[%04d]TOTAL IOPS %llu, BW %.2fMiB/s, AVG %.3fus (nvmf %.3fus, memcpy %.3fus)\n", etatime,
               (unsigned long long)total_reqdone, bw_mib_s, avg_us, avg_nvmf_us, avg_memcpy_us);
    } else {
        printf("[%04d]TOTAL IOPS --, BW --MiB/s, AVG --us (nvmf --us, memcpy --us)\n", etatime);
    }

    alarm(1);
}

void print_usage(void)
{
    printf("Usage:\n");
    printf("\t--bs=\n");
    printf("\t--transport=\n");
    printf("\t--traddr=\n");
    printf("\t--trsvcid=\n");
    printf("\t--nqn=\n");
    printf("\t--nsid=\n");
    printf("\t--iodepth=\n");
    printf("\t--channels=\n");
    printf("\t--kato=\n");
    printf("\t--runtime=\n");
    printf("\t--iotype={randread|randwrite|randrw|randdiscard|randwritezeroes|seqread|seqwrite}\n");
    printf("\t--gpu-pcie=<addr>  GPU PCIe address (e.g. 0000:65:00.0)\n");
    printf("\t--direct  enable CPU-IO + GPU-memory direct zero-copy\n");
    printf("\t--direct-per-io-buf  allocate/register direct GPU buffer per I/O and free/unregister after completion\n");
    printf("\t--direct-per-batch-buf=<N>  allocate/register direct GPU buffer per slot after every N I/Os\n");
}

int main(int argc, char *argv[])
{
    nvmf_ctrl_t ctrl;
    nvmf_options_t options;
    struct sigaction sa;
    int long_index = 0, opt;
    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    unsigned int nsid_input = 0;
    unsigned int kato_ms = 3000;
    int ret;
    static struct option long_options[] = {{"bs", required_argument, 0, 'b'},
                                           {"iodepth", required_argument, 0, 'd'},
                                           {"transport", required_argument, 0, 'T'},
                                           {"traddr", required_argument, 0, 'a'},
                                           {"trsvcid", required_argument, 0, 's'},
                                           {"nqn", required_argument, 0, 'n'},
                                           {"nsid", required_argument, 0, 'i'},
                                           {"channels", required_argument, 0, 'q'},
                                           {"kato", required_argument, 0, 'k'},
                                           {"runtime", required_argument, 0, 't'},
                                           {"iotype", required_argument, 0, 'o'},
                                           {"gpu-pcie", required_argument, 0, 'g'},
                                           {"direct", no_argument, 0, 'D'},
                                           {"direct-per-io-buf", no_argument, 0, 'P'},
                                           {"direct-per-batch-buf", required_argument, 0, 'B'},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "b:d:T:a:s:n:i:q:k:t:o:g:DP:B:h", long_options,
                              &long_index)) != -1) {
        switch (opt) {
        case 'b':
            bs = atoi(optarg);
            break;
        case 'd':
            iodepth = atoi(optarg);
            break;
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
        case 'q':
            channels = atoi(optarg);
            break;
        case 'k':
            kato_ms = atoi(optarg);
            break;
        case 't':
            runtime = atoi(optarg);
            break;
        case 'o':
            if (!strcmp(optarg, "randread")) {
                iotype = RANDREAD;
            } else if (!strcmp(optarg, "randwrite")) {
                iotype = RANDWRITE;
            } else if (!strcmp(optarg, "randrw")) {
                iotype = RANDRW;
            } else if (!strcmp(optarg, "randdiscard")) {
                iotype = RANDDISCARD;
            } else if (!strcmp(optarg, "randwritezeroes")) {
                iotype = RANDWRITEZEROES;
            } else if (!strcmp(optarg, "seqread")) {
                iotype = SEQREAD;
            } else if (!strcmp(optarg, "seqwrite")) {
                iotype = SEQWRITE;
            } else {
                printf("Unknown iotype '%s'\n", optarg);
                print_usage();
                return 0;
            }
            break;
        case 'g':
            gpu_pcie = optarg;
            break;
        case 'D':
            use_direct = true;
            break;
        case 'P':
            direct_per_io_buf = true;
            break;
        case 'B':
            direct_per_batch_buf = true;
            direct_batch_io_count = (unsigned int)atoi(optarg);
            break;
        case 'h':
        default:
            print_usage();
            return 0;
        }
    }

    if (!iotype) {
        printf("Missing iotype option\n");
        return 0;
    }

    if (!traddr || !trsvcid || !nqn) {
        printf("Missing traddr/trsvcid/nqn\n");
        return 0;
    }

    if (!channels || !iodepth || !bs || !runtime) {
        printf("channels/iodepth/bs/runtime must be > 0\n");
        return 0;
    }
    if (direct_per_io_buf && direct_per_batch_buf) {
        printf("--direct-per-io-buf and --direct-per-batch-buf are mutually exclusive\n");
        return 0;
    }
    if (direct_per_io_buf && !use_direct) {
        printf("--direct-per-io-buf requires --direct\n");
        return 0;
    }
    if (direct_per_batch_buf && !use_direct) {
        printf("--direct-per-batch-buf requires --direct\n");
        return 0;
    }
    if (direct_per_batch_buf && !direct_batch_io_count) {
        printf("--direct-per-batch-buf requires N > 0\n");
        return 0;
    }
    printf("data path: %s\n", use_direct ? "CPU-IO + GPU-direct (zero-copy)" : "CPU-IO + host-bounce");

    signal(SIGPIPE, SIG_IGN);

    select_gpu_by_pcie_or_default(gpu_pcie);

    options = nvmf_options_init();
    if (!options) {
        return -1;
    }

    ret = nvmf_options_set_transport(options, transport);
    ret |= nvmf_options_set_traddr(options, traddr);
    ret |= nvmf_options_set_trsvcid(options, trsvcid);
    ret |= nvmf_options_set_trnqn(options, nqn);
    if (nsid_input) {
        ret |= nvmf_options_set_nsid(options, nsid_input);
    }
    if (ret) {
        nvmf_options_free(options);
        return -1;
    }

    nvmf_options_set_kato(options, kato_ms);
    nvmf_options_set_max_channels(options, channels);
    ctrl = nvmf_ctrl_create(options);
    if (!ctrl) {
        printf("create src ctrl failed\n");
        nvmf_options_free(options);
        return -1;
    }

    {
        show_result("NVMf ctrl conf:\n");
        show_result("\tcount %d\n", nvmf_ns_count(ctrl));
    }

    sa.sa_handler = alarm_handler;
    sa.sa_flags = 0;
    if (sigaction(SIGALRM, &sa, NULL)) {
        return -1;
    }

    if (nsid_input) {
        fio_ns_count = 1;
        fio_ns_ctxs = (struct fio_ns_ctx *)calloc(1, sizeof(*fio_ns_ctxs));
        fio_ns_ctxs[0].nsid = nsid_input;
        fio_ns_ctxs[0].blksize =
            (off_t)((1ULL << nvmf_ns_lbads(ctrl, nsid_input)) * (unsigned long long)nvmf_ns_nsze(ctrl, nsid_input));
        if (fio_ns_ctxs[0].blksize <= 0) {
            printf("invalid namespace size for nsid %u\n", nsid_input);
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            free(fio_ns_ctxs);
            fio_ns_ctxs = NULL;
            fio_ns_count = 0;
            return -1;
        }
        show_result("\tnsid %u\n", fio_ns_ctxs[0].nsid);
        show_result("\tsize %ld\n", fio_ns_ctxs[0].blksize);
    } else {
        unsigned int discovered = nvmf_ns_count(ctrl);
        unsigned int write_idx = 0;
        fio_ns_ctxs = (struct fio_ns_ctx *)calloc(discovered, sizeof(*fio_ns_ctxs));
        for (unsigned int i = 0; i < discovered; i++) {
            unsigned int nsid = nvmf_ns_nsid(ctrl, i);
            unsigned char lbads = nvmf_ns_lbads(ctrl, nsid);
            unsigned long nsze = nvmf_ns_nsze(ctrl, nsid);
            off_t blksize = (off_t)((1ULL << lbads) * (unsigned long long)nsze);
            if (!nsid || blksize <= 0) {
                continue;
            }
            fio_ns_ctxs[write_idx].nsid = nsid;
            fio_ns_ctxs[write_idx].blksize = blksize;
            show_result("\tns[%u] nsid %u size %ld\n", write_idx, nsid, fio_ns_ctxs[write_idx].blksize);
            write_idx++;
        }
        fio_ns_count = write_idx;
    }

    if (!fio_ns_count || !fio_ns_ctxs) {
        printf("no namespace discovered\n");
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        return -1;
    }

    fio_channel_count = channels;
    fio_channels = (nvmf_channel_t *)calloc(fio_channel_count, sizeof(*fio_channels));
    if (!fio_channels) {
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        free(fio_ns_ctxs);
        fio_ns_ctxs = NULL;
        fio_ns_count = 0;
        return -1;
    }
    for (unsigned int i = 0; i < fio_channel_count; i++) {
        fio_channels[i] = nvmf_channel_create_cpu(ctrl);
        if (!fio_channels[i]) {
            fio_channel_count = i;
            break;
        }
    }
    if (!fio_channel_count) {
        free(fio_channels);
        fio_channels = NULL;
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        free(fio_ns_ctxs);
        fio_ns_ctxs = NULL;
        fio_ns_count = 0;
        return -1;
    }

    fio_loop(ctrl);

    {
        uint64_t total_reqdone = 0;
        uint64_t total_iodone = 0;
        uint64_t total_reqtime = 0;
        uint64_t runtime_sec = runtime ? runtime : 1;

        for (unsigned int i = 0; i < fio_ns_count; i++) {
            struct fio_ns_ctx *ns = &fio_ns_ctxs[i];
            uint64_t reqdone = __atomic_load_n(&ns->stats.total_reqdone, __ATOMIC_SEQ_CST);
            uint64_t iodone = __atomic_load_n(&ns->stats.total_iodone, __ATOMIC_SEQ_CST);
            uint64_t reqtime = __atomic_load_n(&ns->stats.total_reqtime, __ATOMIC_SEQ_CST);
            total_reqdone += reqdone;
            total_iodone += iodone;
            total_reqtime += reqtime;

            if (reqdone) {
                double bw_mib_s = ((double)iodone / (double)runtime_sec) / (1024.0 * 1024.0);
                double avg_us = ((double)reqtime / (double)reqdone) / 1000.0;
                printf("SUMMARY nsid %u IOPS %llu, BW %.2fMiB/s, AVG %.3fus\n", ns->nsid,
                       (unsigned long long)(reqdone / runtime_sec),
                       bw_mib_s,
                       avg_us);
            } else {
                printf("SUMMARY nsid %u IOPS --, BW --MiB/s, AVG --us\n", ns->nsid);
            }
        }

        if (total_reqdone) {
            double bw_mib_s = ((double)total_iodone / (double)runtime_sec) / (1024.0 * 1024.0);
            double avg_us = ((double)total_reqtime / (double)total_reqdone) / 1000.0;
            printf("SUMMARY TOTAL IOPS %llu, BW %.2fMiB/s, AVG %.3fus\n",
                   (unsigned long long)(total_reqdone / runtime_sec),
                   bw_mib_s,
                   avg_us);
        } else {
            printf("SUMMARY TOTAL IOPS --, BW --MiB/s, AVG --us\n");
        }
    }

    for (unsigned int i = 0; i < fio_channel_count; i++) {
        if (fio_channels[i]) {
            nvmf_channel_destroy(fio_channels[i]);
        }
    }
    free(fio_channels);
    fio_channels = NULL;
    fio_channel_count = 0;

    nvmf_ctrl_release(ctrl);
    free(fio_ns_ctxs);
    fio_ns_ctxs = NULL;
    fio_ns_count = 0;

    nvmf_options_free(options);
    return 0;
}
