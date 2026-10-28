#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime.h>

#include "libnvmf/nvmf.h"

#define CUDA_CHECK(call)                                                                               \
    do {                                                                                               \
        cudaError_t err__ = (call);                                                                    \
        if (err__ != cudaSuccess) {                                                                    \
            fprintf(stderr, "CUDA error at %s:%d code=%d(%s)\n", __FILE__, __LINE__, (int)err__,     \
                    cudaGetErrorString(err__));                                                        \
            exit(1);                                                                                   \
        }                                                                                              \
    } while (0)

#define MATMUL_ELEMENTS_PER_PAGE 512U
#define MATMUL_ELEM_BYTES 8U
#define MATMUL_PAGE_BYTES (MATMUL_ELEMENTS_PER_PAGE * MATMUL_ELEM_BYTES)

#ifndef NVMF_DEF_MAX_CHANNELS
#define NVMF_DEF_MAX_CHANNELS 128U
#endif

#ifndef MATMUL_IO_DEPTH_MAX
#define MATMUL_IO_DEPTH_MAX 64U
#endif

struct vec_async_cb {
    volatile int done;
    unsigned short status;
    int handled;
};

struct vec_cpu_slot {
    struct vec_async_cb cb;
    struct iovec iov;
    nvmf_req_t req;
    uint8_t *host_buf;
    uint8_t *gpu_buf;
    size_t len;
    int host_registered;
    nvmf_mem_handle_t mem_handle;
    int is_write;
};

static inline uint64_t now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0;
    return (uint64_t)ts.tv_sec * 1000ULL * 1000ULL * 1000ULL + (uint64_t)ts.tv_nsec;
}

static void select_gpu_by_pcie_or_default(const char *pcie)
{
    int dev = 0;
    if (pcie && pcie[0])
        CUDA_CHECK(cudaDeviceGetByPCIBusId(&dev, pcie));
    CUDA_CHECK(cudaSetDevice(dev));
}

static void vec_io_async_cb(unsigned short status, void *opaque)
{
    struct vec_cpu_slot *s = (struct vec_cpu_slot *)opaque;
    if (!s)
        return;
    s->cb.status = status;
    s->cb.done = 1;
}

static int wait_and_handle_batch(nvmf_channel_t ch, struct vec_cpu_slot *slots, unsigned int batch,
                                 int use_direct, int *io_err, uint64_t *memcpy_ns_accum)
{
    unsigned int completed = 0;
    struct pollfd pfd;
    pfd.fd = nvmf_channel_fd(ch);
    pfd.events = POLLIN;
    pfd.revents = 0;

    while (completed < batch) {
        int pret = poll(&pfd, 1, 10);
        if (pret < 0) {
            if (errno == EINTR)
                continue;
            return -errno;
        }
        nvmf_channel_process(ch);
        for (unsigned int i = 0; i < batch; i++) {
            if (!slots[i].cb.done || slots[i].cb.handled)
                continue;
            slots[i].cb.handled = 1;
            completed++;
            if (slots[i].cb.status != 0 && *io_err == 0)
                *io_err = -EIO;
            if (!slots[i].is_write && slots[i].gpu_buf && slots[i].iov.iov_base && slots[i].len) {
                uint64_t t_mc = now_ns();
                CUDA_CHECK(cudaMemcpy(slots[i].gpu_buf, slots[i].iov.iov_base, slots[i].len,
                                      use_direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice));
                if (memcpy_ns_accum)
                    *memcpy_ns_accum += now_ns() - t_mc;
            }
            if (slots[i].req) {
                nvmf_req_free(slots[i].req);
                slots[i].req = NULL;
            }
        }
    }

    return 0;
}

static int matmul_read_ns_cpu(nvmf_channel_t ch, struct vec_cpu_slot *slots, unsigned int nsid,
                                 unsigned int ns_idx, unsigned int N, unsigned int p,
                                 unsigned int iodepth, int use_direct, int *io_err,
                                 uint64_t *memcpy_read_ns_accum, uint8_t *d_vec1, uint8_t *d_vec2)
{
    unsigned long M = (unsigned long)ns_idx;
    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > MATMUL_IO_DEPTH_MAX)
        depth = MATMUL_IO_DEPTH_MAX;

    while (M < 2UL * (unsigned long)p) {
        unsigned long limit = 2UL * (unsigned long)p;
        unsigned long span = (limit > M) ? (limit - M) : 0UL;
        unsigned long remain = (span + (unsigned long)N - 1UL) / (unsigned long)N;
        unsigned int batch = (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
        if (batch == 0U)
            return -EINVAL;

        for (unsigned int i = 0; i < batch; i++) {
            unsigned long Mi = M + (unsigned long)i * (unsigned long)N;
            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = page_in_ns * (unsigned long)MATMUL_PAGE_BYTES;
            uint8_t *gpu_ptr;
            int flags;

            if (Mi < (unsigned long)p)
                gpu_ptr = d_vec1 + Mi * (unsigned long)MATMUL_PAGE_BYTES;
            else
                gpu_ptr = d_vec2 + (Mi - (unsigned long)p) * (unsigned long)MATMUL_PAGE_BYTES;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;
            slots[i].req = NULL;
            slots[i].gpu_buf = gpu_ptr;
            slots[i].len = (size_t)MATMUL_PAGE_BYTES;
            slots[i].is_write = 0;
            slots[i].iov.iov_len = MATMUL_PAGE_BYTES;
            if (use_direct) {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = NVMF_MEM_REGISTERED;
            } else {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = slots[i].host_registered ? NVMF_MEM_REGISTERED : 0;
            }

            slots[i].req = nvmf_cpu_read_async(ch, nsid, &slots[i].iov, 1, offset, flags,
                                               vec_io_async_cb, (void *)&slots[i]);
            if (!slots[i].req)
                return -ENOMEM;
        }

        {
            int ret = wait_and_handle_batch(ch, slots, batch, use_direct, io_err, memcpy_read_ns_accum);
            if (ret != 0)
                return ret;
        }
        if (*io_err != 0)
            return *io_err;
        M += (unsigned long)batch * (unsigned long)N;
    }

    return 0;
}

static int matmul_write_ns_cpu(nvmf_channel_t ch, struct vec_cpu_slot *slots, unsigned int nsid,
                                  unsigned int ns_idx, unsigned int N, unsigned int p,
                                  unsigned int iodepth, int use_direct, int *io_err,
                                  uint64_t *memcpy_write_ns_accum, uint8_t *d_vec1)
{
    unsigned long M = (unsigned long)ns_idx;
    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > MATMUL_IO_DEPTH_MAX)
        depth = MATMUL_IO_DEPTH_MAX;

    while (M < (unsigned long)p) {
        unsigned long limit = (unsigned long)p;
        unsigned long span = (limit > M) ? (limit - M) : 0UL;
        unsigned long remain = (span + (unsigned long)N - 1UL) / (unsigned long)N;
        unsigned int batch = (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
        if (batch == 0U)
            return -EINVAL;

        for (unsigned int i = 0; i < batch; i++) {
            unsigned long Mi = M + (unsigned long)i * (unsigned long)N;
            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = page_in_ns * (unsigned long)MATMUL_PAGE_BYTES;
            uint8_t *gpu_ptr = d_vec1 + Mi * (unsigned long)MATMUL_PAGE_BYTES;
            int flags;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;
            slots[i].req = NULL;
            slots[i].gpu_buf = gpu_ptr;
            slots[i].len = (size_t)MATMUL_PAGE_BYTES;
            slots[i].is_write = 1;
            slots[i].iov.iov_len = MATMUL_PAGE_BYTES;

            if (use_direct) {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = NVMF_MEM_REGISTERED;
                {
                    uint64_t t_mc = now_ns();
                    CUDA_CHECK(cudaMemcpy(slots[i].iov.iov_base, gpu_ptr, slots[i].len,
                                          cudaMemcpyDeviceToDevice));
                    if (memcpy_write_ns_accum)
                        *memcpy_write_ns_accum += now_ns() - t_mc;
                }
            } else {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = slots[i].host_registered ? NVMF_MEM_REGISTERED : 0;
                {
                    uint64_t t_mc = now_ns();
                    CUDA_CHECK(cudaMemcpy(slots[i].iov.iov_base, gpu_ptr, slots[i].len,
                                          cudaMemcpyDeviceToHost));
                    if (memcpy_write_ns_accum)
                        *memcpy_write_ns_accum += now_ns() - t_mc;
                }
            }

            slots[i].req = nvmf_cpu_write_async(ch, nsid, &slots[i].iov, 1, offset, flags,
                                                vec_io_async_cb, (void *)&slots[i]);
            if (!slots[i].req)
                return -ENOMEM;
        }

        {
            int ret = wait_and_handle_batch(ch, slots, batch, use_direct, io_err, NULL);
            if (ret != 0)
                return ret;
        }
        if (*io_err != 0)
            return *io_err;
        M += (unsigned long)batch * (unsigned long)N;
    }

    return 0;
}

__global__ void matmul_square_kernel(double *c, const double *a, const double *b, size_t n)
{
    size_t total = n * n;
    size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; idx < total;
         idx += stride) {
        size_t i = idx / n;
        size_t j = idx % n;
        double sum = 0.0;
        for (size_t k = 0; k < n; ++k)
            sum += a[i * n + k] * b[k * n + j];
        c[idx] = sum;
    }
}

static int matmul_n_from_pages(unsigned int p, size_t *n_out)
{
    uint64_t total = (uint64_t)p * (uint64_t)MATMUL_ELEMENTS_PER_PAGE;
    uint64_t n = (uint64_t)sqrt((double)total);
    if (n * n != total) {
        fprintf(stderr,
                "matmul_cpu: pages * %u must be n^2 for row-major n×n matrices; got %" PRIu64 " elements\n",
                MATMUL_ELEMENTS_PER_PAGE, total);
        return -EINVAL;
    }
    *n_out = (size_t)n;
    return 0;
}

static void print_usage(void)
{
    printf("Usage: matmul_cpu [options]\n");
    printf("\t--transport=<trtype>    Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>           Transport address\n");
    printf("\t--trsvcid=<port>        Transport service ID (port)\n");
    printf("\t--nqn=<nqn>             Target NQN\n");
    printf("\t--pages=<n>             Pages per matrix (512 doubles/page; total = n^2 elements)\n");
    printf("\t--channels=<n>          CPU I/O channels (default: namespace count; must equal N)\n");
    printf("\t--iodepth=<n>           Async batch depth per channel (default: 32, max %u)\n",
           (unsigned)MATMUL_IO_DEPTH_MAX);
    printf("\t--matmul-blocks=<n>     Matmul kernel grid blocks (default: 0 = auto, ceil(n^2/256))\n");
    printf("\t--gpu-pcie=<addr>       GPU PCIe address (e.g. 0000:01:00.0); optional\n");
    printf("\t--ib-dev=<name>         IB device name (e.g. mlx5_0)\n");
    printf("\t--direct                CPU-IO + GPU-direct zero-copy (no host bounce)\n");
}

static int validate_ns_capacity(nvmf_ctrl_t ctrl, unsigned int N, unsigned int p, unsigned int *nsids)
{
    for (unsigned int k = 0; k < N; k++) {
        unsigned long max_page_in_ns = 0;
        int used = 0;
        for (unsigned long M = 0; M < 2UL * (unsigned long)p; M++) {
            if (M % (unsigned long)N != (unsigned long)k)
                continue;
            used = 1;
            {
                unsigned long pin = M / (unsigned long)N;
                if (pin > max_page_in_ns)
                    max_page_in_ns = pin;
            }
        }
        if (!used)
            continue;
        {
            unsigned int nsid = nsids[k];
            unsigned long ns_bytes =
                (unsigned long)nvmf_ns_nsze(ctrl, nsid) * (1UL << (unsigned)nvmf_ns_lbads(ctrl, nsid));
            unsigned long need = (max_page_in_ns + 1UL) * (unsigned long)MATMUL_PAGE_BYTES;
            if (need > ns_bytes) {
                fprintf(stderr,
                        "namespace index %u (nsid %u): need at least %" PRIu64 " bytes for layout, have %lu\n",
                        k, nsid, (uint64_t)need, ns_bytes);
                return -EINVAL;
            }
        }
    }
    return 0;
}

int main(int argc, char *argv[])
{
    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    char *gpu_pcie = NULL;
    char *ib_dev = NULL;
    unsigned int p = 0;
    unsigned int channels_cfg = 0;
    unsigned int iodepth = 32;
    unsigned int matmul_blocks_cfg = 0U;
    int use_direct = 0;
    int opt, long_index = 0;
    int ret_code = 1;

    nvmf_options_t options = NULL;
    nvmf_ctrl_t ctrl = NULL;
    nvmf_channel_t *ch = NULL;
    unsigned int *nsids = NULL;
    struct vec_cpu_slot **slots = NULL;
    uint8_t *d_vec1 = NULL;
    uint8_t *d_vec2 = NULL;

    unsigned int N = 0;
    size_t vec_bytes = 0;
    int read_err = 0;
    int write_err = 0;
    float ms_read = 0.f;
    float ms_compute = 0.f;
    float ms_write = 0.f;
    uint64_t memcpy_read_ns = 0;
    uint64_t memcpy_write_ns = 0;

    enum { OPT_DIRECT = 1000 };
    static struct option long_options[] = {{"transport", required_argument, 0, 'T'},
                                           {"traddr", required_argument, 0, 'a'},
                                           {"trsvcid", required_argument, 0, 's'},
                                           {"nqn", required_argument, 0, 'n'},
                                           {"pages", required_argument, 0, 'P'},
                                           {"channels", required_argument, 0, 'c'},
                                           {"iodepth", required_argument, 0, 'd'},
                                           {"matmul-blocks", required_argument, 0, 'B'},
                                           {"gpu-pcie", required_argument, 0, 'g'},
                                           {"ib-dev", required_argument, 0, 'i'},
                                           {"direct", no_argument, 0, OPT_DIRECT},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:P:c:d:B:g:i:", long_options, &long_index)) != -1) {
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
        case 'P':
            p = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'c':
            channels_cfg = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'd':
            iodepth = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'B':
            matmul_blocks_cfg = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'g':
            gpu_pcie = optarg;
            break;
        case 'i':
            ib_dev = optarg;
            break;
        case OPT_DIRECT:
            use_direct = 1;
            break;
        default:
            print_usage();
            return 1;
        }
    }

    if (!traddr || !trsvcid || !nqn || p == 0) {
        print_usage();
        return 1;
    }
    if (iodepth == 0 || iodepth > MATMUL_IO_DEPTH_MAX) {
        fprintf(stderr, "iodepth must be 1..%u\n", (unsigned)MATMUL_IO_DEPTH_MAX);
        return 1;
    }
    {
        size_t n_chk = 0;
        if (matmul_n_from_pages(p, &n_chk) != 0)
            return 1;
    }

    printf("data path: %s\n", use_direct ? "CPU-IO + GPU-direct (zero-copy)"
                                        : "CPU-IO + host-bounce + cudaMemcpy");

    select_gpu_by_pcie_or_default(gpu_pcie);

    options = nvmf_options_init();
    if (!options) {
        fprintf(stderr, "nvmf_options_init failed\n");
        goto cleanup;
    }

    nvmf_options_set_transport(options, transport);
    nvmf_options_set_traddr(options, traddr);
    nvmf_options_set_trsvcid(options, trsvcid);
    nvmf_options_set_trnqn(options, nqn);
    if (channels_cfg != 0)
        nvmf_options_set_max_channels(options, channels_cfg);
    if (ib_dev && ib_dev[0])
        nvmf_options_set_ib_dev_name(options, ib_dev);

    ctrl = nvmf_ctrl_create(options);
    if (!ctrl) {
        fprintf(stderr, "nvmf_ctrl_create failed\n");
        goto cleanup;
    }

    N = nvmf_ns_count(ctrl);
    if (N == 0) {
        fprintf(stderr, "no namespaces on controller\n");
        goto cleanup;
    }

    if (N > NVMF_DEF_MAX_CHANNELS && channels_cfg == 0) {
        nvmf_ctrl_release(ctrl);
        ctrl = NULL;
        nvmf_options_set_max_channels(options, N);
        ctrl = nvmf_ctrl_create(options);
        if (!ctrl) {
            fprintf(stderr, "nvmf_ctrl_create failed (max_channels=%u)\n", N);
            goto cleanup;
        }
        N = nvmf_ns_count(ctrl);
        if (N == 0) {
            fprintf(stderr, "no namespaces on controller\n");
            goto cleanup;
        }
    }

    {
        unsigned int channels = channels_cfg ? channels_cfg : N;
        if (channels != N) {
            fprintf(stderr, "matmul_cpu: --channels must equal namespace count (%u); got %u\n", N,
                    channels);
            goto cleanup;
        }
    }

    nsids = (unsigned int *)calloc(N, sizeof(unsigned int));
    ch = (nvmf_channel_t *)calloc(N, sizeof(nvmf_channel_t));
    slots = (struct vec_cpu_slot **)calloc(N, sizeof(struct vec_cpu_slot *));
    if (!nsids || !ch || !slots)
        goto cleanup;

    for (unsigned int i = 0; i < N; i++)
        nsids[i] = nvmf_ns_nsid(ctrl, i);

    if (validate_ns_capacity(ctrl, N, p, nsids) != 0)
        goto cleanup;

    vec_bytes = (size_t)p * (size_t)MATMUL_PAGE_BYTES;
    CUDA_CHECK(cudaMalloc((void **)&d_vec1, vec_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_vec2, vec_bytes));

    for (unsigned int k = 0; k < N; k++) {
        ch[k] = nvmf_channel_create_cpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_cpu failed for channel %u\n", k);
            goto cleanup;
        }
    }

    for (unsigned int k = 0; k < N; k++) {
        slots[k] = (struct vec_cpu_slot *)calloc(iodepth, sizeof(struct vec_cpu_slot));
        if (!slots[k])
            goto cleanup;
        for (unsigned int i = 0; i < iodepth; i++) {
            if (use_direct) {
                CUDA_CHECK(cudaMalloc((void **)&slots[k][i].host_buf, MATMUL_PAGE_BYTES));
                slots[k][i].host_registered = 1;
                if (nvmf_mem_register(ch[k], slots[k][i].host_buf, MATMUL_PAGE_BYTES,
                                      &slots[k][i].mem_handle) != 0) {
                    fprintf(stderr, "nvmf_mem_register(slot gpu buf) failed for channel %u slot %u\n", k,
                            i);
                    goto cleanup;
                }
            } else {
                void *buf = nvmf_mem_alloc(ch[k], MATMUL_PAGE_BYTES);
                if (buf) {
                    slots[k][i].host_registered = 1;
                } else {
                    buf = malloc(MATMUL_PAGE_BYTES);
                    slots[k][i].host_registered = 0;
                }
                if (!buf)
                    goto cleanup;
                slots[k][i].host_buf = (uint8_t *)buf;
            }
        }
    }

    {
        uint64_t t0 = now_ns();
        for (unsigned int k = 0; k < N; k++) {
            int io_err = 0;
            int rc = matmul_read_ns_cpu(ch[k], slots[k], nsids[k], k, N, p, iodepth, use_direct,
                                           &io_err, &memcpy_read_ns, d_vec1, d_vec2);
            if (rc != 0 || io_err != 0) {
                read_err = (rc != 0) ? rc : io_err;
                fprintf(stderr, "phase 1 read failed (channel/ns %u): %d\n", k, read_err);
                break;
            }
        }
        ms_read = (float)((double)(now_ns() - t0) / 1000000.0);
    }

    if (read_err == 0) {
        uint64_t t0 = now_ns();
        double *d_a = (double *)d_vec1;
        double *d_b = (double *)d_vec2;
        size_t n_side = 0;
        (void)matmul_n_from_pages(p, &n_side);
        {
            size_t n_elem = n_side * n_side;
            double *d_c = NULL;
            CUDA_CHECK(cudaMalloc((void **)&d_c, vec_bytes));
            const unsigned int threads = 256U;
            unsigned int auto_full = (unsigned int)((n_elem + (size_t)threads - 1U) / (size_t)threads);
            unsigned int blocks;
            if (auto_full == 0U)
                auto_full = 1U;
            if (matmul_blocks_cfg == 0U)
                blocks = auto_full;
            else
                blocks = (matmul_blocks_cfg < auto_full) ? matmul_blocks_cfg : auto_full;
            if (blocks == 0U)
                blocks = 1U;
            matmul_square_kernel<<<blocks, threads>>>(d_c, d_a, d_b, n_side);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(d_vec1, d_c, vec_bytes, cudaMemcpyDeviceToDevice));
            cudaFree(d_c);
            ms_compute = (float)((double)(now_ns() - t0) / 1000000.0);
        }

        if (read_err == 0) {
            t0 = now_ns();
            for (unsigned int k = 0; k < N; k++) {
                int io_err = 0;
                int rc = matmul_write_ns_cpu(ch[k], slots[k], nsids[k], k, N, p, iodepth, use_direct,
                                             &io_err, &memcpy_write_ns, d_vec1);
                if (rc != 0 || io_err != 0) {
                    write_err = (rc != 0) ? rc : io_err;
                    fprintf(stderr, "phase 3 write failed (channel/ns %u): %d\n", k, write_err);
                    break;
                }
            }
            ms_write = (float)((double)(now_ns() - t0) / 1000000.0);

            if (write_err == 0) {
                printf("matmul_cpu: completed (pages/matrix=%u, N=%u channels, iodepth=%u, direct=%s)\n",
                       p, N, iodepth, use_direct ? "on" : "off");
            }
        }
    }

    {
        float ms_read_memcpy = (float)((double)memcpy_read_ns / 1000000.0);
        float ms_read_io = ms_read - ms_read_memcpy;
        if (ms_read_io < 0.f)
            ms_read_io = 0.f;
        printf("matmul_cpu timing (ms): read %.3f (io %.3f, memcpy %.3f)", ms_read, ms_read_io,
               ms_read_memcpy);
        if (read_err == 0) {
            float ms_write_memcpy = (float)((double)memcpy_write_ns / 1000000.0);
            float ms_write_io = ms_write - ms_write_memcpy;
            if (ms_write_io < 0.f)
                ms_write_io = 0.f;
            printf(", compute %.3f, write %.3f (io %.3f, memcpy %.3f), total %.3f", ms_compute, ms_write,
                   ms_write_io, ms_write_memcpy, ms_read + ms_compute + ms_write);
        }
        printf("\n");
    }

    ret_code = (read_err != 0 || write_err != 0) ? 1 : 0;

cleanup:
    if (slots) {
        for (unsigned int k = 0; k < N; k++) {
            if (!slots[k])
                continue;
            for (unsigned int i = 0; i < iodepth; i++) {
                if (slots[k][i].req) {
                    nvmf_req_free(slots[k][i].req);
                    slots[k][i].req = NULL;
                }
                if (!slots[k][i].host_buf)
                    continue;
                if (slots[k][i].host_registered) {
                    if (use_direct) {
                        if (ch && ch[k] && slots[k][i].mem_handle)
                            nvmf_mem_unregister(ch[k], slots[k][i].mem_handle);
                        cudaFree(slots[k][i].host_buf);
                    } else if (ch && ch[k]) {
                        nvmf_mem_free(ch[k], slots[k][i].host_buf);
                    }
                } else {
                    free(slots[k][i].host_buf);
                }
                slots[k][i].host_buf = NULL;
            }
            free(slots[k]);
            slots[k] = NULL;
        }
    }

    if (d_vec1)
        cudaFree(d_vec1);
    if (d_vec2)
        cudaFree(d_vec2);

    if (ch) {
        for (unsigned int k = 0; k < N; k++) {
            if (ch[k])
                nvmf_channel_destroy(ch[k]);
        }
    }

    free(slots);
    free(ch);
    free(nsids);

    if (ctrl)
        nvmf_ctrl_release(ctrl);
    if (options)
        nvmf_options_free(options);

    return ret_code;
}
