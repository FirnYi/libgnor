#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <limits.h>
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

#define IMAGE_PAGE_BYTES 4096U

#define IMAGE_IN_W 512U
#define IMAGE_IN_H 512U
#define IMAGE_IN_C 3U
#define IMAGE_IN_PAYLOAD_BYTES ((size_t)IMAGE_IN_W * (size_t)IMAGE_IN_H * (size_t)IMAGE_IN_C)
#define IMAGE_IN_PAGES_PER_IMAGE ((unsigned int)(IMAGE_IN_PAYLOAD_BYTES / (size_t)IMAGE_PAGE_BYTES))

#ifndef NVMF_DEF_MAX_CHANNELS
#define NVMF_DEF_MAX_CHANNELS 128U
#endif

#ifndef IMAGE_IO_DEPTH_MAX
#define IMAGE_IO_DEPTH_MAX 64U
#endif

struct img_async_cb {
    volatile int done;
    unsigned short status;
    int handled;
};

struct img_cpu_slot {
    struct img_async_cb cb;
    struct iovec iov;
    nvmf_req_t req;
    uint8_t *host_buf;
    uint8_t *gpu_buf;
    size_t len;
    int host_registered;
    nvmf_mem_handle_t mem_handle;
    int is_write;
};

static inline size_t image_align_up_bytes(size_t x, size_t align)
{
    return (x + align - 1) / align * align;
}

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

static void img_io_async_cb(unsigned short status, void *opaque)
{
    struct img_cpu_slot *s = (struct img_cpu_slot *)opaque;
    if (!s)
        return;
    s->cb.status = status;
    s->cb.done = 1;
}

static int wait_and_handle_batch(nvmf_channel_t ch, struct img_cpu_slot *slots, unsigned int batch,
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

static int image_read_ns_cpu(nvmf_channel_t ch, struct img_cpu_slot *slots, unsigned int nsid,
                             unsigned int ns_idx, unsigned int N, unsigned long P_read,
                             unsigned int iodepth, int use_direct, int *io_err,
                             uint64_t *memcpy_read_ns_accum, uint8_t *d_in)
{
    unsigned long M = (unsigned long)ns_idx;
    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > IMAGE_IO_DEPTH_MAX)
        depth = IMAGE_IO_DEPTH_MAX;

    while (M < P_read) {
        unsigned long limit = P_read;
        unsigned long span = (limit > M) ? (limit - M) : 0UL;
        unsigned long remain = (span + (unsigned long)N - 1UL) / (unsigned long)N;
        unsigned int batch = (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
        if (batch == 0U)
            return -EINVAL;

        for (unsigned int i = 0; i < batch; i++) {
            unsigned long Mi = M + (unsigned long)i * (unsigned long)N;
            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = page_in_ns * (unsigned long)IMAGE_PAGE_BYTES;
            uint8_t *gpu_ptr = d_in + Mi * (unsigned long)IMAGE_PAGE_BYTES;
            int flags;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;
            slots[i].req = NULL;
            slots[i].gpu_buf = gpu_ptr;
            slots[i].len = (size_t)IMAGE_PAGE_BYTES;
            slots[i].is_write = 0;
            slots[i].iov.iov_len = IMAGE_PAGE_BYTES;
            if (use_direct) {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = NVMF_MEM_REGISTERED;
            } else {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = slots[i].host_registered ? NVMF_MEM_REGISTERED : 0;
            }

            slots[i].req = nvmf_cpu_read_async(ch, nsid, &slots[i].iov, 1, offset, flags, img_io_async_cb,
                                               (void *)&slots[i]);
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

static int image_write_ns_cpu(nvmf_channel_t ch, struct img_cpu_slot *slots, unsigned int nsid,
                              unsigned int ns_idx, unsigned int N, unsigned long P_read,
                              unsigned long P_write, unsigned int iodepth, int use_direct, int *io_err,
                              uint64_t *memcpy_write_ns_accum, uint8_t *d_out)
{
    unsigned long M = P_read;
    while (M % (unsigned long)N != (unsigned long)ns_idx)
        M++;

    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > IMAGE_IO_DEPTH_MAX)
        depth = IMAGE_IO_DEPTH_MAX;

    unsigned long limit = P_read + P_write;

    while (M < limit) {
        unsigned long span = (limit > M) ? (limit - M) : 0UL;
        unsigned long remain = (span + (unsigned long)N - 1UL) / (unsigned long)N;
        unsigned int batch = (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
        if (batch == 0U)
            return -EINVAL;

        for (unsigned int i = 0; i < batch; i++) {
            unsigned long Mi = M + (unsigned long)i * (unsigned long)N;
            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = page_in_ns * (unsigned long)IMAGE_PAGE_BYTES;
            uint8_t *gpu_ptr = d_out + (Mi - P_read) * (unsigned long)IMAGE_PAGE_BYTES;
            int flags;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;
            slots[i].req = NULL;
            slots[i].gpu_buf = gpu_ptr;
            slots[i].len = (size_t)IMAGE_PAGE_BYTES;
            slots[i].is_write = 1;
            slots[i].iov.iov_len = IMAGE_PAGE_BYTES;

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

            slots[i].req = nvmf_cpu_write_async(ch, nsid, &slots[i].iov, 1, offset, flags, img_io_async_cb,
                                                (void *)&slots[i]);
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

__global__ void resize_bilinear_rgb_kernel(const uint8_t *src_base, uint8_t *dst_base,
                                             unsigned int num_images, unsigned int in_w, unsigned int in_h,
                                             unsigned int out_w, unsigned int out_h, size_t stride_in_bytes,
                                             size_t stride_out_bytes)
{
    size_t out_pixels = (size_t)out_w * (size_t)out_h;
    size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = out_pixels * (size_t)num_images;

    for (; tid < total; tid += stride) {
        unsigned int img = (unsigned int)(tid / out_pixels);
        size_t rem = tid - (size_t)img * out_pixels;
        unsigned int oy = (unsigned int)(rem / (size_t)out_w);
        unsigned int ox = (unsigned int)(rem % (size_t)out_w);

        const uint8_t *src = src_base + (size_t)img * stride_in_bytes;
        uint8_t *dst = dst_base + (size_t)img * stride_out_bytes;

        float fx = (((float)ox + 0.5f) * (float)in_w / (float)out_w) - 0.5f;
        float fy = (((float)oy + 0.5f) * (float)in_h / (float)out_h) - 0.5f;

        int x0 = (int)floorf(fx);
        int y0 = (int)floorf(fy);
        float dx = fx - (float)x0;
        float dy = fy - (float)y0;

        int x1 = x0 + 1;
        int y1 = y0 + 1;
        if (x0 < 0)
            x0 = 0;
        if (y0 < 0)
            y0 = 0;
        if (x1 >= (int)in_w)
            x1 = (int)in_w - 1;
        if (y1 >= (int)in_h)
            y1 = (int)in_h - 1;
        if (x0 > x1)
            x0 = x1;
        if (y0 > y1)
            y0 = y1;

        size_t row0 = (size_t)y0 * (size_t)in_w;
        size_t row1 = (size_t)y1 * (size_t)in_w;

        for (int c = 0; c < 3; c++) {
            float v00 = (float)src[(row0 + (size_t)x0) * 3U + (size_t)c];
            float v01 = (float)src[(row0 + (size_t)x1) * 3U + (size_t)c];
            float v10 = (float)src[(row1 + (size_t)x0) * 3U + (size_t)c];
            float v11 = (float)src[(row1 + (size_t)x1) * 3U + (size_t)c];
            float v0 = v00 * (1.f - dx) + v01 * dx;
            float v1 = v10 * (1.f - dx) + v11 * dx;
            float v = v0 * (1.f - dy) + v1 * dy;
            if (v < 0.f)
                v = 0.f;
            if (v > 255.f)
                v = 255.f;
            dst[((size_t)oy * (size_t)out_w + (size_t)ox) * 3U + (size_t)c] = (uint8_t)(v + 0.5f);
        }
    }
}

static void print_usage(void)
{
    printf("Usage: image_cpu [options]\n");
    printf("\t--transport=<trtype>    Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>           Transport address\n");
    printf("\t--trsvcid=<port>        Transport service ID (port)\n");
    printf("\t--nqn=<nqn>             Target NQN\n");
    printf("\t--images=<n>            Number of 512x512x3 RGB images (192 pages each)\n");
    printf("\t--out-w=<n>             Output width (default: 256)\n");
    printf("\t--out-h=<n>             Output height (default: 256)\n");
    printf("\t--channels=<n>          CPU I/O channels (default: namespace count; must equal N)\n");
    printf("\t--iodepth=<n>           Async batch depth per channel (default: 32, max %u)\n",
           (unsigned)IMAGE_IO_DEPTH_MAX);
    printf("\t--add-blocks=<n>        Resize kernel grid blocks (default: 0 = auto, ceil(pixels/256))\n");
    printf("\t--gpu-pcie=<addr>       GPU PCIe address (e.g. 0000:01:00.0); optional\n");
    printf("\t--ib-dev=<name>         IB device name (e.g. mlx5_0)\n");
    printf("\t--direct                CPU-IO + GPU-direct zero-copy (no host bounce)\n");
}

static int validate_image_ns_capacity(nvmf_ctrl_t ctrl, unsigned int N, unsigned long P_read,
                                      unsigned long P_write, unsigned int *nsids)
{
    unsigned long limit = P_read + P_write;

    for (unsigned int k = 0; k < N; k++) {
        unsigned long max_page_in_ns = 0;
        int used = 0;
        for (unsigned long M = 0; M < limit; M++) {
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
            unsigned long need = (max_page_in_ns + 1UL) * (unsigned long)IMAGE_PAGE_BYTES;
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
    unsigned int num_images = 0;
    unsigned int out_w = 256;
    unsigned int out_h = 256;
    unsigned int channels_cfg = 0;
    unsigned int iodepth = 32;
    unsigned int add_blocks_cfg = 0U;
    int use_direct = 0;
    int opt, long_index = 0;
    int ret_code = 1;

    nvmf_options_t options = NULL;
    nvmf_ctrl_t ctrl = NULL;
    nvmf_channel_t *ch = NULL;
    unsigned int *nsids = NULL;
    struct img_cpu_slot **slots = NULL;
    uint8_t *d_in = NULL;
    uint8_t *d_out = NULL;

    unsigned int N = 0;
    unsigned long P_read = 0;
    unsigned long P_write = 0;
    size_t stride_out_bytes = 0;
    unsigned int out_pages_per_image = 0;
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
                                           {"images", required_argument, 0, 'I'},
                                           {"out-w", required_argument, 0, 'W'},
                                           {"out-h", required_argument, 0, 'H'},
                                           {"channels", required_argument, 0, 'c'},
                                           {"iodepth", required_argument, 0, 'd'},
                                           {"add-blocks", required_argument, 0, 'B'},
                                           {"gpu-pcie", required_argument, 0, 'g'},
                                           {"ib-dev", required_argument, 0, 'i'},
                                           {"direct", no_argument, 0, OPT_DIRECT},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:I:W:H:c:d:B:g:i:", long_options, &long_index)) != -1) {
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
        case 'I':
            num_images = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'W':
            out_w = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'H':
            out_h = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'c':
            channels_cfg = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'd':
            iodepth = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'B':
            add_blocks_cfg = (unsigned int)strtoul(optarg, NULL, 10);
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

    if (!traddr || !trsvcid || !nqn || num_images == 0) {
        print_usage();
        return 1;
    }
    if (out_w == 0 || out_h == 0) {
        fprintf(stderr, "out-w and out-h must be positive\n");
        return 1;
    }
    if (iodepth == 0 || iodepth > IMAGE_IO_DEPTH_MAX) {
        fprintf(stderr, "iodepth must be 1..%u\n", (unsigned)IMAGE_IO_DEPTH_MAX);
        return 1;
    }

    {
        size_t out_payload = (size_t)out_w * (size_t)out_h * 3U;
        stride_out_bytes = image_align_up_bytes(out_payload, (size_t)IMAGE_PAGE_BYTES);
        if (stride_out_bytes / (size_t)IMAGE_PAGE_BYTES > (size_t)UINT_MAX) {
            fprintf(stderr, "output stride per image too large\n");
            return 1;
        }
        out_pages_per_image = (unsigned int)(stride_out_bytes / (size_t)IMAGE_PAGE_BYTES);
    }

    P_read = (unsigned long)num_images * (unsigned long)IMAGE_IN_PAGES_PER_IMAGE;
    P_write = (unsigned long)num_images * (unsigned long)out_pages_per_image;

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
            fprintf(stderr, "image_cpu: --channels must equal namespace count (%u); got %u\n", N,
                    channels);
            goto cleanup;
        }
    }

    nsids = (unsigned int *)calloc(N, sizeof(unsigned int));
    ch = (nvmf_channel_t *)calloc(N, sizeof(nvmf_channel_t));
    slots = (struct img_cpu_slot **)calloc(N, sizeof(struct img_cpu_slot *));
    if (!nsids || !ch || !slots)
        goto cleanup;

    for (unsigned int i = 0; i < N; i++)
        nsids[i] = nvmf_ns_nsid(ctrl, i);

    if (validate_image_ns_capacity(ctrl, N, P_read, P_write, nsids) != 0)
        goto cleanup;

    {
        size_t in_bytes = (size_t)P_read * (size_t)IMAGE_PAGE_BYTES;
        size_t out_bytes = (size_t)P_write * (size_t)IMAGE_PAGE_BYTES;
        if (P_read != 0 && in_bytes / (size_t)IMAGE_PAGE_BYTES != P_read) {
            fprintf(stderr, "input size overflow\n");
            goto cleanup;
        }
        if (P_write != 0 && out_bytes / (size_t)IMAGE_PAGE_BYTES != P_write) {
            fprintf(stderr, "output size overflow\n");
            goto cleanup;
        }
        CUDA_CHECK(cudaMalloc((void **)&d_in, in_bytes));
        CUDA_CHECK(cudaMalloc((void **)&d_out, out_bytes));
    }

    for (unsigned int k = 0; k < N; k++) {
        ch[k] = nvmf_channel_create_cpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_cpu failed for channel %u\n", k);
            goto cleanup;
        }
    }

    for (unsigned int k = 0; k < N; k++) {
        slots[k] = (struct img_cpu_slot *)calloc(iodepth, sizeof(struct img_cpu_slot));
        if (!slots[k])
            goto cleanup;
        for (unsigned int i = 0; i < iodepth; i++) {
            if (use_direct) {
                CUDA_CHECK(cudaMalloc((void **)&slots[k][i].host_buf, IMAGE_PAGE_BYTES));
                slots[k][i].host_registered = 1;
                if (nvmf_mem_register(ch[k], slots[k][i].host_buf, IMAGE_PAGE_BYTES, &slots[k][i].mem_handle) !=
                    0) {
                    fprintf(stderr, "nvmf_mem_register(slot gpu buf) failed for channel %u slot %u\n", k,
                            i);
                    goto cleanup;
                }
            } else {
                void *buf = nvmf_mem_alloc(ch[k], IMAGE_PAGE_BYTES);
                if (buf) {
                    slots[k][i].host_registered = 1;
                } else {
                    buf = malloc(IMAGE_PAGE_BYTES);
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
            int rc = image_read_ns_cpu(ch[k], slots[k], nsids[k], k, N, P_read, iodepth, use_direct, &io_err,
                                       &memcpy_read_ns, d_in);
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
        CUDA_CHECK(cudaMemset(d_out, 0, (size_t)P_write * (size_t)IMAGE_PAGE_BYTES));
        {
            size_t total_out_pix = (size_t)num_images * (size_t)out_w * (size_t)out_h;
            const unsigned int threads = 256U;
            unsigned int auto_full = (unsigned int)((total_out_pix + (size_t)threads - 1U) / (size_t)threads);
            unsigned int blocks;
            if (auto_full == 0U)
                auto_full = 1U;
            if (add_blocks_cfg == 0U)
                blocks = auto_full;
            else
                blocks = (add_blocks_cfg < auto_full) ? add_blocks_cfg : auto_full;
            if (blocks == 0U)
                blocks = 1U;
            if (blocks > 65535U)
                blocks = 65535U;
            resize_bilinear_rgb_kernel<<<blocks, threads>>>(d_in, d_out, num_images, IMAGE_IN_W, IMAGE_IN_H,
                                                            out_w, out_h, IMAGE_IN_PAYLOAD_BYTES,
                                                            stride_out_bytes);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        ms_compute = (float)((double)(now_ns() - t0) / 1000000.0);

        t0 = now_ns();
        for (unsigned int k = 0; k < N; k++) {
            int io_err = 0;
            int rc = image_write_ns_cpu(ch[k], slots[k], nsids[k], k, N, P_read, P_write, iodepth, use_direct,
                                        &io_err, &memcpy_write_ns, d_out);
            if (rc != 0 || io_err != 0) {
                write_err = (rc != 0) ? rc : io_err;
                fprintf(stderr, "phase 3 write failed (channel/ns %u): %d\n", k, write_err);
                break;
            }
        }
        ms_write = (float)((double)(now_ns() - t0) / 1000000.0);

        if (write_err == 0) {
            printf("image_cpu: completed (images=%u, out %ux%u, pages/out=%u, N=%u, iodepth=%u, direct=%s)\n",
                   num_images, out_w, out_h, out_pages_per_image, N, iodepth, use_direct ? "on" : "off");
        }
    }

    {
        float ms_read_memcpy = (float)((double)memcpy_read_ns / 1000000.0);
        float ms_read_io = ms_read - ms_read_memcpy;
        if (ms_read_io < 0.f)
            ms_read_io = 0.f;
        printf("image_cpu timing (ms): read %.3f (io %.3f, memcpy %.3f)", ms_read, ms_read_io,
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

    if (d_in)
        cudaFree(d_in);
    if (d_out)
        cudaFree(d_out);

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
