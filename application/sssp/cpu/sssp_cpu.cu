#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <fstream>
#include <string>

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

#ifndef NVMF_DEF_MAX_CHANNELS
#define NVMF_DEF_MAX_CHANNELS 128U
#endif

#ifndef BFS_IO_DEPTH_MAX
#define BFS_IO_DEPTH_MAX 64U
#endif

#define BFS_PAGE_BYTES 4096UL
#define BFS_INF 0xFFFFFFFFU

typedef uint64_t EdgeT;
typedef uint32_t WeightT;

struct bfs_async_cb {
    volatile int done;
    unsigned short status;
    int handled;
};

struct bfs_cpu_slot {
    struct bfs_async_cb cb;
    struct iovec iov;
    nvmf_req_t req;
    uint8_t *host_buf;
    uint8_t *gpu_buf;
    size_t len;
    int host_registered;
    nvmf_mem_handle_t mem_handle;
};

struct graph_layout {
    uint64_t packed_size;
    uint64_t col_offset;
    uint64_t dst_offset;
    uint64_t val_offset;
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

static void bfs_io_async_cb(unsigned short status, void *opaque)
{
    struct bfs_cpu_slot *s = (struct bfs_cpu_slot *)opaque;
    if (!s)
        return;
    s->cb.status = status;
    s->cb.done = 1;
}

static int wait_and_copy_batch(nvmf_channel_t ch, struct bfs_cpu_slot *slots, unsigned int batch,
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
            if (slots[i].gpu_buf && slots[i].iov.iov_base && slots[i].len) {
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

static int striped_read_ns_cpu(nvmf_channel_t ch, struct bfs_cpu_slot *slots, unsigned int nsid,
                               unsigned int ns_idx, unsigned int N, uint64_t total_pages,
                               unsigned int iodepth, int use_direct, int *io_err,
                               uint64_t *memcpy_read_ns_accum, uint8_t *d_packed)
{
    uint64_t M = (uint64_t)ns_idx;
    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > BFS_IO_DEPTH_MAX)
        depth = BFS_IO_DEPTH_MAX;

    while (M < total_pages) {
        uint64_t remain = (total_pages - M + (uint64_t)N - 1ULL) / (uint64_t)N;
        unsigned int batch = (unsigned int)((remain > (uint64_t)depth) ? (uint64_t)depth : remain);
        if (batch == 0U)
            return -EINVAL;

        for (unsigned int i = 0; i < batch; i++) {
            uint64_t Mi = M + (uint64_t)i * (uint64_t)N;
            uint64_t page_in_ns = Mi / (uint64_t)N;
            uint64_t offset = page_in_ns * BFS_PAGE_BYTES;
            uint8_t *gpu_ptr = d_packed + Mi * BFS_PAGE_BYTES;
            int flags;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;
            slots[i].req = NULL;
            slots[i].gpu_buf = gpu_ptr;
            slots[i].len = (size_t)BFS_PAGE_BYTES;
            slots[i].iov.iov_len = BFS_PAGE_BYTES;
            slots[i].iov.iov_base = slots[i].host_buf;
            flags = slots[i].host_registered ? NVMF_MEM_REGISTERED : 0;

            slots[i].req = nvmf_cpu_read_async(ch, nsid, &slots[i].iov, 1, offset, flags,
                                               bfs_io_async_cb, (void *)&slots[i]);
            if (!slots[i].req)
                return -ENOMEM;
        }

        {
            int ret = wait_and_copy_batch(ch, slots, batch, use_direct, io_err, memcpy_read_ns_accum);
            if (ret != 0)
                return ret;
        }
        if (*io_err != 0)
            return *io_err;
        M += (uint64_t)batch * (uint64_t)N;
    }

    return 0;
}

static int parse_json_u64(const std::string &txt, const char *key, uint64_t *out)
{
    std::string k = "\"";
    k += key;
    k += "\"";
    size_t p = txt.find(k);
    if (p == std::string::npos)
        return -ENOENT;
    p = txt.find(':', p + k.size());
    if (p == std::string::npos)
        return -EINVAL;
    p++;
    while (p < txt.size() && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r'))
        p++;
    if (p >= txt.size())
        return -EINVAL;
    char *endp = NULL;
    errno = 0;
    uint64_t v = strtoull(txt.c_str() + p, &endp, 10);
    if (errno != 0 || endp == txt.c_str() + p)
        return -EINVAL;
    *out = v;
    return 0;
}

static int load_layout(const char *meta_path, uint64_t packed_size_cli, uint64_t dst_offset_cli,
                       uint64_t val_offset_cli, struct graph_layout *layout)
{
    layout->packed_size = packed_size_cli;
    layout->col_offset = 0;
    layout->dst_offset = dst_offset_cli;
    layout->val_offset = val_offset_cli;

    if (!meta_path || !meta_path[0]) {
        if (layout->packed_size == 0)
            return -EINVAL;
        return 0;
    }

    std::ifstream ifs(meta_path);
    if (!ifs.good())
        return -ENOENT;

    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    uint64_t v = 0;
    if (parse_json_u64(txt, "packed_size", &v) == 0)
        layout->packed_size = v;
    if (layout->packed_size == 0)
        return -EINVAL;

    size_t dst_sec = txt.find("\"dst\"");
    if (dst_sec != std::string::npos) {
        std::string sub = txt.substr(dst_sec);
        if (parse_json_u64(sub, "offset", &v) == 0)
            layout->dst_offset = v;
    }

    size_t val_sec = txt.find("\"val\"");
    if (val_sec != std::string::npos) {
        std::string sub = txt.substr(val_sec);
        if (parse_json_u64(sub, "offset", &v) == 0)
            layout->val_offset = v;
    }
    return 0;
}

static int validate_ns_capacity(nvmf_ctrl_t ctrl, unsigned int N, uint64_t total_pages,
                                unsigned int *nsids)
{
    for (unsigned int k = 0; k < N; k++) {
        uint64_t max_page_in_ns = 0;
        int used = 0;
        for (uint64_t M = 0; M < total_pages; M++) {
            if (M % (uint64_t)N != (uint64_t)k)
                continue;
            used = 1;
            uint64_t pin = M / (uint64_t)N;
            if (pin > max_page_in_ns)
                max_page_in_ns = pin;
        }
        if (!used)
            continue;
        {
            unsigned int nsid = nsids[k];
            uint64_t ns_bytes =
                (uint64_t)nvmf_ns_nsze(ctrl, nsid) * (1ULL << (unsigned)nvmf_ns_lbads(ctrl, nsid));
            uint64_t need = (max_page_in_ns + 1ULL) * BFS_PAGE_BYTES;
            if (need > ns_bytes) {
                fprintf(stderr,
                        "namespace index %u (nsid %u): need at least %" PRIu64 " bytes for layout, have "
                        "%" PRIu64 "\n",
                        k, nsid, need, ns_bytes);
                return -EINVAL;
            }
        }
    }
    return 0;
}

__global__ void sssp_relax_baseline_kernel(bool *label, const WeightT * /*costList*/,
                                            WeightT *newCostList, const uint64_t vertex_count,
                                            const uint64_t *vertexList, const EdgeT *edgeList,
                                            const WeightT *weightList)
{
    const uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (tid >= vertex_count || !label[tid])
        return;

    uint64_t start = vertexList[tid];
    uint64_t end = vertexList[tid + 1];

    WeightT cost = newCostList[tid];
    for (uint64_t i = start; i < end; i++) {
        if (newCostList[tid] != cost)
            break;
        const EdgeT next = edgeList[i];
        const WeightT weight = weightList[i];
        const WeightT cand = (WeightT)(cost + weight);
        if (newCostList[next] > cand && i >= start)
            atomicMin((unsigned int *)&newCostList[next], (unsigned int)cand);
    }
    label[tid] = false;
}

__global__ void sssp_update_kernel(bool *label, WeightT *costList, WeightT *newCostList,
                                    const uint32_t vertex_count, bool *changed)
{
    const uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (tid < (uint64_t)vertex_count) {
        if (newCostList[tid] < costList[tid]) {
            costList[tid] = newCostList[tid];
            label[tid] = true;
            *changed = true;
        }
    }
}

static void print_usage(void)
{
    printf("Usage: sssp_cpu [options]\n");
    printf("\t--transport=<trtype>    Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>           Transport address\n");
    printf("\t--trsvcid=<port>        Transport service ID (port)\n");
    printf("\t--nqn=<nqn>             Target NQN\n");
    printf("\t--gpu-pcie=<addr>       GPU PCIe address (optional)\n");
    printf("\t--ib-dev=<name>         IB device name (optional)\n");
    printf("\t--iodepth=<n>           Async batch depth per channel (default: 32, max %u)\n",
           (unsigned)BFS_IO_DEPTH_MAX);
    printf("\t--direct                CPU-IO + GPU-direct zero-copy (no host bounce)\n");
    printf("\t--input-bin=<path>      Packed bin path for logging\n");
    printf("\t--meta=<path>           Meta json path containing packed_size/dst/val offsets\n");
    printf("\t--packed-size=<bytes>   Packed bytes (required if --meta missing)\n");
    printf("\t--dst-offset=<bytes>    Dst section offset (optional; default from meta)\n");
    printf("\t--val-offset=<bytes>    Val section offset (optional; default from meta)\n");
    printf("\t--src=<id>              SSSP source vertex (default: 0)\n");
}

int main(int argc, char *argv[])
{
    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    char *gpu_pcie = NULL;
    char *ib_dev = NULL;
    char *input_bin = NULL;
    char *meta_path = NULL;
    unsigned int iodepth = 32U;
    int use_direct = 0;
    uint64_t packed_size_cli = 0;
    uint64_t dst_offset_cli = 0;
    uint64_t val_offset_cli = 0;
    uint64_t src = 0;
    int opt, long_index = 0;
    int ret_code = 1;

    nvmf_options_t options = NULL;
    nvmf_ctrl_t ctrl = NULL;
    nvmf_channel_t *ch = NULL;
    unsigned int *nsids = NULL;
    struct bfs_cpu_slot **slots = NULL;
    uint8_t *d_packed = NULL;

    bool *label_d = NULL;
    WeightT *costList_d = NULL;
    WeightT *newCostList_d = NULL;
    bool *changed_d = NULL;

    uint64_t packed_size = 0;
    uint64_t total_pages = 0;
    unsigned int N = 0;
    uint64_t memcpy_read_ns = 0;
    float ms_read = 0.f;
    float ms_compute = 0.f;
    uint64_t vertex_count_plus1 = 0;
    uint64_t vertex_count = 0;
    uint64_t edge_count = 0;
    uint64_t weight_count = 0;
    uint64_t col_offset = 0;
    uint64_t dst_offset = 0;
    uint64_t val_offset = 0;

    enum { OPT_DIRECT = 1000 };
    static struct option long_options[] = {
        {"transport", required_argument, 0, 'T'}, {"traddr", required_argument, 0, 'a'},
        {"trsvcid", required_argument, 0, 's'},   {"nqn", required_argument, 0, 'n'},
        {"gpu-pcie", required_argument, 0, 'g'},  {"ib-dev", required_argument, 0, 'i'},
        {"iodepth", required_argument, 0, 'd'},   {"input-bin", required_argument, 0, 'f'},
        {"meta", required_argument, 0, 'm'},      {"packed-size", required_argument, 0, 'p'},
        {"dst-offset", required_argument, 0, 'o'}, {"val-offset", required_argument, 0, 'v'},
        {"src", required_argument, 0, 'S'},
        {"direct", no_argument, 0, OPT_DIRECT}, {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:g:i:d:f:m:p:o:v:S:", long_options, &long_index)) !=
           -1) {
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
        case 'g':
            gpu_pcie = optarg;
            break;
        case 'i':
            ib_dev = optarg;
            break;
        case 'd':
            iodepth = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'f':
            input_bin = optarg;
            break;
        case 'm':
            meta_path = optarg;
            break;
        case 'p':
            packed_size_cli = strtoull(optarg, NULL, 10);
            break;
        case 'o':
            dst_offset_cli = strtoull(optarg, NULL, 10);
            break;
        case 'v':
            val_offset_cli = strtoull(optarg, NULL, 10);
            break;
        case 'S':
            src = strtoull(optarg, NULL, 10);
            break;
        case OPT_DIRECT:
            use_direct = 1;
            break;
        default:
            print_usage();
            return 1;
        }
    }

    if (!traddr || !trsvcid || !nqn) {
        print_usage();
        return 1;
    }
    if (iodepth == 0 || iodepth > BFS_IO_DEPTH_MAX) {
        fprintf(stderr, "iodepth must be 1..%u\n", (unsigned)BFS_IO_DEPTH_MAX);
        return 1;
    }

    {
        struct graph_layout layout;
        if (load_layout(meta_path, packed_size_cli, dst_offset_cli, val_offset_cli, &layout) != 0) {
            fprintf(stderr, "failed to resolve graph layout, provide --meta or --packed-size/offsets\n");
            return 1;
        }
        packed_size = layout.packed_size;
        col_offset = layout.col_offset;
        dst_offset = layout.dst_offset;
        val_offset = layout.val_offset;
    }

    if (packed_size == 0 || (packed_size % BFS_PAGE_BYTES) != 0) {
        fprintf(stderr, "packed_size must be non-zero and 4KB aligned\n");
        return 1;
    }
    if (dst_offset >= packed_size) {
        fprintf(stderr, "dst_offset out of range\n");
        return 1;
    }
    if (val_offset >= packed_size) {
        fprintf(stderr, "val_offset out of range\n");
        return 1;
    }

    total_pages = packed_size / BFS_PAGE_BYTES;

    printf("sssp_cpu data path: %s\n",
           use_direct ? "CPU-IO + GPU-direct (zero-copy)" : "CPU-IO + host-bounce + cudaMemcpy");
    printf("input_bin=%s packed_size=%" PRIu64 " dst_offset=%" PRIu64 " val_offset=%" PRIu64 " pages=%" PRIu64 "\n",
           input_bin ? input_bin : "(unset)", packed_size, dst_offset, val_offset, total_pages);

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

    if (N > NVMF_DEF_MAX_CHANNELS) {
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

    nsids = (unsigned int *)calloc(N, sizeof(unsigned int));
    ch = (nvmf_channel_t *)calloc(N, sizeof(nvmf_channel_t));
    slots = (struct bfs_cpu_slot **)calloc(N, sizeof(struct bfs_cpu_slot *));
    if (!nsids || !ch || !slots)
        goto cleanup;

    for (unsigned int i = 0; i < N; i++)
        nsids[i] = nvmf_ns_nsid(ctrl, i);

    if (validate_ns_capacity(ctrl, N, total_pages, nsids) != 0)
        goto cleanup;

    CUDA_CHECK(cudaMalloc((void **)&d_packed, (size_t)packed_size));

    for (unsigned int k = 0; k < N; k++) {
        ch[k] = nvmf_channel_create_cpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_cpu failed for channel %u\n", k);
            goto cleanup;
        }
    }

    for (unsigned int k = 0; k < N; k++) {
        slots[k] = (struct bfs_cpu_slot *)calloc(iodepth, sizeof(struct bfs_cpu_slot));
        if (!slots[k])
            goto cleanup;
        for (unsigned int i = 0; i < iodepth; i++) {
            if (use_direct) {
                CUDA_CHECK(cudaMalloc((void **)&slots[k][i].host_buf, BFS_PAGE_BYTES));
                slots[k][i].host_registered = 1;
                if (nvmf_mem_register(ch[k], slots[k][i].host_buf, BFS_PAGE_BYTES,
                                      &slots[k][i].mem_handle) != 0) {
                    fprintf(stderr, "nvmf_mem_register(slot gpu buf) failed for channel %u slot %u\n", k, i);
                    goto cleanup;
                }
            } else {
                void *buf = nvmf_mem_alloc(ch[k], BFS_PAGE_BYTES);
                if (buf) {
                    slots[k][i].host_registered = 1;
                } else {
                    buf = malloc(BFS_PAGE_BYTES);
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
            int rc = striped_read_ns_cpu(ch[k], slots[k], nsids[k], k, N, total_pages, iodepth,
                                         use_direct, &io_err, &memcpy_read_ns, d_packed);
            if (rc != 0 || io_err != 0) {
                fprintf(stderr, "striped read failed (channel/ns %u): %d/%d\n", k, rc, io_err);
                goto cleanup;
            }
        }
        ms_read = (float)((double)(now_ns() - t0) / 1000000.0);
    }

    {
        uint64_t h_col_hdr[2] = {0, 0};
        uint64_t h_dst_hdr[2] = {0, 0};
        uint64_t h_val_hdr[2] = {0, 0};
        CUDA_CHECK(cudaMemcpy(h_col_hdr, d_packed + col_offset, sizeof(h_col_hdr), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dst_hdr, d_packed + dst_offset, sizeof(h_dst_hdr), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_val_hdr, d_packed + val_offset, sizeof(h_val_hdr), cudaMemcpyDeviceToHost));
        vertex_count_plus1 = h_col_hdr[0];
        edge_count = h_dst_hdr[0];
        weight_count = h_val_hdr[0];
    }

    if (vertex_count_plus1 == 0) {
        fprintf(stderr, "invalid vertex_count_plus1 from packed graph\n");
        goto cleanup;
    }
    if (weight_count != edge_count) {
        fprintf(stderr, "weight_count mismatch: weight=%" PRIu64 " edge=%" PRIu64 "\n", weight_count, edge_count);
        goto cleanup;
    }

    vertex_count = vertex_count_plus1 - 1ULL;
    if (src >= vertex_count) {
        fprintf(stderr, "src out of range: src=%" PRIu64 ", vertex_count=%" PRIu64 "\n", src, vertex_count);
        goto cleanup;
    }

    {
        uint64_t need_col = col_offset + 16ULL + (vertex_count + 1ULL) * sizeof(uint64_t);
        uint64_t need_dst = dst_offset + 16ULL + edge_count * sizeof(uint64_t);
        uint64_t need_val = val_offset + 16ULL + weight_count * sizeof(uint32_t);
        if (need_col > packed_size || need_dst > packed_size || need_val > packed_size) {
            fprintf(stderr, "packed graph layout out of range\n");
            goto cleanup;
        }
    }

    {
        const uint64_t *vertexList_d = (const uint64_t *)(d_packed + col_offset + 16ULL);
        const EdgeT *edgeList_d = (const EdgeT *)(d_packed + dst_offset + 16ULL);
        const WeightT *weightList_d = (const WeightT *)(d_packed + val_offset + 16ULL);

        const unsigned int threads = 256U;
        unsigned int blocks = (unsigned int)((vertex_count + (uint64_t)threads - 1ULL) / (uint64_t)threads);
        if (blocks == 0U)
            blocks = 1U;

        CUDA_CHECK(cudaMalloc((void **)&label_d, vertex_count * sizeof(bool)));
        CUDA_CHECK(cudaMalloc((void **)&changed_d, sizeof(bool)));
        CUDA_CHECK(cudaMalloc((void **)&costList_d, vertex_count * sizeof(WeightT)));
        CUDA_CHECK(cudaMalloc((void **)&newCostList_d, vertex_count * sizeof(WeightT)));

        CUDA_CHECK(cudaMemset(costList_d, 0xFF, vertex_count * sizeof(WeightT)));
        CUDA_CHECK(cudaMemset(newCostList_d, 0xFF, vertex_count * sizeof(WeightT)));
        CUDA_CHECK(cudaMemset(label_d, 0, vertex_count * sizeof(bool)));

        WeightT zero = 0;
        bool one = true;
        CUDA_CHECK(cudaMemcpy(&label_d[src], &one, sizeof(bool), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(&costList_d[src], &zero, sizeof(WeightT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(&newCostList_d[src], &zero, sizeof(WeightT), cudaMemcpyHostToDevice));

        uint64_t iter = 0;
        bool changed_h = false;
        {
            uint64_t t0 = now_ns();
            do {
                changed_h = false;
                CUDA_CHECK(cudaMemcpy(changed_d, &changed_h, sizeof(bool), cudaMemcpyHostToDevice));
                sssp_relax_baseline_kernel<<<blocks, threads>>>(label_d, costList_d, newCostList_d, vertex_count,
                                                                 vertexList_d, edgeList_d, weightList_d);
                sssp_update_kernel<<<blocks, threads>>>(label_d, costList_d, newCostList_d, (uint32_t)vertex_count, changed_d);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&changed_h, changed_d, sizeof(bool), cudaMemcpyDeviceToHost));
                iter++;
            } while (changed_h);
            ms_compute = (float)((double)(now_ns() - t0) / 1000000.0);
        }

        WeightT dist_src = 0;
        CUDA_CHECK(cudaMemcpy(&dist_src, &costList_d[src], sizeof(WeightT), cudaMemcpyDeviceToHost));
        printf("sssp_cpu: graph vertices=%" PRIu64 " edges=%" PRIu64 " src=%" PRIu64 " dist(src)=%u\n",
               vertex_count, edge_count, src, (unsigned)dist_src);
        printf("sssp_cpu: converged iterations=%" PRIu64 "\n", iter);
    }

    {
        float ms_read_memcpy = (float)((double)memcpy_read_ns / 1000000.0);
        float ms_read_io = ms_read - ms_read_memcpy;
        if (ms_read_io < 0.f)
            ms_read_io = 0.f;
        printf("sssp_cpu timing (ms): read %.3f (io %.3f, memcpy %.3f), compute %.3f, total %.3f\n",
               ms_read, ms_read_io, ms_read_memcpy, ms_compute, ms_read + ms_compute);
    }

    ret_code = 0;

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

    if (changed_d)
        cudaFree(changed_d);
    if (newCostList_d)
        cudaFree(newCostList_d);
    if (costList_d)
        cudaFree(costList_d);
    if (label_d)
        cudaFree(label_d);

    if (d_packed)
        cudaFree(d_packed);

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

