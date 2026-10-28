#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <fstream>
#include <string>

#include <cuda_runtime.h>

#include "libnvmf/nvmf.h"
#include "libnvmf/nvmf_gpu.cuh"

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

#ifndef BFS_POLL_THREADS_MAX
#define BFS_POLL_THREADS_MAX 32U
#endif

#define BFS_PAGE_BYTES 4096UL
#define BFS_INF 0xFFFFFFFFU

typedef uint64_t EdgeT;
typedef uint32_t WeightT;

struct bfs_io_slot {
    volatile int done;
    unsigned short status;
    int handled;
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

__device__ void bfs_io_async_cb(unsigned short status, void *opaque)
{
    struct bfs_io_slot *s = (struct bfs_io_slot *)opaque;
    if (!s)
        return;
    s->status = status;
    s->done = 1;
}

/* Read packed graph by striped pages directly into GPU memory (ext_buf + async/defer-commit). */
__global__ void bfs_read_ns_kernel(struct nvmf_gpu_channel_desc ctx, uint8_t *d_packed,
                                   unsigned int nsid, unsigned int ns_idx, unsigned int N,
                                   uint64_t total_pages, unsigned int iodepth, int *d_err,
                                   uint64_t packed_bytes, uint32_t ext_rkey)
{
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t bdim = (uint32_t)blockDim.x;

    __shared__ struct bfs_io_slot slots[BFS_IO_DEPTH_MAX];
    __shared__ struct nvmf_gpu_poll_parallel_state poll_state;
    __shared__ int poll_ret;
    __shared__ int proto_mismatch;
    __shared__ int shared_err;
    __shared__ int shared_io_err;
    __shared__ uint32_t ext_handle;
    __shared__ unsigned int batch;
    __shared__ unsigned int completed;
    __shared__ uint64_t M;

    if (tid == 0) {
        shared_err = 0;
        shared_io_err = 0;
        M = (uint64_t)ns_idx;
        if (!ctx.gpu_rdma || !ctx.cmd_buf_arr || ctx.qsize == 0 || !ctx.slot_ring.recv_ring_head ||
            !ctx.slot_ring.recv_ring_tail || !ctx.req_state.req_by_cid || !ctx.req_state.slot_bind_cid)
            shared_err = -EINVAL;
        else if (ctx.data_buddy.block_size == 0 || ctx.data_buddy.l0_units == 0 ||
                 !ctx.data_buddy.base_addr || !ctx.data_buddy.bitmap_l0 || !ctx.data_buddy.bitmap_l1 ||
                 !ctx.data_buddy.bitmap_l2 || !ctx.data_buddy.alloc_order ||
                 !ctx.data_buddy.alloc_span_blocks)
            shared_err = -EINVAL;
    }
    __syncthreads();

    if (shared_err != 0) {
        if (tid == 0 && d_err)
            *d_err = shared_err;
        return;
    }

    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > BFS_IO_DEPTH_MAX)
        depth = BFS_IO_DEPTH_MAX;

    if (tid == 0) {
        if (nvmf_gpu_register_ext_buf(&ctx, d_packed, packed_bytes, ext_rkey, &ext_handle) != 0) {
            shared_err = -EINVAL;
            if (d_err)
                *d_err = shared_err;
        }
    }
    __syncthreads();
    if (shared_err != 0)
        return;

    struct nvmf_gpu_io_opts opts;
    opts.flags = NVMF_GPU_IO_F_DEFER_COMMIT;
    opts.timing_slot_sum = NULL;
    opts.timing_validate_sum = NULL;
    opts.timing_get_buf_sum = NULL;
    opts.timing_build_sum = NULL;
    opts.timing_send_sum = NULL;
    opts.timing_count = NULL;

    while (M < total_pages) {
        if (tid == 0) {
            uint64_t remain = (total_pages - M + (uint64_t)N - 1ULL) / (uint64_t)N;
            batch = (unsigned int)((remain > (uint64_t)depth) ? (uint64_t)depth : remain);
            completed = 0U;
            shared_err = (batch == 0U) ? -EINVAL : 0;
            shared_io_err = 0;
        }
        __syncthreads();
        if (shared_err != 0)
            break;

        for (unsigned int i = tid; i < batch; i += bdim) {
            uint64_t Mi = M + (uint64_t)i * (uint64_t)N;
            uint64_t page_in_ns = Mi / (uint64_t)N;
            uint64_t offset = page_in_ns * BFS_PAGE_BYTES;
            void *dst = d_packed + Mi * BFS_PAGE_BYTES;

            slots[i].done = 0;
            slots[i].status = 0;
            slots[i].handled = 0;

            opts.ext_handles = (int *)&ext_handle;
            opts.num_ext_handles = 1;

            struct nvmf_gpu_req *req =
                nvmf_gpu_read_async(&ctx, nsid, dst, BFS_PAGE_BYTES, offset, &opts, bfs_io_async_cb,
                                    (void *)&slots[i]);
            if (!req) {
                int e = -((int)i + 1000);
                (void)atomicCAS(&shared_err, 0, e);
                if (d_err)
                    (void)atomicCAS(d_err, 0, e);
            }
        }
        __syncthreads();

        if (tid == 0 && shared_err == 0) {
            int cret = nvmf_gpu_channel_io_commit(&ctx);
            if (cret != 0) {
                shared_err = cret;
                if (d_err)
                    *d_err = cret;
            }
        }
        __syncthreads();
        if (shared_err != 0)
            break;

        while (completed < batch) {
            if (tid == 0) {
                proto_mismatch = 0;
                poll_state.proto_mismatch = &proto_mismatch;
                poll_ret = nvmf_gpu_poll_begin(&ctx, &poll_state);
            }
            __syncthreads();

            if (poll_ret == 0 && poll_state.num_ops > 0) {
                for (uint32_t i = tid; i < poll_state.num_ops; i += bdim)
                    nvmf_gpu_poll_dispatch_one(&ctx, &poll_state, i);
            }
            __syncthreads();
            if (tid == 0 && poll_ret == 0 && poll_state.num_ops > 0)
                poll_ret = nvmf_gpu_poll_commit(&ctx, &poll_state);
            __syncthreads();

            if (poll_ret != 0 && poll_ret != -EBUSY) {
                if (tid == 0) {
                    shared_err = poll_ret;
                    if (d_err)
                        *d_err = poll_ret;
                }
            } else if (poll_ret == 0) {
                for (unsigned int i = tid; i < batch; i += bdim) {
                    if (slots[i].done && !slots[i].handled) {
                        slots[i].handled = 1;
                        if (slots[i].status != 0)
                            (void)atomicCAS(&shared_io_err, 0, -(int)slots[i].status - 2000);
                        atomicAdd(&completed, 1U);
                    }
                }
            }
            __syncthreads();
            if (tid == 0 && shared_io_err != 0) {
                shared_err = shared_io_err;
                if (d_err)
                    *d_err = shared_io_err;
            }
            __syncthreads();
            if (shared_err != 0)
                break;
        }

        if (shared_err != 0)
            break;
        if (tid == 0)
            M += (uint64_t)batch * (uint64_t)N;
        __syncthreads();
    }

    if (tid == 0) {
        nvmf_gpu_unregister_ext_buf(&ctx, ext_handle);
        if (d_err && shared_err == 0)
            *d_err = 0;
    }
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
    printf("Usage: sssp_gpu [options]\n");
    printf("\t--transport=<trtype>    Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>           Transport address\n");
    printf("\t--trsvcid=<port>        Transport service ID (port)\n");
    printf("\t--nqn=<nqn>             Target NQN\n");
    printf("\t--gpu-pcie=<addr>       GPU PCIe address (optional; auto from CUDA if omitted)\n");
    printf("\t--ib-dev=<name>         IB device name (optional)\n");
    printf("\t--iodepth=<n>           Async batch depth per channel (default: 32, max %u)\n",
           (unsigned)BFS_IO_DEPTH_MAX);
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
    char gpu_pcie_buf[32];
    unsigned int iodepth = 32U;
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
    struct nvmf_gpu_channel_desc *h_ctx = NULL;
    cudaStream_t *streams = NULL;
    uint8_t *d_packed = NULL;
    int *d_read_errs = NULL;

    bool *label_d = NULL;
    WeightT *costList_d = NULL;
    WeightT *newCostList_d = NULL;
    bool *changed_d = NULL;

    nvmf_gpu_ext_buf_t *ext_buf = NULL;
    uint32_t *host_rkey = NULL;
    unsigned int ext_registered_count = 0;

    uint64_t packed_size = 0;
    uint64_t total_pages = 0;
    unsigned int N = 0;
    float ms_read = 0.f;
    float ms_compute = 0.f;
    uint64_t vertex_count_plus1 = 0;
    uint64_t vertex_count = 0;
    uint64_t edge_count = 0;
    uint64_t weight_count = 0;
    uint64_t col_offset = 0;
    uint64_t dst_offset = 0;
    uint64_t val_offset = 0;
    int read_err = 0;

    static struct option long_options[] = {
        {"transport", required_argument, 0, 'T'}, {"traddr", required_argument, 0, 'a'},
        {"trsvcid", required_argument, 0, 's'},   {"nqn", required_argument, 0, 'n'},
        {"gpu-pcie", required_argument, 0, 'g'},  {"ib-dev", required_argument, 0, 'i'},
        {"iodepth", required_argument, 0, 'd'},   {"input-bin", required_argument, 0, 'f'},
        {"meta", required_argument, 0, 'm'},      {"packed-size", required_argument, 0, 'p'},
        {"dst-offset", required_argument, 0, 'o'}, {"val-offset", required_argument, 0, 'v'},
        {"src", required_argument, 0, 'S'},
        {0, 0, 0, 0}};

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

    printf("sssp_gpu data path: GPU-IO + ext_buf zero-copy (async parallel)\n");
    printf("input_bin=%s packed_size=%" PRIu64 " dst_offset=%" PRIu64 " val_offset=%" PRIu64 " pages=%" PRIu64 "\n",
           input_bin ? input_bin : "(unset)", packed_size, dst_offset, val_offset, total_pages);

    options = nvmf_options_init();
    if (!options) {
        fprintf(stderr, "nvmf_options_init failed\n");
        goto cleanup;
    }
    nvmf_options_set_transport(options, transport);
    nvmf_options_set_traddr(options, traddr);
    nvmf_options_set_trsvcid(options, trsvcid);
    nvmf_options_set_trnqn(options, nqn);

    if (nvmf_options_set_gpu_data_buddy_block_size(options, BFS_PAGE_BYTES) != 0) {
        fprintf(stderr, "nvmf_options_set_gpu_data_buddy_block_size failed\n");
        goto cleanup;
    }
    {
        unsigned int bb = iodepth + 16U;
        if (bb < 64U)
            bb = 64U;
        if (nvmf_options_set_gpu_data_buddy_blocks(options, bb) != 0) {
            fprintf(stderr, "nvmf_options_set_gpu_data_buddy_blocks failed\n");
            goto cleanup;
        }
    }

    if (gpu_pcie && gpu_pcie[0]) {
        nvmf_options_set_gpu_pcie_addr(options, gpu_pcie);
    } else if (nvmf_get_gpu_pcie_addr_from_cuda(gpu_pcie_buf, sizeof(gpu_pcie_buf)) == 0) {
        nvmf_options_set_gpu_pcie_addr(options, gpu_pcie_buf);
        printf("Auto-detected GPU PCIe: %s\n", gpu_pcie_buf);
    } else {
        fprintf(stderr, "GPU PCIe address required (--gpu-pcie or CUDA device)\n");
        goto cleanup;
    }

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
    h_ctx = (struct nvmf_gpu_channel_desc *)calloc(N, sizeof(struct nvmf_gpu_channel_desc));
    streams = (cudaStream_t *)calloc(N, sizeof(cudaStream_t));
    if (!nsids || !ch || !h_ctx || !streams)
        goto cleanup;

    for (unsigned int i = 0; i < N; i++)
        nsids[i] = nvmf_ns_nsid(ctrl, i);

    if (validate_ns_capacity(ctrl, N, total_pages, nsids) != 0)
        goto cleanup;

    CUDA_CHECK(cudaMalloc((void **)&d_packed, (size_t)packed_size));
    for (unsigned int k = 0; k < N; k++) {
        ch[k] = nvmf_channel_create_gpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_gpu failed for channel %u\n", k);
            goto cleanup;
        }
        if (nvmf_gpu_get_channel_desc(ch[k], &h_ctx[k]) != 0) {
            fprintf(stderr, "nvmf_gpu_get_channel_desc failed for channel %u\n", k);
            goto cleanup;
        }
        CUDA_CHECK(cudaStreamCreate(&streams[k]));
    }

    ext_buf = (nvmf_gpu_ext_buf_t *)calloc(N, sizeof(nvmf_gpu_ext_buf_t));
    host_rkey = (uint32_t *)calloc(N, sizeof(uint32_t));
    if (!ext_buf || !host_rkey)
        goto cleanup;

    for (unsigned int k = 0; k < N; k++) {
        if (nvmf_gpu_ext_buf_register_ptr(ch[k], d_packed, (size_t)packed_size, &host_rkey[k],
                                          &ext_buf[k]) != 0) {
            fprintf(stderr, "nvmf_gpu_ext_buf_register_ptr(d_packed) failed for channel %u\n", k);
            goto cleanup;
        }
        ext_registered_count++;
    }

    CUDA_CHECK(cudaMalloc((void **)&d_read_errs, sizeof(int) * N));
    CUDA_CHECK(cudaMemset(d_read_errs, 0, sizeof(int) * N));

    {
        uint64_t t0 = now_ns();
        unsigned int tpb = iodepth;
        if (tpb > BFS_POLL_THREADS_MAX)
            tpb = BFS_POLL_THREADS_MAX;
        if (tpb == 0)
            tpb = 1U;
        for (unsigned int k = 0; k < N; k++) {
            bfs_read_ns_kernel<<<1, tpb, 0, streams[k]>>>(h_ctx[k], d_packed, nsids[k], k, N, total_pages,
                                                           iodepth, d_read_errs + k, packed_size,
                                                           host_rkey[k]);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        ms_read = (float)((double)(now_ns() - t0) / 1000000.0);
    }

    {
        int *h_errs = (int *)malloc(sizeof(int) * N);
        if (!h_errs) {
            read_err = -ENOMEM;
        } else {
            CUDA_CHECK(cudaMemcpy(h_errs, d_read_errs, sizeof(int) * N, cudaMemcpyDeviceToHost));
            for (unsigned int k = 0; k < N; k++) {
                if (h_errs[k] != 0) {
                    read_err = h_errs[k];
                    fprintf(stderr, "striped read failed (channel/ns %u): %d\n", k, h_errs[k]);
                    break;
                }
            }
            free(h_errs);
        }
    }
    if (read_err != 0)
        goto cleanup;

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
                sssp_update_kernel<<<blocks, threads>>>(label_d, costList_d, newCostList_d,
                                                          (uint32_t)vertex_count, changed_d);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&changed_h, changed_d, sizeof(bool), cudaMemcpyDeviceToHost));
                iter++;
            } while (changed_h);
            ms_compute = (float)((double)(now_ns() - t0) / 1000000.0);
        }

        WeightT dist_src = 0;
        CUDA_CHECK(cudaMemcpy(&dist_src, &costList_d[src], sizeof(WeightT), cudaMemcpyDeviceToHost));
        printf("sssp_gpu: graph vertices=%" PRIu64 " edges=%" PRIu64 " src=%" PRIu64 " dist(src)=%u\n",
               vertex_count, edge_count, src, (unsigned)dist_src);
        printf("sssp_gpu: converged iterations=%" PRIu64 "\n", iter);
    }

    printf("sssp_gpu timing (ms): read %.3f, compute %.3f, total %.3f\n", ms_read, ms_compute,
           ms_read + ms_compute);
    ret_code = 0;

cleanup:
    if (ext_buf) {
        for (unsigned int k = 0; k < ext_registered_count; k++)
            nvmf_gpu_ext_buf_destroy(ext_buf[k]);
    }
    free(ext_buf);
    free(host_rkey);

    if (changed_d)
        cudaFree(changed_d);
    if (newCostList_d)
        cudaFree(newCostList_d);
    if (costList_d)
        cudaFree(costList_d);
    if (label_d)
        cudaFree(label_d);

    if (d_read_errs)
        cudaFree(d_read_errs);
    if (d_packed)
        cudaFree(d_packed);

    if (streams) {
        for (unsigned int k = 0; k < N; k++) {
            if (streams[k])
                cudaStreamDestroy(streams[k]);
        }
    }
    if (ch) {
        for (unsigned int k = 0; k < N; k++) {
            if (ch[k])
                nvmf_channel_destroy(ch[k]);
        }
    }

    free(streams);
    free(h_ctx);
    free(ch);
    free(nsids);

    if (ctrl)
        nvmf_ctrl_release(ctrl);
    if (options)
        nvmf_options_free(options);

    return ret_code;
}

