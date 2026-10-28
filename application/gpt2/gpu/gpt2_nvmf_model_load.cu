/*
 * Striped NVMf read of padded model blob — GPU channel path (see matmul.cu).
 */

#include "gpt2_nvmf_model_load.h"

#include "gpt2_train_file_io.h"

#include <cassert>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

#include "libnvmf/nvmf.h"
#include "libnvmf/nvmf_gpu.cuh"

extern void gpt2_allocate_weights(GPT2* model);

Gpt2NvmfLoadConfig g_gpt2_nvmf_load_config;
static double g_last_model_load_pure_io_seconds = 0.0;

namespace {

inline void cuda_check(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] at %s:%d: %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
#define cudaCheck(err) cuda_check((err), __FILE__, __LINE__)

#ifndef NVMF_DEF_MAX_CHANNELS
#define NVMF_DEF_MAX_CHANNELS 128U
#endif

#ifndef GPT2_NVMF_IO_DEPTH_MAX
#define GPT2_NVMF_IO_DEPTH_MAX 128U
#endif

#ifndef GPT2_NVMF_GPU_IO_DEPTH_MAX
#define GPT2_NVMF_GPU_IO_DEPTH_MAX 64U
#endif

#ifndef GPT2_NVMF_POLL_THREADS_MAX
#define GPT2_NVMF_POLL_THREADS_MAX 32U
#endif

struct vec_async_cb {
    volatile int done;
    unsigned short status;
    int handled;
};

struct vec_io_slot {
    struct vec_async_cb cb;
    struct iovec iov;
    uint32_t iovcnt;
    uint8_t* dst;
    int ext_handle;
};

struct ns_info {
    unsigned int nsid;
    unsigned long long capacity_bytes;
};

__device__ void vec_io_async_cb(unsigned short status, void* opaque) {
    struct vec_io_slot* s = (struct vec_io_slot*)opaque;
    if (!s)
        return;
    s->cb.status = status;
    s->cb.done = 1;
}

__device__ void gpt2_read_ext_unreg(struct nvmf_gpu_channel_desc* ctx, uint32_t ext_h1) {
    nvmf_gpu_unregister_ext_buf(ctx, ext_h1);
}

__global__ void gpt2_striped_read_ns_kernel(struct nvmf_gpu_channel_desc ctx, uint8_t* d_staging, unsigned int nsid,
                                            unsigned int ns_idx, unsigned int N, uint64_t total_pages,
                                            unsigned int page_size, unsigned int n_replica, unsigned int iodepth,
                                            int* d_err, uint64_t blob_bytes, uint32_t ext_rkey1) {
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t bdim = (uint32_t)blockDim.x;

    __shared__ struct vec_io_slot slots[GPT2_NVMF_GPU_IO_DEPTH_MAX];
    __shared__ struct nvmf_gpu_poll_parallel_state shared_poll_state;
    __shared__ int shared_poll_ret;
    __shared__ int shared_proto_mismatch;
    __shared__ int shared_err;
    __shared__ int shared_io_err;
    __shared__ unsigned int shared_batch;
    __shared__ unsigned int shared_completed;
    __shared__ uint64_t shared_M;
    __shared__ unsigned int shared_pool_depth;
    __shared__ uint32_t shared_ext_h1;

    if (tid == 0) {
        shared_err = 0;
        shared_io_err = 0;
        shared_M = (uint64_t)ns_idx;
        if (!ctx.gpu_rdma || !ctx.cmd_buf_arr || ctx.qsize == 0 || !ctx.slot_ring.recv_ring_head ||
            !ctx.slot_ring.recv_ring_tail || !ctx.req_state.req_by_cid || !ctx.req_state.slot_bind_cid)
            shared_err = -22;
        else if (ctx.data_buddy.block_size == 0 || ctx.data_buddy.l0_units == 0 || !ctx.data_buddy.base_addr ||
                 !ctx.data_buddy.bitmap_l0 || !ctx.data_buddy.bitmap_l1 || !ctx.data_buddy.bitmap_l2 ||
                 !ctx.data_buddy.alloc_order || !ctx.data_buddy.alloc_span_blocks)
            shared_err = -22;
    }
    __syncthreads();
    if (shared_err != 0) {
        if (tid == 0 && d_err)
            *d_err = shared_err;
        return;
    }

    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > GPT2_NVMF_GPU_IO_DEPTH_MAX)
        depth = GPT2_NVMF_GPU_IO_DEPTH_MAX;

    if (tid == 0) {
        shared_err = 0;
        shared_pool_depth = depth;
        uint32_t h1 = 0U;
        if (nvmf_gpu_register_ext_buf(&ctx, d_staging, blob_bytes, ext_rkey1, &h1) != 0) {
            shared_pool_depth = 0U;
            if (d_err)
                *d_err = -EINVAL;
            shared_err = -EINVAL;
        } else {
            shared_ext_h1 = h1;
        }
        for (unsigned int i = 0; i < depth; i++)
            slots[i].iovcnt = 0U;
    }
    __syncthreads();
    if (shared_err != 0 || shared_pool_depth == 0U)
        return;

    struct nvmf_gpu_io_opts opts;
    opts.flags = NVMF_GPU_IO_F_DEFER_COMMIT;
    opts.timing_slot_sum = NULL;
    opts.timing_validate_sum = NULL;
    opts.timing_get_buf_sum = NULL;
    opts.timing_build_sum = NULL;
    opts.timing_send_sum = NULL;
    opts.timing_count = NULL;

    while (shared_M < total_pages) {
        if (tid == 0) {
            shared_err = 0;
            shared_io_err = 0;
            uint64_t remain =
                (total_pages > shared_M) ? ((total_pages - 1ULL - shared_M) / (uint64_t)N + 1ULL) : 0ULL;
            unsigned int batch =
                (unsigned int)((remain > (uint64_t)depth) ? (uint64_t)depth : remain);
            if (batch > shared_pool_depth)
                batch = shared_pool_depth;
            shared_batch = batch;
            if (batch == 0U)
                shared_err = -EINVAL;
            shared_completed = 0U;
        }
        __syncthreads();
        if (shared_err != 0) {
            if (tid == 0)
                gpt2_read_ext_unreg(&ctx, shared_ext_h1);
            return;
        }

        for (unsigned int i = tid; i < shared_batch; i += bdim) {
            uint64_t Mi = shared_M + (uint64_t)i * (uint64_t)N;
            uint64_t local_page = Mi / (uint64_t)N;
            uint64_t page_in_ns = local_page * (uint64_t)(n_replica ? n_replica : 1U);
            uint64_t offset = page_in_ns * (uint64_t)page_size;

            slots[i].dst = d_staging + Mi * (uint64_t)page_size;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;

            slots[i].iov.iov_base = slots[i].dst;
            slots[i].iov.iov_len = page_size;
            slots[i].iovcnt = 1U;
            slots[i].ext_handle = (int)shared_ext_h1;
            opts.ext_handles = &slots[i].ext_handle;
            opts.num_ext_handles = 1;

            struct nvmf_gpu_req* req =
                nvmf_gpu_read_async(&ctx, nsid, slots[i].iov.iov_base, page_size, offset, &opts, vec_io_async_cb,
                                    (void*)&slots[i]);
            if (!req) {
                int e = -((int)(Mi & 0x7fffffffU) + 1000);
                (void)atomicCAS(&shared_err, 0, e);
                if (d_err)
                    (void)atomicCAS(d_err, 0, e);
            }
        }
        __syncthreads();
        if (tid == 0 && shared_err == 0) {
            int cret = nvmf_gpu_channel_io_commit(&ctx);
            if (cret != 0) {
                if (d_err)
                    *d_err = cret;
                shared_err = cret;
            }
        }
        __syncthreads();
        if (shared_err != 0) {
            if (tid == 0)
                gpt2_read_ext_unreg(&ctx, shared_ext_h1);
            return;
        }

        while (shared_completed < shared_batch) {
            if (tid == 0) {
                shared_proto_mismatch = 0;
                shared_poll_state.proto_mismatch = &shared_proto_mismatch;
                shared_poll_ret = nvmf_gpu_poll_begin(&ctx, &shared_poll_state);
            }
            __syncthreads();
            if (shared_poll_ret == 0 && shared_poll_state.num_ops > 0) {
                for (uint32_t i = tid; i < shared_poll_state.num_ops; i += bdim)
                    nvmf_gpu_poll_dispatch_one(&ctx, &shared_poll_state, i);
            }
            __syncthreads();
            if (tid == 0 && shared_poll_ret == 0 && shared_poll_state.num_ops > 0)
                shared_poll_ret = nvmf_gpu_poll_commit(&ctx, &shared_poll_state);
            __syncthreads();

            if (shared_poll_ret != 0 && shared_poll_ret != -EBUSY) {
                if (tid == 0) {
                    if (d_err)
                        *d_err = shared_poll_ret;
                    shared_err = shared_poll_ret;
                }
            } else if (shared_poll_ret == 0) {
                for (unsigned int i = tid; i < shared_batch; i += bdim) {
                    if (slots[i].cb.done && !slots[i].cb.handled) {
                        slots[i].cb.handled = 1;
                        if (slots[i].cb.status != 0) {
                            int e = -(int)slots[i].cb.status - 3000;
                            (void)atomicCAS(&shared_io_err, 0, e);
                        }
                        atomicAdd(&shared_completed, 1U);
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
            if (shared_err != 0) {
                if (tid == 0)
                    gpt2_read_ext_unreg(&ctx, shared_ext_h1);
                return;
            }
        }

        if (tid == 0)
            shared_M += (uint64_t)shared_batch * (uint64_t)N;
        __syncthreads();
    }

    if (tid == 0) {
        if (d_err)
            *d_err = 0;
        gpt2_read_ext_unreg(&ctx, shared_ext_h1);
    }
}

static int read_file_to_string(const char* path, char** out_buf, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "open %s: %s\n", path, strerror(errno));
        return -errno;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -EIO;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        return -EIO;
    }
    rewind(f);
    char* b = (char*)malloc((size_t)sz + 1);
    if (!b) {
        fclose(f);
        return -ENOMEM;
    }
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) {
        free(b);
        fclose(f);
        return -EIO;
    }
    fclose(f);
    b[(size_t)sz] = '\0';
    *out_buf = b;
    *out_len = (size_t)sz;
    return 0;
}

static uint64_t parse_json_uint64(const char* json, const char* key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(json, pattern);
    if (!p)
        return 0;
    p = strchr(p, ':');
    if (!p)
        return 0;
    p++;
    while (*p && (isspace((unsigned char)*p) || *p == '\"'))
        p++;
    return strtoull(p, NULL, 10);
}

static uint32_t parse_json_uint32_optional(const char* json, const char* key) {
    return (uint32_t)parse_json_uint64(json, key);
}

static int gpt2_apply_gpu_transport_options(nvmf_options_t options, unsigned int page_size, unsigned int iodepth) {
    if (nvmf_options_set_gpu_data_buddy_block_size(options, page_size) != 0) {
        fprintf(stderr, "nvmf_options_set_gpu_data_buddy_block_size failed\n");
        return -1;
    }
    unsigned int bb = iodepth + 16U;
    if (bb < 64U)
        bb = 64U;
    if (nvmf_options_set_gpu_data_buddy_blocks(options, bb) != 0) {
        fprintf(stderr, "nvmf_options_set_gpu_data_buddy_blocks failed\n");
        return -1;
    }
    char gpu_pcie_buf[64] = {0};
    const char* gpu_pcie = g_gpt2_nvmf_load_config.gpu_pcie;
    if (gpu_pcie && gpu_pcie[0]) {
        nvmf_options_set_gpu_pcie_addr(options, gpu_pcie);
    } else if (nvmf_get_gpu_pcie_addr_from_cuda(gpu_pcie_buf, sizeof(gpu_pcie_buf)) == 0) {
        nvmf_options_set_gpu_pcie_addr(options, gpu_pcie_buf);
    } else {
        fprintf(stderr, "GPU PCIe address required (--gpu-pcie or CUDA device)\n");
        return -1;
    }
    return 0;
}

}  // namespace

void gpt2_build_from_checkpoint_nvmf(GPT2* model, const char* meta_json_path, int weight_init) {
    g_last_model_load_pure_io_seconds = 0.0;
    if (PRECISION_MODE == PRECISION_FP16) {
        fprintf(stderr, "gpt2_build_from_checkpoint_nvmf: fp16 not supported\n");
        exit(EXIT_FAILURE);
    }

    uint64_t raw_size_chk = 0;
    int version = 0;
    int model_header[256];

    char* meta_str = NULL;
    size_t meta_len = 0;
    if (read_file_to_string(meta_json_path, &meta_str, &meta_len) != 0) {
        fprintf(stderr, "failed to read meta json %s\n", meta_json_path);
        exit(EXIT_FAILURE);
    }

    uint64_t padded_size = parse_json_uint64(meta_str, "padded_size");
    uint64_t raw_size = parse_json_uint64(meta_str, "raw_size");
    uint32_t page_size = (uint32_t)parse_json_uint64(meta_str, "page_size");
    if (page_size == 0)
        page_size = 4096;
    uint32_t expected_ns = parse_json_uint32_optional(meta_str, "expected_ns_count");

    free(meta_str);

    if (padded_size == 0 || (padded_size % page_size) != 0) {
        fprintf(stderr, "invalid padded_size=%" PRIu64 " (page_size=%u)\n", padded_size, page_size);
        exit(EXIT_FAILURE);
    }

    const char* transport = g_gpt2_nvmf_load_config.transport ? g_gpt2_nvmf_load_config.transport : "rdma";
    const char* traddr = g_gpt2_nvmf_load_config.traddr;
    const char* trsvcid = g_gpt2_nvmf_load_config.trsvcid;
    const char* nqn = g_gpt2_nvmf_load_config.nqn;
    if (!traddr || !trsvcid || !nqn) {
        fprintf(stderr, "gpt2_build_from_checkpoint_nvmf: set traddr, trsvcid, nqn in g_gpt2_nvmf_load_config\n");
        exit(EXIT_FAILURE);
    }

    unsigned int iodepth = g_gpt2_nvmf_load_config.iodepth ? g_gpt2_nvmf_load_config.iodepth : 32U;
    if (iodepth > GPT2_NVMF_IO_DEPTH_MAX)
        iodepth = GPT2_NVMF_IO_DEPTH_MAX;
    unsigned int iodepth_gpu = iodepth;
    if (iodepth_gpu > GPT2_NVMF_GPU_IO_DEPTH_MAX)
        iodepth_gpu = GPT2_NVMF_GPU_IO_DEPTH_MAX;
    unsigned int n_replica = g_gpt2_nvmf_load_config.replica ? g_gpt2_nvmf_load_config.replica : 1U;

    cudaCheck(cudaSetDevice(g_gpt2_nvmf_load_config.gpu_device));

    nvmf_options_t options = nvmf_options_init();
    if (!options) {
        fprintf(stderr, "nvmf_options_init failed\n");
        exit(EXIT_FAILURE);
    }
    int mret = nvmf_options_set_transport(options, transport);
    mret |= nvmf_options_set_traddr(options, traddr);
    mret |= nvmf_options_set_trsvcid(options, trsvcid);
    mret |= nvmf_options_set_trnqn(options, nqn);
    if (mret) {
        fprintf(stderr, "nvmf_options_set failed\n");
        nvmf_options_free(options);
        exit(EXIT_FAILURE);
    }
    if (gpt2_apply_gpu_transport_options(options, page_size, iodepth_gpu) != 0) {
        nvmf_options_free(options);
        exit(EXIT_FAILURE);
    }
    nvmf_options_set_kato(options, 3000);
    nvmf_options_set_max_channels(options, NVMF_DEF_MAX_CHANNELS);
    if (g_gpt2_nvmf_load_config.ib_dev && g_gpt2_nvmf_load_config.ib_dev[0])
        nvmf_options_set_ib_dev_name(options, g_gpt2_nvmf_load_config.ib_dev);

    nvmf_ctrl_t ctrl = nvmf_ctrl_create(options);
    if (!ctrl) {
        fprintf(stderr, "nvmf_ctrl_create failed\n");
        nvmf_options_free(options);
        exit(EXIT_FAILURE);
    }

    unsigned int n_ns = 0;
    struct ns_info* nss = NULL;
    {
        unsigned int discovered = nvmf_ns_count(ctrl);
        nss = (struct ns_info*)calloc(discovered, sizeof(*nss));
        if (!nss) {
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            exit(EXIT_FAILURE);
        }
        unsigned int w = 0;
        for (unsigned int i = 0; i < discovered; i++) {
            unsigned int nsid = nvmf_ns_nsid(ctrl, i);
            if (!nsid)
                continue;
            unsigned char lbads = nvmf_ns_lbads(ctrl, nsid);
            unsigned long nsze = nvmf_ns_nsze(ctrl, nsid);
            if (!lbads || !nsze)
                continue;
            unsigned int lba_bytes = (1U << lbads);
            if (page_size % lba_bytes != 0) {
                fprintf(stderr, "nsid %u: page_size %u not multiple of LBA %u\n", nsid, page_size, lba_bytes);
                free(nss);
                nvmf_ctrl_release(ctrl);
                nvmf_options_free(options);
                exit(EXIT_FAILURE);
            }
            unsigned long long cap = (unsigned long long)nsze << lbads;
            nss[w].nsid = nsid;
            nss[w].capacity_bytes = cap;
            w++;
        }
        n_ns = w;
    }

    if (n_ns == 0) {
        fprintf(stderr, "no usable namespaces\n");
        free(nss);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        exit(EXIT_FAILURE);
    }

    if (n_ns > NVMF_DEF_MAX_CHANNELS) {
        nvmf_ctrl_release(ctrl);
        ctrl = NULL;
        nvmf_options_set_max_channels(options, n_ns);
        ctrl = nvmf_ctrl_create(options);
        if (!ctrl) {
            fprintf(stderr, "nvmf_ctrl_create failed (max_channels=%u)\n", n_ns);
            free(nss);
            nvmf_options_free(options);
            exit(EXIT_FAILURE);
        }
        free(nss);
        nss = NULL;
        {
            unsigned int discovered = nvmf_ns_count(ctrl);
            nss = (struct ns_info*)calloc(discovered, sizeof(*nss));
            if (!nss) {
                nvmf_ctrl_release(ctrl);
                nvmf_options_free(options);
                exit(EXIT_FAILURE);
            }
            unsigned int w = 0;
            for (unsigned int i = 0; i < discovered; i++) {
                unsigned int nsid = nvmf_ns_nsid(ctrl, i);
                if (!nsid)
                    continue;
                unsigned char lbads = nvmf_ns_lbads(ctrl, nsid);
                unsigned long nsze = nvmf_ns_nsze(ctrl, nsid);
                if (!lbads || !nsze)
                    continue;
                unsigned int lba_bytes = (1U << lbads);
                if (page_size % lba_bytes != 0) {
                    fprintf(stderr, "nsid %u: page_size %u not multiple of LBA %u\n", nsid, page_size, lba_bytes);
                    free(nss);
                    nvmf_ctrl_release(ctrl);
                    nvmf_options_free(options);
                    exit(EXIT_FAILURE);
                }
                unsigned long long cap = (unsigned long long)nsze << lbads;
                nss[w].nsid = nsid;
                nss[w].capacity_bytes = cap;
                w++;
            }
            n_ns = w;
        }
    }

    if (expected_ns != 0 && expected_ns != n_ns) {
        fprintf(stderr, "expected_ns_count %u != discovered %u\n", expected_ns, n_ns);
        free(nss);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        exit(EXIT_FAILURE);
    }

    uint64_t total_pages = padded_size / (uint64_t)page_size;
    {
        uint64_t p;
        for (p = 0; p < total_pages; p++) {
            unsigned int ns_idx = (unsigned int)(p % (uint64_t)n_ns);
            uint64_t local_page = p / (uint64_t)n_ns;
            unsigned long long page_in_ns =
                (unsigned long long)local_page * (unsigned long long)n_replica + 0ULL;
            unsigned long long offset = page_in_ns * (unsigned long long)page_size;
            unsigned long long end = offset + (unsigned long long)page_size;
            if (end > nss[ns_idx].capacity_bytes) {
                fprintf(stderr,
                        "logical page %" PRIu64 " exceeds ns capacity (ns_idx=%u end=%llu cap=%llu)\n",
                        p, ns_idx, end, nss[ns_idx].capacity_bytes);
                free(nss);
                nvmf_ctrl_release(ctrl);
                nvmf_options_free(options);
                exit(EXIT_FAILURE);
            }
        }
    }

    unsigned int* nsids = (unsigned int*)calloc(n_ns, sizeof(unsigned int));
    nvmf_channel_t* ch = (nvmf_channel_t*)calloc(n_ns, sizeof(nvmf_channel_t));
    struct nvmf_gpu_channel_desc* h_ctx =
        (struct nvmf_gpu_channel_desc*)calloc(n_ns, sizeof(struct nvmf_gpu_channel_desc));
    cudaStream_t* streams = (cudaStream_t*)calloc(n_ns, sizeof(cudaStream_t));
    nvmf_gpu_ext_buf_t* ext_buf = (nvmf_gpu_ext_buf_t*)calloc(n_ns, sizeof(nvmf_gpu_ext_buf_t));
    uint32_t* host_rkey = (uint32_t*)calloc(n_ns, sizeof(uint32_t));
    int* d_read_errs = NULL;

    if (!nsids || !ch || !h_ctx || !streams || !ext_buf || !host_rkey) {
        free(nsids);
        free(ch);
        free(h_ctx);
        free(streams);
        free(ext_buf);
        free(host_rkey);
        free(nss);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        exit(EXIT_FAILURE);
    }

    for (unsigned int i = 0; i < n_ns; i++)
        nsids[i] = nss[i].nsid;

    uint8_t* d_staging = NULL;
    cudaEvent_t io_start = nullptr;
    cudaEvent_t io_stop = nullptr;
    cudaCheck(cudaMalloc((void**)&d_staging, padded_size));
    cudaCheck(cudaMemset(d_staging, 0, padded_size));
    cudaCheck(cudaMalloc((void**)&d_read_errs, sizeof(int) * (size_t)n_ns));
    cudaCheck(cudaMemset(d_read_errs, 0, sizeof(int) * (size_t)n_ns));

    unsigned int n_ch_ready = 0;
    unsigned int n_ext_reg = 0;
    for (unsigned int k = 0; k < n_ns; k++) {
        ch[k] = nvmf_channel_create_gpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_gpu failed for channel %u\n", k);
            goto fail_after_alloc;
        }
        if (nvmf_gpu_get_channel_desc(ch[k], &h_ctx[k]) != 0) {
            fprintf(stderr, "nvmf_gpu_get_channel_desc failed for channel %u\n", k);
            nvmf_channel_destroy(ch[k]);
            ch[k] = NULL;
            goto fail_after_alloc;
        }
        cudaCheck(cudaStreamCreate(&streams[k]));
        n_ch_ready++;
    }

    for (unsigned int k = 0; k < n_ns; k++) {
        if (nvmf_gpu_ext_buf_register_ptr(ch[k], d_staging, padded_size, &host_rkey[k], &ext_buf[k]) != 0) {
            fprintf(stderr, "nvmf_gpu_ext_buf_register_ptr failed for channel %u\n", k);
            goto fail_after_alloc;
        }
        n_ext_reg++;
    }

    cudaCheck(cudaEventCreate(&io_start));
    cudaCheck(cudaEventCreate(&io_stop));
    cudaCheck(cudaEventRecord(io_start));
    {
        unsigned int tpb = iodepth_gpu;
        if (tpb > GPT2_NVMF_POLL_THREADS_MAX)
            tpb = GPT2_NVMF_POLL_THREADS_MAX;
        if (tpb < 1U)
            tpb = 1U;
        for (unsigned int k = 0; k < n_ns; k++) {
            gpt2_striped_read_ns_kernel<<<1, tpb, 0, streams[k]>>>(
                h_ctx[k], d_staging, nsids[k], k, n_ns, total_pages, page_size, n_replica, iodepth_gpu,
                d_read_errs + k,
                (uint64_t)padded_size, host_rkey[k]);
        }
    }
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaEventRecord(io_stop));
    cudaCheck(cudaEventSynchronize(io_stop));
    {
        float io_ms = 0.0f;
        cudaCheck(cudaEventElapsedTime(&io_ms, io_start, io_stop));
        g_last_model_load_pure_io_seconds = (double)io_ms / 1000.0;
    }
    cudaCheck(cudaEventDestroy(io_start));
    cudaCheck(cudaEventDestroy(io_stop));

    {
        int* h_errs = (int*)malloc(sizeof(int) * (size_t)n_ns);
        if (!h_errs) {
            fprintf(stderr, "malloc h_errs failed\n");
            goto fail_after_alloc;
        }
        cudaCheck(cudaMemcpy(h_errs, d_read_errs, sizeof(int) * (size_t)n_ns, cudaMemcpyDeviceToHost));
        for (unsigned int k = 0; k < n_ns; k++) {
            if (h_errs[k] != 0) {
                fprintf(stderr, "gpt2_striped_read_ns_kernel failed (channel %u): %d\n", k, h_errs[k]);
                free(h_errs);
                goto fail_after_alloc;
            }
        }
        free(h_errs);
    }

    cudaFree(d_read_errs);
    d_read_errs = NULL;

    for (unsigned int k = 0; k < n_ns; k++) {
        nvmf_gpu_ext_buf_destroy(ext_buf[k]);
        cudaStreamDestroy(streams[k]);
        nvmf_channel_destroy(ch[k]);
    }

    free(ext_buf);
    free(host_rkey);
    free(streams);
    free(h_ctx);
    free(ch);
    free(nsids);
    free(nss);
    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);

    raw_size_chk = raw_size;
    if (raw_size_chk != 0 && padded_size < raw_size_chk) {
        fprintf(stderr, "meta inconsistent: padded < raw_size\n");
        cudaFree(d_staging);
        exit(EXIT_FAILURE);
    }

    cudaCheck(cudaMemcpy(model_header, d_staging, sizeof(model_header), cudaMemcpyDeviceToHost));

    if (model_header[0] != 20240326) {
        fprintf(stderr, "Bad magic model blob\n");
        cudaFree(d_staging);
        exit(EXIT_FAILURE);
    }
    version = model_header[1];
    if (!(version == 3 || version == 5)) {
        fprintf(stderr, "Bad version in model file\n");
        cudaFree(d_staging);
        exit(EXIT_FAILURE);
    }

    if (weight_init) {
        if (PRECISION_MODE == PRECISION_BF16 && version != 5) {
            fprintf(stderr, "BF16 build but model is not bf16 (version!=5)\n");
            cudaFree(d_staging);
            exit(EXIT_FAILURE);
        }
        if (PRECISION_MODE == PRECISION_FP32 && version != 3) {
            fprintf(stderr, "FP32 build but model is not fp32 (version!=3)\n");
            cudaFree(d_staging);
            exit(EXIT_FAILURE);
        }
    }

    model->config.max_seq_len = model_header[2];
    model->config.vocab_size = model_header[3];
    model->config.num_layers = model_header[4];
    model->config.num_heads = model_header[5];
    model->config.channels = model_header[6];
    model->config.padded_vocab_size = model_header[7];

    gpt2_allocate_weights(model);

    if (weight_init) {
        assert(model->params_memory != NULL);
        size_t hdr = 256 * sizeof(int);
        if (hdr + model->num_parameters_bytes > padded_size) {
            fprintf(stderr, "model larger than padded blob (%zu + %zu > %" PRIu64 ")\n", hdr,
                    model->num_parameters_bytes, padded_size);
            cudaFree(d_staging);
            exit(EXIT_FAILURE);
        }
        cudaCheck(cudaMemcpy(model->params_memory, d_staging + hdr, model->num_parameters_bytes,
                             cudaMemcpyDeviceToDevice));
    }

    cudaFree(d_staging);

    cudaCheck(cudaDeviceSynchronize());
    return;

fail_after_alloc:
    if (io_start)
        cudaEventDestroy(io_start);
    if (io_stop)
        cudaEventDestroy(io_stop);
    if (d_read_errs)
        cudaFree(d_read_errs);
    for (unsigned int k = 0; k < n_ext_reg; k++)
        nvmf_gpu_ext_buf_destroy(ext_buf[k]);
    for (unsigned int k = 0; k < n_ch_ready; k++) {
        if (streams && streams[k])
            cudaStreamDestroy(streams[k]);
        if (ch && ch[k])
            nvmf_channel_destroy(ch[k]);
    }
    cudaFree(d_staging);
    free(ext_buf);
    free(host_rkey);
    free(streams);
    free(h_ctx);
    free(ch);
    free(nsids);
    free(nss);
    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);
    exit(EXIT_FAILURE);
}

double gpt2_get_last_model_load_pure_io_seconds(void) {
    return g_last_model_load_pure_io_seconds;
}
