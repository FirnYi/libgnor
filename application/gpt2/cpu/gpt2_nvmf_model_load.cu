/*
 * Striped NVMf read of padded model blob (see bin_striped_write / prepare_gpt2_nvmf_model.py).
 *
 * I/O structure mirrors application/matmul/matmul_cpu.cu: vec_cpu_slot, vec_io_async_cb,
 * wait_and_handle_batch, one CPU channel per namespace, gpt2_striped_read_ns_cpu ~ matmul_read_ns_cpu.
 */

#include "gpt2_nvmf_model_load.h"

#include "gpt2_train_file_io.h"

#include <cassert>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

#include "libnvmf/nvmf.h"
#include "libnvmf/nvmf_cpu.h"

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

/* Same layout as matmul_cpu.cu / vectoradd_cpu.cu */
struct vec_async_cb {
    volatile int done;
    unsigned short status;
    int handled;
};

struct vec_cpu_slot {
    struct vec_async_cb cb;
    struct iovec iov;
    nvmf_req_t req;
    uint8_t* host_buf;
    uint8_t* gpu_buf;
    size_t len;
    int host_registered;
    nvmf_mem_handle_t mem_handle;
    int is_write;
};

struct ns_info {
    unsigned int nsid;
    unsigned long long capacity_bytes;
};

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

static void vec_io_async_cb(unsigned short status, void* opaque) {
    struct vec_cpu_slot* s = (struct vec_cpu_slot*)opaque;
    if (!s)
        return;
    s->cb.status = status;
    s->cb.done = 1;
}

/* Same control flow as matmul_cpu.cu wait_and_handle_batch */
static int wait_and_handle_batch(nvmf_channel_t ch, struct vec_cpu_slot* slots, unsigned int batch, int use_direct,
                                 int* io_err) {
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
                cudaCheck(cudaMemcpy(slots[i].gpu_buf, slots[i].iov.iov_base, slots[i].len,
                                     use_direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice));
            }
            if (slots[i].req) {
                nvmf_req_free(slots[i].req);
                slots[i].req = NULL;
            }
        }
    }

    return 0;
}

/*
 * Same striping as matmul_read_ns_cpu: logical index Mi = M + i*N maps to ns M%N at local page Mi/N.
 * Here total logical pages = total_pages; for channel ns_idx we iterate M = ns_idx, ns_idx+N, ... < total_pages.
 */
static int gpt2_striped_read_ns_cpu(nvmf_channel_t ch, struct vec_cpu_slot* slots, unsigned int nsid,
                                  unsigned int ns_idx, unsigned int N, uint64_t total_pages, unsigned int page_size,
                                  unsigned int iodepth, int use_direct, int* io_err, uint8_t* d_staging) {
    unsigned long M = (unsigned long)ns_idx;
    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > GPT2_NVMF_IO_DEPTH_MAX)
        depth = GPT2_NVMF_IO_DEPTH_MAX;

    while (M < total_pages) {
        unsigned long remain =
            (total_pages > M) ? ((total_pages - 1UL - M) / (unsigned long)N + 1UL) : 0UL;
        unsigned int batch = (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
        if (batch == 0U)
            return -EINVAL;

        for (unsigned int i = 0; i < batch; i++) {
            unsigned long Mi = M + (unsigned long)i * (unsigned long)N;
            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = page_in_ns * (unsigned long)page_size;
            uint8_t* gpu_ptr = d_staging + Mi * (unsigned long)page_size;
            int flags;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;
            slots[i].req = NULL;
            slots[i].gpu_buf = gpu_ptr;
            slots[i].len = (size_t)page_size;
            slots[i].is_write = 0;
            slots[i].iov.iov_len = page_size;
            if (use_direct) {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = NVMF_MEM_REGISTERED;
            } else {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = slots[i].host_registered ? NVMF_MEM_REGISTERED : 0;
            }

            slots[i].req = nvmf_cpu_read_async(ch, nsid, &slots[i].iov, 1, (unsigned long)offset, flags,
                                               vec_io_async_cb, (void*)&slots[i]);
            if (!slots[i].req)
                return -ENOMEM;
        }

        {
            int ret = wait_and_handle_batch(ch, slots, batch, use_direct, io_err);
            if (ret != 0)
                return ret;
        }
        if (*io_err != 0)
            return *io_err;
        M += (unsigned long)batch * (unsigned long)N;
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
    int use_direct = g_gpt2_nvmf_load_config.use_direct;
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
            unsigned long long offset = local_page * (unsigned long long)page_size;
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
    struct vec_cpu_slot** slots = (struct vec_cpu_slot**)calloc(n_ns, sizeof(struct vec_cpu_slot*));
    if (!nsids || !ch || !slots) {
        free(nsids);
        free(ch);
        free(slots);
        free(nss);
        nvmf_ctrl_release(ctrl);
        nvmf_options_free(options);
        exit(EXIT_FAILURE);
    }

    for (unsigned int i = 0; i < n_ns; i++)
        nsids[i] = nss[i].nsid;

    uint8_t* d_staging = NULL;
    cudaCheck(cudaMalloc((void**)&d_staging, padded_size));
    cudaCheck(cudaMemset(d_staging, 0, padded_size));

    for (unsigned int k = 0; k < n_ns; k++) {
        ch[k] = nvmf_channel_create_cpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_cpu failed for channel %u\n", k);
            cudaFree(d_staging);
            free(nsids);
            free(ch);
            free(slots);
            free(nss);
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            exit(EXIT_FAILURE);
        }
    }

    for (unsigned int k = 0; k < n_ns; k++) {
        slots[k] = (struct vec_cpu_slot*)calloc(iodepth, sizeof(struct vec_cpu_slot));
        if (!slots[k]) {
            fprintf(stderr, "calloc slots failed\n");
            cudaFree(d_staging);
            free(nsids);
            for (unsigned int j = 0; j < k; j++)
                free(slots[j]);
            free(ch);
            free(slots);
            free(nss);
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            exit(EXIT_FAILURE);
        }
        for (unsigned int i = 0; i < iodepth; i++) {
            if (use_direct) {
                cudaCheck(cudaMalloc((void**)&slots[k][i].host_buf, page_size));
                slots[k][i].host_registered = 1;
                if (nvmf_mem_register(ch[k], slots[k][i].host_buf, page_size, &slots[k][i].mem_handle) != 0) {
                    fprintf(stderr, "nvmf_mem_register(slot gpu buf) failed for channel %u slot %u\n", k, i);
                    cudaFree(d_staging);
                    free(nsids);
                    for (unsigned int kk = 0; kk <= k; kk++) {
                        if (!slots[kk])
                            continue;
                        for (unsigned int ii = 0; ii < iodepth; ii++) {
                            if (slots[kk][ii].host_buf && use_direct) {
                                if (slots[kk][ii].mem_handle)
                                    nvmf_mem_unregister(ch[kk], slots[kk][ii].mem_handle);
                                cudaFree(slots[kk][ii].host_buf);
                            }
                        }
                        free(slots[kk]);
                    }
                    free(ch);
                    free(slots);
                    free(nss);
                    nvmf_ctrl_release(ctrl);
                    nvmf_options_free(options);
                    exit(EXIT_FAILURE);
                }
            } else {
                void* buf = nvmf_mem_alloc(ch[k], page_size);
                if (buf) {
                    slots[k][i].host_registered = 1;
                } else {
                    buf = malloc(page_size);
                    slots[k][i].host_registered = 0;
                }
                if (!buf) {
                    fprintf(stderr, "buffer alloc failed\n");
                    cudaFree(d_staging);
                    free(nsids);
                    for (unsigned int kk = 0; kk <= k; kk++) {
                        if (!slots[kk])
                            continue;
                        for (unsigned int ii = 0; ii < (kk == k ? i : iodepth); ii++) {
                            if (!slots[kk][ii].host_buf)
                                continue;
                            if (slots[kk][ii].host_registered) {
                                if (use_direct) {
                                    if (slots[kk][ii].mem_handle)
                                        nvmf_mem_unregister(ch[kk], slots[kk][ii].mem_handle);
                                    cudaFree(slots[kk][ii].host_buf);
                                } else
                                    nvmf_mem_free(ch[kk], slots[kk][ii].host_buf);
                            } else
                                free(slots[kk][ii].host_buf);
                        }
                        free(slots[kk]);
                    }
                    free(ch);
                    free(slots);
                    free(nss);
                    nvmf_ctrl_release(ctrl);
                    nvmf_options_free(options);
                    exit(EXIT_FAILURE);
                }
                slots[k][i].host_buf = (uint8_t*)buf;
            }
        }
    }

    int io_err = 0;
    cudaEvent_t io_start = nullptr;
    cudaEvent_t io_stop = nullptr;
    cudaCheck(cudaEventCreate(&io_start));
    cudaCheck(cudaEventCreate(&io_stop));
    cudaCheck(cudaEventRecord(io_start));
    for (unsigned int k = 0; k < n_ns; k++) {
        int err = 0;
        int rc = gpt2_striped_read_ns_cpu(ch[k], slots[k], nsids[k], k, n_ns, total_pages, page_size, iodepth,
                                          use_direct, &err, d_staging);
        if (rc != 0 || err != 0) {
            fprintf(stderr, "gpt2_striped_read_ns_cpu failed (channel %u): rc=%d err=%d\n", k, rc, err);
            io_err = 1;
            break;
        }
    }
    cudaCheck(cudaEventRecord(io_stop));
    cudaCheck(cudaEventSynchronize(io_stop));
    {
        float io_ms = 0.0f;
        cudaCheck(cudaEventElapsedTime(&io_ms, io_start, io_stop));
        g_last_model_load_pure_io_seconds = (double)io_ms / 1000.0;
    }
    cudaCheck(cudaEventDestroy(io_start));
    cudaCheck(cudaEventDestroy(io_stop));

    if (slots) {
        for (unsigned int k = 0; k < n_ns; k++) {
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
                        if (ch[k] && slots[k][i].mem_handle)
                            nvmf_mem_unregister(ch[k], slots[k][i].mem_handle);
                        cudaFree(slots[k][i].host_buf);
                    } else if (ch[k]) {
                        nvmf_mem_free(ch[k], slots[k][i].host_buf);
                    }
                } else {
                    free(slots[k][i].host_buf);
                }
                slots[k][i].host_buf = NULL;
            }
            free(slots[k]);
        }
    }

    if (ch) {
        for (unsigned int k = 0; k < n_ns; k++) {
            if (ch[k])
                nvmf_channel_destroy(ch[k]);
        }
    }

    free(slots);
    free(ch);
    free(nsids);
    free(nss);
    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);

    if (io_err) {
        cudaFree(d_staging);
        exit(EXIT_FAILURE);
    }

    uint64_t raw_size_chk = raw_size;
    if (raw_size_chk != 0 && padded_size < raw_size_chk) {
        fprintf(stderr, "meta inconsistent: padded < raw_size\n");
        cudaFree(d_staging);
        exit(EXIT_FAILURE);
    }

    int model_header[256];
    cudaCheck(cudaMemcpy(model_header, d_staging, sizeof(model_header), cudaMemcpyDeviceToHost));

    if (model_header[0] != 20240326) {
        fprintf(stderr, "Bad magic model blob\n");
        cudaFree(d_staging);
        exit(EXIT_FAILURE);
    }
    int version = model_header[1];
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
}

double gpt2_get_last_model_load_pure_io_seconds(void) {
    return g_last_model_load_pure_io_seconds;
}
