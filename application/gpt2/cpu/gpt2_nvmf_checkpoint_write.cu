/*
 * Striped NVMf write of training checkpoint: model || state (same layout as local .bin files), 4K-padded,
 * base offset per NS from GPT2_NVMF_CHECKPOINT_BASE_OFFSET_BYTES. Mirrors matmul_cpu.cu write path.
 */

#include "gpt2_nvmf_model_load.h"

#include "gpt2_train_types.h"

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

static int gpt2_striped_write_ns_cpu(nvmf_channel_t ch, struct vec_cpu_slot* slots, unsigned int nsid,
                                     unsigned int ns_idx, unsigned int N, uint64_t total_pages, unsigned int page_size,
                                     uint64_t base_offset_bytes, unsigned int iodepth, int use_direct, int* io_err,
                                     uint8_t* d_blob) {
    unsigned long M = (unsigned long)ns_idx;
    unsigned int depth = iodepth ? iodepth : 1U;
    if (depth > GPT2_NVMF_IO_DEPTH_MAX)
        depth = GPT2_NVMF_IO_DEPTH_MAX;

    while (M < (unsigned long)total_pages) {
        unsigned long limit = (unsigned long)total_pages;
        unsigned long span = (limit > M) ? (limit - M) : 0UL;
        unsigned long remain = (span + (unsigned long)N - 1UL) / (unsigned long)N;
        unsigned int batch = (unsigned int)((remain > (unsigned long)depth) ? (unsigned long)depth : remain);
        if (batch == 0U)
            return -EINVAL;

        for (unsigned int i = 0; i < batch; i++) {
            unsigned long Mi = M + (unsigned long)i * (unsigned long)N;
            unsigned long page_in_ns = Mi / (unsigned long)N;
            unsigned long offset = (unsigned long)base_offset_bytes + page_in_ns * (unsigned long)page_size;
            uint8_t* gpu_ptr = d_blob + Mi * (unsigned long)page_size;
            int flags;

            slots[i].cb.done = 0;
            slots[i].cb.status = 0;
            slots[i].cb.handled = 0;
            slots[i].req = NULL;
            slots[i].gpu_buf = gpu_ptr;
            slots[i].len = (size_t)page_size;
            slots[i].is_write = 1;
            slots[i].iov.iov_len = page_size;

            if (use_direct) {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = NVMF_MEM_REGISTERED;
                cudaCheck(cudaMemcpy(slots[i].iov.iov_base, gpu_ptr, slots[i].len, cudaMemcpyDeviceToDevice));
            } else {
                slots[i].iov.iov_base = slots[i].host_buf;
                flags = slots[i].host_registered ? NVMF_MEM_REGISTERED : 0;
                cudaCheck(cudaMemcpy(slots[i].iov.iov_base, gpu_ptr, slots[i].len, cudaMemcpyDeviceToHost));
            }

            slots[i].req = nvmf_cpu_write_async(ch, nsid, &slots[i].iov, 1, offset, flags, vec_io_async_cb,
                                                (void*)&slots[i]);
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

static void free_all_slots(struct vec_cpu_slot** slots, nvmf_channel_t* ch, unsigned int n_ns, unsigned int iodepth,
                           int use_direct) {
    if (!slots)
        return;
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

}  // namespace

extern "C" void gpt2_write_checkpoint_nvmf(const char* meta_json_path, int step, GPT2* model, DataLoader* loader) {
    if (PRECISION_MODE == PRECISION_FP16) {
        fprintf(stderr, "gpt2_write_checkpoint_nvmf: fp16 not supported\n");
        exit(EXIT_FAILURE);
    }

    char* meta_str = NULL;
    size_t meta_len = 0;
    if (read_file_to_string(meta_json_path, &meta_str, &meta_len) != 0) {
        fprintf(stderr, "failed to read meta json %s\n", meta_json_path);
        exit(EXIT_FAILURE);
    }

    uint32_t page_size = (uint32_t)parse_json_uint64(meta_str, "page_size");
    if (page_size == 0)
        page_size = GPT2_NVMF_CHECKPOINT_PAGE_BYTES;
    uint32_t expected_ns = parse_json_uint32_optional(meta_str, "expected_ns_count");

    free(meta_str);

    const char* transport = g_gpt2_nvmf_load_config.transport ? g_gpt2_nvmf_load_config.transport : "rdma";
    const char* traddr = g_gpt2_nvmf_load_config.traddr;
    const char* trsvcid = g_gpt2_nvmf_load_config.trsvcid;
    const char* nqn = g_gpt2_nvmf_load_config.nqn;
    if (!traddr || !trsvcid || !nqn) {
        fprintf(stderr, "gpt2_write_checkpoint_nvmf: set traddr, trsvcid, nqn in g_gpt2_nvmf_load_config\n");
        exit(EXIT_FAILURE);
    }

    unsigned int iodepth = g_gpt2_nvmf_load_config.iodepth ? g_gpt2_nvmf_load_config.iodepth : 32U;
    if (iodepth > GPT2_NVMF_IO_DEPTH_MAX)
        iodepth = GPT2_NVMF_IO_DEPTH_MAX;
    int use_direct = g_gpt2_nvmf_load_config.use_direct;
    cudaCheck(cudaSetDevice(g_gpt2_nvmf_load_config.gpu_device));

    const size_t hdr_model = 256u * sizeof(int);
    const size_t hdr_state = 256u * sizeof(int);
    size_t shard_bytes = model->num_parameters * sizeof(float);
    int state_parts = 2 + (model->use_master_weights ? 1 : 0);
    size_t state_body_bytes = shard_bytes * (size_t)state_parts;
    size_t shuffle_tail = 0;
    if (loader->should_shuffle) {
        shuffle_tail = sizeof(size_t) + loader->num_samples * sizeof(int) + sizeof(mt19937_state);
    }

    size_t raw_total = hdr_model + model->num_parameters_bytes + hdr_state + state_body_bytes + shuffle_tail;
    uint64_t padded_size = (uint64_t)((raw_total + (size_t)page_size - 1) / (size_t)page_size * (size_t)page_size);
    if (padded_size == 0) {
        fprintf(stderr, "gpt2_write_checkpoint_nvmf: empty checkpoint\n");
        exit(EXIT_FAILURE);
    }

    uint8_t* d_blob = NULL;
    cudaCheck(cudaMalloc((void**)&d_blob, padded_size));
    cudaCheck(cudaMemset(d_blob, 0, padded_size));

    int model_header[256];
    memset(model_header, 0, sizeof(model_header));
    model_header[0] = 20240326;
    assert(PRECISION_MODE == PRECISION_FP32 || PRECISION_MODE == PRECISION_BF16);
    model_header[1] = PRECISION_MODE == PRECISION_FP32 ? 3 : 5;
    model_header[2] = model->config.max_seq_len;
    model_header[3] = model->config.vocab_size;
    model_header[4] = model->config.num_layers;
    model_header[5] = model->config.num_heads;
    model_header[6] = model->config.channels;
    model_header[7] = model->config.padded_vocab_size;
    cudaCheck(cudaMemcpy(d_blob, model_header, sizeof(model_header), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_blob + hdr_model, model->params_memory, model->num_parameters_bytes, cudaMemcpyDeviceToDevice));

    size_t state_off = hdr_model + model->num_parameters_bytes;
    int state_header[256];
    memset(state_header, 0, sizeof(state_header));
    state_header[0] = 20240527;
    state_header[1] = 2;
    state_header[2] = 1;
    state_header[3] = 0;
    state_header[4] = model->use_master_weights;
    state_header[5] = loader->should_shuffle;
    state_header[10] = step;
    *((unsigned long long*)&state_header[20]) = model->rng_state;
    *((unsigned long long*)&state_header[22]) = model->rng_state_last_update;
    *((size_t*)&state_header[30]) = 0;
    *((size_t*)&state_header[32]) = loader->current_sample_idx;
    cudaCheck(cudaMemcpy(d_blob + state_off, state_header, sizeof(state_header), cudaMemcpyHostToDevice));

    assert(model->state_contiguous_gpu != nullptr);
    char* pack = (char*)model->state_contiguous_gpu;
    cudaCheck(cudaMemcpy(pack, model->m_memory, shard_bytes, cudaMemcpyDeviceToDevice));
    cudaCheck(cudaMemcpy(pack + shard_bytes, model->v_memory, shard_bytes, cudaMemcpyDeviceToDevice));
    size_t total_state_bytes = shard_bytes * 2;
    if (model->use_master_weights) {
        assert(model->master_weights != nullptr);
        cudaCheck(cudaMemcpy(pack + 2 * shard_bytes, model->master_weights, shard_bytes, cudaMemcpyDeviceToDevice));
        total_state_bytes += shard_bytes;
    }
    cudaCheck(cudaDeviceSynchronize());
    size_t state_body_off = state_off + hdr_state;
    cudaCheck(cudaMemcpy(d_blob + state_body_off, model->state_contiguous_gpu, total_state_bytes, cudaMemcpyDeviceToDevice));

    if (loader->should_shuffle) {
        size_t sh_off = state_body_off + total_state_bytes;
        cudaCheck(cudaMemcpy(d_blob + sh_off, &loader->num_samples, sizeof(size_t), cudaMemcpyHostToDevice));
        cudaCheck(
            cudaMemcpy(d_blob + sh_off + sizeof(size_t), loader->sample_indices, loader->num_samples * sizeof(int),
                       cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(d_blob + sh_off + sizeof(size_t) + loader->num_samples * sizeof(int), &loader->shuffle_rng,
                             sizeof(mt19937_state), cudaMemcpyHostToDevice));
    }

    cudaCheck(cudaDeviceSynchronize());

    nvmf_options_t options = nvmf_options_init();
    if (!options) {
        fprintf(stderr, "nvmf_options_init failed\n");
        cudaFree(d_blob);
        exit(EXIT_FAILURE);
    }
    int mret = nvmf_options_set_transport(options, transport);
    mret |= nvmf_options_set_traddr(options, traddr);
    mret |= nvmf_options_set_trsvcid(options, trsvcid);
    mret |= nvmf_options_set_trnqn(options, nqn);
    if (mret) {
        fprintf(stderr, "nvmf_options_set failed\n");
        nvmf_options_free(options);
        cudaFree(d_blob);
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
        cudaFree(d_blob);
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
            cudaFree(d_blob);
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
                cudaFree(d_blob);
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
        cudaFree(d_blob);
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
            cudaFree(d_blob);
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
                cudaFree(d_blob);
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
                    cudaFree(d_blob);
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
        cudaFree(d_blob);
        exit(EXIT_FAILURE);
    }

    uint64_t total_pages = padded_size / (uint64_t)page_size;
    const uint64_t base_off = GPT2_NVMF_CHECKPOINT_BASE_OFFSET_BYTES;
    {
        uint64_t p;
        for (p = 0; p < total_pages; p++) {
            unsigned int ns_idx = (unsigned int)(p % (uint64_t)n_ns);
            uint64_t local_page = p / (uint64_t)n_ns;
            unsigned long long offset = (unsigned long long)base_off + local_page * (unsigned long long)page_size;
            unsigned long long end = offset + (unsigned long long)page_size;
            if (end > nss[ns_idx].capacity_bytes) {
                fprintf(stderr,
                        "checkpoint logical page %" PRIu64 " exceeds ns capacity (ns_idx=%u end=%llu cap=%llu)\n", p,
                        ns_idx, end, nss[ns_idx].capacity_bytes);
                free(nss);
                nvmf_ctrl_release(ctrl);
                nvmf_options_free(options);
                cudaFree(d_blob);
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
        cudaFree(d_blob);
        exit(EXIT_FAILURE);
    }

    for (unsigned int i = 0; i < n_ns; i++)
        nsids[i] = nss[i].nsid;

    for (unsigned int k = 0; k < n_ns; k++) {
        ch[k] = nvmf_channel_create_cpu(ctrl);
        if (!ch[k]) {
            fprintf(stderr, "nvmf_channel_create_cpu failed for channel %u\n", k);
            for (unsigned int j = 0; j < k; j++)
                nvmf_channel_destroy(ch[j]);
            free(nsids);
            free(ch);
            free(slots);
            free(nss);
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            cudaFree(d_blob);
            exit(EXIT_FAILURE);
        }
    }

    for (unsigned int k = 0; k < n_ns; k++) {
        slots[k] = (struct vec_cpu_slot*)calloc(iodepth, sizeof(struct vec_cpu_slot));
        if (!slots[k]) {
            fprintf(stderr, "calloc slots failed\n");
            free_all_slots(slots, ch, n_ns, iodepth, use_direct);
            for (unsigned int j = 0; j < n_ns; j++)
                nvmf_channel_destroy(ch[j]);
            free(nsids);
            free(ch);
            free(slots);
            free(nss);
            nvmf_ctrl_release(ctrl);
            nvmf_options_free(options);
            cudaFree(d_blob);
            exit(EXIT_FAILURE);
        }
        for (unsigned int i = 0; i < iodepth; i++) {
            if (use_direct) {
                cudaCheck(cudaMalloc((void**)&slots[k][i].host_buf, page_size));
                slots[k][i].host_registered = 1;
                if (nvmf_mem_register(ch[k], slots[k][i].host_buf, page_size, &slots[k][i].mem_handle) != 0) {
                    fprintf(stderr, "nvmf_mem_register(slot gpu buf) failed for channel %u slot %u\n", k, i);
                    free_all_slots(slots, ch, n_ns, iodepth, use_direct);
                    for (unsigned int j = 0; j < n_ns; j++)
                        nvmf_channel_destroy(ch[j]);
                    free(nsids);
                    free(ch);
                    free(slots);
                    free(nss);
                    nvmf_ctrl_release(ctrl);
                    nvmf_options_free(options);
                    cudaFree(d_blob);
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
                    free_all_slots(slots, ch, n_ns, iodepth, use_direct);
                    for (unsigned int j = 0; j < n_ns; j++)
                        nvmf_channel_destroy(ch[j]);
                    free(nsids);
                    free(ch);
                    free(slots);
                    free(nss);
                    nvmf_ctrl_release(ctrl);
                    nvmf_options_free(options);
                    cudaFree(d_blob);
                    exit(EXIT_FAILURE);
                }
                slots[k][i].host_buf = (uint8_t*)buf;
            }
        }
    }

    printf("Writing NVMf checkpoint at step %d (padded %" PRIu64 " bytes, base offset %" PRIu64 ")\n", step,
           padded_size, base_off);

    int io_err = 0;
    for (unsigned int k = 0; k < n_ns; k++) {
        int err = 0;
        int rc = gpt2_striped_write_ns_cpu(ch[k], slots[k], nsids[k], k, n_ns, total_pages, page_size, base_off, iodepth,
                                           use_direct, &err, d_blob);
        if (rc != 0 || err != 0) {
            fprintf(stderr, "gpt2_striped_write_ns_cpu failed (channel %u): rc=%d err=%d\n", k, rc, err);
            io_err = 1;
            break;
        }
    }

    free_all_slots(slots, ch, n_ns, iodepth, use_direct);
    for (unsigned int k = 0; k < n_ns; k++) {
        if (ch[k])
            nvmf_channel_destroy(ch[k]);
    }

    free(slots);
    free(ch);
    free(nsids);
    free(nss);
    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);
    cudaFree(d_blob);

    if (io_err)
        exit(EXIT_FAILURE);
}
