/*
 * Load GPT-2 model checkpoint from libnvmf target (GPU path, striped 4K pages).
 * Connection parameters must be set in g_gpt2_nvmf_load_config before calling
 * gpt2_build_from_checkpoint_nvmf (typically from train_gpt2_nvmf_gpu main).
 */
#pragma once

#include "gpt2_train_types.h"

#include <stdint.h>

/* Striped checkpoint write region: per-NS LBA offset where logical page 0 of the checkpoint blob starts. */
#ifndef GPT2_NVMF_CHECKPOINT_BASE_OFFSET_BYTES
#define GPT2_NVMF_CHECKPOINT_BASE_OFFSET_BYTES (10ULL * 1024ULL * 1024ULL * 1024ULL)
#endif
#ifndef GPT2_NVMF_CHECKPOINT_PAGE_BYTES
#define GPT2_NVMF_CHECKPOINT_PAGE_BYTES 4096U
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Gpt2NvmfLoadConfig {
    const char* transport; /* default "rdma" */
    const char* traddr;
    const char* trsvcid;
    const char* nqn;
    const char* ib_dev; /* optional */
    unsigned int iodepth; /* default 32; GPU kernel clamps to GPT2_NVMF_GPU_IO_DEPTH_MAX */
    unsigned int replica; /* write replica count, default 1 */
    int use_direct;       /* unused on GPU path (CPU bounce/direct only) */
    int gpu_device;       /* cudaSetDevice index, default 0 */
    const char* gpu_pcie; /* optional PCI BDF for nvmf_options_set_gpu_pcie_addr; NULL = auto from CUDA */
} Gpt2NvmfLoadConfig;

extern Gpt2NvmfLoadConfig g_gpt2_nvmf_load_config;

void gpt2_build_from_checkpoint_nvmf(GPT2* model, const char* meta_json_path, int weight_init);
double gpt2_get_last_model_load_pure_io_seconds(void);

void gpt2_write_checkpoint_nvmf(const char* meta_json_path, int step, GPT2* model, DataLoader* loader);

#ifdef __cplusplus
}
#endif
