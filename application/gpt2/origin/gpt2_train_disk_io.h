/*
 * Disk / GDS (cuFile) checkpoint I/O and related helpers.
 * Implementations live in gpt2_train_disk_io.cu — edit that file to change storage backends.
 */
#pragma once

#include "gpt2_train_types.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <sys/types.h>

#include "cufile.h"

void device_to_file(FILE* dest, void* src, size_t num_bytes, size_t buffer_size, cudaStream_t stream);
void file_to_device(void* dest, FILE* src, size_t num_bytes, size_t buffer_size, cudaStream_t stream);

size_t tensor_spec_nbytes(const TensorSpec& spec);
bool should_offload_tensor(int tensor_idx);

void gds_close_file(CUfileHandle_t cf_handle, int fd);
int gds_open_file(const char* filename);
CUfileHandle_t gds_register_file(int fd);
int gds_device_to_file(CUfileHandle_t cf_handle, void* dev_buffer, size_t io_size, off_t file_offset, off_t devBuf_offset);
int gds_file_to_device(CUfileHandle_t cf_handle, void* dev_buffer, size_t io_size, off_t file_offset, off_t devBuf_offset);

void gpt2_cuFileWrite_to_checkpoint(GPT2* model, const char* checkpoint_path);
void gpt2_build_from_checkpoint(GPT2* model, const char* checkpoint_path, bool weight_init = true);
void save_state(const char* filename, int step, GPT2* model, DataLoader* loader);
void write_checkpoint(const char* output_log_dir, int step, GPT2* model, DataLoader* train_loader,
                      int checkpoint_to_nvmf = 0, const char* nvmf_meta_json_path = nullptr);
void delete_checkpoint(const char* output_log_dir, int step, int checkpoint_to_nvmf = 0);

/* Byte sizes matching on-disk layout (for I/O accounting). */
size_t gpt2_model_checkpoint_file_bytes(const GPT2* model);
size_t gpt2_state_checkpoint_file_bytes(const GPT2* model, const DataLoader* loader);
size_t gpt2_one_checkpoint_total_bytes(const GPT2* model, const DataLoader* loader);
/* Total bytes written to NVMf target (4K-padded blob). */
size_t gpt2_one_checkpoint_total_bytes_padded(const GPT2* model, const DataLoader* loader);
