/*
 * GPT-2 training: checkpoint I/O, GDS (cuFile) helpers, and optional host-buffered device<->FILE copies.
 */

#include "gpt2_train_disk_io.h"

#include "gpt2_train_file_io.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#include <cuda_runtime.h>

extern void gpt2_allocate_weights(GPT2* model);

namespace {

inline void cuda_check(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] at %s:%d: %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
#define cudaCheck(err) cuda_check((err), __FILE__, __LINE__)

char filename_buffer[512];

}  // namespace

void device_to_file(FILE* dest, void* src, size_t num_bytes, size_t buffer_size, cudaStream_t stream) {
    char* buffer_space;
    cudaCheck(cudaMallocHost(&buffer_space, 2 * buffer_size));
    void* read_buffer = buffer_space;
    void* write_buffer = buffer_space + buffer_size;

    char* gpu_read_ptr = (char*)src;
    size_t copy_amount = std::min(buffer_size, num_bytes);
    cudaCheck(cudaMemcpyAsync(read_buffer, gpu_read_ptr, copy_amount, cudaMemcpyDeviceToHost, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    size_t rest_bytes = num_bytes - copy_amount;
    size_t write_buffer_size = copy_amount;
    gpu_read_ptr += copy_amount;

    std::swap(read_buffer, write_buffer);
    while (rest_bytes > 0) {
        copy_amount = std::min(buffer_size, rest_bytes);
        cudaCheck(cudaMemcpyAsync(read_buffer, gpu_read_ptr, copy_amount, cudaMemcpyDeviceToHost, stream));
        fwriteCheck(write_buffer, 1, write_buffer_size, dest);
        cudaCheck(cudaStreamSynchronize(stream));

        std::swap(read_buffer, write_buffer);
        rest_bytes -= copy_amount;
        write_buffer_size = copy_amount;
        gpu_read_ptr += copy_amount;
    }

    fwriteCheck(write_buffer, 1, write_buffer_size, dest);
    cudaCheck(cudaFreeHost(buffer_space));
}

void file_to_device(void* dest, FILE* src, size_t num_bytes, size_t buffer_size, cudaStream_t stream) {
    char* buffer_space;
    cudaCheck(cudaMallocHost(&buffer_space, 2 * buffer_size, cudaHostAllocWriteCombined));
    void* read_buffer = buffer_space;
    void* write_buffer = buffer_space + buffer_size;

    char* gpu_write_ptr = (char*)dest;
    size_t copy_amount = std::min(buffer_size, num_bytes);
    freadCheck(read_buffer, 1, copy_amount, src);

    size_t rest_bytes = num_bytes - copy_amount;
    size_t write_buffer_size = copy_amount;
    std::swap(read_buffer, write_buffer);

    while (rest_bytes > 0) {
        copy_amount = std::min(buffer_size, rest_bytes);
        cudaCheck(cudaMemcpyAsync(gpu_write_ptr, write_buffer, write_buffer_size, cudaMemcpyHostToDevice, stream));
        gpu_write_ptr += write_buffer_size;
        freadCheck(read_buffer, 1, copy_amount, src);
        cudaCheck(cudaStreamSynchronize(stream));

        std::swap(read_buffer, write_buffer);
        rest_bytes -= copy_amount;
        write_buffer_size = copy_amount;
    }

    cudaCheck(cudaMemcpyAsync(gpu_write_ptr, write_buffer, write_buffer_size, cudaMemcpyHostToDevice, stream));
    cudaCheck(cudaStreamSynchronize(stream));
    cudaCheck(cudaFreeHost(buffer_space));
}

size_t tensor_spec_nbytes(const TensorSpec& spec) {
    return spec.size * sizeof_dtype(spec.type);
}

bool should_offload_tensor(int tensor_idx) {
    return tensor_idx != 16 && tensor_idx != 18 && tensor_idx != 19 && tensor_idx != 20;
}

void gds_close_file(CUfileHandle_t cf_handle, int fd) {
    cuFileHandleDeregister(cf_handle);
    close(fd);
}

int gds_open_file(const char* filename) {
    int fd = open(filename, O_CREAT | O_RDWR | O_DIRECT, 0664);
    if (fd < 0) {
        printf("file open error\n");
        exit(EXIT_FAILURE);
    }
    return fd;
}

CUfileHandle_t gds_register_file(int fd) {
    CUfileDescr_t cf_descr;
    CUfileHandle_t fh{};
    memset((void*)&cf_descr, 0, sizeof(CUfileDescr_t));
    cf_descr.handle.fd = fd;
    cf_descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    CUfileError_t status = cuFileHandleRegister(&fh, &cf_descr);
    if (status.err != CU_FILE_SUCCESS) {
        printf("file register error\n");
        close(fd);
        exit(EXIT_FAILURE);
    }
    return fh;
}

int gds_device_to_file(CUfileHandle_t cf_handle, void* dev_buffer, size_t io_size, off_t file_offset, off_t devBuf_offset) {
    int ret = cuFileWrite(cf_handle, dev_buffer, io_size, file_offset, devBuf_offset);
    if (ret < 0) {
        printf("GDS write checkpoint to file failed\n");
        cuFileHandleDeregister(cf_handle);
        exit(EXIT_FAILURE);
    }
    return ret;
}

int gds_file_to_device(CUfileHandle_t cf_handle, void* dev_buffer, size_t io_size, off_t file_offset, off_t devBuf_offset) {
    int ret = cuFileRead(cf_handle, dev_buffer, io_size, file_offset, devBuf_offset);
    if (ret < 0) {
        printf("Read model's parameters from file failed\n");
        cuFileHandleDeregister(cf_handle);
        exit(EXIT_FAILURE);
    }
    return ret;
}

void gpt2_cuFileWrite_to_checkpoint(GPT2* model, const char* checkpoint_path) {
    printf("Writing model to %s\n", checkpoint_path);
    FILE* model_file = fopenCheck(checkpoint_path, "wb");

    int fd = gds_open_file(checkpoint_path);
    CUfileHandle_t cf_handle = gds_register_file(fd);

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
    fwriteCheck(model_header, sizeof(int), 256, model_file);
    gds_device_to_file(cf_handle, model->params_memory, model->num_parameters_bytes, sizeof(model_header), 0);
    gds_close_file(cf_handle, fd);
    fcloseCheck(model_file);
}

void gpt2_build_from_checkpoint(GPT2* model, const char* checkpoint_path, bool weight_init) {
    if (PRECISION_MODE == PRECISION_FP16) {
        fprintf(stderr, "build_from_checkpoint() does not support fp16 right now.\n");
        exit(EXIT_FAILURE);
    }

    FILE* model_file = fopenCheck(checkpoint_path, "rb");

    int fd = gds_open_file(checkpoint_path);
    CUfileHandle_t cf_handle = gds_register_file(fd);

    printf("register success\n");
    int model_header[256];
    freadCheck(model_header, sizeof(int), 256, model_file);
    if (model_header[0] != 20240326) {
        printf("Bad magic model file\n");
        exit(EXIT_FAILURE);
    }
    int version = model_header[1];
    if (!(version == 3 || version == 5)) {
        fprintf(stderr, "Bad version in model file\n");
        fprintf(stderr, "---> HINT: try to re-run `python train_gpt2.py`\n");
        exit(EXIT_FAILURE);
    }

    if (weight_init) {
        if (PRECISION_MODE == PRECISION_BF16 && version != 5) {
            fprintf(stderr, "Precision is configured as BF16 but model at %s is not.\n", checkpoint_path);
            fprintf(stderr, "---> HINT: are you sure you're loading a _bf16.bin file?\n");
            exit(EXIT_FAILURE);
        }
        if (PRECISION_MODE == PRECISION_FP32 && version != 3) {
            fprintf(stderr, "Precision is configured as FP32 but model at %s is not.\n", checkpoint_path);
            fprintf(stderr, "---> HINT: to turn on FP32 you have to compile like: `make train_gpt2cu PRECISION=FP32`\n");
            fprintf(stderr, "---> HINT: are you sure you're loading a .bin file without any _bf16 in the name?\n");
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
        gds_file_to_device(cf_handle, model->params_memory, model->num_parameters_bytes, sizeof(model_header), 0);
    }
    fcloseCheck(model_file);
    gds_close_file(cf_handle, fd);

    cudaCheck(cudaDeviceSynchronize());
}

void save_state(const char* filename, int step, GPT2* model, DataLoader* loader) {
    printf("Writing states to %s\n", filename);
    FILE* state_file = fopenCheck(filename, "wb");

    int fd = gds_open_file(filename);
    CUfileHandle_t cf_handle = gds_register_file(fd);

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
    fwriteCheck(state_header, sizeof(int), 256, state_file);

    size_t shard_num_parameters = model->num_parameters;
    size_t state_offset = sizeof(state_header);
    size_t shard_bytes = shard_num_parameters * sizeof(float);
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
    gds_device_to_file(cf_handle, model->state_contiguous_gpu, total_state_bytes, state_offset, 0);

    if (loader->should_shuffle) {
        fwriteCheck(&loader->num_samples, sizeof(size_t), 1, state_file);
        fwriteCheck(loader->sample_indices, sizeof(int), loader->num_samples, state_file);
        fwriteCheck(&loader->shuffle_rng, sizeof(mt19937_state), 1, state_file);
    }
    fcloseCheck(state_file);
    gds_close_file(cf_handle, fd);
}

void write_checkpoint(const char* output_log_dir, int step, GPT2* model, DataLoader* train_loader,
                      int checkpoint_to_nvmf, const char* nvmf_meta_json_path) {
    if (checkpoint_to_nvmf) {
        (void)nvmf_meta_json_path;
        fprintf(stderr, "write_checkpoint: NVMf checkpoint is only supported in train_gpt2_nvmf\n");
        exit(EXIT_FAILURE);
    }
    if (!output_log_dir) {
        fprintf(stderr, "write_checkpoint: output_log_dir required for local checkpoint\n");
        exit(EXIT_FAILURE);
    }
    printf("Writing checkpoint at step %d\n", step);
    snprintf(filename_buffer, sizeof(filename_buffer), "%s/model_%08d.bin", output_log_dir, step);
    gpt2_cuFileWrite_to_checkpoint(model, filename_buffer);
    snprintf(filename_buffer, sizeof(filename_buffer), "%s/state_%08d_%05d.bin", output_log_dir, step, 0);
    save_state(filename_buffer, step, model, train_loader);
    snprintf(filename_buffer, sizeof(filename_buffer), "%s/DONE_%08d", output_log_dir, step);
    FILE* done_file = fopenCheck(filename_buffer, "w");
    fcloseCheck(done_file);
}

void delete_checkpoint(const char* output_log_dir, int step, int checkpoint_to_nvmf) {
    if (checkpoint_to_nvmf)
        return;
    if (!output_log_dir)
        return;
    printf("Deleting checkpoint at step %d\n", step);
    snprintf(filename_buffer, sizeof(filename_buffer), "%s/model_%08d.bin", output_log_dir, step);
    remove(filename_buffer);
    snprintf(filename_buffer, sizeof(filename_buffer), "%s/state_%08d_%05d.bin", output_log_dir, step, 0);
    remove(filename_buffer);
    snprintf(filename_buffer, sizeof(filename_buffer), "%s/DONE_%08d", output_log_dir, step);
    remove(filename_buffer);
}

size_t gpt2_model_checkpoint_file_bytes(const GPT2* model) {
    return 256u * sizeof(int) + model->num_parameters_bytes;
}

size_t gpt2_state_checkpoint_file_bytes(const GPT2* model, const DataLoader* loader) {
    size_t n = 256u * sizeof(int);
    size_t shard_bytes = model->num_parameters * sizeof(float);
    int parts = 2 + (model->use_master_weights ? 1 : 0);
    n += shard_bytes * (size_t)parts;
    if (loader->should_shuffle) {
        n += sizeof(size_t);
        n += loader->num_samples * sizeof(int);
        n += sizeof(mt19937_state);
    }
    return n;
}

size_t gpt2_one_checkpoint_total_bytes(const GPT2* model, const DataLoader* loader) {
    return gpt2_model_checkpoint_file_bytes(model) + gpt2_state_checkpoint_file_bytes(model, loader);
}

size_t gpt2_one_checkpoint_total_bytes_padded(const GPT2* model, const DataLoader* loader) {
    size_t n = gpt2_one_checkpoint_total_bytes(model, loader);
    const size_t pg = 4096u;
    return (n + pg - 1u) / pg * pg;
}
