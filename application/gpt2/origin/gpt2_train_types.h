/*
 * Shared training types: precision, tensor dtypes, RNG state, DataLoader layout, GPT-2 model structs.
 * (CMake ENABLE_FP32 / FP16 / BF16 must match floatX here.)
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// Precision (floatX)
// ---------------------------------------------------------------------------

enum PrecisionMode {
    PRECISION_FP32,
    PRECISION_FP16,
    PRECISION_BF16
};

#if defined(ENABLE_FP32)
typedef float floatX;
#define PRECISION_MODE PRECISION_FP32
#elif defined(ENABLE_FP16)
typedef half floatX;
#define PRECISION_MODE PRECISION_FP16
#else
typedef __nv_bfloat16 floatX;
#define PRECISION_MODE PRECISION_BF16
#endif

// ---------------------------------------------------------------------------
// Tensor dtype tagging (TensorSpec / activation sizing)
// ---------------------------------------------------------------------------

enum class DType : uint8_t { FP32, FP16, BF16 };

inline size_t sizeof_dtype(DType type) {
    switch (type) {
        case DType::FP32:
            return sizeof(float);
        case DType::FP16:
            return sizeof(half);
        case DType::BF16:
            return sizeof(nv_bfloat16);
        default:
            fprintf(stderr, "Unknown datatype\n");
            exit(EXIT_FAILURE);
    }
}

// ---------------------------------------------------------------------------
// Mersenne Twister state (must match llmc/rand.h logic)
// ---------------------------------------------------------------------------

#define MERSENNE_STATE_M 397u
#define MERSENNE_STATE_N 624u

typedef struct mt19937_state {
    unsigned long long seed_;
    int left_;
    unsigned int next_;
    unsigned int state_[MERSENNE_STATE_N];
    unsigned int MATRIX_A[2];
} mt19937_state;

// ---------------------------------------------------------------------------
// DataLoader (must stay in sync with dataloader code in train_gpt2_simple.cu)
// ---------------------------------------------------------------------------

#define HEADER_SIZE 256

typedef struct DataLoader {
    size_t B;
    size_t T;
    size_t num_tokens;
    size_t num_samples;
    size_t current_sample_idx;
    char* data_filename;
    FILE* tokens_file;
    uint16_t* buffer;
    int* inputs;
    int* targets;
    mt19937_state shuffle_rng;
    int should_shuffle;
    int* sample_indices;
    size_t total_batch_size_bytes;
    size_t local_batch_offset_bytes;
    size_t header_bytes;
    int64_t file_size_bytes;
} DataLoader;

// ---------------------------------------------------------------------------
// GPT-2 model
// ---------------------------------------------------------------------------

typedef struct {
    int max_seq_len;
    int vocab_size;
    int padded_vocab_size;
    int num_layers;
    int num_heads;
    int channels;
} GPT2Config;

constexpr const int NUM_PARAMETER_TENSORS = 16;
typedef struct {
    floatX* wte;
    floatX* wpe;
    floatX* ln1w;
    floatX* ln1b;
    floatX* qkvw;
    floatX* qkvb;
    floatX* attprojw;
    floatX* attprojb;
    floatX* ln2w;
    floatX* ln2b;
    floatX* fcw;
    floatX* fcb;
    floatX* fcprojw;
    floatX* fcprojb;
    floatX* lnfw;
    floatX* lnfb;
} ParameterTensors;
static_assert(sizeof(ParameterTensors) == NUM_PARAMETER_TENSORS * sizeof(void*), "Inconsistent sizes!");

constexpr int NUM_ACTIVATION_TENSORS = 21;
typedef struct {
    floatX* encoded;
    floatX* ln1;
    float* ln1_mean;
    float* ln1_rstd;
    floatX* atty;
#if ENABLE_CUDNN
    float* att;
#else
    floatX* att;
#endif
    floatX* residual2;
    floatX* ln2;
    float* ln2_mean;
    float* ln2_rstd;
    floatX* fch;
    floatX* fch_gelu;
    floatX* residual3;
    floatX* lnf;
    float* lnf_mean;
    float* lnf_rstd;
    float* losses;
    floatX* qkvr;
    floatX* output;
    floatX* scratch_bt4c;
    floatX* scratch_btc;
} ActivationTensors;

struct TensorSpec {
    void** ptr;
    size_t size;
    DType type;
};

typedef struct {
    GPT2Config config;
    ParameterTensors params;
    size_t param_elements[NUM_PARAMETER_TENSORS];
    size_t param_sizeof[NUM_PARAMETER_TENSORS];
    void* params_memory;
    size_t num_parameters;
    size_t num_parameters_bytes;
    ParameterTensors grads;
    void* grads_memory;
    float* m_memory;
    float* v_memory;
    float* master_weights;
    void* state_contiguous_gpu; /* packed m||v||master for checkpoint I/O; size = num_parameters*sizeof(float)*(2 or 3) */
    ActivationTensors acts;
    TensorSpec acts_specs[NUM_ACTIVATION_TENSORS];
    void* acts_memory;
    int batch_size;
    int seq_len;
    int* inputs;
    int* targets;
    float mean_loss;
    float* accumulated_mean_loss;
    float* cpu_losses;
    unsigned long long rng_state;
    unsigned long long rng_state_last_update;
    int use_master_weights;
    bool init_state;
    int gelu_fusion;
    int recompute;
    int* workload_indices;
    int4* bucket_info;
} GPT2;
