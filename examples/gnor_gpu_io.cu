/*
 * NVMe-oF GPU Channel IO Submission Test 
 *
 * This test verifies that we can:
 * 1. Register GPU memory using Host API.
 * 2. Get GPU Context using Host API.
 * 3. Submit IO using custom GPU Kernel and Device API.
 *    - Sync Read/Write
 *    - Async Read/Write
 *    - Sync Readv/Writev (Scatter-Gather)
 *    - Async Readv/Writev (Scatter-Gather)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <getopt.h>

#include "libgnor/gnor_host.h"

/* We include the GPU header to access Device API in our custom kernel */
#include "libgnor/gnor_gpu.cuh"

/* Check CUDA errors */
#define CUDA_CHECK(call)                                                                               \
    do {                                                                                               \
        cudaError_t err = call;                                                                        \
        if (err != cudaSuccess) {                                                                      \
            fprintf(stderr, "CUDA error at %s:%d code=%d(%s)\n", __FILE__, __LINE__, err,              \
                    cudaGetErrorString(err));                                                          \
            exit(1);                                                                                   \
        }                                                                                              \
    } while (0)

enum TestType {
    TEST_SYNC_READ = 0,
    TEST_SYNC_WRITE = 1,
    TEST_ASYNC_READ = 2,
    TEST_ASYNC_WRITE = 3,
    TEST_SYNC_READV = 4,
    TEST_SYNC_WRITEV = 5,
    TEST_ASYNC_READV = 6,
    TEST_ASYNC_WRITEV = 7
};

struct gpu_async_ctx {
    int done;
    unsigned short status;
};

__device__ void gpu_async_cb(unsigned short status, void *opaque)
{
    struct gpu_async_ctx *ctx = (struct gpu_async_ctx *)opaque;
    if (!ctx) {
        return;
    }
    ctx->status = status;
    ctx->done = 1;
}

/* 
 * User-defined Kernel that uses libgnor Device API
 */
__global__ void user_io_kernel(
    struct gnor_gpu_channel_desc ctx,
    uint32_t *completions,
    int test_type)
{
    int ret = -1;
    uint64_t cons_index = 0; 
    uint32_t data_len;
    void *data_buf = NULL;
    int iovcnt = 0;
    struct iovec iovs[2];
    struct gnor_gpu_req *req = NULL;
    struct gpu_async_ctx cb_ctx;
    
    /* Initialize CQ index if using async polling manually */
    if (ctx.poll_state.cq_idx) cons_index = *ctx.poll_state.cq_idx;
    /* Require valid buddy allocator: data_buddy for allocation, cmd_buf_arr for IO */
    if (ctx.data_buddy.block_size == 0 || ctx.data_buddy.l0_units == 0 || !ctx.data_buddy.base_addr ||
        !ctx.data_buddy.bitmap_l0 || !ctx.cmd_buf_arr || ctx.qsize == 0) {
        return;
    }

    data_len = ctx.data_buddy.block_size;

    switch (test_type) {
    case TEST_SYNC_READ: {
        iovcnt = gnor_gpu_channel_mem_alloc(&ctx,
                                            data_len,
                                            iovs,
                                            1);
        if (iovcnt <= 0) {
            break;
        }
        data_buf = iovs[0].iov_base;
        ret = gnor_gpu_read(&ctx, 1, data_buf, data_len, 0, NULL);
        break;
    }
        
    case TEST_SYNC_WRITE: {
        iovcnt = gnor_gpu_channel_mem_alloc(&ctx,
                                            data_len,
                                            iovs,
                                            1);
        if (iovcnt <= 0) {
            break;
        }
        data_buf = iovs[0].iov_base;
        ret = gnor_gpu_write(&ctx, 1, data_buf, data_len, 0, NULL);
        break;
    }
        
    case TEST_ASYNC_READ: {
        iovcnt = gnor_gpu_channel_mem_alloc(&ctx,
                                            data_len,
                                            iovs,
                                            1);
        if (iovcnt <= 0) {
            break;
        }
        data_buf = iovs[0].iov_base;
        cb_ctx.done = 0;
        cb_ctx.status = 0;
        req = gnor_gpu_read_async(&ctx, 1, data_buf, data_len, 0, NULL, gpu_async_cb, &cb_ctx);
        if (!req) {
            break;
        }
        while (!cb_ctx.done) {
            gnor_gpu_poll_and_dispatch(&ctx, &cons_index);
        }
        ret = (cb_ctx.status == 0) ? 0 : -EIO;
        break;
    }
        
    case TEST_ASYNC_WRITE: {
        iovcnt = gnor_gpu_channel_mem_alloc(&ctx,
                                            data_len,
                                            iovs,
                                            1);
        if (iovcnt <= 0) {
            break;
        }
        data_buf = iovs[0].iov_base;
        cb_ctx.done = 0;
        cb_ctx.status = 0;
        req = gnor_gpu_write_async(&ctx, 1, data_buf, data_len, 0, NULL, gpu_async_cb, &cb_ctx);
        if (!req) {
            break;
        }
        while (!cb_ctx.done) {
            gnor_gpu_poll_and_dispatch(&ctx, &cons_index);
        }
        ret = (cb_ctx.status == 0) ? 0 : -EIO;
        break;
    }

    case TEST_SYNC_READV:
    case TEST_SYNC_WRITEV:
    case TEST_ASYNC_READV:
    case TEST_ASYNC_WRITEV:
        {
            iovcnt = gnor_gpu_channel_mem_alloc(&ctx,
                                                data_len * 2,
                                                iovs,
                                                2);
            if (iovcnt <= 0) {
                break;
            }

            if (test_type == TEST_SYNC_READV) {
                ret = gnor_gpu_readv(&ctx, 1, iovs, iovcnt, 0, NULL);
            } else if (test_type == TEST_SYNC_WRITEV) {
                ret = gnor_gpu_writev(&ctx, 1, iovs, iovcnt, 0, NULL);
            } else if (test_type == TEST_ASYNC_READV) {
                cb_ctx.done = 0;
                cb_ctx.status = 0;
                req = gnor_gpu_readv_async(&ctx, 1, iovs, iovcnt, 0, NULL, gpu_async_cb, &cb_ctx);
                if (!req) {
                    break;
                }
                while (!cb_ctx.done) {
                    gnor_gpu_poll_and_dispatch(&ctx, &cons_index);
                }
                ret = (cb_ctx.status == 0) ? 0 : -EIO;
            } else { // TEST_ASYNC_WRITEV
                cb_ctx.done = 0;
                cb_ctx.status = 0;
                req = gnor_gpu_writev_async(&ctx, 1, iovs, iovcnt, 0, NULL, gpu_async_cb, &cb_ctx);
                if (!req) {
                    break;
                }
                while (!cb_ctx.done) {
                    gnor_gpu_poll_and_dispatch(&ctx, &cons_index);
                }
                ret = (cb_ctx.status == 0) ? 0 : -EIO;
            }
        }
        break;
        
    default:
        return;
    }
    
    if (ret == 0) {
        atomicAdd(completions, 1);
    }

    if (iovcnt > 0) {
        gnor_gpu_channel_mem_free(&ctx, iovs, (uint32_t)iovcnt);
    }
}

static void print_usage(void)
{
    printf("Usage: gnor-gpu-io [options]\n");
    printf("\t--help                 Show this help and exit\n");
    printf("\t--transport=<trtype>    Transport type (default: rdma)\n");
    printf("\t--traddr=<ip>           Transport address\n");
    printf("\t--trsvcid=<port>        Transport service ID (port)\n");
    printf("\t--nqn=<nqn>             Target NQN\n");
    printf("\t--gpu-pcie=<addr>       GPU PCIe address (e.g. 0000:01:00.0); auto from CUDA if omitted\n");
    printf("\t--ib-dev=<name>         IB device name (e.g. mlx5_0); default mlx5_0\n");
}

int main(int argc, char *argv[])
{
    gnor_ctrl_t ctrl;
    gnor_channel_t ch;
    gnor_options_t options;
    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    char *gpu_pcie = NULL;
    char *ib_dev = NULL;
    char gpu_pcie_buf[32];
    int long_index = 0, opt;
    int ret;
    int exit_status = EXIT_FAILURE;
    unsigned int failures = 0;
    
    /* GPU Resources */
    uint32_t *d_completions = NULL;
    
    /* Host Resources */
    uint32_t *h_completions = NULL;
    struct gnor_gpu_channel_desc h_ctx;

    static struct option long_options[] = {{"transport", required_argument, 0, 'T'},
                                           {"traddr", required_argument, 0, 'a'},
                                           {"trsvcid", required_argument, 0, 's'},
                                           {"nqn", required_argument, 0, 'n'},
                                           {"gpu-pcie", required_argument, 0, 'g'},
                                           {"ib-dev", required_argument, 0, 'i'},
                                           {"help", no_argument, 0, 'h'},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "hT:a:s:n:g:i:", long_options, &long_index)) != -1) {
        switch (opt) {
        case 'h':
            print_usage();
            return 0;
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
        default:
            print_usage();
            return 1;
        }
    }

    if (!traddr || !trsvcid || !nqn) {
        print_usage();
        return 1;
    }

    printf("Initializing NVMe Controller...\n");
    options = gnor_options_init();
    if (!options) {
        fprintf(stderr, "Failed to allocate options\n");
        return 1;
    }
    gnor_options_set_transport(options, transport);
    gnor_options_set_traddr(options, traddr);
    gnor_options_set_trsvcid(options, trsvcid);
    gnor_options_set_trnqn(options, nqn);

    /* DOCA Native requires gpu_pcie_addr; auto-detect from CUDA if not provided */
    if (gpu_pcie && gpu_pcie[0]) {
        gnor_options_set_gpu_pcie_addr(options, gpu_pcie);
    } else if (gnor_get_gpu_pcie_addr_from_cuda(gpu_pcie_buf, sizeof(gpu_pcie_buf)) == 0) {
        gnor_options_set_gpu_pcie_addr(options, gpu_pcie_buf);
        printf("Auto-detected GPU PCIe: %s\n", gpu_pcie_buf);
    } else {
        fprintf(stderr, "GPU PCIe address required. Use --gpu-pcie=0000:01:00.0 or ensure CUDA device is available\n");
        gnor_options_free(options);
        return 1;
    }
    if (ib_dev && ib_dev[0]) {
        gnor_options_set_ib_dev_name(options, ib_dev);
    }

    ctrl = gnor_ctrl_create(options);
    if (!ctrl) {
        fprintf(stderr, "Failed to create controller\n");
        gnor_options_free(options);
        return 1;
    }

    printf("Connecting to Target...\n");
    /* Create GPU Channel */
    printf("Creating GPU Channel...\n");
    ch = gnor_channel_create_gpu(ctrl);
    if (!ch) {
        fprintf(stderr, "Failed to create GPU channel\n");
        gnor_ctrl_release(ctrl);
        gnor_options_free(options);
        return 1;
    }
    
    /* Get GPU Context */
    ret = gnor_gpu_get_channel_desc(ch, &h_ctx);
    if (ret != 0) {
        fprintf(stderr, "Failed to get GPU context: %d\n", ret);
        goto cleanup;
    }

    CUDA_CHECK(cudaMalloc(&d_completions, sizeof(uint32_t)));
    
    CUDA_CHECK(cudaMallocHost(&h_completions, sizeof(uint32_t)));

    /* ---------------------------------------------------------------- */
    /* Test 1: Sync Read */
    printf("\n[Test 1] Sync Read...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_SYNC_READ);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    /* Test 2: Sync Write */
    printf("\n[Test 2] Sync Write...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_SYNC_WRITE);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    /* Test 3: Async Read */
    printf("\n[Test 3] Async Read (Manual Poll)...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_ASYNC_READ);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    /* Test 4: Async Write */
    printf("\n[Test 4] Async Write (Manual Poll)...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_ASYNC_WRITE);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    /* Test 5: Sync Readv (Scatter-Gather) */
    printf("\n[Test 5] Sync Readv (Scatter-Gather)...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_SYNC_READV);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    /* Test 6: Sync Writev (Scatter-Gather) */
    printf("\n[Test 6] Sync Writev (Scatter-Gather)...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_SYNC_WRITEV);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    /* Test 7: Async Readv (Scatter-Gather) */
    printf("\n[Test 7] Async Readv (Scatter-Gather)...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_ASYNC_READV);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    /* Test 8: Async Writev (Scatter-Gather) */
    printf("\n[Test 8] Async Writev (Scatter-Gather)...\n");
    CUDA_CHECK(cudaMemset(d_completions, 0, sizeof(uint32_t)));
    user_io_kernel<<<1, 1>>>(h_ctx, d_completions, TEST_ASYNC_WRITEV);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_completions, d_completions, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("Result: %s\n", *h_completions > 0 ? "PASS" : "FAIL");
    failures += (*h_completions == 0);

    exit_status = failures ? EXIT_FAILURE : EXIT_SUCCESS;

cleanup:
    if (d_completions) cudaFree(d_completions);
    if (h_completions) cudaFreeHost(h_completions);
    
    if (ch) gnor_channel_destroy(ch);
    if (ctrl) gnor_ctrl_release(ctrl);
    gnor_options_free(options);

    return exit_status;
}
