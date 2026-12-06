/*
 * NVMe-oF GPU Path Content Verification Test
 *
 * This test verifies that the GPU path correctly transfers data:
 * Phase 1 - Basic write/read:
 *   1. Writes a known pattern to the namespace via gnor_gpu_write
 *   2. Reads the data back via gnor_gpu_read
 *   3. Compares read content with written content (not just I/O completion)
 * Phase 2 - Overwrite verification:
 *   4. Overwrites the same LBA with a different pattern
 *   5. Reads back and verifies the read returns the second (overwritten) content
 * Phase 3 - Different LBA:
 *   6. Writes a third pattern to a different LBA (offset 1)
 *   7. Reads back and verifies the data at the new address
 *      (ensures multi-LBA access works and addresses do not interfere)
 * Phase 4 - Cross-channel read (channel 1):
 *   8. Creates a new channel (channel 1)
 *   9. Uses channel 1 to read LBA 0 and LBA 1
 *  10. Verifies channel 1 reads the same content that channel 0 wrote
 *      (ensures multiple channels share the same namespace correctly)
 *
 * Pass = all four phases complete successfully AND content matches byte-for-byte.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <getopt.h>

#include "libgnor/gnor_host.h"
#include "libgnor/gnor_gpu.cuh"

#define PREVIEW_BYTES 64   /* Number of bytes to print for write/read preview */

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

struct gpu_verify_result {
    int write_ret;          /* gnor_gpu_write return: 0=ok, <0=error */
    int read_ret;           /* gnor_gpu_read return: 0=ok, <0=error */
    int content_match;      /* 1=bytes match, 0=mismatch */
    uint32_t mismatch_off;  /* First byte offset where mismatch occurred */
    uint8_t expected_byte;  /* Expected value at mismatch offset */
    uint8_t actual_byte;    /* Actual value at mismatch offset */
    uint8_t write_preview[PREVIEW_BYTES];  /* First bytes of written data */
    uint8_t read_preview[PREVIEW_BYTES];   /* First bytes of read-back data */
    uint32_t preview_len;                  /* Number of valid bytes in previews */
    /* Phase 2: overwrite test */
    int overwrite_write_ret;               /* Second write return */
    int overwrite_read_ret;                /* Read after overwrite return */
    int overwrite_content_match;           /* 1=match, 0=mismatch */
    uint32_t overwrite_mismatch_off;
    uint8_t overwrite_expected_byte;
    uint8_t overwrite_actual_byte;
    uint8_t overwrite_write_preview[PREVIEW_BYTES];
    uint8_t overwrite_read_preview[PREVIEW_BYTES];
    uint32_t overwrite_preview_len;
    /* Phase 3: different LBA test */
    int diff_addr_write_ret;
    int diff_addr_read_ret;
    int diff_addr_content_match;
    uint32_t diff_addr_mismatch_off;
    uint8_t diff_addr_expected_byte;
    uint8_t diff_addr_actual_byte;
    uint8_t diff_addr_write_preview[PREVIEW_BYTES];
    uint8_t diff_addr_read_preview[PREVIEW_BYTES];
    uint32_t diff_addr_preview_len;
    /* Phase 4: cross-channel read (channel 1 reads channel 0's data) */
    int ch1_lba0_read_ret;           /* Channel 1 read LBA 0 return */
    int ch1_lba0_content_match;      /* 1=match expected (fill_pattern_alt), 0=mismatch */
    uint32_t ch1_lba0_mismatch_off;
    uint8_t ch1_lba0_expected_byte;
    uint8_t ch1_lba0_actual_byte;
    uint8_t ch1_lba0_read_preview[PREVIEW_BYTES];
    int ch1_lba1_read_ret;
    int ch1_lba1_content_match;
    uint32_t ch1_lba1_mismatch_off;
    uint8_t ch1_lba1_expected_byte;
    uint8_t ch1_lba1_actual_byte;
    uint8_t ch1_lba1_read_preview[PREVIEW_BYTES];
    uint32_t ch1_preview_len;
};

/*
 * Kernel: fill buffer with deterministic pattern.
 * Pattern 1: byte[i] = (i * 7 + 13) % 256
 */
__device__ void fill_pattern(uint8_t *buf, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        buf[i] = (uint8_t)((i * 7 + 13) % 256);
    }
}

/*
 * Alternative pattern for overwrite test. Must differ from fill_pattern.
 * Pattern 2: byte[i] = (i * 11 + 17) % 256
 */
__device__ void fill_pattern_alt(uint8_t *buf, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        buf[i] = (uint8_t)((i * 11 + 17) % 256);
    }
}

/*
 * Third pattern for different-LBA test.
 * Pattern 3: byte[i] = (i * 13 + 19) % 256
 */
__device__ void fill_pattern_third(uint8_t *buf, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        buf[i] = (uint8_t)((i * 13 + 19) % 256);
    }
}

/*
 * Kernel: compare two buffers byte-by-byte.
 * Returns 1 if match, 0 if mismatch. On mismatch, fills first offset and bytes.
 */
__device__ int compare_buffers(const uint8_t *expected, const uint8_t *actual,
                               uint32_t len,
                               uint32_t *mismatch_off,
                               uint8_t *exp_byte, uint8_t *act_byte)
{
    for (uint32_t i = 0; i < len; i++) {
        if (expected[i] != actual[i]) {
            *mismatch_off = i;
            *exp_byte = expected[i];
            *act_byte = actual[i];
            return 0;
        }
    }
    return 1;
}

__global__ void gpu_write_read_verify_kernel(
    struct gnor_gpu_channel_desc ctx,
    struct gpu_verify_result *result)
{
    uint32_t data_len;
    void *write_buf = NULL;
    void *read_buf = NULL;
    int wr_ret, rd_ret;
    int match;

    result->write_ret = -1;
    result->read_ret = -1;
    result->content_match = 0;
    result->mismatch_off = 0xFFFFFFFFu;
    result->expected_byte = 0;
    result->actual_byte = 0;
    result->preview_len = 0;
    result->overwrite_write_ret = -1;
    result->overwrite_read_ret = -1;
    result->overwrite_content_match = 0;
    result->overwrite_mismatch_off = 0xFFFFFFFFu;
    result->overwrite_preview_len = 0;
    result->diff_addr_write_ret = -1;
    result->diff_addr_read_ret = -1;
    result->diff_addr_content_match = 0;
    result->diff_addr_mismatch_off = 0xFFFFFFFFu;
    result->diff_addr_preview_len = 0;

    /* Require valid context: data_buddy (base, bitmap, block_size, blocks), cmd_buf_arr */
    if (ctx.data_buddy.block_size == 0 || ctx.data_buddy.l0_units == 0 ||
        !ctx.data_buddy.base_addr || !ctx.data_buddy.bitmap_l0 || !ctx.cmd_buf_arr || ctx.qsize == 0) {
        return;
    }

    data_len = ctx.data_buddy.block_size;

    struct iovec iov_pair[2];
    int iovcnt = gnor_gpu_channel_mem_alloc(&ctx,
                                            data_len * 2U,
                                            iov_pair,
                                            2);
    if (iovcnt <= 0) {
        return;
    }
    if (iovcnt == 1) {
        if (iov_pair[0].iov_len < (size_t)(data_len * 2U)) {
            gnor_gpu_channel_mem_free(&ctx, iov_pair, 1U);
            return;
        }
        write_buf = iov_pair[0].iov_base;
        read_buf = (void *)((uint8_t *)iov_pair[0].iov_base + data_len);
    } else {
        write_buf = iov_pair[0].iov_base;
        read_buf = iov_pair[1].iov_base;
    }

    /* 1. Fill write buffer with known pattern */
    fill_pattern((uint8_t *)write_buf, data_len);

    /* 2. Write to namespace at offset 0 */
    wr_ret = gnor_gpu_write(&ctx, 1, write_buf, data_len, 0, NULL);
    result->write_ret = wr_ret;
    if (wr_ret != 0) {
        gnor_gpu_channel_mem_free(&ctx, iov_pair, (uint32_t)iovcnt);
        return;
    }

    /* 3. Read back from namespace at offset 0 */
    rd_ret = gnor_gpu_read(&ctx, 1, read_buf, data_len, 0, NULL);
    result->read_ret = rd_ret;
    if (rd_ret != 0) {
        gnor_gpu_channel_mem_free(&ctx, iov_pair, (uint32_t)iovcnt);
        return;
    }

    /* 4. Compare content: written buffer vs read buffer */
    match = compare_buffers((const uint8_t *)write_buf, (const uint8_t *)read_buf,
                            data_len,
                            &result->mismatch_off,
                            &result->expected_byte, &result->actual_byte);
    result->content_match = match;

    /* 5. Copy first PREVIEW_BYTES for host-side display */
    uint32_t preview_len = (data_len < PREVIEW_BYTES) ? data_len : PREVIEW_BYTES;
    result->preview_len = preview_len;
    for (uint32_t i = 0; i < preview_len; i++) {
        result->write_preview[i] = ((uint8_t *)write_buf)[i];
        result->read_preview[i] = ((uint8_t *)read_buf)[i];
    }

    /* Phase 2: Overwrite same LBA with different pattern, then read & verify */
    fill_pattern_alt((uint8_t *)write_buf, data_len);
    wr_ret = gnor_gpu_write(&ctx, 1, write_buf, data_len, 0, NULL);
    result->overwrite_write_ret = wr_ret;
    if (wr_ret != 0) {
        gnor_gpu_channel_mem_free(&ctx, iov_pair, (uint32_t)iovcnt);
        return;
    }

    rd_ret = gnor_gpu_read(&ctx, 1, read_buf, data_len, 0, NULL);
    result->overwrite_read_ret = rd_ret;
    if (rd_ret != 0) {
        gnor_gpu_channel_mem_free(&ctx, iov_pair, (uint32_t)iovcnt);
        return;
    }

    match = compare_buffers((const uint8_t *)write_buf, (const uint8_t *)read_buf,
                            data_len,
                            &result->overwrite_mismatch_off,
                            &result->overwrite_expected_byte, &result->overwrite_actual_byte);
    result->overwrite_content_match = match;

    result->overwrite_preview_len = preview_len;
    for (uint32_t i = 0; i < preview_len; i++) {
        result->overwrite_write_preview[i] = ((uint8_t *)write_buf)[i];
        result->overwrite_read_preview[i] = ((uint8_t *)read_buf)[i];
    }

    /* Phase 3: Write/read at different LBA (byte offset = data_len, i.e. LBA 1) with third pattern.
     * API uses byte offset, not LBA; offset must be block_size aligned. */
    fill_pattern_third((uint8_t *)write_buf, data_len);
    wr_ret = gnor_gpu_write(&ctx, 1, write_buf, data_len, data_len, NULL);
    result->diff_addr_write_ret = wr_ret;
    if (wr_ret != 0) {
        gnor_gpu_channel_mem_free(&ctx, iov_pair, (uint32_t)iovcnt);
        return;
    }

    rd_ret = gnor_gpu_read(&ctx, 1, read_buf, data_len, data_len, NULL);
    result->diff_addr_read_ret = rd_ret;
    if (rd_ret != 0) {
        gnor_gpu_channel_mem_free(&ctx, iov_pair, (uint32_t)iovcnt);
        return;
    }

    match = compare_buffers((const uint8_t *)write_buf, (const uint8_t *)read_buf,
                            data_len,
                            &result->diff_addr_mismatch_off,
                            &result->diff_addr_expected_byte, &result->diff_addr_actual_byte);
    result->diff_addr_content_match = match;

    result->diff_addr_preview_len = preview_len;
    for (uint32_t i = 0; i < preview_len; i++) {
        result->diff_addr_write_preview[i] = ((uint8_t *)write_buf)[i];
        result->diff_addr_read_preview[i] = ((uint8_t *)read_buf)[i];
    }

    gnor_gpu_channel_mem_free(&ctx, iov_pair, (uint32_t)iovcnt);
}

/*
 * Kernel: Phase 4 - use channel 1 to read LBA 0 and LBA 1,
 * verify content matches what channel 0 wrote (fill_pattern_alt at LBA 0,
 * fill_pattern_third at LBA 1).
 */
__global__ void gpu_cross_channel_read_kernel(
    struct gnor_gpu_channel_desc ctx1,
    struct gpu_verify_result *result)
{
    uint32_t data_len;
    void *read_buf = NULL;
    void *expected_buf = NULL;
    int rd_ret;
    int match;

    result->ch1_lba0_read_ret = -1;
    result->ch1_lba0_content_match = 0;
    result->ch1_lba0_mismatch_off = 0xFFFFFFFFu;
    result->ch1_lba1_read_ret = -1;
    result->ch1_lba1_content_match = 0;
    result->ch1_lba1_mismatch_off = 0xFFFFFFFFu;
    result->ch1_preview_len = 0;

    if (ctx1.data_buddy.block_size == 0 || ctx1.data_buddy.l0_units == 0 ||
        !ctx1.data_buddy.base_addr || !ctx1.data_buddy.bitmap_l0 || !ctx1.cmd_buf_arr || ctx1.qsize == 0) {
        return;
    }

    data_len = ctx1.data_buddy.block_size;

    struct iovec iov_pair[2];
    int iovcnt = gnor_gpu_channel_mem_alloc(&ctx1,
                                            data_len * 2U,
                                            iov_pair,
                                            2);
    if (iovcnt <= 0) {
        return;
    }
    if (iovcnt == 1) {
        if (iov_pair[0].iov_len < (size_t)(data_len * 2U)) {
            gnor_gpu_channel_mem_free(&ctx1, iov_pair, 1U);
            return;
        }
        read_buf = iov_pair[0].iov_base;
        expected_buf = (void *)((uint8_t *)iov_pair[0].iov_base + data_len);
    } else {
        read_buf = iov_pair[0].iov_base;
        expected_buf = iov_pair[1].iov_base;
    }

    /* LBA 0: channel 0 wrote fill_pattern_alt in Phase 2 */
    fill_pattern_alt((uint8_t *)expected_buf, data_len);
    rd_ret = gnor_gpu_read(&ctx1, 1, read_buf, data_len, 0, NULL);
    result->ch1_lba0_read_ret = rd_ret;
    if (rd_ret == 0) {
        match = compare_buffers((const uint8_t *)expected_buf, (const uint8_t *)read_buf,
                               data_len,
                               &result->ch1_lba0_mismatch_off,
                               &result->ch1_lba0_expected_byte, &result->ch1_lba0_actual_byte);
        result->ch1_lba0_content_match = match;

        uint32_t plen = (data_len < PREVIEW_BYTES) ? data_len : (uint32_t)PREVIEW_BYTES;
        for (uint32_t i = 0; i < plen; i++) {
            result->ch1_lba0_read_preview[i] = ((uint8_t *)read_buf)[i];
        }
    }

    /* LBA 1: channel 0 wrote fill_pattern_third in Phase 3 */
    fill_pattern_third((uint8_t *)expected_buf, data_len);
    rd_ret = gnor_gpu_read(&ctx1, 1, read_buf, data_len, data_len, NULL);
    result->ch1_lba1_read_ret = rd_ret;
    if (rd_ret == 0) {
        match = compare_buffers((const uint8_t *)expected_buf, (const uint8_t *)read_buf,
                               data_len,
                               &result->ch1_lba1_mismatch_off,
                               &result->ch1_lba1_expected_byte, &result->ch1_lba1_actual_byte);
        result->ch1_lba1_content_match = match;

        uint32_t plen = (data_len < PREVIEW_BYTES) ? data_len : (uint32_t)PREVIEW_BYTES;
        result->ch1_preview_len = plen;
        for (uint32_t i = 0; i < plen; i++) {
            result->ch1_lba1_read_preview[i] = ((uint8_t *)read_buf)[i];
        }
    }

    gnor_gpu_channel_mem_free(&ctx1, iov_pair, (uint32_t)iovcnt);
}


static void print_hex_preview(const char *label, const uint8_t *buf, uint32_t len)
{
    printf("%s (first %u bytes):\n", label, len);
    for (uint32_t i = 0; i < len; i += 16) {
        printf("  %04x:", i);
        for (uint32_t j = 0; j < 16 && (i + j) < len; j++)
            printf(" %02x", buf[i + j]);
        printf("\n");
    }
}

static void print_usage(void)
{
    printf("Usage: gnor-gpu-io-verify [options]\n");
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
    gnor_ctrl_t ctrl = NULL;
    gnor_channel_t ch = NULL;   /* channel 0 */
    gnor_channel_t ch1 = NULL;  /* channel 1, for Phase 4 cross-channel read */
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
    struct gnor_gpu_channel_desc h_ctx;
    struct gnor_gpu_channel_desc h_ctx1;  /* channel 1 context for Phase 4 */
    struct gpu_verify_result *d_result = NULL;
    struct gpu_verify_result h_result = {0};

    static struct option long_options[] = {
        {"transport", required_argument, 0, 'T'},
        {"traddr", required_argument, 0, 'a'},
        {"trsvcid", required_argument, 0, 's'},
        {"nqn", required_argument, 0, 'n'},
        {"gpu-pcie", required_argument, 0, 'g'},
        {"ib-dev", required_argument, 0, 'i'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };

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

    printf("GPU Path Content Verification Test\n");
    printf("Connecting to %s:%s nqn=%s\n", traddr, trsvcid, nqn);

    ctrl = gnor_ctrl_create(options);
    if (!ctrl) {
        fprintf(stderr, "Failed to create controller\n");
        gnor_options_free(options);
        return 1;
    }

    ch = gnor_channel_create_gpu(ctrl);
    if (!ch) {
        fprintf(stderr, "Failed to create GPU channel\n");
        gnor_ctrl_release(ctrl);
        gnor_options_free(options);
        return 1;
    }

    ret = gnor_gpu_get_channel_desc(ch, &h_ctx);
    if (ret != 0) {
        fprintf(stderr, "Failed to get GPU context: %d\n", ret);
        goto cleanup;
    }

    /* Phase 4: create channel 1 for cross-channel read verification */
    ch1 = gnor_channel_create_gpu(ctrl);
    if (!ch1) {
        fprintf(stderr, "Failed to create GPU channel 1 (for cross-channel test)\n");
        goto cleanup;
    }
    ret = gnor_gpu_get_channel_desc(ch1, &h_ctx1);
    if (ret != 0) {
        fprintf(stderr, "Failed to get GPU context for channel 1: %d\n", ret);
        goto cleanup;
    }

    CUDA_CHECK(cudaMalloc(&d_result, sizeof(struct gpu_verify_result)));
    gpu_write_read_verify_kernel<<<1, 1>>>(h_ctx, d_result);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Phase 4: channel 1 reads LBA 0 and LBA 1, verifies content matches channel 0's writes */
    gpu_cross_channel_read_kernel<<<1, 1>>>(h_ctx1, d_result);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(&h_result, d_result, sizeof(struct gpu_verify_result),
                         cudaMemcpyDeviceToHost));

    /* Evaluate result */
    printf("\n--- Phase 1: Basic write/read ---\n");
    printf("Write I/O:  %s (ret=%d)\n",
           h_result.write_ret == 0 ? "OK" : "FAIL", h_result.write_ret);
    printf("Read I/O:   %s (ret=%d)\n",
           h_result.read_ret == 0 ? "OK" : "FAIL", h_result.read_ret);
    printf("Content:    %s\n",
           h_result.content_match ? "MATCH (data verified)" : "MISMATCH (data corrupted)");

    if (!h_result.content_match && h_result.mismatch_off != 0xFFFFFFFFu) {
        printf("  First mismatch at offset %u: expected 0x%02x, got 0x%02x\n",
               h_result.mismatch_off, h_result.expected_byte, h_result.actual_byte);
    }

    printf("\n--- Phase 2: Overwrite verification ---\n");
    printf("Overwrite write: %s (ret=%d)\n",
           h_result.overwrite_write_ret == 0 ? "OK" : "FAIL", h_result.overwrite_write_ret);
    printf("Overwrite read:  %s (ret=%d)\n",
           h_result.overwrite_read_ret == 0 ? "OK" : "FAIL", h_result.overwrite_read_ret);
    printf("Content:         %s\n",
           h_result.overwrite_content_match ? "MATCH (last written data verified)" : "MISMATCH (stale/corrupted)");

    if (!h_result.overwrite_content_match && h_result.overwrite_mismatch_off != 0xFFFFFFFFu) {
        printf("  First mismatch at offset %u: expected 0x%02x, got 0x%02x\n",
               h_result.overwrite_mismatch_off,
               h_result.overwrite_expected_byte, h_result.overwrite_actual_byte);
    }

    printf("\n--- Phase 3: Different LBA (offset 1) ---\n");
    printf("Write I/O:  %s (ret=%d)\n",
           h_result.diff_addr_write_ret == 0 ? "OK" : "FAIL", h_result.diff_addr_write_ret);
    printf("Read I/O:   %s (ret=%d)\n",
           h_result.diff_addr_read_ret == 0 ? "OK" : "FAIL", h_result.diff_addr_read_ret);
    printf("Content:    %s\n",
           h_result.diff_addr_content_match ? "MATCH (data verified)" : "MISMATCH (data corrupted)");

    if (!h_result.diff_addr_content_match && h_result.diff_addr_mismatch_off != 0xFFFFFFFFu) {
        printf("  First mismatch at offset %u: expected 0x%02x, got 0x%02x\n",
               h_result.diff_addr_mismatch_off,
               h_result.diff_addr_expected_byte, h_result.diff_addr_actual_byte);
    }

    if (h_result.preview_len > 0 && h_result.write_ret == 0 && h_result.read_ret == 0) {
        printf("\n--- Phase 1 data preview ---\n");
        print_hex_preview("Written", h_result.write_preview, h_result.preview_len);
        print_hex_preview("Read", h_result.read_preview, h_result.preview_len);
    }
    if (h_result.overwrite_preview_len > 0 && h_result.overwrite_write_ret == 0 && h_result.overwrite_read_ret == 0) {
        printf("\n--- Phase 2 data preview (after overwrite) ---\n");
        print_hex_preview("Overwritten", h_result.overwrite_write_preview, h_result.overwrite_preview_len);
        print_hex_preview("Read", h_result.overwrite_read_preview, h_result.overwrite_preview_len);
    }
    if (h_result.diff_addr_preview_len > 0 && h_result.diff_addr_write_ret == 0 && h_result.diff_addr_read_ret == 0) {
        printf("\n--- Phase 3 data preview (LBA 1) ---\n");
        print_hex_preview("Written", h_result.diff_addr_write_preview, h_result.diff_addr_preview_len);
        print_hex_preview("Read", h_result.diff_addr_read_preview, h_result.diff_addr_preview_len);
    }

    printf("\n--- Phase 4: Cross-channel read (channel 1 reads channel 0's data) ---\n");
    printf("Channel 1 read LBA 0:  %s (ret=%d), content %s\n",
           h_result.ch1_lba0_read_ret == 0 ? "OK" : "FAIL", h_result.ch1_lba0_read_ret,
           h_result.ch1_lba0_content_match ? "MATCH" : "MISMATCH");
    printf("Channel 1 read LBA 1:  %s (ret=%d), content %s\n",
           h_result.ch1_lba1_read_ret == 0 ? "OK" : "FAIL", h_result.ch1_lba1_read_ret,
           h_result.ch1_lba1_content_match ? "MATCH" : "MISMATCH");
    if (!h_result.ch1_lba0_content_match && h_result.ch1_lba0_mismatch_off != 0xFFFFFFFFu) {
        printf("  LBA 0 first mismatch at offset %u: expected 0x%02x, got 0x%02x\n",
               h_result.ch1_lba0_mismatch_off,
               h_result.ch1_lba0_expected_byte, h_result.ch1_lba0_actual_byte);
    }
    if (!h_result.ch1_lba1_content_match && h_result.ch1_lba1_mismatch_off != 0xFFFFFFFFu) {
        printf("  LBA 1 first mismatch at offset %u: expected 0x%02x, got 0x%02x\n",
               h_result.ch1_lba1_mismatch_off,
               h_result.ch1_lba1_expected_byte, h_result.ch1_lba1_actual_byte);
    }
    if (h_result.ch1_preview_len > 0 && h_result.ch1_lba0_read_ret == 0) {
        printf("\n--- Phase 4 data preview (channel 1 read LBA 0) ---\n");
        print_hex_preview("Channel 1 read", h_result.ch1_lba0_read_preview, h_result.ch1_preview_len);
    }
    if (h_result.ch1_preview_len > 0 && h_result.ch1_lba1_read_ret == 0) {
        printf("\n--- Phase 4 data preview (channel 1 read LBA 1) ---\n");
        print_hex_preview("Channel 1 read", h_result.ch1_lba1_read_preview, h_result.ch1_preview_len);
    }

    cudaFree(d_result);

cleanup:
    if (ch1) gnor_channel_destroy(ch1);
    if (ch) gnor_channel_destroy(ch);
    if (ctrl) gnor_ctrl_release(ctrl);
    gnor_options_free(options);

    if (h_result.write_ret != 0 || h_result.read_ret != 0 || !h_result.content_match ||
        h_result.overwrite_write_ret != 0 || h_result.overwrite_read_ret != 0 || !h_result.overwrite_content_match ||
        h_result.diff_addr_write_ret != 0 || h_result.diff_addr_read_ret != 0 || !h_result.diff_addr_content_match ||
        h_result.ch1_lba0_read_ret != 0 || !h_result.ch1_lba0_content_match ||
        h_result.ch1_lba1_read_ret != 0 || !h_result.ch1_lba1_content_match) {
        printf("\nFAIL: GPU path content verification failed\n");
        return 1;
    }
    printf("\nPASS: Write, overwrite, different-LBA, cross-channel read, all content verified correctly\n");
    return 0;
}
