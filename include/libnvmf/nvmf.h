#ifndef _LIBNVMF_NVMF_
#define _LIBNVMF_NVMF_

#include <sys/uio.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *nvmf_ctrl_t;
typedef void *nvmf_options_t;
typedef void *nvmf_channel_t;
typedef void *nvmf_req_t;
typedef void *nvmf_gpu_ext_buf_t;
typedef void *nvmf_mem_handle_t;

/* options API */
/**
 * @brief Initialize a new options handle with library defaults.
 *
 * @return A handle to options on success; NULL on error.
 */
nvmf_options_t nvmf_options_init(void);

/**
 * @brief Free an options handle created by nvmf_options_init().
 *
 * @param options Options handle.
 */
void nvmf_options_free(nvmf_options_t options);

/**
 * @brief Set transport type.
 *
 * Currently only "rdma" is supported.
 *
 * @param opts Options handle.
 * @param transport Transport name string.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_transport(nvmf_options_t opts, const char *transport);

/**
 * @brief Set target transport address (TRADDR).
 *
 * @param opts Options handle.
 * @param traddr Transport address string.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_traddr(nvmf_options_t opts, const char *traddr);

/**
 * @brief Set target transport service id / port (TRSVCID).
 *
 * @param opts Options handle.
 * @param trsvcid Transport service id string.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_trsvcid(nvmf_options_t opts, const char *trsvcid);

/**
 * @brief Set target subsystem NQN (TRNQN).
 *
 * @param opts Options handle.
 * @param trnqn Subsystem NQN string.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_trnqn(nvmf_options_t opts, const char *trnqn);

/**
 * @brief Select namespace id (NSID) used for I/O commands.
 *
 * @param opts Options handle.
 * @param nsid Namespace id.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_nsid(nvmf_options_t opts, unsigned int nsid);

/**
 * @brief Set keep-alive timeout (KATO) in milliseconds.
 *
 * @param opts Options handle.
 * @param milliseconds Keep-alive timeout in milliseconds.
 */
void nvmf_options_set_kato(nvmf_options_t opts, unsigned int milliseconds);

/**
 * @brief Set maximum number of I/O channels.
 *
 * Note: queue id 0 is the admin queue; I/O queues start at qid 1.
 *
 * @param opts Options handle.
 * @param max_channels Maximum number of I/O channels.
 */
void nvmf_options_set_max_channels(nvmf_options_t opts, unsigned int max_channels);

/**
 * @brief Set GPU buddy allocator block size in bytes.
 *
 * If set to 0, the library default is used.
 *
 * @param opts Options handle.
 * @param block_size Block size in bytes.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_gpu_data_buddy_block_size(nvmf_options_t opts, unsigned int block_size);

/**
 * @brief Set GPU buddy allocator total blocks.
 *
 * If set to 0, the library default is used.
 *
 * @param opts Options handle.
 * @param blocks Number of blocks in the slab.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_gpu_data_buddy_blocks(nvmf_options_t opts, unsigned int blocks);

/**
 * @brief Set GPU PCIe address for DOCA Native mode (e.g. 0000:01:00.0).
 *
 * Required when using GPU channels with DOCA RDMA Native. If NULL, the library
 * will try to derive from the current CUDA device.
 *
 * @param opts Options handle.
 * @param gpu_pcie_addr GPU PCIe address string.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_gpu_pcie_addr(nvmf_options_t opts, const char *gpu_pcie_addr);

/**
 * @brief Get GPU PCIe address from the current CUDA device.
 *
 * Queries the current CUDA device (cudaGetDevice) and formats its PCIe address
 * as "domain:bus:device.0" (e.g. "0000:01:00.0"). Use this when the user has
 * not specified --gpu-pcie to auto-detect the GPU for DOCA Native mode.
 *
 * @param pci_addr Output buffer for the PCIe address string.
 * @param size Size of @p pci_addr in bytes.
 * @return 0 on success; -1 on error (no CUDA device or query failed).
 */
int nvmf_get_gpu_pcie_addr_from_cuda(char *pci_addr, size_t size);

/**
 * @brief Set InfiniBand device name for DOCA Native mode (e.g. mlx5_0).
 *
 * Required when using GPU channels with DOCA RDMA Native. If NULL, "mlx5_0" is used.
 *
 * @param opts Options handle.
 * @param ib_dev_name IB device name string.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_ib_dev_name(nvmf_options_t opts, const char *ib_dev_name);

/**
 * @brief Override the host NQN used during connect.
 *
 * @param opts Options handle.
 * @param hostnqn Host NQN string.
 * @param length Length of @p hostnqn in bytes.
 * @return 0 on success; negative errno on error.
 */
int nvmf_options_set_hostnqn(nvmf_options_t opts, const char *hostnqn, size_t length);

/* ctrl API */
/**
 * @brief Create and connect a controller using the provided options.
 *
 * @param options Options handle. The options must remain valid for the lifetime of the controller.
 * @return A controller handle on success; NULL on error.
 */
nvmf_ctrl_t nvmf_ctrl_create(nvmf_options_t options);

/**
 * @brief Disconnect and release a controller handle.
 *
 * @param ctrl Controller handle.
 */
void nvmf_ctrl_release(nvmf_ctrl_t ctrl);

/**
 * @brief Get the event file descriptor for driving controller processing.
 *
 * When the fd becomes readable, call nvmf_ctrl_process() to progress completions.
 *
 * @param ctrl Controller handle.
 * @return A valid eventfd on success; negative errno on error.
 */
int nvmf_ctrl_fd(nvmf_ctrl_t ctrl);

/**
 * @brief Progress controller completions and invoke user callbacks.
 *
 * Note: It is recommended to call this function from a single thread. If multiple
 * threads call it concurrently, internal serialization will add overhead.
 *
 * @param ctrl Controller handle.
 */
void nvmf_ctrl_process(nvmf_ctrl_t ctrl);

/* channel API */
/**
 * @brief Create a CPU channel associated with a controller.
 *
 * A channel is a per-thread (or per-user) I/O completion context:
 * - It is bound to one NVMe I/O queue (qid >= 1).
 * - Async I/O completions submitted on this channel are delivered by invoking
 *   user callbacks from within nvmf_channel_process().
 * - Use nvmf_channel_fd() + poll/epoll to integrate completion processing into
 *   an existing event loop.
 *
 * @param ctrl Controller handle.
 * @return A channel handle on success; NULL on error.
 */
nvmf_channel_t nvmf_channel_create_cpu(nvmf_ctrl_t ctrl);
/**
 * @brief Create a GPU channel associated with a controller.
 *
 * The GPU channel uses DOCA Native for GPU-direct I/O and provides
 * a GPU channel descriptor via nvmf_gpu_get_context().
 *
 * @param ctrl Controller handle.
 * @return A channel handle on success; NULL on error.
 */
nvmf_channel_t nvmf_channel_create_gpu(nvmf_ctrl_t ctrl);

/**
 * @brief Destroy a channel created by nvmf_channel_create_cpu() or
 * nvmf_channel_create_gpu().
 *
 * The caller must ensure there are no in-flight requests on this channel.
 *
 * @param ch Channel handle.
 */
void nvmf_channel_destroy(nvmf_channel_t ch);

/**
 * @brief Get the event file descriptor for driving channel processing.
 *
 * When the fd becomes readable, call nvmf_channel_process() to drain completed
 * requests and invoke user callbacks associated with this channel.
 *
 * @param ch Channel handle.
 * @return A valid eventfd on success; negative errno on error.
 */
int nvmf_channel_fd(nvmf_channel_t ch);

/**
 * @brief Progress channel completions and invoke user callbacks.
 *
 * It is recommended to call this from a single thread per channel.
 *
 * @param ch Channel handle.
 */
void nvmf_channel_process(nvmf_channel_t ch);

/**
 * @brief Get connected controller id (CNTLID).
 *
 * @param ctrl Controller handle.
 * @return Controller id.
 */
unsigned int nvmf_ctrl_cntlid(nvmf_ctrl_t ctrl);

/**
 * @brief Get controller serial number (SN).
 *
 * @param ctrl Controller handle.
 * @return NUL-terminated SN string.
 */
const char *nvmf_ctrl_sn(nvmf_ctrl_t ctrl);

/**
 * @brief Get controller model number (MN).
 *
 * @param ctrl Controller handle.
 * @return NUL-terminated MN string.
 */
const char *nvmf_ctrl_mn(nvmf_ctrl_t ctrl);

/**
 * @brief Get number of namespaces (NN) reported by the controller.
 *
 * @param ctrl Controller handle.
 * @return Number of namespaces.
 */
unsigned int nvmf_ctrl_nn(nvmf_ctrl_t ctrl);

/**
 * @brief Get volatile write cache feature (VWC).
 *
 * @param ctrl Controller handle.
 * @return VWC field value from Identify Controller data.
 */
unsigned int nvmf_ctrl_vwc(nvmf_ctrl_t ctrl);

/**
 * @brief Get optional NVM command support flags (ONCS).
 *
 * @param ctrl Controller handle.
 * @return ONCS bitmask from Identify Controller data.
 */
unsigned int nvmf_ctrl_oncs(nvmf_ctrl_t ctrl);

/**
 * @brief Get maximum data transfer size (MDTS) in bytes.
 *
 * @param ctrl Controller handle.
 * @return Maximum data transfer size in bytes.
 */
unsigned int nvmf_ctrl_mdts(nvmf_ctrl_t ctrl);

/**
 * @brief Get maximum number of data set management ranges.
 *
 * @param ctrl Controller handle.
 * @return Maximum number of ranges; 0 if DSM is not supported.
 */
unsigned int nvmf_ctrl_dsm_segments(nvmf_ctrl_t ctrl);

/* namespace API */
/**
 * @brief Get number of namespaces discovered on the controller.
 *
 * @param ctrl Controller handle.
 * @return Number of namespaces.
 */
unsigned int nvmf_ns_count(nvmf_ctrl_t ctrl);

/**
 * @brief Get namespace id by index in the discovered namespace list.
 *
 * @param ctrl Controller handle.
 * @param index Namespace list index (0..nvmf_ns_count()-1).
 * @return Namespace id; 0 if out of range.
 */
unsigned int nvmf_ns_nsid(nvmf_ctrl_t ctrl, unsigned int index);

/**
 * @brief Get LBA data size shift (LBADS) for a namespace.
 *
 * LBA size in bytes is (1U << lbads).
 *
 * @param ctrl Controller handle.
 * @param nsid Namespace id.
 * @return LBADS value; 0 if not found.
 */
unsigned char nvmf_ns_lbads(nvmf_ctrl_t ctrl, unsigned int nsid);

/**
 * @brief Get namespace size (NSZE) in logical blocks.
 *
 * @param ctrl Controller handle.
 * @param nsid Namespace id.
 * @return NSZE value; 0 if not found.
 */
unsigned long nvmf_ns_nsze(nvmf_ctrl_t ctrl, unsigned int nsid);

/**
 * @brief Get the currently selected namespace id.
 *
 * This is the nsid configured via nvmf_options_set_nsid().
 *
 * @param ctrl Controller handle.
 * @return Namespace id.
 */
unsigned int nvmf_ns_id(nvmf_ctrl_t ctrl);

/* IO API */
#include "libnvmf/nvmf_cpu.h"

/**
 * @brief Get queue depth for a given channel.
 *
 * @param ch Channel handle.
 * @return Queue depth on success; negative errno on error.
 */
int nvmf_channel_depth(nvmf_channel_t ch);

/**
 * @brief Get number of in-flight requests on a given channel.
 *
 * @param ch Channel handle.
 * @return In-flight request count on success; negative errno on error.
 */
int nvmf_channel_nr_inflight(nvmf_channel_t ch);

/**
 * @brief Allocate and RDMA-register a GPU buffer for use as an external data buffer.
 *
 * This helper uses the same DOCA + Verbs flow as the internal data_slab:
 * - Allocates GPU memory via DOCA on the same device as the GPU channel.
 * - Registers it as an ibv_mr to obtain an rkey for remote access.
 *
 * The returned device pointer and rkey can be passed to GPU kernels and
 * registered there via nvmf_gpu_register_ext_buf() to simulate real
 * applications that manage their own GPU buffers.
 *
 * Lifetime:
 * - The buffer is tied to the underlying DOCA context used by the GPU channel.
 * - The caller must destroy the buffer before destroying the associated
 *   GPU channel/controller.
 *
 * @param ch GPU channel handle created by nvmf_channel_create_gpu().
 * @param bytes Size in bytes to allocate on the GPU.
 * @param alignment Alignment in bytes for the GPU allocation (e.g. 4096).
 * @param device_addr_out Output: device pointer to the allocated GPU buffer.
 * @param rkey_out Output: Verbs rkey for RDMA access to the buffer.
 * @param buf_out Output: opaque handle for later destruction.
 * @return 0 on success; negative errno on failure.
 */
int nvmf_gpu_ext_buf_create(nvmf_channel_t ch,
                            size_t bytes,
                            size_t alignment,
                            void **device_addr_out,
                            uint32_t *rkey_out,
                            nvmf_gpu_ext_buf_t *buf_out);
/**
 * @brief RDMA-register an existing GPU pointer for use as an external data buffer.
 *
 * Unlike nvmf_gpu_ext_buf_create(), this API does not allocate GPU memory.
 * It only registers the caller-provided GPU address range and returns an
 * opaque host-side handle that can later be destroyed with
 * nvmf_gpu_ext_buf_destroy().
 *
 * @param ch GPU channel handle created by nvmf_channel_create_gpu().
 * @param device_addr Base device pointer to an existing GPU allocation.
 * @param bytes Size in bytes of the buffer to register.
 * @param rkey_out Output: Verbs rkey for RDMA access to the buffer.
 * @param buf_out Output: opaque handle for later destruction.
 * @return 0 on success; negative errno on failure.
 */
int nvmf_gpu_ext_buf_register_ptr(nvmf_channel_t ch,
                                  void *device_addr,
                                  size_t bytes,
                                  uint32_t *rkey_out,
                                  nvmf_gpu_ext_buf_t *buf_out);

/**
 * @brief Destroy a GPU external buffer previously created by nvmf_gpu_ext_buf_create().
 *
 * This deregisters the Verbs MR and frees the underlying DOCA GPU memory.
 * All GPU I/O using this buffer must be complete before calling.
 *
 * @param buf Opaque handle returned by nvmf_gpu_ext_buf_create().
 * @return 0 on success; negative errno on failure.
 */
int nvmf_gpu_ext_buf_destroy(nvmf_gpu_ext_buf_t buf);

#ifdef __cplusplus
}
#endif

#endif /* _LIBNVMF_NVMF_ */
