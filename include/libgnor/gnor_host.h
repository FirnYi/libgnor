#ifndef LIBGNOR_GNOR_HOST_H
#define LIBGNOR_GNOR_HOST_H

#include <sys/uio.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *gnor_ctrl_t;
typedef void *gnor_options_t;
typedef void *gnor_channel_t;
typedef void *gnor_gpu_ext_buf_t;

struct gnor_gpu_channel_desc;

/* options API */
/**
 * @brief Initialize a new options handle with library defaults.
 *
 * @return A handle to options on success; NULL on error.
 */
gnor_options_t gnor_options_init(void);

/**
 * @brief Free an options handle created by gnor_options_init().
 *
 * @param options Options handle.
 */
void gnor_options_free(gnor_options_t options);

/**
 * @brief Set transport type.
 *
 * Currently only "rdma" is supported.
 *
 * @param opts Options handle.
 * @param transport Transport name string.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_transport(gnor_options_t opts, const char *transport);

/**
 * @brief Set target transport address (TRADDR).
 *
 * @param opts Options handle.
 * @param traddr Transport address string.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_traddr(gnor_options_t opts, const char *traddr);

/**
 * @brief Set target transport service id / port (TRSVCID).
 *
 * @param opts Options handle.
 * @param trsvcid Transport service id string.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_trsvcid(gnor_options_t opts, const char *trsvcid);

/**
 * @brief Set target subsystem NQN (TRNQN).
 *
 * @param opts Options handle.
 * @param trnqn Subsystem NQN string.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_trnqn(gnor_options_t opts, const char *trnqn);

/**
 * @brief Select namespace id (NSID) used for I/O commands.
 *
 * @param opts Options handle.
 * @param nsid Namespace id.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_nsid(gnor_options_t opts, unsigned int nsid);

/**
 * @brief Set keep-alive timeout (KATO) in milliseconds.
 *
 * @param opts Options handle.
 * @param milliseconds Keep-alive timeout in milliseconds.
 */
void gnor_options_set_kato(gnor_options_t opts, unsigned int milliseconds);

/**
 * @brief Set maximum number of I/O channels.
 *
 * Note: queue id 0 is the admin queue; I/O queues start at qid 1.
 *
 * @param opts Options handle.
 * @param max_channels Maximum number of I/O channels.
 */
void gnor_options_set_max_channels(gnor_options_t opts, unsigned int max_channels);

/**
 * @brief Set GPU buddy allocator block size in bytes.
 *
 * If set to 0, the library default is used.
 *
 * @param opts Options handle.
 * @param block_size Block size in bytes.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_gpu_data_buddy_block_size(gnor_options_t opts, unsigned int block_size);

/**
 * @brief Set GPU buddy allocator total blocks.
 *
 * If set to 0, the library default is used.
 *
 * @param opts Options handle.
 * @param blocks Number of blocks in the slab.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_gpu_data_buddy_blocks(gnor_options_t opts, unsigned int blocks);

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
int gnor_options_set_gpu_pcie_addr(gnor_options_t opts, const char *gpu_pcie_addr);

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
int gnor_get_gpu_pcie_addr_from_cuda(char *pci_addr, size_t size);

/**
 * @brief Set InfiniBand device name for DOCA Native mode (e.g. mlx5_0).
 *
 * Required when using GPU channels with DOCA RDMA Native. If NULL, "mlx5_0" is used.
 *
 * @param opts Options handle.
 * @param ib_dev_name IB device name string.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_ib_dev_name(gnor_options_t opts, const char *ib_dev_name);

/**
 * @brief Override the host NQN used during connect.
 *
 * @param opts Options handle.
 * @param hostnqn Host NQN string.
 * @param length Length of @p hostnqn in bytes.
 * @return 0 on success; negative errno on error.
 */
int gnor_options_set_hostnqn(gnor_options_t opts, const char *hostnqn, size_t length);

/* ctrl API */
/**
 * @brief Create and connect a controller using the provided options.
 *
 * @param options Options handle. The options must remain valid for the lifetime of the controller.
 * @return A controller handle on success; NULL on error.
 */
gnor_ctrl_t gnor_ctrl_create(gnor_options_t options);

/**
 * @brief Disconnect and release a controller handle.
 *
 * @param ctrl Controller handle.
 */
void gnor_ctrl_release(gnor_ctrl_t ctrl);

/**
 * @brief Get the event file descriptor for driving controller processing.
 *
 * When the fd becomes readable, call gnor_ctrl_process() and check its return value.
 *
 * @param ctrl Controller handle.
 * @return A valid eventfd on success; negative errno on error.
 */
int gnor_ctrl_fd(gnor_ctrl_t ctrl);

/**
 * @brief Process host controller events and report recovery errors.
 *
 * Note: It is recommended to call this function from a single thread. If multiple
 * threads call it concurrently, internal serialization will add overhead.
 *
 * GPU I/O completion callbacks run on the GPU. This call does not poll them.
 * Automatic recovery with live GPU channels is unsupported. On -ENOTSUP,
 * stop and synchronize GPU work, release external buffers, then destroy the
 * channels/controller and recreate them. No GPU resources are rebuilt here.
 *
 * @param ctrl Controller handle.
 * @return 0 on success; -ENOTSUP when GPU channels require explicit recreation;
 *         other negative errno on failure.
 */
int gnor_ctrl_process(gnor_ctrl_t ctrl);

/* channel API */
/**
 * @brief Create a GPU channel associated with a controller.
 *
 * The GPU channel uses DOCA Native for GPU-direct I/O and provides
 * a GPU channel descriptor via gnor_gpu_get_channel_desc().
 *
 * @param ctrl Controller handle.
 * @return A channel handle on success; NULL on error.
 */
gnor_channel_t gnor_channel_create_gpu(gnor_ctrl_t ctrl);

/**
 * @brief Destroy a channel created by gnor_channel_create_gpu().
 *
 * The caller must ensure there are no in-flight requests on this channel.
 *
 * @param ch Channel handle.
 */
void gnor_channel_destroy(gnor_channel_t ch);

/**
 * @brief Get the GPU channel descriptor for a channel.
 *
 * Populates the device-side descriptor (gpu_rdma, buf_arrs, data_buddy,
 * req/slot/poll state) from the host channel. The channel must be created
 * with gnor_channel_create_gpu(). Copy the returned descriptor to GPU
 * memory for use in kernels.
 *
 * @param ch Channel handle.
 * @param desc_out Pointer to the structure to be filled.
 * @return 0 on success, negative errno on failure.
 */
int gnor_gpu_get_channel_desc(gnor_channel_t ch, struct gnor_gpu_channel_desc *desc_out);

/**
 * @brief Get connected controller id (CNTLID).
 *
 * @param ctrl Controller handle.
 * @return Controller id.
 */
unsigned int gnor_ctrl_cntlid(gnor_ctrl_t ctrl);

/**
 * @brief Get controller serial number (SN).
 *
 * @param ctrl Controller handle.
 * @return NUL-terminated SN string.
 */
const char *gnor_ctrl_sn(gnor_ctrl_t ctrl);

/**
 * @brief Get controller model number (MN).
 *
 * @param ctrl Controller handle.
 * @return NUL-terminated MN string.
 */
const char *gnor_ctrl_mn(gnor_ctrl_t ctrl);

/**
 * @brief Get number of namespaces (NN) reported by the controller.
 *
 * @param ctrl Controller handle.
 * @return Number of namespaces.
 */
unsigned int gnor_ctrl_nn(gnor_ctrl_t ctrl);

/**
 * @brief Get volatile write cache feature (VWC).
 *
 * @param ctrl Controller handle.
 * @return VWC field value from Identify Controller data.
 */
unsigned int gnor_ctrl_vwc(gnor_ctrl_t ctrl);

/**
 * @brief Get optional NVM command support flags (ONCS).
 *
 * @param ctrl Controller handle.
 * @return ONCS bitmask from Identify Controller data.
 */
unsigned int gnor_ctrl_oncs(gnor_ctrl_t ctrl);

/**
 * @brief Get maximum data transfer size (MDTS) in bytes.
 *
 * @param ctrl Controller handle.
 * @return Maximum data transfer size in bytes.
 */
unsigned int gnor_ctrl_mdts(gnor_ctrl_t ctrl);

/**
 * @brief Get maximum number of data set management ranges.
 *
 * @param ctrl Controller handle.
 * @return Maximum number of ranges; 0 if DSM is not supported.
 */
unsigned int gnor_ctrl_dsm_segments(gnor_ctrl_t ctrl);

/* namespace API */
/**
 * @brief Get number of namespaces discovered on the controller.
 *
 * @param ctrl Controller handle.
 * @return Number of namespaces.
 */
unsigned int gnor_ns_count(gnor_ctrl_t ctrl);

/**
 * @brief Get namespace id by index in the discovered namespace list.
 *
 * @param ctrl Controller handle.
 * @param index Namespace list index (0..gnor_ns_count()-1).
 * @return Namespace id; 0 if out of range.
 */
unsigned int gnor_ns_nsid(gnor_ctrl_t ctrl, unsigned int index);

/**
 * @brief Get LBA data size shift (LBADS) for a namespace.
 *
 * LBA size in bytes is (1U << lbads).
 *
 * @param ctrl Controller handle.
 * @param nsid Namespace id.
 * @return LBADS value; 0 if not found.
 */
unsigned char gnor_ns_lbads(gnor_ctrl_t ctrl, unsigned int nsid);

/**
 * @brief Get namespace size (NSZE) in logical blocks.
 *
 * @param ctrl Controller handle.
 * @param nsid Namespace id.
 * @return NSZE value; 0 if not found.
 */
unsigned long gnor_ns_nsze(gnor_ctrl_t ctrl, unsigned int nsid);

/**
 * @brief Get the currently selected namespace id.
 *
 * This is the nsid configured via gnor_options_set_nsid().
 *
 * @param ctrl Controller handle.
 * @return Namespace id.
 */
unsigned int gnor_ns_id(gnor_ctrl_t ctrl);

/**
 * @brief Get queue depth for a given channel.
 *
 * @param ch Channel handle.
 * @return Queue depth on success; negative errno on error.
 */
int gnor_channel_depth(gnor_channel_t ch);

/**
 * @brief Allocate and RDMA-register a GPU buffer for use as an external data buffer.
 *
 * This helper uses the same DOCA + Verbs flow as the internal data_slab:
 * - Allocates GPU memory via DOCA on the same device as the GPU channel.
 * - Registers it as an ibv_mr to obtain an rkey for remote access.
 *
 * The returned device pointer and rkey can be passed to GPU kernels and
 * registered there via gnor_gpu_register_ext_buf() to simulate real
 * applications that manage their own GPU buffers.
 *
 * Lifetime:
 * - The buffer is tied to the underlying DOCA context used by the GPU channel.
 * - The caller must destroy the buffer before destroying the associated
 *   GPU channel/controller.
 *
 * @param ch GPU channel handle created by gnor_channel_create_gpu().
 * @param bytes Size in bytes to allocate on the GPU.
 * @param alignment Alignment in bytes for the GPU allocation (e.g. 4096).
 * @param device_addr_out Output: device pointer to the allocated GPU buffer.
 * @param rkey_out Output: Verbs rkey for RDMA access to the buffer.
 * @param buf_out Output: opaque handle for later destruction.
 * @return 0 on success; negative errno on failure.
 */
int gnor_gpu_ext_buf_create(gnor_channel_t ch,
                            size_t bytes,
                            size_t alignment,
                            void **device_addr_out,
                            uint32_t *rkey_out,
                            gnor_gpu_ext_buf_t *buf_out);
/**
 * @brief RDMA-register an existing GPU pointer for use as an external data buffer.
 *
 * Unlike gnor_gpu_ext_buf_create(), this API does not allocate GPU memory.
 * It only registers the caller-provided GPU address range and returns an
 * opaque host-side handle that can later be destroyed with
 * gnor_gpu_ext_buf_destroy().
 *
 * @param ch GPU channel handle created by gnor_channel_create_gpu().
 * @param device_addr Base device pointer to an existing GPU allocation.
 * @param bytes Size in bytes of the buffer to register.
 * @param rkey_out Output: Verbs rkey for RDMA access to the buffer.
 * @param buf_out Output: opaque handle for later destruction.
 * @return 0 on success; negative errno on failure.
 */
int gnor_gpu_ext_buf_register_ptr(gnor_channel_t ch,
                                  void *device_addr,
                                  size_t bytes,
                                  uint32_t *rkey_out,
                                  gnor_gpu_ext_buf_t *buf_out);

/**
 * @brief Release a GPU external buffer handle created or registered by the host API.
 *
 * This deregisters the Verbs MR. Memory allocated by gnor_gpu_ext_buf_create()
 * is freed; memory supplied to gnor_gpu_ext_buf_register_ptr() remains owned
 * by the caller and must be freed separately after deregistration.
 * All GPU I/O using this buffer must be complete before calling.
 *
 * @param buf Opaque handle returned by gnor_gpu_ext_buf_create() or gnor_gpu_ext_buf_register_ptr().
 * @return 0 on success; negative errno on failure.
 */
int gnor_gpu_ext_buf_destroy(gnor_gpu_ext_buf_t buf);

#ifdef __cplusplus
}
#endif

#endif /* LIBGNOR_GNOR_HOST_H */
