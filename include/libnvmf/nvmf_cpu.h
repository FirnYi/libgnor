#ifndef _LIBNVMF_CPU_H_
#define _LIBNVMF_CPU_H_

#include "libnvmf/nvmf.h"

#ifdef __cplusplus
extern "C" {
#endif

/* IO API (CPU based) */

/**
 * @brief Get maximum iovec count supported by the library.
 *
 * @param ctrl Controller handle.
 * @return Maximum number of iov entries.
 */
int nvmf_max_iov(nvmf_ctrl_t ctrl);

/**
 * @brief Allocate registered memory for RDMA zero-copy.
 *
 * @param ch Channel handle (must be a CPU channel).
 * @param size Size of the buffer to allocate.
 * @return Pointer to allocated memory, or NULL on error.
 */
void *nvmf_mem_alloc(nvmf_channel_t ch, size_t size);

/**
 * @brief Free registered memory allocated by nvmf_mem_alloc().
 *
 * @param ch Channel handle.
 * @param ptr Pointer to the buffer to free.
 * @return 0 on success; negative errno on error.
 */
int nvmf_mem_free(nvmf_channel_t ch, void *ptr);

/**
 * @brief Register an existing pointer as RDMA-registered memory for zero-copy I/O.
 *
 * This API is intended for externally managed buffers (for example GPU memory).
 * The registration is bound to the given CPU channel and must be explicitly
 * released by nvmf_mem_unregister().
 *
 * @param ch Channel handle (must be a CPU channel).
 * @param ptr Base pointer of the memory range to register.
 * @param size Size in bytes of the range.
 * @param handle_out Output opaque handle used by nvmf_mem_unregister().
 * @return 0 on success; negative errno on error.
 */
int nvmf_mem_register(nvmf_channel_t ch, void *ptr, size_t size, nvmf_mem_handle_t *handle_out);

/**
 * @brief Unregister a memory registration created by nvmf_mem_register().
 *
 * @param ch Channel handle (must be the same channel used during registration).
 * @param handle Opaque handle returned by nvmf_mem_register().
 * @return 0 on success; negative errno on error.
 */
int nvmf_mem_unregister(nvmf_channel_t ch, nvmf_mem_handle_t handle);

/**
 * @brief Use a registered buffer allocated by nvmf_mem_alloc() for I/O.
 *
 * When set in the @p flags argument of read/write APIs, the buffer must be
 * registered by nvmf_mem_alloc() or nvmf_mem_register() and remain valid until
 * the request completes.
 */
#define NVMF_MEM_REGISTERED 0x1

/**
 * @brief Submit a synchronous NVM Read for a contiguous buffer.
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param buf Destination buffer.
 * @param count Length in bytes.
 * @param offset Byte offset from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @return 0 on success; negative errno on error.
 */
int nvmf_cpu_read(nvmf_channel_t ch, unsigned int nsid, void *buf, unsigned long count,
              unsigned long offset, int flags);

/**
 * @brief Submit a synchronous NVM Write for a contiguous buffer.
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param buf Source buffer.
 * @param count Length in bytes.
 * @param offset Byte offset from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @return 0 on success; negative errno on error.
 */
int nvmf_cpu_write(nvmf_channel_t ch, unsigned int nsid, void *buf, unsigned long count,
               unsigned long offset, int flags);

/**
 * @brief Submit a synchronous NVM Read for a scatter-gather buffer.
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param iovs I/O vectors describing the destination buffers.
 * @param iovcnt Number of entries in @p iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @return 0 on success; negative errno on error.
 */
int nvmf_cpu_readv(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs, int iovcnt,
               unsigned long offset, int flags);

/**
 * @brief Submit a synchronous NVM Write for a scatter-gather buffer.
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param iovs I/O vectors describing the source buffers.
 * @param iovcnt Number of entries in @p iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @return 0 on success; negative errno on error.
 */
int nvmf_cpu_writev(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs, int iovcnt,
                unsigned long offset, int flags);

/**
 * @brief Submit an asynchronous NVM Read.
 *
 * Completion is delivered by invoking @p cb from within nvmf_channel_process().
 * Call nvmf_channel_fd() + poll/epoll to drive progress.
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param iovs I/O vectors describing the destination buffers.
 * @param iovcnt Number of entries in @p iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @param cb Completion callback; status is NVMe status field.
 * @param opaque User context passed to @p cb.
 * @return A request handle on success; NULL on error.
 */
nvmf_req_t nvmf_cpu_read_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                           int iovcnt,
                           unsigned long offset, int flags,
                           void (*cb)(unsigned short status, void *opaque), void *opaque);

/**
 * @brief Submit an asynchronous NVM Write.
 *
 * Completion is delivered by invoking @p cb from within nvmf_channel_process().
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param iovs I/O vectors describing the source buffers.
 * @param iovcnt Number of entries in @p iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @param cb Completion callback; status is NVMe status field.
 * @param opaque User context passed to @p cb.
 * @return A request handle on success; NULL on error.
 */
nvmf_req_t nvmf_cpu_write_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                            int iovcnt,
                            unsigned long offset, int flags,
                            void (*cb)(unsigned short status, void *opaque), void *opaque);

/**
 * @brief Submit an asynchronous discard (DSM deallocate).
 *
 * The discard range is described by @p offset and the sum of iov lengths in @p iovs.
 * Each iov entry length is treated as a contiguous range length in bytes.
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param iovs I/O vectors describing per-range lengths (iov_base is ignored).
 * @param iovcnt Number of entries in @p iovs; must be <= nvmf_ctrl_dsm_segments().
 * @param offset Byte offset of the first range from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @param cb Completion callback; status is NVMe status field.
 * @param opaque User context passed to @p cb.
 * @return A request handle on success; NULL on error.
 */
nvmf_req_t nvmf_cpu_discard_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                              int iovcnt,
                              unsigned long offset, int flags,
                              void (*cb)(unsigned short status, void *opaque), void *opaque);

/**
 * @brief Submit an asynchronous write zeroes.
 *
 * The range length is the sum of iov lengths in @p iovs; iov_base is ignored.
 *
 * @param ch Channel handle.
 * @param nsid Namespace id.
 * @param iovs I/O vectors describing the total range length (iov_base is ignored).
 * @param iovcnt Number of entries in @p iovs.
 * @param offset Byte offset from the start of the namespace.
 * @param flags Reserved for future use (use 0).
 * @param cb Completion callback; status is NVMe status field.
 * @param opaque User context passed to @p cb.
 * @return A request handle on success; NULL on error.
 */
nvmf_req_t nvmf_cpu_writezeroes_async(nvmf_channel_t ch, unsigned int nsid, struct iovec *iovs,
                                  int iovcnt,
                                  unsigned long offset, int flags,
                                  void (*cb)(unsigned short status, void *opaque), void *opaque);

/**
 * @brief Set per-request timeout (milliseconds).
 *
 * @param req Request handle.
 * @param ms Timeout in milliseconds.
 * @return The timeout value set (milliseconds).
 */
int nvmf_req_set_timeout(nvmf_req_t req, unsigned int ms);

/**
 * @brief Free an asynchronous request handle.
 *
 * The request should be freed only after its completion callback has run.
 *
 * @param req Request handle.
 * @return 0 on success; negative errno on error.
 */
int nvmf_req_free(nvmf_req_t req);

#ifdef __cplusplus
}
#endif

#endif /* _LIBNVMF_CPU_H_ */
