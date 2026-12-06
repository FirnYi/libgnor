#ifndef LIBGNOR_CORE_OPTIONS_H
#define LIBGNOR_CORE_OPTIONS_H

#include "internal/util/types.h"
#include "internal/transport/transport.h"

struct gnor_ctrl_options {
    unsigned mask;
    char *transport;
    /* Transport type resolved from the user-provided transport string. */
    enum gnor_transport_type transport_type;
    char *traddr;
    char *trsvcid;
    char *trnqn;
    char *hostnqn;
    char *host_traddr;
    unsigned int nsid;
    uuid_t uuid;

    unsigned int max_channels;
    unsigned int qsize;
    unsigned int kato;
    unsigned int max_reconnects;
    unsigned int queue_poll_timeout_ms;
    bool rdma_busy_poll;
    unsigned int gpu_buddy_block_size;
    unsigned int gpu_buddy_blocks;

    char *gpu_pcie_addr; /* GPU PCIe address, e.g. 0000:01:00.0; auto from CUDA if NULL */
    char *ib_dev_name;   /* IB device name, e.g. mlx5_0; default "mlx5_0" if NULL */
};

#endif /* LIBGNOR_CORE_OPTIONS_H */
