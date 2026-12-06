#ifndef LIBGNOR_ADMIN_COMMANDS_H
#define LIBGNOR_ADMIN_COMMANDS_H

#include "internal/util/types.h"

struct gnor_ctrl;
struct gnor_queue;
struct gnor_request;
struct nvme_ns;

int gnor_connect_admin_queue(struct gnor_queue *queue);
int gnor_reg_read32(struct gnor_ctrl *ctrl, __u32 offset, __u32 *val);
int gnor_reg_read64(struct gnor_ctrl *ctrl, __u32 offset, __u64 *val);
int gnor_reg_write32(struct gnor_ctrl *ctrl, __u64 offset, __u64 val);
int gnor_set_features(struct gnor_ctrl *ctrl, __u32 feature, __u32 val);
int gnor_identify(struct gnor_ctrl *ctrl, __u8 cns, struct nvme_ns *ns);
int gnor_ns_identify(struct gnor_ctrl *ctrl);
int gnor_ns_active_list_identify(struct gnor_ctrl *ctrl);
struct gnor_request *gnor_keepalive_async(struct gnor_queue *queue,
                                          void (*cb)(unsigned short status, void *opaque),
                                          void *opaque);

#endif /* LIBGNOR_ADMIN_COMMANDS_H */
