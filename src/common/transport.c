#include "internal/nvmf-private.h"
#include "internal/list.h"

#include <errno.h>
#include <pthread.h>

LIST_HEAD(transport_list);
pthread_mutex_t transport_list_lock = PTHREAD_MUTEX_INITIALIZER;

int nvmf_transport_register(struct nvmf_transport_ops *ops)
{
    if (!ops->name || ops->type <= NVMF_TRANSPORT_INVALID || ops->type >= NVMF_TRANSPORT_MAX) {
        return -EINVAL;
    }

    pthread_mutex_lock(&transport_list_lock);
    list_add_tail(&ops->entry, &transport_list);
    pthread_mutex_unlock(&transport_list_lock);

    return 0;
}

void nvmf_transport_unregister(struct nvmf_transport_ops *ops)
{
    pthread_mutex_lock(&transport_list_lock);
    list_del(&ops->entry);
    pthread_mutex_unlock(&transport_list_lock);
}

struct nvmf_transport_ops *nvmf_transport_lookup(enum nvmf_transport_type type)
{
    struct nvmf_transport_ops *ops;

    list_for_each_entry (ops, &transport_list, entry) {
        if (ops->type == type) {
            return ops;
        }
    }

    return NULL;
}
