#include "internal/transport/transport.h"
#include "internal/util/list.h"

#include <errno.h>
#include <pthread.h>

LIST_HEAD(transport_list);
pthread_mutex_t transport_list_lock = PTHREAD_MUTEX_INITIALIZER;

int gnor_transport_register(struct gnor_transport_ops *ops)
{
    if (!ops->name || ops->type <= GNOR_TRANSPORT_INVALID || ops->type >= GNOR_TRANSPORT_MAX) {
        return -EINVAL;
    }

    pthread_mutex_lock(&transport_list_lock);
    list_add_tail(&ops->entry, &transport_list);
    pthread_mutex_unlock(&transport_list_lock);

    return 0;
}

void gnor_transport_unregister(struct gnor_transport_ops *ops)
{
    pthread_mutex_lock(&transport_list_lock);
    list_del(&ops->entry);
    pthread_mutex_unlock(&transport_list_lock);
}

struct gnor_transport_ops *gnor_transport_lookup(enum gnor_transport_type type)
{
    struct gnor_transport_ops *ops;

    list_for_each_entry (ops, &transport_list, entry) {
        if (ops->type == type) {
            return ops;
        }
    }

    return NULL;
}
