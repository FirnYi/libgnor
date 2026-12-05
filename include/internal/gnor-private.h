#ifndef _LIBGNOR_PRIVATE_
#define _LIBGNOR_PRIVATE_

#include "internal/types.h"
#include "internal/list.h"
#include "internal/llist.h"
#include "internal/nvme.h"
#include "internal/slab.h"
#include "internal/utils.h"

#include <sys/uio.h>
#include <stddef.h>
#include <pthread.h>
#include <poll.h>

#define GNOR_MIN_QUEUE_SIZE 16
#define GNOR_GPU_MAX_SGL_DESCS 16
#define GNOR_MAX_QUEUE_SIZE 1024
#define GNOR_DEF_QUEUE_SIZE 128
#define GNOR_DEF_MAX_CHANNELS 128
#define NVME_DEF_KATO 5000
#define NVME_KATO_GRACE 1000
#define GNOR_MAX_IOV 128
#define GNOR_DEF_MDTS 8
#define GNOR_DEF_PAGE_SHIFT 12
#define GNOR_SECTOR_SIZE 512
#define GNOR_SECTOR_SHIFT 9
#define GNOR_GPU_DATA_BUDDY_BLOCK_SIZE_DEFAULT (1U << GNOR_DEF_PAGE_SHIFT)
#define GNOR_GPU_DATA_BUDDY_MIN_BLOCK_SIZE (1U << GNOR_DEF_PAGE_SHIFT)
/*
 * GPU Data Slab Blocks Default:
 * - 0: Enable runtime sizing per GPU channel. The library estimates total
 *      bytes as (1U << mdts) * 512B * queue_size, applies
 *      GNOR_RDMA_BUDDY_PREALLOC_DIV if >1, then divides by block_size,
 *      rounds up, enforces minimum 2 blocks, and rounds up to the nearest
 *      power of two.
 * - 1: Invalid value. The library rejects 1 to avoid a degenerate slab.
 * - N (>1): Use a fixed number of blocks per GPU channel. No runtime
 *      estimation or rounding is applied; the exact value is used.
 *
 * Users can override per-controller via gnor_options_set_gpu_data_slab_blocks()
 * with the same semantics.
 */
#define GNOR_GPU_DATA_SLAB_BLOCKS_DEFAULT 0
/* Default I/O queue poll timeout in milliseconds. 0 means tight polling. */
#define GNOR_DEF_QUEUE_POLL_TIMEOUT_MS 0
/* Default RDMA CQ processing mode. true enables busy-poll for lower latency. */
#define GNOR_DEF_RDMA_BUSY_POLL true

/*
 * Internal transport identifiers used for fast selection without string
 * comparisons. These are separate from NVMe discovery TRTYPE values.
 */
enum gnor_transport_type {
    GNOR_TRANSPORT_INVALID = 0,
    GNOR_TRANSPORT_RDMA = 1,
    GNOR_TRANSPORT_MAX,
};

struct gnor_channel;
struct gnor_request;

/*
 * GPU Channel Private Data (DOCA Native).
 */
struct doca_gpu;
struct gnor_gpu_req;

struct doca_mmap;
struct doca_buf_arr;

/**
 * Host-side buddy allocator state for GPU I/O buffers.
 * Aggregates allocation handles and Verbs registration for unified lifecycle management.
 * GPU view is assembled in gnor_gpu_get_context() as gnor_gpu_buddy_desc.
 */
struct gnor_gpu_buddy_host {
    void *mem;           /**< GPU memory from doca_gpu_mem_alloc */
    void *bitmap_l0;     /**< GPU bitmap for L0 (1 block) allocator units */
    void *bitmap_l1;     /**< GPU bitmap for L1 (GNOR_GPU_BUDDY_L1_BLOCKS blocks) allocator units */
    void *bitmap_l2;     /**< GPU bitmap for L2 (GNOR_GPU_BUDDY_L2_BLOCKS blocks) allocator units */
    void *alloc_order;   /**< GPU per-block allocation order metadata */
    void *alloc_span_blocks; /**< GPU per-block allocation span metadata */
    uint32_t block_size;
    uint32_t l0_units;
    uint32_t l1_units;
    uint32_t l2_units;
    void *mr;            /**< ibv_mr * for Verbs registration (rkey for SPDK target) */
    uint32_t lkey;
    uint32_t rkey;
};

/**
 * Host-side handle for an external, DOCA-allocated and Verbs-registered GPU buffer.
 * Used to simulate application-managed GPU memory that is later registered on
 * the device via gnor_gpu_register_ext_buf().
 */
struct gnor_gpu_ext_buf_host {
    void *doca_gpu;   /**< DOCA GPU handle used for allocation (struct doca_gpu *). */
    void *mem;        /**< GPU memory from doca_gpu_mem_alloc. */
    void *mr;         /**< ibv_mr * for Verbs registration. */
    size_t size;      /**< Size in bytes of the allocation. */
    uint32_t rkey;    /**< Verbs rkey for RDMA access. */
    bool owns_mem;
};

/** DOCA buf pool: mem + mmap + buf_arr (host) + buf_arr_gpu (device handle). */
struct gnor_gpu_doca_buf_pool {
    struct doca_mmap *mmap;
    struct doca_buf_arr *buf_arr;
    void *buf_arr_gpu;   /**< doca_gpu_buf_arr * for device-side API */
    void *mem;           /**< doca_gpu_mem * from doca_gpu_mem_alloc */
};

/** Host-side: request state (allocation handles for cid metadata). */
struct gnor_gpu_channel_req_host {
    struct gnor_gpu_req *req_by_cid;
    uint32_t *slot_bind_cid;
    uint32_t slot_count;
};

/** Host-side: slot ring (allocation handles for head, tail, etc.). */
struct gnor_gpu_channel_slot_host {
    void *slot_bitmap;         /**< GPU: per-slot in-use bitmap (reserved) */
    uint32_t *recv_slot_ring;  /**< GPU: FIFO of slot indices (reserved) */
    uint32_t *recv_ring_head;  /**< GPU: consumer index */
    uint32_t *recv_ring_tail;  /**< GPU: producer index */
};

/** Host-side: poll state (allocation handle for cq_idx). */
struct gnor_gpu_channel_poll_host {
    void *cq_idx;   /**< GPU: CQ consumer index */
    uint32_t cq_depth;
};

/** Connect params: host fills, GPU reads to build capsule. Must match gnor_gpu.cuh. */
struct gnor_gpu_connect_params_host {
    uint8_t  hostid[16];
    uint16_t cntlid;
    uint16_t qid;
    uint16_t sqsize;
    uint32_t kato;
    char     subnqn[256];
    char     hostnqn[256];
};

/** Host-side GPU channel private data (DOCA Native). */
struct gnor_gpu_channel {
    void *gpu_rdma;  /* DOCA Native: struct doca_gpu_dev_rdma * */

    /* DOCA Native: cmd, recv, sgl pools (data uses buddy allocator) */
    struct gnor_gpu_doca_buf_pool cmd_pool;
    struct gnor_gpu_doca_buf_pool recv_pool;
    struct gnor_gpu_doca_buf_pool sgl_pool;

    /** Connect: dedicated capsule buffer (GNOR_CONNECT_CAPSULE_SIZE bytes); GPU builds capsule here */
    struct gnor_gpu_doca_buf_pool connect_capsule;

    /* DOCA Native: aggregated buddy allocator (mem, bitmap, mr, etc.) */
    struct gnor_gpu_buddy_host data_buddy; 

    /* Optional table of external, pre-registered GPU buffers (device memory). */
    void *ext_bufs;      /**< GPU pointer to array of struct gnor_gpu_ext_buf_desc. */
    uint32_t ext_buf_cap;/**< Capacity (number of entries) in ext_bufs array. */
    uint32_t *ns_map_nsid;
    uint32_t *ns_map_lba_size;
    uint32_t ns_map_cap;
    uint32_t ns_map_count;

    struct gnor_gpu_connect_params_host connect_params;

    struct gnor_gpu_channel_req_host req_state;
    struct gnor_gpu_channel_slot_host slot_ring;
    struct gnor_gpu_channel_poll_host poll_state;
};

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

typedef void *gnor_transport_ctrl_t;

struct nvme_ns {
    __u32 nsid;

    __u8 lbads; /* LBA data size */
    __u64 nsze;
    __u64 ncap;
};

#define REQ_ALLOCATED 0
#define REQ_QUEUED 1
#define REQ_GRABED 2
#define REQ_POST_SEND 3
#define REQ_WC_RECV 4
#define REQ_COMPLETE 5
#define REQ_DONE 6
#define REQ_STATE_MAX 7

struct gnor_request {
    /* Host admin request; data I/O requests live on the GPU. */
    struct gnor_queue *queue;

    /* nvme cmd & cqe */
    struct nvme_command *cmd;
    struct nvme_completion *cqe;

    int timeout;

    __u16 tag;

    /* does request finish? */
    bool done;

    /* for queueing/pending/complete state */
    struct llist_node llist;

    /* for inflight/retransfer state */
    struct list_head node;

    /* cb: callback function used by libgnor */
    void (*cb)(struct gnor_request *req, void *opaque);
    void *opaque;
    /* Internal admin completion callback (keep-alive). */
    void (*ucb)(__u16 status, void *opaque);
    void *uopaque;

    /* private data used by transport */
    void *priv;

    /* io vectors for user */
    int iovcnt; /* total iov count */
    struct iovec *iovs;

#ifdef LAT_DEBUG
    unsigned long lat_debug[REQ_STATE_MAX];
#endif
};

#ifdef LAT_DEBUG
static inline void gnor_request_set_lat(struct gnor_request *req, int state)
{
    req->lat_debug[state] = gnor_now_us();
}
#else
static inline void gnor_request_set_lat(struct gnor_request *req, int state)
{
}
#endif

#define QUEUE_STATE_UNINITIALIZED 0
#define QUEUE_STATE_READY 1
#define QUEUE_STATE_IDLE 2
#define QUEUE_STATE_RUNNING 3
#define QUEUE_STATE_DYING 4
#define QUEUE_STATE_EXIT 5
#define QUEUE_STATE_ERROR 99

struct gnor_queue_work {
    struct llist_node node;
    int (*func)(void *arg);
    void *arg;
    int retval;
    bool done;
    pthread_cond_t wait;
    pthread_mutex_t mutex;
};

struct gnor_queue_timer {
    struct list_head node;
    void (*func)(struct gnor_queue_timer *timer, void *arg);
    void *arg;
    __u64 expired;
};

struct gnor_ctrl;
struct gnor_queue;
struct gnor_channel;

struct gnor_pfd {
    struct list_head node;
    struct pollfd pfd;
    int (*pollin_cb)(struct gnor_queue *queue, short event);
    int (*pollout_cb)(struct gnor_queue *queue, short event);
};

struct gnor_channel {
    /*
     * A channel is a per-user io context.
     *
     * - node links the channel into ctrl->channels for lifecycle management.
     * - queue points to the NVMe I/O queue (qid >= 1) bound to this channel.
     * - priv points to the GPU channel resources.
     */
    struct list_head node;
    struct gnor_ctrl *ctrl;
    struct gnor_queue *queue;
    /*
     * GPU channel private data.
     */
    void *priv;
};

int gnor_gpu_channel_init(struct gnor_channel *ch);
void gnor_gpu_channel_deinit(struct gnor_channel *ch);

/* typically, thread eventfd, io queue fd, io queue ctrl fd(Ex, rdma cma) */
#define PFDMAX 3
struct gnor_queue {
    struct gnor_ctrl *ctrl;
    void *priv;
    __u32 qsize;
    __u16 qid;
    bool gpu_only;
    int nr_inflight;
    /* maintained by queue thread */
    unsigned char state;
    /* Stop the host admin worker. */
    bool should_stop;

    /* list for pfds */
    struct list_head pfds;

    /* Only qid 0 has a host worker; GPU I/O queues are device-driven. */
    pthread_t thread;
    bool thread_started;
    /* eventfd to kick queue */
    int eventfd;
    /* double linked list for timer events */
    struct list_head timers;
    /* lockless list for pending works, thread call function */
    struct llist_head works;

    /* lockless list for queueing requests, insert request to queue */
    struct llist_head queueing;
    /* prepare to process */
    struct llist_node *pending;
    /* double linked list for inflight request */
    struct list_head inflight;
    /* double linked list for retransfer request during re-connect */
    struct list_head retransfer;

    /* gnor_request slab */
    slab_t slab_req;
};

struct gnor_ctrl {
    struct gnor_transport_ops *transport_ops;
    struct gnor_ctrl_options *opts;

    __u16 cntlid;

    /* ctrl regs */
    __u64 reg_cap;
    __u32 reg_vs;
    __u32 reg_cc;
    __u32 reg_csts;

    /* ctrl identify */
    char sn[20 + 1];
    char mn[40 + 1];
    __u32 nn;
    __u8 mdts;
    __u8 vwc;

    __u32 ioccsz;
    __u32 iorcsz;
    __u16 icdoff;
    __u16 maxcmd;
    __u16 oncs;

    /* ns identify */
    __u32 nscount;
    struct nvme_ns *nslist; /* all the namespaces */

    /* queues */
    struct gnor_queue *queues;
    pthread_mutex_t channel_lock;
    struct list_head channels;

    /* if ctrl is running or idle */
    bool running;
    /* if ctrl need reset */
    bool reset;
    /* eventfd to kick ctrl */
    int eventfd;
    pthread_mutex_t process_lock;
    /* kato request */
    struct gnor_request *kato_req;
};

struct gnor_transport_ops {
    struct list_head entry;
    const char *name;
    /* Enum identifier used for fast transport selection. */
    enum gnor_transport_type type;

    int (*ctrl_process_queue)(struct gnor_queue *queue, short revents);
    int (*create_queue)(struct gnor_queue *queue);
    int (*release_queue)(struct gnor_queue *queue);
    int (*restart_queue)(struct gnor_queue *queue);
    struct gnor_request *(*alloc_request)(struct gnor_queue *queue);
    void (*free_request)(struct gnor_request *req);
    int (*queue_request)(struct gnor_request *req, struct iovec *iovs, int iovcnt);
    int (*queue_fd)(struct gnor_queue *queue);
    int (*queue_event)(struct gnor_queue *queue);
};

/* transport API */
int gnor_transport_register(struct gnor_transport_ops *ops);
void gnor_transport_unregister(struct gnor_transport_ops *ops);
struct gnor_transport_ops *gnor_transport_lookup(enum gnor_transport_type type);
void gnor_transport_rdma_init(void);
int gnor_rdma_get_gpu_handle(struct gnor_queue *queue, void **gpu_rdma_out);

/* ctrl API */
int gnor_ctrl_enable(struct gnor_ctrl *ctrl);
int gnor_ctrl_identify(struct gnor_ctrl *ctrl);
int gnor_ctrl_set_io_queues(struct gnor_ctrl *ctrl, int queues);
void gnor_ctrl_kick(struct gnor_ctrl *ctrl);
void gnor_ctrl_set_reset(struct gnor_ctrl *ctrl, bool reset);
static inline void gnor_req_set_done(struct gnor_request *req, bool done)
{
    __atomic_store_n(&req->done, done, __ATOMIC_SEQ_CST);
}

static inline struct gnor_request *gnor_ctrl_alloc_request(struct gnor_ctrl *ctrl,
                                                           struct gnor_queue *queue)
{
    struct gnor_request *req = ctrl->transport_ops->alloc_request(queue);

    if (req) {
        queue->nr_inflight++;
        gnor_request_set_lat(req, REQ_ALLOCATED);
    }

    return req;
}

static inline void gnor_ctrl_free_request(struct gnor_ctrl *ctrl, struct gnor_request *req)
{
    --req->queue->nr_inflight;
    ctrl->transport_ops->free_request(req);
}

/* fabric API */
int gnor_connect_admin_queue(struct gnor_queue *queue);
/* DOCA Native: GPU Connect for gpu_only IO queues (ch must have gch initialized) */
int gnor_doca_connect_io_queue(struct gnor_queue *queue, struct gnor_channel *ch);
int gnor_reg_read32(struct gnor_ctrl *ctrl, __u32 offset, __u32 *val);
int gnor_reg_read64(struct gnor_ctrl *ctrl, __u32 offset, __u64 *val);
int gnor_reg_write32(struct gnor_ctrl *ctrl, __u64 offset, __u64 val);
int gnor_set_features(struct gnor_ctrl *ctrl, __u32 feature, __u32 val);
int gnor_identify(struct gnor_ctrl *ctrl, __u8 cns, struct nvme_ns *ns);
int gnor_ns_identify(struct gnor_ctrl *ctrl);
int gnor_ns_active_list_identify(struct gnor_ctrl *ctrl);
struct nvme_ns *gnor_ctrl_find_ns(struct gnor_ctrl *ctrl, unsigned int nsid);
struct gnor_request *gnor_keepalive_async(struct gnor_queue *queue,
                                          void (*cb)(unsigned short status, void *opaque),
                                          void *opaque);

/* Host admin queue maintenance (qid 0 only). */
void gnor_admin_queue_init(struct gnor_queue *queue);

/* queue API */
int gnor_queue_thread_start(struct gnor_queue *queue);
int gnor_queue_init(struct gnor_queue *queue, struct gnor_ctrl *ctrl, unsigned int qid);
int gnor_queue_release(struct gnor_queue *queue);
int gnor_queue_timer_new(struct gnor_queue *queue,
                         void (*func)(struct gnor_queue_timer *timer, void *arg), void *arg,
                         uint64_t timeout_ms);
void gnor_queue_timer_mod(struct gnor_queue_timer *timer, uint64_t timeout_ms);
int gnor_queue_call_function(struct gnor_queue *queue, int (*func)(void *arg), void *arg);
__u16 gnor_queue_req_get_tag(struct gnor_request *req);
struct gnor_request *gnor_queue_req_by_tag(struct gnor_queue *queue, __u16 tag);
struct gnor_request *gnor_queue_grab_req(struct gnor_queue *queue);
int gnor_queue_req(struct gnor_queue *queue, struct gnor_request *req);
int gnor_queue_do_req(struct gnor_request *req);
int gnor_queue_wait_state(struct gnor_queue *queue, int state, int timeout_ms);
int gnor_queue_teardown(struct gnor_queue *queue);
int gnor_queue_restart(struct gnor_queue *queue);
int gnor_queue_set_event(struct gnor_queue *queue, int fd,
                         int (*pollin_cb)(struct gnor_queue *queue, short event),
                         int (*pollout_cb)(struct gnor_queue *queue, short event));
int gnor_queue_set_error(void *arg);
void gnor_queue_retransfer_save(struct gnor_queue *queue);
void gnor_queue_retransfer_restore(struct gnor_queue *queue);

static inline bool gnor_queue_is_idle(struct gnor_queue *queue)
{
    return llist_empty(&queue->queueing) && (!__atomic_load_n(&queue->pending, __ATOMIC_SEQ_CST));
}

static inline void gnor_queue_req_inflight(struct gnor_request *req)
{
    list_add_tail(&req->node, &req->queue->inflight);
}

static inline void gnor_queue_req_finish(struct gnor_request *req)
{
    /* to make sure delete from inflight list */
    list_del_init(&req->node);
}

static inline int gnor_queue_state_get(struct gnor_queue *queue)
{
    return __atomic_load_n(&queue->state, __ATOMIC_SEQ_CST);
}

static inline void gnor_queue_state_set(struct gnor_queue *queue, int val)
{
    __atomic_store_n(&queue->state, val, __ATOMIC_SEQ_CST);
}

#endif /* _LIBGNOR_PRIVATE_ */
