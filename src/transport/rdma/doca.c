/*
 * GPU path RDMA transport - DOCA Native
 *
 * Host-side resource creation and connection management using doca_rdma
 * instead of librdmacm + verbs bridge. QP/CQ are placed in GPU memory
 * via doca_ctx_set_datapath_on_gpu.
 *
 * The host prepares the DOCA resources; data I/O is submitted on the GPU.
 */

#include "internal/transport/rdma.h"
#include "internal/core/queue.h"
#include "internal/core/ctrl.h"
#include "internal/core/options.h"
#include "internal/util/log.h"
#include "internal/util/utils.h"

#include <doca_dev.h>
#include <doca_error.h>
#include <doca_gpunetio.h>
#include <doca_pe.h>
#include <doca_rdma.h>
#include <doca_types.h>

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Send queue size - must be set before doca_ctx_set_datapath_on_gpu.
 * 1024 is sufficient for NVMe-oF; larger values consume more device resources. */
#define DOCA_RDMA_SEND_QUEUE_SIZE 1024

#define DOCA_RDMA_PERMISSIONS (DOCA_ACCESS_FLAG_LOCAL_READ_WRITE | \
			       DOCA_ACCESS_FLAG_RDMA_READ | DOCA_ACCESS_FLAG_RDMA_WRITE)

struct gnor_rdma_queue_doca {
	struct gnor_queue *queue;
	struct doca_dev *doca_device;
	struct doca_gpu *doca_gpu;
	struct doca_rdma *doca_rdma;
	struct doca_ctx *rdma_ctx;
	struct doca_pe *pe;
	struct doca_rdma_addr *cm_addr;
	struct doca_rdma_connection *connection;
	struct doca_gpu_dev_rdma *gpu_rdma;

	volatile bool connection_established;
	volatile bool connection_error;
};

static doca_error_t rdma_cap_task_write_supported(struct doca_devinfo *devinfo)
{
	return doca_rdma_cap_task_write_is_supported((const struct doca_devinfo *)devinfo);
}

static doca_error_t open_doca_device_ibdev(const char *ib_dev_name, struct doca_dev **dev_out)
{
	struct doca_devinfo **dev_list;
	uint32_t nb_devs;
	char buf[DOCA_DEVINFO_IBDEV_NAME_SIZE];
	doca_error_t res;
	size_t i;
	size_t name_len = strlen(ib_dev_name);

	if (name_len >= DOCA_DEVINFO_IBDEV_NAME_SIZE) {
		log_error("IB dev name too long\n");
		return DOCA_ERROR_INVALID_VALUE;
	}

	*dev_out = NULL;

	res = doca_devinfo_create_list(&dev_list, &nb_devs);
	if (res != DOCA_SUCCESS) {
		log_error("doca_devinfo_create_list failed: %s\n", doca_error_get_descr(res));
		return res;
	}

	for (i = 0; i < nb_devs; i++) {
		res = doca_devinfo_get_ibdev_name(dev_list[i], buf, sizeof(buf));
		if (res != DOCA_SUCCESS)
			continue;
		if (strncmp(buf, ib_dev_name, name_len) != 0 || buf[name_len] != '\0')
			continue;
		if (rdma_cap_task_write_supported(dev_list[i]) != DOCA_SUCCESS)
			continue;

		res = doca_dev_open(dev_list[i], dev_out);
		doca_devinfo_destroy_list(dev_list);
		return res;
	}

	log_error("No matching DOCA device for ibdev %s\n", ib_dev_name);
	doca_devinfo_destroy_list(dev_list);
	return DOCA_ERROR_NOT_FOUND;
}

static void rdma_connect_established_cb(struct doca_rdma_connection *conn,
					union doca_data conn_data,
					union doca_data ctx_data)
{
	struct gnor_rdma_queue_doca *dq = (struct gnor_rdma_queue_doca *)ctx_data.ptr;
	(void)conn_data;

	dq->connection = conn;
	dq->connection_established = true;
}

static void rdma_connect_failure_cb(struct doca_rdma_connection *conn,
				    union doca_data conn_data,
				    union doca_data ctx_data)
{
	struct gnor_rdma_queue_doca *dq = (struct gnor_rdma_queue_doca *)ctx_data.ptr;
	(void)conn;
	(void)conn_data;

	dq->connection_error = true;
}

static void rdma_disconnect_cb(struct doca_rdma_connection *conn,
			       union doca_data conn_data,
			       union doca_data ctx_data)
{
	struct gnor_rdma_queue_doca *dq = (struct gnor_rdma_queue_doca *)ctx_data.ptr;
	(void)conn;
	(void)conn_data;

	dq->connection_established = false;
}

static enum doca_rdma_addr_type gnor_traddr_to_addr_type(const char *traddr)
{
	struct in6_addr a6;
	struct in_addr a4;

	if (inet_pton(AF_INET6, traddr, &a6) == 1)
		return DOCA_RDMA_ADDR_TYPE_IPv6;
	if (inet_pton(AF_INET, traddr, &a4) == 1)
		return DOCA_RDMA_ADDR_TYPE_IPv4;
	/* Assume IPv4 for hostnames; doca_rdma_addr_create may resolve */
	return DOCA_RDMA_ADDR_TYPE_IPv4;
}

static int gnor_doca_rdma_create_and_connect(struct gnor_rdma_queue_doca *dq)
{
	struct gnor_queue *queue = dq->queue;
	struct gnor_ctrl_options *opts = queue->ctrl->opts;
	const char *gpu_pcie = opts->gpu_pcie_addr;
	const char *ib_dev = opts->ib_dev_name ? opts->ib_dev_name : "mlx5_0";
	uint16_t port;
	union doca_data ctx_data;
	enum doca_rdma_addr_type addr_type;
	doca_error_t res;
	struct timespec ts = { .tv_sec = 0, .tv_nsec = 50000000 };
	int timeout_ms = 5000;
	int elapsed = 0;

	/* GPU PCI address must be set via gnor_options_set_gpu_pcie_addr() */
	if (!gpu_pcie || !gpu_pcie[0]) {
		log_error("DOCA Native requires gnor_options_set_gpu_pcie_addr() "
			  "(e.g. 0000:01:00.0)\n");
		return -EINVAL;
	}

	res = open_doca_device_ibdev(ib_dev, &dq->doca_device);
	if (res != DOCA_SUCCESS) {
		log_error("open_doca_device_ibdev(%s) failed: %s\n",
			  ib_dev, doca_error_get_descr(res));
		return -EIO;
	}

	res = doca_gpu_create(gpu_pcie, &dq->doca_gpu);
	if (res != DOCA_SUCCESS) {
		log_error("doca_gpu_create failed: %s\n", doca_error_get_descr(res));
		goto close_dev;
	}

	res = doca_rdma_create(dq->doca_device, &dq->doca_rdma);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_create failed: %s\n", doca_error_get_descr(res));
		goto destroy_gpu;
	}

	dq->rdma_ctx = doca_rdma_as_ctx(dq->doca_rdma);
	if (!dq->rdma_ctx) {
		res = DOCA_ERROR_UNEXPECTED;
		goto destroy_rdma;
	}

	/* Permissions - must be before ctx start */
	res = doca_rdma_set_permissions(dq->doca_rdma, DOCA_RDMA_PERMISSIONS);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_set_permissions failed: %s\n", doca_error_get_descr(res));
		goto destroy_rdma;
	}

	/* Queue sizes - must be BEFORE doca_ctx_set_datapath_on_gpu per doc */
	res = doca_rdma_set_send_queue_size(dq->doca_rdma, DOCA_RDMA_SEND_QUEUE_SIZE);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_set_send_queue_size failed: %s\n", doca_error_get_descr(res));
		goto destroy_rdma;
	}

	/* Recv queue size: not set - we do not use SRQ. Per-QP recv is managed by our buffer pool. */

	/* Datapath on GPU - SQ/RQ/CQ in GPU memory */
	res = doca_ctx_set_datapath_on_gpu(dq->rdma_ctx, dq->doca_gpu);
	if (res != DOCA_SUCCESS) {
		log_error("doca_ctx_set_datapath_on_gpu failed: %s\n", doca_error_get_descr(res));
		goto destroy_rdma;
	}

	res = doca_rdma_set_grh_enabled(dq->doca_rdma, true);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_set_grh_enabled failed: %s\n", doca_error_get_descr(res));
		goto destroy_rdma;
	}

	res = doca_pe_create(&dq->pe);
	if (res != DOCA_SUCCESS) {
		log_error("doca_pe_create failed: %s\n", doca_error_get_descr(res));
		goto destroy_rdma;
	}

	res = doca_pe_connect_ctx(dq->pe, dq->rdma_ctx);
	if (res != DOCA_SUCCESS) {
		log_error("doca_pe_connect_ctx failed: %s\n", doca_error_get_descr(res));
		goto destroy_pe;
	}

	res = doca_rdma_set_max_num_connections(dq->doca_rdma, 1);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_set_max_num_connections failed: %s\n", doca_error_get_descr(res));
		goto destroy_pe;
	}

	res = doca_rdma_set_connection_state_callbacks(dq->doca_rdma,
						       NULL, /* connect_request (server only) */
						       rdma_connect_established_cb,
						       rdma_connect_failure_cb,
						       rdma_disconnect_cb);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_set_connection_state_callbacks failed: %s\n",
			  doca_error_get_descr(res));
		goto destroy_pe;
	}

	ctx_data.ptr = dq;
	res = doca_ctx_set_user_data(dq->rdma_ctx, ctx_data);
	if (res != DOCA_SUCCESS) {
		log_error("doca_ctx_set_user_data failed: %s\n", doca_error_get_descr(res));
		goto destroy_pe;
	}

	res = doca_ctx_start(dq->rdma_ctx);
	if (res != DOCA_SUCCESS) {
		log_error("doca_ctx_start failed: %s\n", doca_error_get_descr(res));
		goto destroy_pe;
	}

	/* Create address and connect to NVMe-oF target */
	port = (uint16_t)atoi(opts->trsvcid);
	addr_type = gnor_traddr_to_addr_type(opts->traddr);

	res = doca_rdma_addr_create(addr_type, opts->traddr, port, &dq->cm_addr);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_addr_create failed: %s\n", doca_error_get_descr(res));
		goto stop_ctx;
	}

	ctx_data.ptr = dq;
	res = doca_rdma_connect_to_addr(dq->doca_rdma, dq->cm_addr, ctx_data);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_connect_to_addr failed: %s\n", doca_error_get_descr(res));
		goto destroy_addr;
	}

	/* Wait for connection */
	while (!dq->connection_established && !dq->connection_error && elapsed < timeout_ms) {
		if (doca_pe_progress(dq->pe) == 0)
			nanosleep(&ts, NULL);
		elapsed += 50;
	}

	if (dq->connection_error) {
		log_error("DOCA RDMA connection failed\n");
		res = DOCA_ERROR_CONNECTION_ABORTED;
		goto destroy_addr;
	}
	if (!dq->connection_established) {
		log_error("DOCA RDMA connection timeout\n");
		res = DOCA_ERROR_CONNECTION_ABORTED;
		goto destroy_addr;
	}

	/* Get GPU handle for CUDA kernels */
	res = doca_rdma_get_gpu_handle(dq->doca_rdma, &dq->gpu_rdma);
	if (res != DOCA_SUCCESS) {
		log_error("doca_rdma_get_gpu_handle failed: %s\n", doca_error_get_descr(res));
		goto disconnect;
	}

	/* Log NVMe over RDMA queue depths (GPU path) */
	{
		uint32_t rdma_sq = 0, rdma_rq = 0;
		unsigned int expected = queue->ctrl->opts->qsize;
		unsigned int negotiated = queue->qsize;
		(void)doca_rdma_get_send_queue_size(dq->doca_rdma, &rdma_sq);
		(void)doca_rdma_get_recv_queue_size(dq->doca_rdma, &rdma_rq);
		/* rdma_rq from API is SRQ only; per-QP we use negotiated as recv slot count */
		unsigned int rdma_rq_depth = (rdma_rq > 0) ? rdma_rq : negotiated;
		log_info("NVMe over RDMA: nvme_sq_depth(expected)=%u nvme_sq_depth(negotiated)=%u "
		       "rdma_sq_depth=%u rdma_rq_depth=%u\n",
		       expected, negotiated, rdma_sq, rdma_rq_depth);
	}

	return 0;

disconnect:
	doca_rdma_connection_disconnect(dq->connection);
destroy_addr:
	doca_rdma_addr_destroy(dq->cm_addr);
stop_ctx:
	doca_ctx_stop(dq->rdma_ctx);
destroy_pe:
	doca_pe_destroy(dq->pe);
destroy_rdma:
	doca_rdma_destroy(dq->doca_rdma);
destroy_gpu:
	doca_gpu_destroy(dq->doca_gpu);
close_dev:
	doca_dev_close(dq->doca_device);
	return -EIO;
}

static void gnor_doca_rdma_destroy(struct gnor_rdma_queue_doca *dq)
{
	doca_error_t res;

	if (dq->connection) {
		res = doca_rdma_connection_disconnect(dq->connection);
		if (res != DOCA_SUCCESS)
			log_warn("doca_rdma_connection_disconnect: %s\n", doca_error_get_descr(res));
	}

	if (dq->cm_addr) {
		doca_rdma_addr_destroy(dq->cm_addr);
		dq->cm_addr = NULL;
	}

	if (dq->rdma_ctx) {
		doca_ctx_stop(dq->rdma_ctx);
		dq->rdma_ctx = NULL;
	}

	if (dq->pe) {
		doca_pe_destroy(dq->pe);
		dq->pe = NULL;
	}

	if (dq->doca_rdma) {
		doca_rdma_destroy(dq->doca_rdma);
		dq->doca_rdma = NULL;
	}

	if (dq->doca_gpu) {
		doca_gpu_destroy(dq->doca_gpu);
		dq->doca_gpu = NULL;
	}

	if (dq->doca_device) {
		doca_dev_close(dq->doca_device);
		dq->doca_device = NULL;
	}
}

/* Backend entry points used by the RDMA dispatcher. */
int gnor_rdma_doca_create_queue(struct gnor_queue *queue, void **priv_out)
{
	struct gnor_rdma_queue_doca *dq;
	int ret;

	dq = gnor_calloc(1, sizeof(*dq));
	if (!dq)
		return -ENOMEM;

	dq->queue = queue;

	/* Set queue size (normally done in Verbs create_queue) */
	queue->qsize = queue->ctrl->opts->qsize;

	ret = gnor_doca_rdma_create_and_connect(dq);
	if (ret < 0) {
		gnor_free(dq);
		return ret;
	}

	queue->state = QUEUE_STATE_READY;
	*priv_out = dq;
	return 0;
}

void gnor_rdma_doca_release_queue(void *priv)
{
	struct gnor_rdma_queue_doca *dq = (struct gnor_rdma_queue_doca *)priv;

	if (!dq)
		return;

	gnor_doca_rdma_destroy(dq);
	gnor_free(dq);
}

int gnor_rdma_doca_get_gpu_handle(void *priv, struct doca_gpu_dev_rdma **gpu_rdma_out)
{
	struct gnor_rdma_queue_doca *dq = (struct gnor_rdma_queue_doca *)priv;

	if (!dq || !gpu_rdma_out)
		return -EINVAL;

	if (!dq->gpu_rdma)
		return -ENOTCONN;

	*gpu_rdma_out = dq->gpu_rdma;
	return 0;
}

int gnor_rdma_doca_get_devices(void *priv, void **doca_device_out, void **doca_gpu_out)
{
	struct gnor_rdma_queue_doca *dq = (struct gnor_rdma_queue_doca *)priv;

	if (!dq || !doca_device_out || !doca_gpu_out)
		return -EINVAL;

	*doca_device_out = dq->doca_device;
	*doca_gpu_out = dq->doca_gpu;
	return 0;
}
