### 现状分析
当前实现使用的是 Hybrid（混合）模式 ：
- 创建 ：使用 rdma_create_qp 在 Host Memory 中创建 QP/CQ。
- 桥接 ：使用 doca_gpu_verbs_bridge_export_qp 将 Host QP 的门铃和缓冲区地址暴露给 GPU。
- 缺点 ：GPU 每次提交 WQE 或读取 CQE 都需要通过 PCIe 访问 Host 内存，存在延迟。

### 目的
将GPU IO所用的rdma qp/cq注册到gpu mem上。

### 提议方案：DOCA RDMA Native 模式
根据doca库/opt/mellanox/doca/include/和示例/opt/mellanox/doca/samples/，官方推荐的“QP/CQ 位于 GPU 显存”的实现方式是使用 DOCA GPUNetIO RDMA (doca_rdma) 库。
该方案完全绕过 Host Verbs API，直接由 DOCA 管理 GPU 上的 RDMA 资源。

核心改动点
1. 资源创建 (Host侧)
   - 废弃 ：不再使用 nvmf_rdma_get_qp_cq 和 doca_gpu_verbs_bridge_export_qp 。
   - 引入 ：
     - doca_rdma_create : 创建 DOCA RDMA 实例。
     - doca_ctx_set_datapath_on_gpu : 关键步骤 ，显式告知 DOCA 将数据路径资源（QP/CQ Ring）放置在 GPU 可直接访问的内存中（通常是 GPU 显存或 BAR 空间）。
     - doca_rdma_get_gpu_handle : 获取用于 CUDA Kernel 的 GPU 句柄。
2. 连接管理 (Host侧)
   - doca_rdma 库内部封装了 rdma_cm 。我们需要将现有的 libnvmf 连接逻辑（基于 librdmacm ）替换为 doca_rdma 的连接回调机制 ( doca_rdma_set_connection_state_callbacks )，或者让 doca_rdma 接管连接建立过程。
   - 限制：doca_rdma_connect_to_addr 无法在 RDMA CM 连接请求中携带 private data（nvme_rdma_cm_req）。见下方「7. Connection Private Data」。
3. 设备代码 (CUDA Kernel)
   - 废弃 ： doca_gpu_dev_verbs_send_thread 等 Verbs 接口。
   - 引入 ： doca_gpu_dev_rdma_write_weak / doca_gpu_dev_rdma_read_weak 等 GPUNetIO RDMA 专用接口。这些接口针对 GPU 驻留队列进行了优化。

### 注意事项与最佳实践
1. Queue Size 配置
   - 必须在 doca_ctx_set_datapath_on_gpu 之前调用 doca_rdma_set_send_queue_size。
   - doca_rdma_set_recv_queue_size 仅对 SRQ 模式有效；当前实现不使用 SRQ，故不调用。
   - send_queue_size 建议 1024，过大会消耗设备资源。
2. 权限管理
   - 在 doca_ctx_start 之前，必须调用 doca_rdma_set_permissions 设置 DOCA_ACCESS_FLAG_RDMA_WRITE / READ 等必要权限。
3. CUDA Stream 与并发模式
   - 若使用 Weak 模式接口 (doca_gpu_dev_rdma_*_weak)，需注意 position 参数的管理，确保多线程并发时的正确性。
   - 或者考虑使用 Strong 模式接口，由 DOCA 内部处理原子性（可能会有轻微性能损耗）。
4. IO 完成处理机制的范式转变
   - 现状：io_gpu.cu 使用 poll_one_cq_at 随机/逐个访问 CQE，混合处理 Send/Recv 完成，且未 re-post RECV。
   - 变化：DOCA Native API 不提供 CQ 轮询，而是 wait_all（Send/Write）与 recv_wait_all（Recv）拆分；recv_wait_all 返回已完成 Recv 缓冲及数量。
   - 行动：
     - 分离完成路径：必须将“发送完成确认”和“接收响应”逻辑拆分，接口语义即保证 SEND/RECV 区分。
     - 按 command_id 派发：从 recv buffer 读出 nvme_completion，用 comp->command_id 查 req_table 派发回调，与 CQE wr_id/cons_index 解耦，避免错位（A.2）。
     - 批量处理：recv_wait_all 返回 num_recv，一次处理 N 个完成，无“逐个 CQE”限制。
     - 强制 re-post：recv_wait_all 后立即对同一 buf 再 recv_strong+commit，否则 RNR（B）。
     - 多 in-flight：ring slot 分配（slot = tail % qsize），completion 时 slot = head % qsize；通过 comp->command_id 与 req->cid 校验，若不匹配则判定 cid 不一致，回调 NVMF_GPU_STATUS_CID_MISMATCH 并返回 -EPROTO。
5. Receive Buffer 的持续补充
   - 在处理完 doca_gpu_dev_rdma_recv_wait_all 返回的 N 个响应后，必须立即对同一批 buffer 调用 doca_gpu_dev_rdma_recv_weak/strong+commit 重新投递，防止 RNR。该模式为 Native API 强制要求。
6. NVMe Connect 握手策略 (Critical)
   - 挑战：NVMe 协议要求在 RDMA 连接建立后发送 Connect Command，但 DOCA Native 模式下 CPU 无法操作位于 GPU 显存的 QP。
   - 解决方案：
     - 注意：握手是 Per-Channel 的。每次创建 GPU Channel 时都必须执行。
     - CPU 准备：在 Host 端构造 Connect Capsule，拷贝到 GPU 显存。
     - GPU 发送：在 Kernel 启动初期（或专用 handshake kernel），由 GPU 读取数据构造 Send WQE 并提交。
     - GPU 等待：GPU 轮询等待 Connect Response，验证成功后通过显存标志位通知 Host。
     - Host 同步：Host 轮询该标志位，确认握手成功后才将 Channel 标记为 Ready。
     - 持久化复用：握手完成后，该 Channel 的 GPU Context（QP/CQ 句柄）即进入 Ready 状态。后续的所有 IO Kernel (Read/Write) 均可直接复用此 Context，无需再次握手，直到 Channel 销毁。
7. Connection Private Data 与 Target 兼容性 (Critical - 阻断性问题)
   - 问题：NVMe-oF 规范要求 initiator 在 rdma_connect 时通过 RDMA CM private data 发送 nvme_rdma_cm_req（含 hrqsize/hsqsize 等）。当前 DOCA API doca_rdma_connect_to_addr 不提供传入 private data 的接口，故无法发送该结构。
   - 连锁影响：
     - nvme_rdma_cm_req 用于协商 incapsule 数据大小。没有它，target 只为每个 Recv 分配最小的 64 字节（NVMe command 大小）。
     - NVMe-oF 规范要求 Connect 命令的 1024 字节数据必须作为 incapsule 发送（不能用 RDMA Read），需要 1088 字节 Recv buffer。
     - 结果：发送 Connect capsule 时 target 报 "local length error"（Recv buffer 不足）。
   - 对实施计划的影响：
     - **阻断 Native 路径**：无法与任何标准 NVMe-oF RDMA target (Linux nvmet_rdma 或 SPDK) 正常握手。
   - **Target 侧修改方案（SPDK）**
     - 修改文件：`spdk/lib/nvmf/rdma.c` 的 `nvmf_rdma_connect()`
     - 现状：当 `rdma_param->private_data == NULL` 或 `private_data_len` 不足时，SPDK 直接 reject。
     - 方案：增加 fallback 路径，使用默认值代替拒绝。
       - 默认结构：`recfmt=0, qid=0, hrqsize=128, hsqsize=128, cntlid=0`
       - qid 占位为 0 即可：SPDK 在处理 Connect 命令时会执行 `qpair->qid = cmd->qid`（ctrlr.c:909），以 Connect capsule 的 qid 覆盖。Admin/IO 连接均可共用此默认值，无需按连接顺序区分。
       - cntlid 同样由 Connect data 提供，private data 中的值为占位。
       - SPDK 的 Recv buffer 大小（in_capsule_data_size）来自 transport 配置（默认 4096 字节），不依赖 private data，故 1088 字节 Connect capsule 可正常接收。
     - 验证：修改后的 SPDK nvmf_tgt 可接受 DOCA Native initiator 连接，Connect 握手成功，Admin/IO 流程完整。

### 分阶段实施计划
**阶段 1：Host 侧资源与连接管理迁移**
- 资源创建替换为 doca_rdma_create + doca_ctx_set_datapath_on_gpu，废弃 nvmf_rdma_get_qp_cq 与 verbs bridge。
- 在 ctx start 前设置队列与权限：doca_rdma_set_send_queue_size / recv_queue_size + doca_rdma_set_permissions。
- 用 doca_rdma 连接回调替代 librdmacm 连接流程，并对外提供 GPU handle。

**阶段 2：GPU 侧 IO 路径改造**
- 将 verbs 接口替换为 doca_gpu_dev_rdma_send_strong / recv_strong / recv_wait_all。
- doca_mmap + doca_buf_arr 管理 cmd、data、recv 池（channel_gpu.cu: nvmf_gpu_setup_pools_doca）。
- Sync read/write（io_gpu.cu: nvmf_gpu_read, nvmf_gpu_write）：
  - 与 async 共享 slot 分配（recv_ring_tail），支持 sync/async 混用。
  - sync 分配 slot、使用 sync_waiter，发请求后循环调用 nvmf_gpu_poll_and_dispatch 直至完成；completion 由 poll 通过 command_id 匹配并写入 waiter.status。
  - init 预投递 qsize 个 RECV；send_strong + commit → poll 循环（recv_wait_all + 解析 + re-post）直至本请求完成。
- 需链接 libdoca_gpunetio_device 以解析 GPU device 符号。

**阶段 3：NVMe Connect 握手 GPU 化**
- Host 构造 Connect capsule 并拷贝到 GPU 显存。
- GPU 在 channel 初始化时发送 Connect 并等待响应。
- 通过显存标志位同步握手结果，Host 确认后标记 channel ready。
- channel 上下文 ready 后复用，不再重复握手。

**阶段 4：SPDK target 适配（解除 private data 阻断）**
- 修改 spdk/lib/nvmf/rdma.c 的 nvmf_rdma_connect，当 private_data 为空或长度不足时走 fallback 默认值。

**阶段 5：清理**
- 删除 Hybrid 残留文件与配置，文档仅保留 DOCA Native 路径。

**阶段 6：验证**
- 验证单/多连接握手、队列稳定性与 recv repost 是否触发 RNR。