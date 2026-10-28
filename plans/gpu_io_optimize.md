# GPU IO 性能优化计划

本文档基于 DOCA 文档/库（`/opt/mellanox/doca/`）分析当前 GPU 路径 IO 实现的性能瓶颈，并提出优化方向与实施计划。

***

## 一、DOCA 文档中的 GPU 并发要点

根据 `/opt/mellanox/doca/include/doca_gpunetio_dev_rdma.cuh`：

**Weak 模式**

- 多线程可同时调用，在同一 RDMA 队列上**并行入队**，各线程使用不同 `position`
- 开发者需自行保证 position 的顺序性
- 适合多线程并行提交

**Strong 模式**

- Position 由内部推导，API 更简单
- 内部可能使用原子操作，多线程下可能有竞争

**commit / recv 限制**

- `doca_gpu_dev_rdma_commit_strong` / `commit_weak`：**必须且只能由单一线程**调用
- `doca_gpu_dev_rdma_recv_wait_all`：**必须且只能由单一线程**调用

***

### 阶段 1：Weak 模式

**目标**：以 Weak 模式替代 Strong，减少 DOCA 内部原子争用。

**要点**：

将 `send_strong` 改为 `send_weak`，用 `position = slot` 显式指定队列位置：

```cuda
doca_gpu_dev_rdma_send_weak(ctx->gpu_rdma, 0, cmd_buf, 0, len, imm, flags, slot);
// ...
doca_gpu_dev_rdma_commit_weak(ctx->gpu_rdma, 0, num_ops);
```

- 多线程各自使用不同 position，避免内部原子竞争
- 需保证 position 顺序符合 DOCA 要求

**产出**：提升多线程 scalability，降低原子 contention。

***

### 阶段 2：批量 IO API（用户可选）

**目标**：在保持现有单条 IO API（如 `nvmf_gpu_read` / `*_async`）不变的前提下，新增**显式批量 IO 接口**，让上层应用可以一次性提交多条 IO，由库内部完成并行化和批处理调度，减少用户手动改造 kernel 的成本。

**设计思路（草案）**：

- **批量描述结构**
  - 定义 `struct nvmf_gpu_io_desc`，描述一条 IO：
    - `iovs` / `iovcnt`：SGL 或单一 buffer
    - `offset` / `length`：命名空间内起始偏移与长度
    - `opcode`：读/写（等价于 READ / WRITE）
    - `cb` / `opaque`：可选完成回调
  - `struct nvmf_gpu_io_batch`：一组 `nvmf_gpu_io_desc` + 计数 `num_reqs`。
- **候选接口形态**
  - **异步批量**（推荐）：
    - `__device__ int nvmf_gpu_submit_batch_async(struct nvmf_gpu_channel_desc *ctx,                                        uint32_t nsid,                                        struct nvmf_gpu_io_batch *batch,                                        const struct nvmf_gpu_io_opts *opts);`
    - 语义：尝试提交 `batch->num_reqs` 条 IO，成功入队的条目在各自回调中完成。
  - **同步批量**（可选）：
    - `__device__ int nvmf_gpu_submit_batch_sync(...);`
    - 语义：在当前线程内阻塞，直到整批 IO 完成或超时。
- **内部并行化与 DOCA 映射**
  - 对于一个 `batch`：
    - 在单个 CUDA block 内启动多线程：
      - 每个线程负责 1 条或多条 `io_desc`：
        - 分配 slot（基于阶段 1 的 ring/bitmap 逻辑）
        - build cmd（读/写/SGLExt）
        - `send_strong` / 未来的 `send_weak(position=slot)`
    - 由单线程统一：
      - `commit_strong` / `commit_weak(num_ops=batch_size)`
      - 调用 `recv_wait_all` 并通过现有 `nvmf_gpu_poll_and_dispatch` 完成回调分发。

- **使用示例（概念）**
  上层 kernel 中，用户可以从“逐条提交”：
  ```cuda
  // 旧：循环内一条条 nvmf_gpu_readv_async(...)
  for (int i = 0; i < num_reqs; i++) {
      nvmf_gpu_readv_async(ctx, nsid, &iovs[i][0], iovcnt[i],
                           offsets[i], &opts[i], cb[i], opaque[i]);
  }
  ```
  迁移为“组装 batch 后一次性提交”：
  ```cuda
  // 新：构造 batch，由库内部完成多线程并行 + 批量 commit
  struct nvmf_gpu_io_batch batch;
  batch.descs = desc_array;   // 每个 desc 填好 iovs / offset / opcode / cb / opaque
  batch.num_reqs = num_reqs;
  nvmf_gpu_submit_batch_async(ctx, nsid, &batch, common_opts);
  ```



