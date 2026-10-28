### 目标
- 解决大 I/O（例如 1MiB）在 target `max_io_size=128KiB` 下被拒绝的问题。
- 在 CPU 与 GPU 路径统一支持“按 MDTS 分片提交”。

### 问题拆解
1. I/O 提交路径无自动分片
- CPU 路径未在提交前按 MDTS 切分。
- GPU 路径（同步/异步）都未按 MDTS 切分。
- 当上层给定 1MiB 时，会直接发单条 1MiB 命令，target 直接返回 SGL length invalid。

### 设计原则
- 不改现有对外 API 签名，内部完成分片。
- 先保证正确性，再做性能优化（并发分片、批量提交）。
- 分片单位同时满足：
  - 不超过 MDTS（字节）
  - 与 namespace LBA 大小对齐
  - 对 write zeroes / dsm 等命令后续单独评估，不与本次 RW 主线耦合

### 实施计划
#### 阶段 1：CPU 路径分片
1. 新增内部分片提交流程（`src/cpu/io_cpu.c`）
- 在 `nvmf_ns_rw_sync()` / `nvmf_ns_rw_async()` 前置计算：
  - `max_xfer = nvmf_ctrl_mdts(ctrl)`
  - `lba_size = 1 << ns->lbads`
  - `chunk = floor(max_xfer / lba_size) * lba_size`
- 若 `total_len <= chunk`，走原路径。
- 若 `total_len > chunk`，切分为多个子请求。

2. IOV 切片复用现有工具
- 使用 `nvmf_iov_copy()` 生成每个子请求 iov window。
- 每片推进 `offset += sub_len`，直到完成总长度。

3. 同步语义
- 同步接口按片串行提交，任一子请求失败立即返回失败。

4. 异步语义
- 引入“聚合上下文”：
  - 记录剩余分片数
  - 记录首个错误状态
  - 子请求全部完成后触发用户回调一次
- 返回值仍为 `nvmf_req_t`，对外保持一致。

交付结果：
- CPU `read/write/readv/writev` 自动支持大 I/O 分片。

#### 阶段 2：GPU 路径分片（以公共实现为中心）
1. 核心改造点（`src/gpu/io_gpu.cu`）
- 同步公共实现函数：`nvmf_gpu_rwv_sync_impl`
- 异步公共实现函数：`nvmf_gpu_rwv_async_impl`
- 原则：分片逻辑收敛到这两个公共函数，外层 API 仅保留参数校验与转发。

2. 同步分片设计（`nvmf_gpu_rwv_sync_impl`）
- 在函数内部统一完成：
  - `chunk_bytes` 计算与 LBA 对齐
  - 对 `iovs/iovcnt/offset` 按窗口切片
  - 循环提交子命令并等待完成
- 返回语义保持不变：任一子命令失败则整体失败。

3. 异步分片设计（`nvmf_gpu_rwv_async_impl`）
- 在函数内部引入 parent request 状态机：
  - 记录总长度、已完成长度、当前切片窗口、首个错误码
  - 子命令完成后推进到下一片
  - 全部分片完成后只触发一次用户回调
- 外层 async API 不再单独维护分片逻辑，仅把参数透传到公共实现。

4. 外层 API 的最小化调整
- `nvmf_gpu_read/write/readv/writev`
- `nvmf_gpu_read_async/write_async/readv_async/writev_async`
- 只做输入参数校验、单 buffer 到 iov 的包装、调用公共实现。
- 明确禁止在这些外层函数重复实现分片，避免逻辑分叉。

5. 上下文字段扩展
- 在 GPU channel 描述中增加 `max_xfer_bytes`（host 初始化下发）。
- 公共实现优先使用 `ctx->max_xfer_bytes`，避免在 device 侧重复推导 MDTS。

交付结果：
- GPU 分片策略集中在两个公共实现函数，维护点单一。
- 同步与异步共享一致的切片规则，行为一致且可验证。

