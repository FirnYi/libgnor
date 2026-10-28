# SPDK target 补丁

本目录维护 libgnor 的 NVMe-oF RDMA target 兼容修改。libgnor 自身的 CMake
不编译或链接 SPDK；部署 GPU DOCA Native target 时才需要准备此子模块。

- 上游：<https://github.com/spdk/spdk.git>
- 基线：`559f03a9ad9526542fb20e67e96d135aa601c4ea`，同时保存在 `BASE` 和主仓库 gitlink 中。
- 上游 `VERSION`：`25.09.0-pre`，不是正式的 25.09 发布版。
- 提取来源：`FirnYi/opafa` 的 `763189f5b048d4d28c467d7436ee4a86abbd15ec`。
- 不包含 OPAFA manager、OPC、LRAID、SMR、NVMeVirt 等后端修改。

## 补丁组合

| 补丁 | 选择方式 | 来源 |
| --- | --- | --- |
| `0001-nvmf-rdma-doca-private-data-fallback.patch` | 默认 `series` | `4fdb91ecd`、`f0acd2bbb` 的握手修改 |
| `0002-nvmf-rdma-error-log-opcode.patch` | `--with-rdma-error-opcode` | 基于 `f0acd2bbb` 的错误诊断修改 |
| `0003-nvmf-rdma-qpair-stats.patch` | `--with-rdma-qpair-stats` | `26eaba084` 的性能观测修改 |

两个可选补丁各有一个 `optional/*.series` 清单，相互独立。所有补丁只修改
`lib/nvmf/rdma.c`，以同一基线生成，可按编号组合应用。准备脚本校验所有四种组合。

### 必选兼容补丁

当前 GPU 路径调用 `doca_rdma_connect_to_addr()`，不提供 NVMe RDMA CM private data。
补丁在 private data 缺失、长度不足，或 `hrqsize` 和 `hsqsize` 同时为零时，采用
`recfmt=0, qid=0, hrqsize=128, hsqsize=128, cntlid=0`。实际 qid 随后由 Fabrics
Connect 设置。CPU 路径显式发送 private data，不需要此 fallback。

这是与当前客户端配套的非标准兼容行为，不是通用 NVMe-oF 合规修复。第一版保留
fork 中的无条件 fallback，没有新增 transport 开关。fallback 还会覆盖所提供结构
中的其他字段，不能把它视为严格的 private data 校验。后续可单独增加显式启用选项。

目标端容量至多为 128，并受硬件和 transport 配置进一步限制。GPU 客户端中的
`negotiated` 日志来自本地队列大小，不代表已经解析服务端 CM accept 参数；不要据此
认为任意队列深度都能自动协商。客户端队列大小必须与目标端实际能力匹配。

### 可选 opcode 错误日志

非 flush 的 SEND/DATA 错误日志增加十六进制 NVMe opcode。相对原 fork，在接收请求时缓存 opcode，并在 completion
处理回收请求之前保存日志所需副本（接收缓冲可能在 completion 到达前就被重新投递）；RECV 错误无法保证命令有效，显示
`opcode=unavailable`。flush 错误继续使用原有 debug 日志，避免断连时大量 error 日志。
该补丁不改变错误处理或重试策略。

### 可选 qpair 统计

按 I/O qpair 大约每秒输出 IOPS、MiB/s、累计错误事件数、队列深度和三个阶段的平均耗时：

- `recv->exec`：处理 RECV completion 时记录的批次时间，到请求进入执行阶段。
- `exec->complete`：进入执行阶段，到 target 请求完成回调。
- `complete->sendwc`：完成回调，到处理响应 SEND completion。

这些是 target 软件路径的时间，不是客户端端到端延迟，也不是线速时间戳。
只累计时间顺序有效的阶段样本，输出 `stage_samples`；它可能少于 I/O 计数。
管理队列不计入阶段样本或每队列日志。SEND 时间使用 completion 处理时的时钟，
避免同一 CQ 批次起始时间早于请求执行时间而导致样本被丢弃。

保留来源补丁的计数语义：IOPS 是成功完成 SEND 的 I/O 队列请求数，可能包含 NVMe
错误响应和非读写命令；带宽累计请求的 `length`，不等于成功传输字节数。
日志字段 `cum_err_io` 累计 NVMe 错误响应和 RDMA 错误 completion 事件，不是去重后的
失败 I/O 数。第一笔完成建立统计基准；此后即使空闲也可输出零速率。新 qpair
重新计数，qpair 销毁时不保证输出最后一个不足一秒的窗口。

`nvmf_get_stats` 同时增加每个 RDMA poller 的 `req_stage_*` 累计 ticks、样本数和
`req_stage_avg_*_us` 平均值。它们是 poller 汇总，和每 qpair 日志的窗口均值不同。

该补丁会增加正常 I/O 路径的取时钟、计数和遍历开销，默认不应用。
报告基准结果时必须记录启用的补丁组合，并对比关闭统计时的性能。

## 维护与许可

使用主仓库中的 `scripts/prepare-spdk.sh`，不要在 `spdk/` 中提交补丁覆盖层。
应用后 `spdk` 显示 modified 是预期状态，gitlink 始终指向官方上游基线。

升级时，在独立干净检出中同步更新 `BASE`、gitlink 和补丁，跑完四组合检查及构建；
GPU/RDMA 验证单独记录。不要把整个 fork 的 diff 重新打包进来。

补丁沿用 SPDK 源文件的 BSD-3-Clause 许可，保留上游版权声明。
许可证正文见 [LICENSE](LICENSE)，上游许可范围和例外见 `spdk/LICENSE`。
SPDK 嵌套子模块各有自己的许可；此说明不为 libgnor 的其他文件指定许可证。

构建、部署和验证步骤见 [target 文档](../../docs/spdk-target.md)。
