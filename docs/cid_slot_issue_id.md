# cid / slot / issue_id 关系说明

本文说明 GPU I/O 路径中 `cid`、`slot`、`issue_id` 的当前实现语义（已按代码收敛）。

## 一句话版本

- `cid`：请求身份标识，用于与 completion 的 `command_id` 对应
- `slot`：队列资源位，用于并发窗口与 per-slot 缓冲定位
- `issue_id`：兼容字段；libnvmf 核心完成匹配不依赖它

## 核心结构与状态

核心请求表为 `req_by_cid[cid]`，完成路径真正依赖的是：

- `cid`
- `slot`
- `cb/opaque`
- `in_use`

另有 `slot_bind_cid[slot]`，表示某个 slot 当前绑定的 cid（存 `cid+1`，0 表示未绑定）。

`issue_id` 仍保留在 `nvmf_gpu_req` 中用于兼容，但核心提交/完成判定不使用该字段。

## 请求生命周期（核心路径）

1. 提交时从 `recv_ring_tail` 取 ticket，得到 `slot = ticket % qsize`
2. 根据 qsize 规则生成 `cid`
3. 在 `req_by_cid[cid]` 填入请求信息（`cid/slot/cb/opaque/in_use`）
4. 设置 `slot_bind_cid[slot] = cid + 1`
5. completion 到达后，用 `command_id` 定位请求并回调
6. 清理 cid 绑定与请求表项

## cid 如何分配，为什么和 qsize 有关系

`cid` 分配逻辑：

- 若 `qsize` 是 2 的幂：`cid = ticket & 0xFFFF`
- 否则：`cid = slot & 0xFFFF`

完成路径会使用 `slot = comp_cid % qsize`。当 `qsize` 非 2 幂时，采用 `cid=slot` 可保证反推 slot 稳定。

## 为什么 slot 不能去掉

即使 completion 主要靠 cid 匹配，`slot` 仍不可省：

1. 并发窗口管理依赖 slot ring（head/tail）
2. cmd/recv/sgl 缓冲按 slot 分配和复用
3. qdepth 本质上就是 slot 数上限
4. `slot_bind_cid` 负责资源侧一致性与异常检测

## issue_id 的当前定位

`issue_id` 的“代际防串扰”能力，在当前仓库中主要由上层调度逻辑使用（例如回调 token 做代际比对），而非 libnvmf 核心完成匹配路径。

因此当前推荐分工是：

- libnvmf 核心：`cid + slot + slot_bind_cid`
- 上层调度：按需使用 `issue_id` 做业务级代际防护

## 常见误区

- 误区：`cid` 与 `slot` 可以二选一  
  实际：`cid` 管身份，`slot` 管资源，缺一不可

- 误区：`issue_id` 已在核心完成路径强校验  
  实际：当前核心实现不依赖 `issue_id`，它是兼容字段

- 误区：`slot_bind_cid` 可省略  
  实际：它是 slot 复用正确性的关键锚点

## 结论

当前收敛后的模型是：

- `cid`：completion 匹配主键
- `slot`：资源位与缓冲定位
- `issue_id`：保留兼容，由上层按需使用
