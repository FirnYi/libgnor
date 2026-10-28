# libgnor

面向 CPU/GPU 的 NVMe-oF RDMA 客户端库。当前构建目标和公开头文件沿用 `libnvmf` 名称 (等待后续提交统一为libgnor)。

客户端构建需要 CUDA、DOCA GPUNetIO/RDMA、Verbs 和 RDMA CM；配置入口为 `CMakeLists.txt`。
SPDK 不参与客户端构建，是可选的服务端及集成验证依赖。

## SPDK target

本仓库使用官方 SPDK 固定版本的子模块，以及一个必选兼容补丁和两个可选诊断补丁：

```sh
./scripts/prepare-spdk.sh
# 可选：同时启用 opcode 错误日志和每 qpair 性能统计
./scripts/prepare-spdk.sh --with-rdma-error-opcode --with-rdma-qpair-stats
```

部署与验证见 [SPDK target 文档](docs/spdk-target.md)，修改来源和限制见
[补丁说明](patches/spdk/README.md)。只构建客户端时不需要初始化 SPDK。
