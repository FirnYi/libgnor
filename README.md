# libgnor

面向 CPU/GPU 的 NVMe-oF RDMA 客户端库。当前构建目标和公开头文件沿用 `libnvmf` 名称 (等待后续提交统一为libgnor)。

客户端构建需要 CUDA、DOCA GPUNetIO/RDMA、Verbs 和 RDMA CM；配置入口为 `CMakeLists.txt`。
SPDK 不参与客户端构建，是可选的服务端及集成验证依赖。

## 构建客户端

在主仓库根目录按本机 CUDA、DOCA、Verbs 环境构建 libgnor：

```sh
cmake -S . -B build
cmake --build build -j"$(nproc)"
```

只构建客户端时不需要初始化 SPDK。当前主库 CMake 的 CPU 示例也链接 CUDA/DOCA
相关库，不代表 CPU 示例可在没有这些构建依赖时独立编译。

## 连接 SPDK target

先按 [SPDK target 配置与补丁说明](patches/spdk/README.md)准备官方 SPDK 子模块、
应用补丁并创建 target；该文档也介绍了两个可选诊断补丁和 host 授权配置。
SPDK target 本身不需要 CUDA 或 DOCA。

在客户端运行以下 GPU I/O 示例。将 `--traddr`、`--trsvcid` 和 `--nqn` 替换为 target 的
RDMA 地址、监听端口和 subsystem NQN，将 `--ib-dev` 替换为客户端 RDMA 网卡名称。
客户端的 host NQN 必须符合 target 的授权配置；自动生成 host NQN 时的测试配置见上述文档。
示例会写入数据，应连接用于测试的 Malloc bdev。

```sh
./build/examples/nvmf-gpu-io --transport=rdma --traddr=192.0.2.10 --trsvcid=4420 --nqn=nqn.2026-09.io.libgnor:test --ib-dev=mlx5_0
./build/examples/nvmf-gpu-io-verify --transport=rdma --traddr=192.0.2.10 --trsvcid=4420 --nqn=nqn.2026-09.io.libgnor:test --ib-dev=mlx5_0
```

