# libgnor

由 GPU 直接发起数据 I/O 的 NVMe-oF RDMA 客户端库。当前构建目标和公开头文件沿用 `libnvmf` 名称 (等待后续提交统一为libgnor)。

客户端构建需要 CUDA、DOCA GPUNetIO/RDMA、Verbs 和 RDMA CM；配置入口为 `CMakeLists.txt`。
SPDK 不参与客户端构建，是可选的服务端及集成验证依赖。

## 构建客户端

在主仓库根目录按本机 CUDA、DOCA、Verbs 环境构建 libgnor：

```sh
cmake -S . -B build
cmake --build build -j"$(nproc)"
```

只构建客户端时不需要初始化 SPDK。CPU 负责控制器初始化、admin queue、Identify、
keep-alive 和 GPU 资源准备；数据 I/O 的提交与完成处理在 GPU 上执行。
CPU 数据 I/O API、CPU channel、CPU-to-GPU 数据示例和独立 Identify 示例已移除。
GPU 外部缓冲区的主机注册接口仍然保留。

当前构建的示例为 `nvmf-gpu-io`、`nvmf-gpu-io-verify`、`nvmf-fio-gpu` 和
`nvmf-fio-gpu-replica`。建议使用新的构建目录，避免把旧目录残留的 CPU 示例误认为本次产物。

应用可通过 `nvmf_ctrl_fd()` 监听主机控制器事件，并调用 `nvmf_ctrl_process()` 处理。
该函数现在返回 `int`：正常为 0，失败为负 errno。存在 GPU channel 时不支持自动重连，
需要恢复时返回 `-ENOTSUP`；库不会在运行中的 GPU kernel 背后重建 QP 或重放数据请求。
应用应停止并同步 GPU 工作，释放外部 GPU 缓冲区，再销毁并重新创建 channel/controller。
GPU I/O 完成仍通过设备端 poll 接口处理。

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

