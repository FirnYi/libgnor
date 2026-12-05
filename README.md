# libgnor

由 GPU 直接发起数据 I/O 的 NVMe-oF RDMA 客户端库。项目名称为 `libgnor`，接口和类型使用 `gnor_` 前缀。

客户端构建需要 CUDA、DOCA GPUNetIO/RDMA、Verbs 和 RDMA CM；配置入口为 `CMakeLists.txt`。
SPDK 不参与客户端构建，是可选的服务端及集成验证依赖。

## 构建客户端

在主仓库根目录按本机 CUDA、DOCA、Verbs 环境构建 libgnor：

```sh
cmake -S . -B build
cmake --build build -j"$(nproc)"
```

构建产物为 `build/libgnor/libgnor.so` 和 `build/libgnor/libgnor.a`。
库构建目标为 `gnor_shared`、`gnor_static`，也可以用 `--target libgnor` 同时构建两者。
应用包含 `<libgnor/gnor.h>`；CUDA 代码额外包含 `<libgnor/gnor_gpu.cuh>`。
直接链接库时使用 `-lgnor`，CUDA 设备代码的完整链接配置可参考示例的 CMake target。
本次统一切换头文件、接口和库名称，不提供旧名称兼容层。

GPU 调试选项为 `GNOR_FIO_GPU_TIMING`（默认 OFF）和
`GNOR_GPU_VALIDATE_RDMA_ADDR`（默认 ON）。

只构建客户端时不需要初始化 SPDK。CPU 负责控制器初始化、admin queue、Identify、
keep-alive 和 GPU 资源准备；数据 I/O 的提交与完成处理在 GPU 上执行。
CPU 数据 I/O API、CPU channel、CPU-to-GPU 数据示例和独立 Identify 示例已移除。
GPU 外部缓冲区的主机注册接口仍然保留。

当前构建的示例为 `gnor-gpu-io`、`gnor-gpu-io-verify`、`gnor-fio-gpu` 和
`gnor-fio-gpu-replica`。建议使用新的构建目录，避免混入旧名称的库和示例产物。

应用可通过 `gnor_ctrl_fd()` 监听主机控制器事件，并调用 `gnor_ctrl_process()` 处理。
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
自动生成的 host NQN 现在使用 `nqn.2014-08.org.nvmexpress:libgnor:` 前缀。
显式设置的 host NQN 保持原值；已有 target 授权应使用实际传入或生成的 host NQN。
示例会写入数据，应连接用于测试的 Malloc bdev。

```sh
./build/examples/gnor-gpu-io --transport=rdma --traddr=192.0.2.10 --trsvcid=4420 --nqn=nqn.2026-09.io.libgnor:test --ib-dev=mlx5_0
./build/examples/gnor-gpu-io-verify --transport=rdma --traddr=192.0.2.10 --trsvcid=4420 --nqn=nqn.2026-09.io.libgnor:test --ib-dev=mlx5_0
```

