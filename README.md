# libgnor

由 GPU 直接发起数据 I/O 的 NVMe-oF RDMA 客户端库。项目名称为 `libgnor`，接口和类型使用 `gnor_` 前缀。

客户端构建需要 CUDA、DOCA GPUNetIO/RDMA、Verbs 和 RDMA CM；配置入口为 `CMakeLists.txt`。
SPDK 不参与客户端构建，是可选的服务端及集成验证依赖。

## 构建客户端

构建需要 Linux、CMake 3.16+、C/C++ 编译器、CUDA Toolkit（含 nvcc）、
DOCA SDK（GPUNetIO 主机库和设备静态库、Common、RDMA）、libibverbs、librdmacm
以及 libmlx5 的开发文件。默认启用测试，还需要 Python 3；可用 `-DBUILD_TESTING=OFF` 关闭。
编译和离线测试不需要连接 GPU/RDMA 设备；运行数据 I/O 需要配套硬件及驱动。

在主仓库根目录构建 libgnor：

```sh
cmake -S . -B build -DEXPORT_COMPILE_COMMANDS=OFF
cmake --build build -j"$(nproc)"
```

`DOCA_DIR` 默认为 `/opt/mellanox/doca`，可通过 `-DDOCA_DIR=/path/to/doca` 指定。
CUDA 编译器不在 PATH 时可设置 `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`。
`CMAKE_CUDA_ARCHITECTURES` 默认为 `80`，应按实际 GPU 架构设置；它不代表已验证的硬件列表。
构建配置会检查必需的 GPU 依赖，缺少依赖时直接失败。
`EXPORT_COMPILE_COMMANDS=ON` 会在源码根目录创建编译数据库符号链接；多构建目录并存时建议关闭。

构建产物为 `build/libgnor/libgnor.so` 和 `build/libgnor/libgnor.a`。
库构建目标为 `gnor_shared`、`gnor_static`，也可以用 `--target libgnor` 同时构建两者。
应用包含 `<libgnor/gnor_host.h>`；CUDA 代码额外包含 `<libgnor/gnor_gpu.cuh>`。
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

## 文件组织与接口边界

公开入口为 `include/libgnor/gnor_host.h`（主机 API）和 `gnor_gpu.cuh`（CUDA 描述符与设备端 API）。
源码按 `core/`、`admin/`、`transport/rdma/`、`gpu/`、`util/` 分组；
私有头文件按模块放在 `include/internal/`，协议定义集中在其中的 `protocol/`。

目录表示职责，`gpu/` 可以包含配套的主机初始化代码，DOCA 连接管理属于 `transport/rdma/`。
后续开发遵循 [架构与文件组织约定](docs/architecture.md)，开发代理入口见 [AGENTS.md](AGENTS.md)。

## 无硬件的软件验证

仅运行主机端离线回归测试时，不需要 CUDA、DOCA 或 SPDK。需要 CMake、C/C++ 编译器、
Python 3 和 Verbs/RDMA CM 开发文件（Debian/Ubuntu 对应 `libibverbs-dev`、`librdmacm-dev`）。
下面的配置只注册测试，不生成客户端库，也不提供 CPU 数据 I/O 后端：

```sh
cmake -S . -B build/offline -DGNOR_BUILD_CLIENT=OFF -DBUILD_TESTING=ON
(cd build/offline && ctest --output-on-failure)
```

测试通过 Python 在临时目录编译真实主机代码并运行，CTest 将使用 CMake 选定的 C/C++ 编译器。
也可不经过 CMake，直接执行：

```sh
python3 -m unittest discover -s tests -p test_host_queue_split.py -v
python3 -m unittest discover -s tests -p test_headers.py -v
```

| 测试 | 验证范围 |
| --- | --- |
| `host_queue_split` | admin/data 队列隔离、传输分流、keep-alive、worker 生命周期；模拟 GPU channel 创建失败、资源清理、qid 复用及恢复限制 |
| `header_boundaries` | 普通 C/C++ 独立包含主机 API、仅使用前置声明调用描述符 getter，以及各私有 C 头文件的独立包含检查 |
| `admin_verbs` | 使用模拟 QP/CQ 执行真实 Verbs 管理路径，核对 Connect、Identify、keep-alive 命令和完成处理，拒绝 CPU 数据队列 |

SPDK 准备脚本另有 13 项离线测试，覆盖四种补丁组合、重复执行和本地修改保护。
启用前需要本地 SPDK Git 对象，但不需要编译 SPDK，也不需要其嵌套依赖。
首次获取对象需联网；已有本地 SPDK 修改时保留当前子模块，不要强制重置：

```sh
# 仅在 spdk 尚未初始化时执行
git submodule update --init spdk

cmake -S . -B build/offline -DGNOR_BUILD_CLIENT=OFF -DBUILD_TESTING=ON -DGNOR_TEST_SPDK=ON
(cd build/offline && ctest --output-on-failure)
```

准备脚本测试使用临时 Git 仓库，不修改工作区中的 SPDK 文件；缺少基线对象会在配置时明确报错。
不需要这些测试时使用 `-DGNOR_TEST_SPDK=OFF`（默认值）。

装有完整客户端 SDK 的机器还应验证默认配置及条件编译分支：

```sh
cmake -S . -B build/check -DBUILD_TESTING=ON -DEXPORT_COMPILE_COMMANDS=OFF
cmake --build build/check -j"$(nproc)"
(cd build/check && ctest --output-on-failure)

cmake -S . -B build/check-debug -DBUILD_TESTING=ON -DEXPORT_COMPILE_COMMANDS=OFF \
  -DDEBUG=ON -DMALLOC_DEBUG=ON -DLAT_DEBUG=ON \
  -DGNOR_FIO_GPU_TIMING=ON -DGNOR_GPU_VALIDATE_RDMA_ADDR=OFF
cmake --build build/check-debug -j"$(nproc)"
(cd build/check-debug && ctest --output-on-failure)
```

完整构建的 CTest 还包含 4 个示例的 `--help` 检查；这些命令不初始化 GPU、不连接 target。
构建目录中应生成 `libgnor.so`、`libgnor.a` 和上述 4 个 GPU 示例。
离线测试中的 GPU/Verbs 操作部分由模拟实现代替，不能据此宣称 GPU 数据传输或 RDMA 互通通过。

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

## 后续硬件验证

以下项目需要 GPU、RDMA 网卡和配套 target，当前未执行。
先使用上一节配置的测试 Malloc bdev，保留客户端和服务端日志，记录主仓库提交、
CUDA/DOCA/驱动版本、GPU/NIC 型号、GPU 架构、SPDK 基线、补丁组合和队列深度。

1. 运行 `gnor-gpu-io`：同步/异步及标量/向量读写共 8 项均应显示 `PASS`，退出码为 0。
   任一项失败或初始化失败都应返回非零；超时或挂起同样不算通过。
2. 运行 `gnor-gpu-io-verify`：基本写读、覆盖写、不同 LBA、跨 channel 读取四阶段均应内容匹配，
   最终输出 `PASS` 且退出码为 0。
3. 使用 `gnor-fio-gpu` 做短时间单 channel 验证，然后增加 channel 和队列深度；
   分别检查默认外部缓冲区及 `--buddy` 路径。使用 `--help` 查看完整参数。
   下列示例需替换 target 地址/NQN 和网卡名；它会写入测试盘：

   ```sh
   ./build/examples/gnor-fio-gpu --transport=rdma --traddr=192.0.2.10 --trsvcid=4420 \
     --nqn=nqn.2026-09.io.libgnor:test --ib-dev=mlx5_0 \
     --channels=1 --iodepth=8 --bs=4096 --runtime=10 --iotype=seqwrite
   ```

   完成数应持续增长，检查客户端错误计数和 target 错误日志。
   队列深度必须符合 target 能力，不能把本地队列大小日志当作服务端协商结果。
   replica 示例需按其实际 namespace 配置单独验证，基础示例通过不能替代该验证。
4. 使用应用测试程序验证外部 GPU 缓冲区注册/注销、反复创建/销毁 channel、keep-alive，
   并在 target 断开后检查控制器错误处理。有活动 GPU channel 时恢复应返回 `-ENOTSUP`；
   应用需停止并同步 GPU 工作、注销外部缓冲区，再销毁并重建 channel/controller。
   当前没有自动重连保证，也没有自动执行上述故障注入的脚本。

## 命名和迁移

项目自己的接口、类型和宏使用 `gnor_` / `GNOR_` 前缀。NVMe-oF 协议类型及常量
（例如 `nvmf_connect_data`、`NVMF_NQN_SIZE`），以及 SPDK RPC、补丁和源文件路径保留上游命名。
迁移旧应用时需更新 include、接口调用、CMake target、编译选项和链接库，并重新编译。
CPU 数据 I/O 调用已移除，需要改用 GPU 设备端 API；不能通过机械改前缀恢复这些接口。

本次头文件调整将 `<libgnor/gnor.h>` 改为 `<libgnor/gnor_host.h>`，不保留旧头文件转发层。
主机 API 函数名和参数不变；示例程序名、库名和现有 CMake 构建目标保持不变。
库内部的 `gnor_gpu_io_qp_connect_kernel` 不再从公开头文件声明，应用通过 channel 创建流程完成连接。
