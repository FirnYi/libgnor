# 准备 SPDK RDMA target

SPDK 是 libgnor 的服务端兼容环境，不参与 libgnor 自身的 CMake 构建。
本流程使用官方 SPDK 固定提交和主仓库保存的补丁；不需要访问 OPAFA fork。
基线、补丁来源和统计语义见 [补丁说明](../patches/spdk/README.md)。

## 获取和准备

克隆 libgnor 后，在主仓库根目录执行（需要 Git、Bash、Python 3 和网络）：

```sh
./scripts/prepare-spdk.sh
```

脚本会初始化 `spdk/` 及其嵌套依赖，然后应用必选握手补丁。可选诊断：

```sh
./scripts/prepare-spdk.sh --with-rdma-error-opcode
./scripts/prepare-spdk.sh --with-rdma-qpair-stats
./scripts/prepare-spdk.sh --with-rdma-error-opcode --with-rdma-qpair-stats
```

以上是不同组合的示例，不是需要逐条执行的序列。脚本允许在现有组合上追加补丁，
但不会自动移除补丁。要减少补丁，使用新的干净克隆；不要对有本地工作的目录执行
强制 reset/clean。再次调用时需要继续传入已经启用的所有可选参数。

```sh
# 离线检查源码覆盖层；不初始化嵌套依赖，不代表已经具备编译条件
./scripts/prepare-spdk.sh --skip-submodules

# 核对默认组合已经应用，不下载、不改变工作文件
./scripts/prepare-spdk.sh --check
```

可选组合的 `--check` 也要带对应参数。检查可能在 Git 对象库写入用于比较的临时树，
但不修改真实索引或工作文件。脚本以主仓库索引中的 gitlink 校验 `BASE`，因此修改
基线的维护者需先暂存新的 gitlink，再执行准备脚本。

脚本拒绝：错误 HEAD、额外受跟踪修改、暂存修改、非忽略的未跟踪文件、部分补丁、
不同补丁组合，以及嵌套依赖的本地修改或版本偏移。忽略的构建产物可以保留。
同时只运行一个准备进程，运行期间不要编辑 SPDK 文件。

应用后主仓库显示 `spdk` modified 是预期状态；不要运行 `git add` 或 `git commit`
把补丁覆盖层提交到 SPDK 子模块中，也不要用忽略子模块差异的配置掩盖它。
GitHub 源码压缩包通常不包含子模块内容，此流程要求使用 Git 克隆。

## 构建 target

以下在 Linux 构建机上执行；不需要 CUDA 或 DOCA 来编译 SPDK target。
首次安装系统依赖会调用包管理器，准备脚本本身不会安装系统软件：

```sh
sudo ./spdk/scripts/pkgdep.sh --rdma
cd spdk
./configure --with-rdma --disable-tests --disable-examples
make -j"$(nproc)"
```

结果为 `spdk/build/bin/nvmf_tgt`（相对主仓库）。需要验证其他补丁组合时，在独立干净检出中手动构建。
不要把仅补丁应用通过写成 target 编译或 GPU 实机测试通过。

## 使用 Malloc bdev 验证

在具备 RDMA 网卡的目标机上操作。以下配置使用内存盘，验证程序会写入其数据。
先配置 hugepages；`PCI_ALLOWED=none` 防止 setup 脚本绑定本机存储设备：

```sh
sudo env PCI_ALLOWED=none HUGEMEM=2048 ./spdk/scripts/setup.sh
sudo ./spdk/build/bin/nvmf_tgt -m 0x1 -r /var/tmp/libgnor-spdk.sock
```

在另一个终端创建 transport、内存盘和 subsystem。把地址替换为目标机 RDMA 地址，
把 host NQN 替换为客户端实际使用的 NQN（客户端可通过 options 设置 host NQN）：

```sh
TARGET_RDMA_IP=192.0.2.10
CLIENT_HOST_NQN=nqn.2014-08.org.nvmexpress:uuid:replace-with-client-host-id
RPC=./spdk/scripts/rpc.py
sudo "$RPC" -s /var/tmp/libgnor-spdk.sock nvmf_create_transport -t RDMA -q 128 -c 4096
sudo "$RPC" -s /var/tmp/libgnor-spdk.sock bdev_malloc_create -b Malloc0 256 512
sudo "$RPC" -s /var/tmp/libgnor-spdk.sock nvmf_create_subsystem nqn.2026-09.io.libgnor:test -s LIBGNOR0001
sudo "$RPC" -s /var/tmp/libgnor-spdk.sock nvmf_subsystem_add_host nqn.2026-09.io.libgnor:test "$CLIENT_HOST_NQN"
sudo "$RPC" -s /var/tmp/libgnor-spdk.sock nvmf_subsystem_add_ns nqn.2026-09.io.libgnor:test Malloc0
sudo "$RPC" -s /var/tmp/libgnor-spdk.sock nvmf_subsystem_add_listener nqn.2026-09.io.libgnor:test -t rdma -a "$TARGET_RDMA_IP" -s 4420
```

若示例程序使用自动生成的 host NQN，可在隔离测试网络中创建 subsystem 时使用
`-a` 允许任意 host，并省略 `nvmf_subsystem_add_host`；生产配置应显式授权 host。
不要混淆 `nvmf_create_subsystem -a` 和 listener 的 `-a <IP>`。

在客户端先按本机 CUDA、DOCA、Verbs 环境构建 libgnor：

```sh
cmake -S . -B build
cmake --build build -j"$(nproc)"
./build/examples/nvmf-io --transport=rdma --traddr=192.0.2.10 --trsvcid=4420 --nqn=nqn.2026-09.io.libgnor:test
./build/examples/nvmf-gpu-io-verify --transport=rdma --traddr=192.0.2.10 --trsvcid=4420 --nqn=nqn.2026-09.io.libgnor:test --ib-dev=mlx5_0
```

GPU 验证程序覆盖读写和跨 channel 检查；仍需另测重连、长时间负载和错误路径。
当前主库 CMake 的 CPU 示例也链接 CUDA/DOCA 相关库，不代表 CPU 示例可在没有这些
构建依赖时独立编译。target 不需要这些客户端依赖。

## 验证与记录

无需 RDMA 硬件的脚本集成测试：

```sh
python3 -m unittest discover -s tests -p 'test_prepare_spdk.py' -v
```

测试使用本地临时 Git 仓库、实际基线的 RDMA 源码和真实补丁，覆盖四组合、幂等性、
追加选项、拒绝隐式移除、错误 HEAD、额外/暂存/未跟踪修改、部分补丁和嵌套依赖保护。
不会重置工作区的 SPDK。仓库不再配置 GitHub Actions 工作流；构建完成后，可手动运行上游 RDMA 单元测试：

```sh
./spdk/test/unit/lib/nvmf/rdma.c/rdma_ut
```

硬件验证记录至少包括：

| 项目 | 需记录内容 |
| --- | --- |
| 环境 | 内核、GPU/网卡型号、固件、驱动、CUDA、DOCA 版本 |
| 源码 | 主仓库 SHA、SPDK SHA、三个补丁中启用哪些 |
| 参数 | 队列数/深度、SRQ 设置、I/O 大小、target 后端 |
| 功能 | CPU/GPU 握手、双 channel、多队列、重连、读写数据一致性 |
| 队列边界 | 低于/等于 128；超出 target 能力时的失败行为 |
| opcode | 可控错误下 SEND/DATA opcode，RECV unavailable，断连不崩溃 |
| 统计 | 管理队列排除、各 qpair 独立、空闲零速率、重连重新计数 |
| 性能 | 关闭/开启统计时的吞吐、延迟及测试时长 |

本次重组不声明任何新的 GPU/RDMA 实机兼容性结果。源码检查、构建、硬件运行三层
结果应分别记录。遇到问题先保存完整补丁选项和 target/客户端日志，不要通过升级
SPDK 或盲目重置子模块掩盖问题。

### 本次本地验证记录（2026-09-27）

环境：Ubuntu 24.04.3、Linux 6.8.0-106-generic、GCC 12.4.0、Python 3.12.3；
使用固定的 SPDK 及其内置 DPDK/ISA-L 子模块。配置命令为
`./configure --with-rdma --disable-tests --disable-examples`，构建使用 `make -j8`。
此配置仍构建上游单元测试。

| 补丁组合 | `nvmf_tgt` 构建 | 上游 `rdma_ut` |
| --- | --- | --- |
| 默认 | 通过 | 9 项测试、579 个断言通过 |
| 默认 + opcode | 通过 | 9 项测试、579 个断言通过 |
| 默认 + stats | 通过 | 9 项测试、579 个断言通过 |
| 默认 + opcode + stats | 通过 | 9 项测试、579 个断言通过 |

13 项准备脚本集成测试通过，包含四种组合的重复运行。Bash 语法、ShellCheck、Python
语法和 workflow YAML 解析通过。上游 RDMA 单元测试未覆盖所有新增诊断行为；表中
结果不替代上述硬件验证清单。原 GitHub Actions 工作流现已移除，后续验证需手动执行。
