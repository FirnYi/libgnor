# 文件组织与开发约定

本文是 libgnor 模块划分、头文件依赖、命名和结构变更验证规则的维护入口。
新增代码先按职责选择模块；调整模块边界时，在同一次修改中更新本文及相关构建、测试引用。
[README](../README.md) 保留使用说明和目录概览，[AGENTS.md](../AGENTS.md) 引导开发代理遵循本文。

## 项目边界

libgnor 提供 GPU 直接发起的 NVMe-over-RDMA 数据 I/O。
主机负责控制器初始化、管理命令、keep-alive、连接和 GPU 资源准备。
管理队列使用主机 Verbs 路径，数据队列使用 GPU DOCA 路径；不得通过新增目录或接口恢复 CPU 数据 I/O 后端。
`host` 表示调用位置，`gpu` 表示 GPU 执行模块及其配套资源管理，两者不对应两套数据 I/O 产品接口。

## 源码模块

| 目录 | 职责与归属依据 |
| --- | --- |
| `src/core/` | options、controller、channel、queue 的核心状态和生命周期，以及 transport 注册与查找 |
| `src/admin/` | NVMe 管理命令、keep-alive、管理请求调度、主机 worker 和定时器 |
| `src/transport/rdma/` | RDMA 后端分流、管理入口校验、Verbs 管理传输，以及 GPU 数据队列的 DOCA 资源和连接管理 |
| `src/gpu/` | 设备端 I/O、完成处理、GPU 内存操作，以及配套的主机资源准备和初始化 kernel |
| `src/util/` | 主机侧 buddy/slab 分配器、链表、日志和可复用的基础工具 |
| `examples/` | 使用公开接口的示例和验证程序，不通过私有头文件访问实现细节 |
| `tests/` | 回归测试及其构建入口；允许包含私有头文件和使用模拟后端 |
| `scripts/` | 开发、依赖准备等辅助脚本，不承载库的运行时实现 |

目录按模块职责组织，不按文件扩展名或执行处理器机械分类：

- `src/transport/rdma/doca.c` 在主机执行，负责为 GPU 数据路径建立 DOCA 连接和资源，归属 transport。
- `src/gpu/channel.cu` 同时包含主机资源准备和初始化 kernel，归属 GPU channel 模块。
- `src/core/queue.c` 负责管理队列和数据队列共用的生命周期；主机 worker、定时器和管理请求调度在 `src/admin/queue.c`。
- `src/admin/commands.c` 负责管理命令；channel 属性查询属于 `src/core/channel.c`，不能因历史调用关系继续堆入命令实现。
- 主机分配器放在 `src/util/`，设备端分配逻辑放在 `src/gpu/`；同为内存管理并不意味着应合并到一个文件。

新增文件优先放进已有模块。不要重新建立收纳各类业务代码的 `common/`，也不要用 `host/` 收纳所有在 CPU 上执行的代码。
仅当某项职责具有独立的数据、生命周期或依赖边界时再拆文件或新增子模块；目录通常保持一到两层，不按函数逐个拆文件。

## 公开接口与私有实现

公开头文件位于 `include/libgnor/`：

| 头文件 | 边界 |
| --- | --- |
| `gnor_host.h` | 普通 C/C++ 可独立包含的主机 API：配置、控制器与 channel 生命周期、GPU 内存注册、描述符 getter 声明；不得引入 CUDA/DOCA 头文件或私有头文件 |
| `gnor_gpu.cuh` | CUDA 描述符完整定义、设备端读写、内存操作及完成处理；包含 `gnor_host.h`，可依赖所需 CUDA/DOCA 设备接口 |

主机调用的接口声明归入 `gnor_host.h`，即使名称含有 `gpu`。
例如 `gnor_gpu_get_channel_desc()` 使用前置声明的 `struct gnor_gpu_channel_desc` 指针；
需要构造描述符对象或访问字段的 CUDA 代码包含 `gnor_gpu.cuh`。

库内部 kernel 和辅助接口不因跨源文件调用而成为公开 API。
例如 Connect kernel 声明位于 `include/internal/gpu/connect.cuh`，应用通过 channel 创建流程完成连接。
公开头文件中已有的 GPU 描述符包含设备端使用的布局，变更时需同步检查主机填充与设备端读取代码。
不要为了隐藏实现而破坏两端共享的数据布局。

私有头文件位于 `include/internal/`：

| 子目录 | 内容 |
| --- | --- |
| `core/` | 核心对象定义、生命周期声明和配置常量 |
| `admin/` | 管理请求、命令、worker 与调度接口 |
| `gpu/` | GPU 资源的主机侧私有状态、内部 kernel 及设备辅助接口 |
| `transport/` | transport 抽象、RDMA 后端接口与后端具体状态 |
| `protocol/` | NVMe/NVMe-oF 协议布局、常量与协议辅助定义 |
| `util/` | 基础类型、链表、日志、分配器和通用工具声明 |

当前不保留旧 `gnor.h` 转发头，也不提供内部总头文件。调用方应直接包含实际需要的模块接口。
新增公开接口前先确认应用确实需要它；仅供实现使用的接口留在私有头文件中。

## 依赖规则

1. 头文件应独立可包含并具有 include guard；显式包含其字段、声明和内联函数所需的依赖，不能依赖调用方的 include 顺序。
2. 只引用对象指针时优先前置声明。需要嵌入对象、访问字段或实现内联函数时才包含完整定义。
3. 不建立新的聚合头文件统一导入所有私有类型，也不让每个拆分后的头文件相互全量包含。避免循环 include。
4. 核心对象头文件尽量不引入后端具体布局。Verbs 具体结构保留在 `transport/rdma_verbs.h`；通用入口通过 `transport/rdma.h` 声明，DOCA 调用方无需因此包含 Verbs 私有状态。
5. `protocol/` 不依赖 controller、queue、DOCA 或主机 worker 等运行时状态；`util/` 不反向依赖业务模块。
6. 跨模块调用通过所属模块的私有接口完成。`core/` 的实现可以协调 admin 和 GPU 生命周期，这不要求核心对象头文件导入全部后端定义。
7. 公共 C API 保持 C/C++ 链接兼容；私有 C 接口从 CUDA 翻译单元调用时也要保持正确的 C linkage。移动声明时不得无意改变符号名。

资源生命周期仍需保持现有约束：qid 0 才能启动主机管理 worker；GPU 描述符被使用期间不能在其背后重建 QP。
销毁资源前完成并同步 GPU 工作，先释放外部缓冲区及依赖 DOCA 的 GPU 资源，再释放相应 channel/transport/controller。
结构整理不得改变这些顺序或引入隐式自动重连。

## 命名规则

| 对象 | 规则 | 示例 |
| --- | --- | --- |
| 自有 C/CUDA 源文件、头文件 | 小写下划线，按职责命名 | `gnor_host.h`、`channel_host.h` |
| 新增多词目录 | 小写下划线，层次表达模块归属 | `test_support/`（命名示例，非现有目录） |
| 项目 API、类型、函数 | `gnor_` 前缀与下划线；局部变量和文件内静态辅助函数按上下文命名 | `gnor_channel_create_gpu` |
| 项目配置宏和公共常量 | `GNOR_` 前缀与大写下划线 | `GNOR_GPU_VALIDATE_RDMA_ADDR` |
| 命令行程序和 Shell 入口 | 小写连字符 | `gnor-gpu-io`、`prepare-spdk.sh` |
| Python 脚本 | 小写下划线 | `prepare_spdk.py` |

目录已经表达模块时，不必在文件名重复所有层级，例如 `src/transport/rdma/doca.c` 和 `src/gpu/io.cu`。
源文件名与程序名可以不同：`examples/gnor_gpu_io.cu` 生成 `gnor-gpu-io`。
现有 CMake 库目标为 `gnor_shared`、`gnor_static`，聚合目标为 `libgnor`，库产物为 `libgnor.so` 和 `libgnor.a`。
仅整理源文件时保持这些使用入口稳定。

协议和第三方名称保留原语义，例如 `nvmf_connect_data`、`NVMF_NQN_SIZE`、SPDK RPC 和补丁文件名。
不要对 `nvmf`、`nvme`、`-` 或 `_` 做无范围的全仓库替换。
现有通用工具宏和历史调试开关不要求为满足新命名规则进行无关改名；修改相关接口时再评估迁移范围。

## 结构变更流程

- 先确定职责归属和依赖，再移动文件；机械改名与行为修改尽量分开，便于审核。
- 移动声明时同步修改定义和调用方，避免重复类型定义。纯组织调整应保持函数签名、结构字段布局和执行逻辑。
- 新增、拆分或移动源文件后，更新根目录 `CMakeLists.txt` 的显式源码清单，以及 `tests/test_host_queue_split.py` 中相关测试的链接清单。
- 测试入口变更同步更新 `tests/CMakeLists.txt`；示例路径、文档链接和使用说明也需更新。
- 搜索旧路径和旧声明，区分遗漏引用、迁移说明及需要保留的第三方名称。
- 架构约定发生变化时更新本文；README 保留概览，AGENTS.md 保留入口，避免复制整套规则。

`spdk/` 是第三方子模块，不参与客户端 CMake 构建。配套修改通过 `patches/spdk/` 维护，按
[SPDK 补丁说明](../patches/spdk/README.md)操作。结构整理不要改写上游标识、重置本地覆盖层或把覆盖层提交进子模块。

## 验证要求

按变更影响选择检查，具体命令统一维护在 [README 软件验证](../README.md#无硬件的软件验证)。

| 变更范围 | 需要的验证 |
| --- | --- |
| 纯文档 | 检查引用路径、链接、示例命令与当前实现是否一致，以及 diff 格式；无需重新编译库 |
| 头文件、include 路径或内部类型拆分 | `header_boundaries`，相关主机回归测试；涉及 CUDA 调用方时还需完整客户端构建 |
| 管理队列、请求调度或 RDMA 管理边界 | `host_queue_split`、`admin_verbs`，以及完整客户端构建 |
| 源码迁移、模块拆分或构建清单调整 | 默认和调试配置的完整构建及 CTest；检查共享库、静态库和四个 GPU 示例均生成 |
| SPDK 准备脚本或补丁调整 | 启用 `GNOR_TEST_SPDK` 运行对应离线测试；涉及 target 行为时补充 target 构建和相关集成验证 |
| GPU 数据路径、资源生命周期或连接行为变化 | 软件检查之外，安排实际 GPU/RDMA 验证，步骤见 [README 硬件验证](../README.md#后续硬件验证) |

`GNOR_BUILD_CLIENT=OFF` 仅用于运行不依赖 CUDA/DOCA 的离线测试，不会生成 CPU 数据 I/O 库。
`GNOR_TEST_SPDK=ON` 需要本地 SPDK 基线 Git 对象；默认客户端与主机离线测试不依赖该子模块。
调试构建覆盖 `DEBUG`、`MALLOC_DEBUG`、`LAT_DEBUG`、GPU timing 及地址检查选项的另一组配置。

纯结构重组还应核对移动前后的函数签名、关键结构布局及项目导出符号，避免 include 或 C/C++ linkage 变化造成接口漂移。
缺少 SDK、硬件或 target 时，完成可运行的检查并明确记录未验证项目；不得把模拟测试、编译或 `--help` 通过描述为实际数据 I/O 通过。
