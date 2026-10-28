CUDA Kernel 启动参数 sharedMemBytes 与 stream

完整语法：`kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args)`

### sharedMemBytes：动态共享内存大小

**含义**：每个 block 额外申请的**动态共享内存**字节数。

**形象比喻**：把 block 想象成一个小组，共享内存是小组公用的白板。  
- 静态共享内存：在代码里写 `__shared__ float buf[256]`，白板大小写死  
- 动态共享内存：通过 `sharedMemBytes` 在启动时指定大小，kernel 里用 `extern __shared__ float s[]` 使用

**资源影响**：  
- 共享内存在 GPU 片内，与全局显存是不同资源池  
- 每个 SM 的共享内存有限（如 48KB–164KB，依架构而定）  
- `sharedMemBytes * 实际启动的 block 数` 不能超过该 kernel 所在 SM 的可用共享内存  
- 设为 0 表示不申请动态共享内存（本项目中 bench_kernel 即如此）

**示例**：

```cuda
// Kernel：用动态共享内存做块内归约
__global__ void sum_reduce(float *out, const float *in) {
    extern __shared__ float s[];  // 大小由 launch 时传入
    int tid = threadIdx.x;
    s[tid] = in[blockIdx.x * blockDim.x + tid];
    __syncthreads();
    // ... 归约 ...
}
// 启动：每个 block 需要 256 个 float = 1024 字节
sum_reduce<<<100, 256, 1024>>>(out, in);  // 第三个参数 1024 即 sharedMemBytes
```

---

### stream：执行队列

**含义**：该 kernel 被放入哪个 **CUDA 流** 执行。流是 GPU 上的任务队列。

**形象比喻**：  
- 默认流（stream 0）：单条流水线，所有任务按顺序执行  
- 非默认流：多条流水线，不同流中的任务可并行执行（在硬件资源允许时）

**执行关系**：  
- 同一流内：kernel A 完成后再执行 kernel B  
- 不同流间：kernel A（流 1）和 kernel B（流 2）可同时执行

**资源影响**：  
- stream 不直接“分配” GPU 算力，SM、寄存器等是固定硬件  
- stream 影响**调度顺序和并行度**：多流可提高 occupancy，让更多 block 同时驻留  
- 每个流里的 kernel 仍然共享同一块 GPU，竞争相同的 SM

**示例**（与 nvmf-gpu-bench 类似）：

```cuda
cudaStream_t stream0, stream1;
cudaStreamCreate(&stream0);
cudaStreamCreate(&stream1);

// 两个 kernel 可能在不同 SM 上同时跑
kernel_A<<<1, 32, 0, stream0>>>(...);   // 在 stream0 上执行
kernel_B<<<1, 32, 0, stream1>>>(...);   // 在 stream1 上执行

// 若都用默认流 0，则 B 会等 A 完成后再跑
// kernel_A<<<1, 32>>>(...);  // 等价于 stream=0
// kernel_B<<<1, 32>>>(...);  // 必须等 A 完成
```

本项目中 `bench_kernel<<<1, 1, 0, streams[c]>>>`：  
每个 channel 使用独立 stream，多个 channel 的 kernel 可并发执行，从而提升总吞吐。