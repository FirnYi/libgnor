# LLM Training

# 编译运行

1. 编译

```bash
cd build
cmake ..
make llm-training-benchmark
```

2. 运行

```bash
sudo ./bin/nvm-llm-training \
  -i /home/wwb/bam_data/llm_training/tinyshakespeare/tiny_shakespeare_train.bin \
  -j /home/wwb/bam_data/llm_training/tinyshakespeare/tiny_shakespeare_val.bin \
  -e /home/wwb/bam_data/llm_training/gpt2_124M_bf16.bin \
  -o /home/wwb/bam_data/llm_training/outputs \
  -b 4 \
  -t 1024 \
  -x 10 \
  -n 1
```

参数解释：
- `-i`: 训练数据路径
- `-j`: 验证数据路径
- `-e`: 初始模型文件路径
- `-o`: 日志输出目录
- `-b`: micro batch size
- `-t`: 序列长度
- `-x`: 训练 step 数量
- `-n`: checkpoint 间隔，`-n 1` 表示每个 step 都写一次 checkpoint，可以通过修改这个参数调整 checkpoint 的频率

## BaM Checkpoint

参考 GeminiFS 的代码，使用 llmc 的源代码以及对应的训练数据、验证数据和模型初始权重：
```bash
const char* hellaswag_path = "/home/wwb/bam_data/llm_training/hellaswag/hellaswag_val.bin";
const char* train_data_pattern = "/home/wwb/bam_data/llm_training/tinyshakespeare/tiny_shakespeare_train.bin";
const char* val_data_pattern = "/home/wwb/bam_data/llm_training/tinyshakespeare/tiny_shakespeare_val.bin";
const char* load_filename = "/home/wwb/bam_data/llm_training/gpt2_124M_bf16.bin"; // bf16 weights of the model
const char* tokenizer_filename = "/home/wwb/bam_data/llm_training/gpt2_tokenizer.bin";
```

核心实现文件为 `train_gpt2_bam.cu` 

现在已经把 checkpoint 的核心读写切到 BaM：

- model checkpoint 写入 libnvm0
- optimizer state (`m`, `v`, `master_weights`) 写入 libnvm0

当前实现里，训练数据和初始模型加载仍然沿用普通文件路径（通过 GDS 加载）；只有 checkpoint 路径改成了 BaM，当前不保存 activation 状态，只保存 model weights 和 optimizer state。

如果需要修改读写 checkpoint 的逻辑，可以主要修改这几个函数：
- bam_init：初始化 BaM controllers
- bam_transfer_contiguous_kernel：负责将数据从 device_ptr 拷贝到 page cache 上，再从 page cache 拷贝到 SSD 上
- bam_write_device_bytes：将数据从 device_ptr 拷贝到 SSD 上
- bam_read_device_bytes：将数据从 SSD 上拷贝到 device_ptr 上
