# 《Transformer Inference Arithmetic》精读与深度解析手册

> **原作者**：kipply ([https://kipp.ly/p/transformer-inference-arithmetic](https://kipp.ly/p/transformer-inference-arithmetic))  
> **整理与解析**：针对大模型推理优化的第一性原理系统精读

---

## 目录
1. [引言与硬件基准（Core Hardware Specs）](#0-引言与硬件基准)
2. [第一部分：KV Cache（原理、显存占用与 208 临界比值）](#1-kv-cache)
3. [第二部分：Capacity（显存容量与装载瓶颈）](#2-capacity)
4. [第三部分：Model Parallelism（张量并行与通信开销）](#3-model-parallelism)
5. [第四部分：Latency Calculations（端到端推理延迟公式）](#4-latency-calculations)
6. [第五部分：Batch Sizes（批大小权衡与 Flops/Byte 比率）](#5-batch-sizes)
7. [第六部分：Flops Counting（为什么每 Token 计算量是 2P）](#6-flops-counting)
8. [第七部分：Intermediate Memory Costs（中间激活与访存瓶颈）](#7-intermediate-memory-costs)
9. [第八部分：Comparing Against Real Benchmarks（实测对比与损耗归因）](#8-comparing-against-real-benchmarks)
10. [文末思考题（Exercises）精解](#9-exercises-精解)
11. [附录：用 vLLM Bench 在 Ubuntu 上复现第八部分（Llama-2-13B）](#10-附录用-vllm-bench-复现第八部分)

---

## 0. 引言与硬件基准

大模型推理延迟和显存分析不需要复杂的数学，基于**第一性原理（First-principles reasoning）**即可给出极其精准的工程预估。

### 硬件基准常数（以单张 NVIDIA A100 40GB SXM 为例）
- **算力（Peak Compute, $A_f$）**：$312 \text{ TFLOPs/s} = 312 \times 10^{12} \text{ FLOP/s}$（FP16/BF16 Tensor Core）
- **显存带宽（Memory Bandwidth, $A_{bm}$）**：$1.5 \text{ TB/s} = 1.5 \times 10^{12} \text{ Byte/s}$
- **卡间通信带宽（NVLink, $A_c$）**：单向 $300 \text{ GB/s} = 300 \times 10^9 \text{ Byte/s}$（双向 600 GB/s）
- **通信固定延迟（Latency）**：约 $8 \ \mu\text{s}$ / 次
- **数据精度假设**：统一采用 FP16/BF16，即 **1 个参数/数据 = 2 Bytes**。

### 核心比值：算力强度临界点（Arithmetic Intensity Threshold）
$$\text{Ratio} = \frac{A_f}{A_{bm}} = \frac{312 \times 10^{12} \text{ FLOP/s}}{1.5 \times 10^{12} \text{ Byte/s}} = 208 \text{ FLOPs/Byte}$$

**物理含义**：
- GPU 从显存读取 1 个字节的时间内，计算核心可以完成 208 次浮点运算。
- 若处理每个字节伴随的计算量 $< 208$ 次，为 **显存带宽受限（Memory Bandwidth Bound）**，算力闲置；
- 若处理每个字节伴随的计算量 $> 208$ 次，为 **算力受限（Compute / FLOPs Bound）**。

---

## 1. KV Cache

### 1.1 动机与原理
大模型推理包含两个阶段：
1. **Prefill（Prompt 阶段）**：并行处理输入的所有 Prompt tokens，计算强度高，属于 Compute-bound。
2. **Decode（自回归生成阶段）**：逐个 Token 生成。生成第 $t$ 个 Token 时需要对前面所有 $t-1$ 个历史 Token 做 Attention。

如果不保存中间结果，每生成一个新 Token 都必须把历史 Token 的 Key 和 Value 从头重算一次，总计算复杂度为 $O(N^2)$。因此我们将历史 Token 的 $K, V$ 向量保存在显存中，称为 **KV Cache**，使生成时间复杂度降为 $O(N)$。

### 1.2 KV Cache 显存占用计算
KV Cache 张量形状为：`[batch_size, 2, n_layers, n_heads, d_head]`。

每个 Token 跨所有 Transformer 层所消耗的显存字节数为：
$$\text{Bytes per token} = 2 \times 2 \times n_\text{layers} \times n_\text{heads} \times d_\text{head} = 4 \cdot n_\text{layers} \cdot d_\text{model} \quad (\text{Bytes})$$

- 因子 2：分别存储 $K$ 和 $V$；
- 因子 2：FP16 数据格式（2 Bytes/element）；
- $n_\text{heads} \times d_\text{head} = d_\text{model}$：模型隐藏层维度。

> **实例（52B 模型，64 层，$d_\text{model} = 8192$）**：
> $$\text{Size per token} = 4 \times 64 \times 8192 = 2,097,152 \text{ Bytes} \approx 2 \text{ MB / token}$$
> 长度为 2048 的单个请求，仅 KV Cache 就需要占据 $2048 \times 2 \text{ MB} = 4 \text{ GB}$ 显存。

### 1.3 算力需求与 208 临界点推导
矩阵向量乘法（GEMV，维度 $1 \times d$ 乘 $d \times d$）的计算量为 $2d^2$ FLOPs（每次点积包含 $d$ 次乘法与 $d$ 次加法）。

计算单个 Token 的 $K, V$ 所需的浮点运算量为：
$$\text{FLOPs}_{kv} = 2 \times 2 \cdot n_\text{layers} \cdot d_\text{model}^2 = 4 \cdot n_\text{layers} \cdot d_\text{model}^2$$

- **读取 $W_k, W_v$ 权重所需时间**：
  $$\text{Time}_\text{mem} = \frac{4 \cdot n_\text{layers} \cdot d_\text{model}^2 \text{ Bytes}}{1.5 \times 10^{12} \text{ Byte/s}}$$
- **计算 $B$ 个 Token 的 $K, V$ 所需时间**：
  $$\text{Time}_\text{compute} = \frac{B \cdot 4 \cdot n_\text{layers} \cdot d_\text{model}^2 \text{ FLOPs}}{312 \times 10^{12} \text{ FLOP/s}}$$

令 $\text{Time}_\text{mem} = \text{Time}_\text{compute}$，模型结构参数全部约去：
$$B = \frac{312 \times 10^{12}}{1.5 \times 10^{12}} = 208$$

### 1.4 核心结论
- **$B \le 208$（单卡 A100）**：推理处于纯粹的 Memory-bound。计算 1 个 Token 的耗时与同时计算 208 个 Token 的耗时几乎完全相同（约 69 ms 单卡读完整模型权重的时间）。
- **极小 Batch 的权衡**：当显存极度紧缺且处于 Memory-bound 时，甚至可以放弃 KV Cache 改为重算，把显存留给更大的 Batch 或更长的上下文。

---

## 2. Capacity

GPU 显存主要承载两部分：**模型权重（Weights）** 与 **动态显存（KV Cache）**。

### 2.1 模型权重显存占用
对于参数量为 $P$ 的模型（FP16 精度）：
$$\text{Memory}_\text{weights} = 2 \cdot P \quad (\text{Bytes})$$

对于 52B 模型：
$$52 \times 10^9 \times 2 \text{ Bytes} \approx 104 \text{ GB}$$

### 2.2 多卡容量划分
- 1 张 A100（40GB）：完全装不下 104GB。
- 3 张 A100（120GB）：
  - 剩余可用显存：$120 - 104 = 16 \text{ GB}$。
  - 最大容纳 Token 数：$\frac{16 \text{ GB}}{0.002 \text{ GB/token}} \approx 8000 \text{ tokens}$。
  - 仅支持 $\text{Batch Size} = 4$（每条 2048 长度），极易发生 OOM。
- 4 张 A100（160GB）：
  - 剩余可用显存：$160 - 104 = 56 \text{ GB}$。
  - 最大容纳 Token 数：$\frac{56 \text{ GB}}{0.002 \text{ GB/token}} \approx 28000 \text{ tokens}$。
  - 既符合 2 的幂次切分，又能支撑更大的 Batch 并发。

---

## 3. Model Parallelism

为了将模型分摊到 $N$ 张 GPU 上，通常采用 **张量并行（Tensor Parallelism, TP）**。

### 3.1 切分机制（Megatron-LM 范式）
- **权重分摊**：每张 GPU 仅加载 $\frac{1}{N}$ 的参数，显存搬运与计算 FLOPs 均除以 $N$。
- **Attention 层**：
  - $W_q, W_k, W_v$ 按列切分（Column Parallel），每张卡独立计算部分 Attention Heads，KV Cache 自然分布在各卡上；
  - 输出投影 $W_o$ 按行切分（Row Parallel），最后执行一次 **All-Reduce** 同步。
- **MLP 层**：
  - 第一个线性层 $W_1$ 按列切分，中间经过激活函数；
  - 第二个线性层 $W_2$ 按行切分，最后执行一次 **All-Reduce** 同步。

### 3.2 通信量推导
每个 All-Reduce 操作在 $N$ 张卡环形通信中，单卡传输字节数为 $\frac{2(N-1)}{N} \times \text{激活大小}$。
- Attention 阶段：1 次 All-Reduce，传输 $\approx 2 \cdot d_\text{model}$ 字节。
- MLP 阶段：1 次 All-Reduce，传输 $\approx 2 \cdot d_\text{model}$ 字节。
- **每层总通信量**：
  $$\text{Comms per layer} = 4 \cdot \left(\frac{N-1}{N}\right) d_\text{model} \approx 4 \cdot d_\text{model} \quad (\text{Bytes})$$

---

## 4. Latency Calculations

根据计算强度，单 Token 解码延迟分为两类估算公式：

### 4.1 小 Batch（Batch Size = 1，Memory-bound）
此时瓶颈在于从显存读取全部模型参数，加上卡间 NVLink 的固定通信时延：

$$\text{Time}_\text{total} = \text{Time}_\text{compute} + \text{Time}_\text{comms}$$

$$\text{Time}_\text{compute} = \frac{2 \cdot P \cdot 2 \text{ Bytes}}{N \cdot A_{bm}}$$
$$\text{Time}_\text{comms} = 4 \cdot n_\text{layers} \cdot \tau_\text{latency} \quad (\tau_\text{latency} \approx 8 \ \mu\text{s})$$

> **实例（52B 模型，4 张 A100）**：
> - 显存读取时间：$\frac{104 \text{ GB}}{4 \times 1.5 \text{ TB/s}} = \frac{104}{6000} \approx 17.3 \text{ ms}$
> - 通信固定时延：$4 \times 64 \times 8 \ \mu\text{s} \approx 2.0 \text{ ms}$
> - 总单步延迟 $\approx 19.3 \text{ ms/token}$

### 4.2 大 Batch（如 Batch Size = 512，Compute-bound）
此时计算与通信通过流水重叠（Overlap），延迟取二者最大值：

$$\text{Time}_\text{total} = \max(\text{Time}_\text{compute}, \text{Time}_\text{comms})$$

$$\text{Time}_\text{compute} = \frac{2 \cdot P \cdot B}{N \cdot A_f}$$
$$\text{Time}_\text{comms} = \frac{4 \cdot n_\text{layers} \cdot B \cdot d_\text{model} \times 2 \text{ Bytes}}{A_c}$$

---

## 5. Batch Sizes

### 5.1 临界 Batch Size
系统从 Memory-bound 切换到 Compute-bound 的理论 Batch Size 为：
$$B_\text{crit} = \frac{A_f}{A_{bm}} = 208$$
- 当 $B < 208$ 时，增大 Batch Size 不会显著增加每个 Batch 的处理耗时，吞吐量（Tokens/sec）线性增长；
- 当 $B > 208$ 时，算力打满，每个 Batch 的处理时间随 $B$ 线性增长，吞吐量趋于饱和。

### 5.2 算力通信比（FLOPs per Byte of Comms）
为了确保通信不拖慢计算，各切分阶段的计算量与通信量之比必须大于硬件的算力通信比：
$$\text{Hardware Ratio} = \frac{A_f}{A_c} = \frac{312 \times 10^{12} \text{ FLOP/s}}{300 \times 10^9 \text{ Byte/s}} = 1040 \text{ FLOPs/Byte}$$

各阶段操作的算力通信比矩阵：

| 模块 | $Q,K,V$ 投影 | 输出投影 $W_o$ | MLP $W_1$ | MLP $W_2$ |
| :--- | :--- | :--- | :--- | :--- |
| **FLOPs** | $3B \cdot d_\text{model}^2$ | $B \cdot d_\text{model}^2$ | $4B \cdot d_\text{model}^2$ | $4B \cdot d_\text{model}^2$ |
| **通信字节 (Bytes)** | $B \cdot d_\text{model}$ | $B \cdot d_\text{model}$ | $B \cdot d_\text{model}$ | $B \cdot d_\text{model}$ |
| **FLOPs / Byte** | $3 \cdot d_\text{model}$ | $d_\text{model}$ | $4 \cdot d_\text{model}$ | $4 \cdot d_\text{model}$ |

**判据**：只要单卡分配到的隐藏维度 $d_\text{model} \ge 1040$，通信耗时就能被计算完全掩盖（Hide Comms）。

---

## 6. Flops Counting

为什么每个 Token 的前向计算量严格等于 **$2P$ FLOPs**？

逐层拆解单层 Transformer（隐藏维度为 $d$）：
1. **$Q,K,V$ 线性投影**：3 个 $d \times d$ 矩阵 $\rightarrow 3 \times 2d^2 = 6d^2$ FLOPs
2. **Attention 输出投影 $W_o$**：1 个 $d \times d$ 矩阵 $\rightarrow 2d^2$ FLOPs
3. **MLP 升维与降维**：$W_1 (d \rightarrow 4d)$ 与 $W_2 (4d \rightarrow d)$ $\rightarrow 2 \times 2 \times (4d \times d) = 16d^2$ FLOPs
4. **单层汇总**：
   - 参数量：$4d^2 (\text{Attn}) + 8d^2 (\text{MLP}) = 12d^2$
   - 浮点计算量：$6d^2 + 2d^2 + 16d^2 = 24d^2 = 2 \times \text{参数量}$
5. **所有层求和**：总计算量 $= 2 \cdot n_\text{layers} \cdot 12d^2 = \mathbf{2P \text{ FLOPs}}$。

> **注**：Softmax、LayerNorm、残差连接等为向量级运算，计算复杂度为 $O(d)$，相比矩阵乘法 $O(d^2)$ 占比 $< 0.1\%$，可忽略不计。

---

## 7. Intermediate Memory Costs

在前面的章节中，我们的 FLOPs 计数几乎完全聚焦在大矩阵乘法（GEMM / GEMV，如线性投影层和 MLP 层）。但在真实的 Transformer 执行过程中，还存在大量非 GEMM 算子。

本节基于经典论文 *《Data Movement Is All You Need》* 的视角，深入剖析**中间激活值（Intermediate Activations）、非 GEMM 算子的访存开销以及 GPU 算子融合（Kernel Fusion）** 对端到端延迟的实质影响。

---

### 7.1 Transformer 算子的三大分类

在底层的硬件执行视角，Transformer 的所有操作可以划分为三类：

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Transformer 底层算子分类                        │
├─────────────────────────┬──────────────────────────────────────────────┤
│ 1. 张量收缩             │ 矩阵乘法（GEMM/GEMV）：QKV 投影、Wo 输出投影、│
│    (Tensor Contractions)│ MLP W1/W2 升降维。计算密集，耗费大量 FLOPs。 │
├─────────────────────────┼──────────────────────────────────────────────┤
│ 2. 统计归一化           │ Softmax、LayerNorm / RMSNorm。               │
│    (Statistical Norms)  │ 需要规约求和计算均值/方差/指数和，访存密集。 │
├─────────────────────────┼──────────────────────────────────────────────┤
│ 3. 逐元素算子           │ 激活函数（GELU/ReLU/SwiGLU）、Bias Add、     │
│    (Element-wise Ops)   │ Dropout、残差连接相加。纯逐点计算，极度访存。│
└─────────────────────────┴──────────────────────────────────────────────┘
```

#### 为什么非 GEMM 算子的延迟不能用 FLOPs 估算？
- 硬件标称的 **312 TFLOPs/s** 算力是专门针对张量乘加单元（Tensor Core 乘加指令，Multiply-Add）给出的。
- LayerNorm、Softmax 和 ReLU 等算子虽然也做数学运算，但其运算强度（FLOPs per Byte）极低（通常 $< 1 \sim 2$），远低于硬件平衡点（208 FLOPs/Byte）。
- **核心结论**：这些非 GEMM 算子的瓶颈**百分之百在显存读写（Memory Bandwidth Bound）**。计算它们的时间并不取决于做了多少次加减法，而是取决于**从显存读写激活值张量（Read/Write Activations）花费了多长时间**。

---

### 7.2 令人震惊的实测现象：Softmax 为什么比 QKV 计算还慢？

引用 *《Data Movement Is All You Need》* 论文中的实测数据（Table A.1）：
在一个 336M 参数量（$n_\text{layers} = 24, d_\text{model} = 1024$）的 BERT 级别模型中：
- **Softmax 的执行延迟居然略高于计算 Q, K, V 投影的总耗时！**（QKV 投影计算量是整个模型的核心，而 Softmax 甚至不需要任何大矩阵乘法）。

#### 为什么会这样？—— 内存往返次数（Round-trips）的诅咒
GPU 执行任务是以 **Kernel（核函数）** 为单位调度的：
1. **未充分融合的 Softmax** 通常包含以下多个连续步骤：
   - Step 1: 从显存读取矩阵 $\rightarrow$ 计算每行最大值 $\text{max}(x)$（防溢出） $\rightarrow$ 写回显存。
   - Step 2: 从显存读取数据和最大值 $\rightarrow$ 计算分子 $\exp(x - \text{max})$ $\rightarrow$ 写回显存。
   - Step 3: 从显存读取 $\exp$ 结果 $\rightarrow$ 求和计算分母 $\sum \exp$ $\rightarrow$ 写回显存。
   - Step 4: 从显存读取分子与分母 $\rightarrow$ 执行除法归一化 $\rightarrow$ 写回显存。
2. 整个流程经历了 **4 次读取 + 4 次写入**（共 8 次显存往返）！对于 $1.5 \text{ TB/s}$ 的显存带宽，频繁搬运整个注意力矩阵造成了严重的显存带宽拥堵。

---

### 7.3 GPU 算子融合（Kernel Fusion）

为了解决内存搬运瓶颈，现代高性能推理框架（如 FasterTransformer、TensorRT-LLM、vLLM 以及 FlashAttention）广泛采用了 **算子融合（Kernel Fusion）**：

```
【未融合状态 (Multiple Kernels)】
  [Global Memory] ──(Read)──> [Kernel 1: Add] ──(Write)──> [Global Memory]
  [Global Memory] ──(Read)──> [Kernel 2: Mul] ──(Write)──> [Global Memory]
  * 代价：2 次读 + 2 次写，两次启动 Kernel 开销

【融合后 (Fused Kernel)】
  [Global Memory] ──(Read)──> [Fused Kernel: Add + Mul in SRAM/Registers] ──(Write)──> [Global Memory]
  * 收益：1 次读 + 1 次写，中间结果暂存在片上寄存器/SRAM 中，减少 50% 显存访存！
```

- **理想 Softmax 融合**：在 GPU 片上共享内存（Shared Memory / SRAM）中一次性完成减最大值、求指数、累加和除法归一化，将访存压缩为 **1 次读 + 1 次写**。
- **Attention 整体融合（FlashAttention 的前身思想）**：作者指出计算 $Q \times K^T$ 产生的大矩阵如果直接写入显存再读出来做 Softmax，是极大的浪费；将 GEMM 与 Softmax 在片上融合计算，能节省巨量显存带宽。

---

### 7.4 模型尺度缩放效应：为什么模型越大，中间激活开销占比越小？

作者给出了一个非常漂亮的**量纲缩放推导（Scaling Analysis）**：

假设模型隐藏层维度为 $d_\text{model}$：
1. **非 GEMM 中间激活算子（LayerNorm, Bias, Softmax, Residual）**：
   - 操作的张量大多是 $1 \times d_\text{model}$ 的向量或中间状态。
   - **显存搬运量按 $O(d_\text{model})$ 线性增长**。
   - 因此中间激活耗费的时间随维度增长为 **$8$ 倍**（当 $d_\text{model}$ 扩大 8 倍时）。
2. **张量收缩大算子（GEMM / GEMV）**：
   - 权重矩阵尺寸为 $d_\text{model} \times d_\text{model}$。
   - **参数量与计算量按 $O(d_\text{model}^2)$ 二次方增长**。
   - 因此主 GEMM 耗费的计算量随维度增长为 **$8^2 = 64$ 倍**。

#### 定量对比结果：
- **在 336M 小模型上（$d_\text{model} = 1024$）**：
  中间激活与非 GEMM 算子的访存耗时占到了整个模型推理总延迟的 **43%**（几乎占了一半耗时！）。
- **在 52B 大模型上（$d_\text{model} = 8192$，$d_\text{model}$ 扩大 8 倍）**：
  GEMM 计算量增长了 64 倍，而向量访存仅增长 8 倍。经计算，中间激活占总延迟的比例急剧下降至仅约 **5%**。

> **核心结论**：**模型越大，Transformer 就越接近纯粹的 GEMM 矩阵乘法**。对于 52B/70B 以上的超大模型，我们在粗算推理延迟时忽略 LayerNorm 和激活函数等中间损耗（误差仅 ~5%），这是第一性原理简化公式依然非常精确的数学根源。

---

## 8. Comparing Against Real Benchmarks

在前面的章节中，我们通过第一性原理建立了理论推理延迟模型。在这一节中，作者使用真实工业级推理引擎 **NVIDIA FasterTransformer**（已良好实现算子融合与张量并行）在 NVIDIA A100 GPU 上实测了一个 **13B 参数量**的模型，验证第一性原理计算与真实性能的贴合程度，并对其中的各项偏差进行**逐毫秒（ms）与微秒（$\mu\text{s}$）级的深度定量剖析**。

---

### 8.1 实验配置与基准参数

- **测试模型**：13B 模型（$n_\text{layers} = 40$ 层, $n_\text{heads} = 40$ 头, $d_\text{head} = 128$，隐藏层维度 $d_\text{model} = 40 \times 128 = 5120$）
- **模型参数量精确计算**：
  $$P \approx 12 \cdot n_\text{layers} \cdot d_\text{model}^2 = 12 \times 40 \times 5120^2 \approx 12.58 \times 10^9 \approx 13\text{B}$$
- **测试场景**：Prompt 上下文长度（Context Length）为 512，Batch Size = 1，自回归解码生成 10 个 Token。
- **硬件基准**：NVIDIA A100 SXM（单卡显存带宽理论峰值 $1.555 \text{ TB/s}$，全篇采用工程标称值 $1.5 \text{ TB/s}$）。

---

### 8.2 解码阶段（Decode Step）实测与理论对比

在 Batch Size = 1 的小 Batch 场景下，自回归生成处于纯粹的 **Memory-bound（内存带宽受限）**。理论上，每一步生成 1 个 Token 的耗时，本质上就是把全量模型权重从显存完整搬运进计算核心的时间。

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   单步 Decode 延迟拆解对比 (Batch Size = 1)                   │
├───────────────────┬───────────────────────────┬─────────────────────────────┤
│ 评测维度          │ 单卡 (1 GPU)              │ 双卡张量并行 (2 GPUs TP=2)  │
├───────────────────┼───────────────────────────┼─────────────────────────────┤
│ 理论第一性原理估算│ 16.8 ms                   │ 8.4 ms (计算) + 1.0 ms(通信)│
│ 真实实测延迟      │ 22.0 ms                   │ 13.5 ms                     │
│ 理论值覆盖比例    │ 76.4%                     │ 62.2%                       │
└───────────────────┴───────────────────────────┴─────────────────────────────┘
```

#### 8.2.1 单卡（1 GPU）Decode 单步耗时深度剖析

1. **理论第一性原理估算**：
   $$\text{Time}_\text{theory} = \frac{2 \cdot P \times 2 \text{ Bytes}}{1.5 \times 10^{12} \text{ Byte/s}} = \frac{2 \times 40 \times 12 \times 5120^2 \text{ FLOPs}}{1.5 \times 10^{12} \text{ Byte/s}} \approx \mathbf{16.8 \text{ ms}}$$
2. **真实跑分实测值（Empirical Benchmark）**：
   $$\text{Time}_\text{actual} = \mathbf{22.0 \text{ ms}}$$
   理论估算达到了实际耗时的 **76%**（存在约 $5.2 \text{ ms}$ 的理论外开销）。
3. **逐项微观 Profiling 深度归因**：
   - **真实显存带宽折损（Bandwidth Efficiency）**：
     实际 GPU Kernel 无法达成 100% 理论带宽。在 $5120$ 维度的 GEMV 访存测试中，Profiler 表明能达到约 **90%** 的有效带宽利用率。
     $$\text{Time}_\text{weight\_load} = \frac{16.8 \text{ ms}}{0.90} \approx \mathbf{18.5 \text{ ms}}$$
   - **中间激活值与非 GEMM 访存（Intermediate Activations）**：
     LayerNorm、Softmax、残差连接等 Element-wise 算子从全局显存反复读写中间状态，带来约 **$2.2 \text{ ms}$** 的额外开销。
     $$\text{Subtotal} = 18.5 + 2.2 = \mathbf{20.7 \text{ ms}}$$
   - **长尾系统与控制流开销**：
     剩余的约 **$1.3 \sim 1.4 \text{ ms}$** 来自：
     1. Token Embedding 查表与最后的 De-embedding (Unembedding) 矩阵乘；
     2. Logits 计算与 Top-k / Top-p 采样（包含并行排序耗时）；
     3. 部分长尾小 Kernel 实际带宽利用率低于 90%；
     4. CUDA Kernel Launch 的 CPU-GPU 驱动发射延迟。
   - **小结**：$18.5\text{ms} (\text{权重}) + 2.2\text{ms} (\text{激活}) + 1.3\text{ms} (\text{长尾}) = 22.0\text{ms}$，理论模型与底层物理执行严格吻合！

---

#### 8.2.2 双卡张量并行（2 GPUs TP=2）Decode 单步耗时深度剖析

1. **理论第一性原理估算**：
   - 模型参数被均分，单卡显存搬运时间减半：$\frac{16.8 \text{ ms}}{2} = \mathbf{8.4 \text{ ms}}$。
   - 卡间 All-Reduce 通信时延：理论估算约 $\mathbf{1.0 \text{ ms}}$。
2. **真实跑分实测值**：
   $$\text{Time}_\text{actual} = \mathbf{13.5 \text{ ms}}$$
   理论估算占实测值的 **62%**（存在约 $5.1 \text{ ms}$ 的理论外延迟）。
3. **逐项微观 Profiling 深度归因**：
   - **小张量导致带宽利用率进一步下降**：
     由于权重矩阵在 2 张卡上被切成两半，单卡 GEMV 的矩阵尺寸变小，GPU 显存控制器流水无法完全填满，有效带宽利用率由 90% 下降至约 **87%**。
     $$\text{Time}_\text{weight\_load} = \frac{8.4 \text{ ms}}{0.87} \approx \mathbf{9.5 \text{ ms}}$$
   - **中间激活访存开销**：与单卡类似，消耗约 **$2.0 \text{ ms}$**，累加达到 **$11.5 \text{ ms}$**。
   - **未完全隐藏的跨卡通信时延（Comms Overhead）**：
     在 Batch Size = 1 场景下，每层 GEMM 计算仅耗费几十微秒，**算力计算无法掩盖通信时间**。Profiler 表明每层张量并行通信实际耗时约为 $40 \sim 50 \ \mu\text{s}$，跨 40 层累加后产生约 **$1.7 \text{ ms}$** 的通信开销。
   - **总计**：
     $$\text{Total} = 9.5\text{ms} (\text{权重}) + 2.0\text{ms} (\text{激活}) + 1.7\text{ms} (\text{通信}) \approx \mathbf{13.2 \sim 13.5 \text{ ms}}$$
     完全解释了双卡实测性能！

---

### 8.3 前向阶段（Prefill / Context Forward Pass）实测与算力陷阱

在 Prefill 阶段，Prompt 中的 512 个 Token 一次性并行输入模型做前向传播。

#### 8.3.1 理论预期公式
前向 Prompt 耗时与 Decode 单步耗时的理论比值应为：
$$\text{Ratio} = \frac{\text{Context Length}}{\text{Flops-to-BW Ratio}}$$
考虑到实际显存带宽利用率为 90%，修正后的临界比值为：
$$\text{Ratio}_\text{corrected} = \frac{312 \times 10^{12} \text{ FLOP/s}}{1.5 \times 10^{12} \times 0.90 \text{ Byte/s}} \approx 231$$
- **1 GPU 预期耗时**：$22.0 \times \left(\frac{512}{231}\right) \approx \mathbf{48.0 \text{ ms}}$，但**实测为 $63.17 \text{ ms}$**；
- **2 GPU 预期耗时**：$13.5 \times \left(\frac{512}{231}\right) \approx \mathbf{30.0 \text{ ms}}$，但**实测为 $45.45 \text{ ms}$**。

```
Prefill 耗时实测对比:
  1 GPU:  [████████████ 理论 48.0 ms ][████ 算力利用率折损与KV写 15.17 ms ] => 63.17 ms
  2 GPUs: [████████ 理论 30.0 ms     ][████ 算力利用率折损与通信 15.45 ms ] => 45.45 ms
```

#### 8.3.2 为什么 Prefill 实际明显慢于理论？（算力利用率 MFU 陷阱）

深入分析 Profiler 数据后，作者发现了大模型推理中极易被忽视的关键现象：**在小/中等 Batch/Seq 维度下，Tensor Core 的实际有效算力（TFLOPs/s）严重低于芯片标称的峰值算力！**

1. **MLP 线性层计算（$512 \times 5120 \times 20480$）**：
   - 理论耗时（若按标称 312 TFLOPs 满载）：
     $$\text{Time} = \frac{512 \times 4 \times 5120^2 \times 2}{312 \times 10^{12}} = \mathbf{344 \ \mu\text{s}}$$
   - 实测耗时：最快也需要 **$476 \ \mu\text{s}$**（实际算力利用率仅为 **72%**）。
2. **Attention 输出投影层（$512 \times 5120 \times 5120$）**：
   - 理论耗时：
     $$\text{Time} = \frac{512 \times 5120^2 \times 2}{312 \times 10^{12}} = \mathbf{86 \ \mu\text{s}}$$
   - 实测耗时：最快需要 **$159 \ \mu\text{s}$**（实际算力利用率仅为 **54%**）。
3. **KV Cache 写入开销**：将 512 个 Token 的 $K, V$ 写入显存并按 Attention 格式组织，每层耗时约 $18 \ \mu\text{s}$（40 层累计 **$0.7 \text{ ms}$**）。
4. **内存初始化开销**：显存置零操作（Memset）消耗约 **$0.2 \text{ ms}$**。

> **文献印证**：NVIDIA Megatron-LM 论文指出，对于 $512 \times 4000 \times 4000$ 这种“中等尺度”矩阵乘，A100 的实际有效算力通常在 **150 TFLOPs/s** 以下，达不到标称 312 TFLOPs 峰值的一半。只有当 Token 数量放大到数千以上时，Tensor Core 才能逐步逼近峰值性能。

---

### 8.4 本章核心工程结论

```
┌────────────────────────────────────────────────────────────────────────┐
│                        现实推理延迟四大损耗构成                         │
├─────────────────────────┬──────────────────────────────────────────────┤
│ 1. 显存带宽折损 (85~90%)│ 访存未对齐、小 Tensor 搬运无法跑满硬件峰值带宽│
├─────────────────────────┼──────────────────────────────────────────────┤
│ 2. 算力利用率折损 (50~75%)│ Token 数量不足时，Tensor Core 无法达到满载算力│
├─────────────────────────┼──────────────────────────────────────────────┤
│ 3. 非 GEMM 访存与小算子 │ LayerNorm / Softmax / Top-k 引入额外内存读写 │
├─────────────────────────┼──────────────────────────────────────────────┤
│ 4. 通信与调度气泡       │ 跨卡 All-Reduce 无法与极短的 GEMM 完全重叠   │
└─────────────────────────┴──────────────────────────────────────────────┘
```

1. **第一性原理公式界定了系统性能的绝对物理下界（Performance Floorline）**：它告诉我们在此硬件架构下，无论怎么极致优化代码，推理速度都不可能逾越这个极限；
2. **实际工程预估的经验法则**：
   - **Decode 单步延迟预估**：直接采用理论公式值 $\times 1.25 \sim 1.35$ 倍；
   - **Prefill 阶段耗时预估**：需依据输入的 Token 总量对 GPU 有效算力（MFU）进行打折修正（通常按峰值的 50% ~ 70% 估算）。

完整的云上复现步骤（Llama-2-13B + `vllm bench`）见下文附录，以及独立执行计划 [`LLAMA2_13B_VLLM_BENCH_PLAN.md`](./LLAMA2_13B_VLLM_BENCH_PLAN.md)。

---

## 9. Exercises 精解

### Q1: 给定 Batch Size $B$、上下文长度 $L$、生成长度 $N$，如何计算 KV Cache 节省的算力？
- **不使用 KV Cache**：第 $i$ 步解码需要计算前 $L + i - 1$ 个 Token 的 Attention，总 FLOPs 随生成步数二次方累加：
  $$\text{FLOPs}_\text{no\_cache} \approx \sum_{i=1}^{N} 2 \cdot (L + i) \cdot P$$
- **使用 KV Cache**：每步仅计算 1 个新 Token 的投影并查询 Cache：
  $$\text{FLOPs}_\text{with\_cache} = N \cdot 2P$$
- **节省计算量**：$\Delta \text{FLOPs} \approx N \cdot L \cdot 2P + N^2 P$。

### Q2: 能否在 Prefill 阶段处于 Memory-bound，而在 Decode 阶段处于 Compute-bound？
**不能**。
Prefill 阶段一次性处理大量 Token（$L \gg 208$），计算强度极高，必然更偏向 Compute-bound；而 Decode 阶段每次只处理 1 个 Token（除非并发 Batch Size $> 208$），计算强度极低，必然更偏向 Memory-bound。

### Q3: 52B 模型使用 8 张或 16 张 GPU（超过容量需求）的权衡是什么？
- **优势**：
  1. 聚合显存带宽翻倍，Decode 单 Token 延迟按比例下降（例如 8 卡比 4 卡延迟降低接近一半）；
  2. 释放海量显存空间，可承载超大 Batch Size 提升系统总吞吐。
- **劣势**：
  1. 张量并行度增加导致 All-Reduce 通信次数与拓扑开销增加；
  2. 每张卡分配到的 $d_\text{model} / N$ 变小，可能低于算力通信比临界点，导致通信无法被隐藏。

---

## 10. 附录：用 vLLM Bench 复现第八部分

在 Ubuntu 云服务器上用 **Llama-2-13B** + **`vllm bench latency`** 对照原文 8.2/8.3。完整命令、排错与结果表见 [`LLAMA2_13B_VLLM_BENCH_PLAN.md`](./LLAMA2_13B_VLLM_BENCH_PLAN.md)。

**最小对照集**（Context=512, Batch=1, 生成 10 tokens）：

```bash
# 单卡端到端（对齐原文 283.60 ms）
vllm bench latency --model meta-llama/Llama-2-13b-hf \
  --tensor-parallel-size 1 --input-len 512 --output-len 10 --batch-size 1 \
  --num-iters-warmup 5 --num-iters 20 --dtype bfloat16

# 单卡 Prefill 近似（对齐 context time 63.17 ms）
vllm bench latency --model meta-llama/Llama-2-13b-hf \
  --tensor-parallel-size 1 --input-len 512 --output-len 1 --batch-size 1 \
  --num-iters-warmup 5 --num-iters 20 --dtype bfloat16
```

Decode 单步：$(T_{512\to10} - T_{512\to1}) / 9$。  
不要追求与 2022 FasterTransformer 毫秒数完全相等；验证的是 **Memory-bound Decode ≈ 读一遍权重 / 带宽**，以及 Prefill 因 MFU 不足而更慢。
