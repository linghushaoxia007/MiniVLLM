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

虽然 LayerNorm、Softmax 和 Activation 的 FLOPs 占比极低，但它们属于 **Element-wise / Normalization** 算子，需要频繁从显存读写激活值（Read/Write），是纯粹的 Memory-bound 操作。

- **Kernel Fusion（算子融合）**：未融合的 Softmax 需要 4 次显存往返；良好融合的算子可以将多次访存合并为 1 次读 1 次写。
- **模型尺度的影响**：
  - 中小模型（如 336M）：非 GEMM 访存开销占总延迟的 **43%**；
  - 超大模型（如 52B）：$d_\text{model}$ 扩大 8 倍，GEMM 计算量增长 64 倍，非 GEMM 开销占比下降至约 **5%**。

---

## 8. Comparing Against Real Benchmarks

作者使用 FasterTransformer 在 2 张 A100 上测试 13B 模型（40 层, $d_\text{model} = 5120$）：

### 8.1 实测与理论差异归因
| 阶段 | 理论估算 | 真实实测 | 差异归因 |
| :--- | :--- | :--- | :--- |
| **单卡 Decode (B=1)** | $16.8 \text{ ms}$ | $22.0 \text{ ms}$ | 实际带宽利用率约 90%（$18.5\text{ms}$）+ 中间激活访存（$2.2\text{ms}$）+ 小算子与 Kernel Launch（$1.4\text{ms}$） |
| **双卡 Decode (B=1)** | $8.4 \text{ ms}$ | $13.5 \text{ ms}$ | 带宽利用率约 87%（$9.5\text{ms}$）+ 激活访存（$2.0\text{ms}$）+ 未完全重叠的通信时延（$1.7\text{ms}$） |

### 8.2 现实硬件损耗总结
1. **显存带宽打不满**：实际 GEMV Kernel 的有效带宽利用率通常为 85% ~ 90%；
2. **小 GEMM 算力利用率低**：小 Batch 下 Tensor Core MFU 极低；
3. **通信未能完全掩盖**：跨卡同步存在微秒级调度与同步气泡。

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
