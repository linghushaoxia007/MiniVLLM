# Llama-2-13B × vLLM Bench 实测执行计划

> 目标：在 Ubuntu 云服务器上复现《Transformer Inference Arithmetic》**第八部分**的对照实验。  
> 原文用 FasterTransformer 测 13B、Context=512、Batch=1、生成 10 个 Token，分别在 1 GPU / 2 GPU 上拆解 Prefill 与 Decode。  
> 本计划用 **Llama-2-13B** + **`vllm bench`** 做同一组对照，并把结果填回第一性原理公式。

---

## 0. 实验目标（对齐原文第 8 部分）

| 原文设置 | 本计划对应 |
| :--- | :--- |
| FasterTransformer 13B | Llama-2-13B（40 层，$d_\text{model}=5120$，40 heads，$d_\text{head}=128$） |
| Context 512, Batch 1, 生成 10 tokens | `--input-len 512 --output-len 10 --batch-size 1` |
| 1 GPU vs 2 GPU TP | `--tensor-parallel-size 1` / `2` |
| 报告 total 与 context time | 拆成 Prefill-only 与 Full 两次跑，反推 Decode/token |
| A100 40GB SXM | **先测你机器真实带宽/算力**，再算理论下界 |

Llama-2-13B 与原文 13B 几乎同构（40×5120×40），但 MLP 是 **SwiGLU**（`intermediate_size=13824`，不是 $4d$），参数量和 FLOPs 会略高于「$12 n_\text{layers} d^2$」的 GPT 近似。对比时用 **实测权重体积** 和 **2P** 即可，不必硬套原文的 16.8 ms。

---

## 1. 前置条件与硬件门槛

### 1.1 最低配置

- **系统**：Ubuntu 20.04 / 22.04 / 24.04
- **GPU**：
  - FP16/BF16 权重约 **26 GB**
  - **1 卡**：建议 ≥ 40 GB（A100 40/80、A6000 48、L40S 48）。24 GB（4090/A10）会很紧，需量化或减小 KV。
  - **2 卡 TP**：每卡 ≥ 24 GB 通常可跑
- **驱动 / CUDA**：能跑当前 vLLM 预编译轮子即可（常见组合：Driver ≥ 535，CUDA 12.4/12.8）
- **磁盘**：权重 + 缓存 ≥ **40 GB** 空闲
- **账号**：Hugging Face 已同意 [Llama 2 Community License](https://huggingface.co/meta-llama/Llama-2-13b-hf)

### 1.2 开工前先摸清硬件（必做）

```bash
nvidia-smi
nvidia-smi -q | grep -E "Product Name|Memory|CUDA Version|Driver Version"
nvidia-smi topo -m          # 看卡间是 NVLink 还是 PCIe
lscpu | grep -E "Model name|Socket|Core"
free -h
df -h .
```

记下下面三个数，后面算理论下界要用：

| 符号 | 含义 | 怎么查 |
| :--- | :--- | :--- |
| $N$ | GPU 张数 | `nvidia-smi -L \| wc -l` |
| $A_{bm}$ | 单卡显存带宽 (Byte/s) | 见步骤 2 的 `bandwidthTest` 或规格表 |
| $A_f$ | 单卡 FP16/BF16 峰值 FLOPs | 规格表（A100 SXM ≈ 312e12，A100 PCIe ≈ 312e12，H100 SXM ≈ 989e12） |

若只有 PCIe 无 NVLink，2 卡通信会明显慢于原文的 300 GB/s NVLink，这是正常差异，不要当成公式错了。

---

## 2. 环境安装（Ubuntu）

建议用独立 conda/venv，避免污染系统 Python。

```bash
# 可选：conda
# conda create -n vllm-bench python=3.12 -y && conda activate vllm-bench

sudo apt-get update
sudo apt-get install -y git wget build-essential python3-venv python3-pip

python3 -m venv ~/venv-vllm
source ~/venv-vllm/bin/activate
pip install -U pip wheel

# 按你的 CUDA 版本选官方轮子，见 https://docs.vllm.ai/en/latest/getting_started/installation/
pip install "vllm[bench]"
# 若官方轮子与驱动不匹配，按文档指定 cu124 / cu128 extra index

python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'vllm', vllm.__version__)"
vllm --help
vllm bench latency --help | head
```

**不要**加 `--enforce-eager`：原文强调 Kernel Fusion，eager 会关掉 CUDA Graph / 部分融合，Decode 会系统性变慢。

可选：测真实 HBM 带宽（比规格表更准）：

```bash
# 若已装 CUDA samples
# bandwidthTest --memory=device
```

没有现成工具时，先用规格表：

| GPU | 典型 HBM 带宽 | 典型 BF16 Tensor Core |
| :--- | :--- | :--- |
| A100 40/80 SXM | 1.555 / 2.039 TB/s | 312 TFLOPs |
| A100 40/80 PCIe | 1.555 / 1.935 TB/s | 312 TFLOPs |
| H100 SXM | ~3.35 TB/s | ~989 TFLOPs |
| L40S | ~864 GB/s | ~733 TFLOPs (FP8 更高) |
| RTX 4090 | ~1.01 TB/s | ~330 TFLOPs (无完整 NVLink) |

---

## 3. 模型准备

### 3.1 Hugging Face 登录并下载

```bash
pip install -U huggingface_hub
huggingface-cli login   # 粘贴有 Llama-2 权限的 token

export HF_HOME="$HOME/.cache/huggingface"
# 国内机器如需镜像：
# export HF_ENDPOINT=https://hf-mirror.com

# 推荐基座权重（与原文「语言模型」更接近）；chat 版延迟几乎相同
huggingface-cli download meta-llama/Llama-2-13b-hf --local-dir "$HOME/models/Llama-2-13b-hf"
```

若已有本地权重，后面全部 `--model` 换成该目录即可。

### 3.2 快速核对结构（应接近原文 13B）

```python
from transformers import AutoConfig
c = AutoConfig.from_pretrained("meta-llama/Llama-2-13b-hf")
print(c.hidden_size, c.num_hidden_layers, c.num_attention_heads, c.intermediate_size)
# 期望: 5120  40  40  13824
```

权重体积粗算（BF16/FP16）：$13 \times 10^9 \times 2 \approx 26\,\text{GB}$。

---

## 4. 先算你这台机器的理论下界（对照原文 16.8 ms）

原文单卡 Decode 公式（Memory-bound, Batch=1）：

$$\text{Time}_\text{decode} \approx \frac{2P \times 2\,\text{Bytes}}{N \cdot A_{bm}}$$

Llama-2-13B 取 $P \approx 13\times 10^9$：

```text
单卡 A100 (1.5 TB/s):  26e9 / 1.5e12 ≈ 17.3 ms   （原文 16.8 ms 用的是 12 n d^2 近似）
双卡 A100:             17.3 / 2 ≈ 8.7 ms
```

把 $A_{bm}$ 换成**你的卡**再算一遍，填进结果表「理论」列。  
Decode 实测通常落在 **理论 × 1.25 ~ 1.40**（带宽利用率 85–90% + 中间激活 + Kernel launch），这正是第八部分要验证的。

Prefill（512 tokens）粗估：

$$\text{Time}_\text{prefill} \approx \text{Time}_\text{decode} \times \frac{512}{A_f / A_{bm}}$$

A100 上 $A_f/A_{bm}\approx 208$，按 90% 带宽修正约 231。中等 GEMM 的 MFU 只有 50–75%，所以 Prefill **会明显高于这个数**——原文 1 卡预期 48 ms、实测 63 ms，就是这个坑。

---

## 5. 实验矩阵（按优先级跑）

固定：`dtype=bfloat16`（A100/H100）或 `float16`（部分消费卡），关闭 prefix cache，固定随机长度。

| ID | 目的 | TP | input | output | batch | 对应原文 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | 单卡端到端 | 1 | 512 | 10 | 1 | `283.60 ms (context 63.17)` |
| A2 | 单卡纯 Prefill | 1 | 512 | 1 | 1 | context time |
| A3 | 双卡端到端 | 2 | 512 | 10 | 1 | `180.86 ms (context 45.45)` |
| A4 | 双卡纯 Prefill | 2 | 512 | 1 | 1 | 2 GPU context time |
| B1 | 单卡 Decode 主导 | 1 | 1 | 128 | 1 | 近似 per-token decode |
| C1 | 临界 Batch（可选） | 1 | 512 | 1 | 1, 32, 128, 256 | 验证 ~208 的 Memory/Compute 拐点 |

**Decode 单步时间**不要直接拿 A1 的平均延迟除以 10。正确拆法：

$$\text{Decode/token} \approx \frac{T_{512\to10} - T_{512\to1}}{9}$$

（`output-len=1` 仍含 1 个 decode step，误差通常 < 1 个 decode；若要更纯，可用 B1：$\text{Decode/token} \approx T_{1\to128}/128$。）

---

## 6. 正式跑分命令

把 `MODEL` 换成你的路径。建议 `tmux` / `screen`，避免 SSH 断开。

```bash
source ~/venv-vllm/bin/activate
export CUDA_VISIBLE_DEVICES=0          # 双卡实验改成 0,1
export MODEL="$HOME/models/Llama-2-13b-hf"
export OUT="$HOME/vllm-bench-llama2-13b"
mkdir -p "$OUT"

# 记录环境
vllm collect-env | tee "$OUT/collect-env.txt"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
```

### 6.1 单卡：512 + 10（主对照）

```bash
CUDA_VISIBLE_DEVICES=0 vllm bench latency \
  --model "$MODEL" \
  --tensor-parallel-size 1 \
  --input-len 512 \
  --output-len 10 \
  --batch-size 1 \
  --num-iters-warmup 5 \
  --num-iters 20 \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.90 \
  --disable-log-stats \
  --output-json "$OUT/A1_tp1_in512_out10.json"
```

### 6.2 单卡：512 + 1（Prefill 近似）

```bash
CUDA_VISIBLE_DEVICES=0 vllm bench latency \
  --model "$MODEL" \
  --tensor-parallel-size 1 \
  --input-len 512 \
  --output-len 1 \
  --batch-size 1 \
  --num-iters-warmup 5 \
  --num-iters 20 \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.90 \
  --disable-log-stats \
  --output-json "$OUT/A2_tp1_in512_out1.json"
```

### 6.3 双卡 TP=2（有两张卡再跑）

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm bench latency \
  --model "$MODEL" \
  --tensor-parallel-size 2 \
  --input-len 512 \
  --output-len 10 \
  --batch-size 1 \
  --num-iters-warmup 5 \
  --num-iters 20 \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.90 \
  --disable-log-stats \
  --output-json "$OUT/A3_tp2_in512_out10.json"

CUDA_VISIBLE_DEVICES=0,1 vllm bench latency \
  --model "$MODEL" \
  --tensor-parallel-size 2 \
  --input-len 512 \
  --output-len 1 \
  --batch-size 1 \
  --num-iters-warmup 5 \
  --num-iters 20 \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.90 \
  --disable-log-stats \
  --output-json "$OUT/A4_tp2_in512_out1.json"
```

### 6.4 可选：Decode 主导 + Serving 拆 TTFT/ITL

```bash
# 几乎无 prefill，观察稳定 ITL
CUDA_VISIBLE_DEVICES=0 vllm bench latency \
  --model "$MODEL" \
  --tensor-parallel-size 1 \
  --input-len 1 \
  --output-len 128 \
  --batch-size 1 \
  --num-iters-warmup 3 \
  --num-iters 10 \
  --dtype bfloat16 \
  --max-model-len 256 \
  --output-json "$OUT/B1_tp1_in1_out128.json"
```

在线拆 TTFT（≈ Prefill）与 ITL（≈ Decode/token）：

```bash
# 终端 1
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.90 \
  --port 8000

# 终端 2（等模型 load 完）
vllm bench serve \
  --backend vllm \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port 8000 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 512 \
  --random-output-len 10 \
  --num-prompts 50 \
  --request-rate inf \
  --ignore-eos \
  --metric-percentiles 50,90,99 \
  --save-result \
  --result-filename "$OUT/serve_tp1_in512_out10.json"
```

`vllm bench serve` 会给出 **TTFT** 和 **ITL/TPOT**，比 `latency` 更接近原文的 context time vs per-token decode。主结论仍以 A1–A4 为准；serve 作为交叉验证。

若某参数报 unknown，用 `vllm bench latency --help` 核对版本差异（例如部分版本用 `--output-json` / `--save-result` 不同）。

---

## 7. 结果怎么读、怎么和第八部分对齐

JSON 里通常有 `avg_latency`、`latencies`、百分位。单位多为 **秒**，换算成 ms。

填写此表：

| 场景 | 理论 Decode ms | 实测 Decode/token ms | 覆盖率 理论/实测 | 理论 Prefill ms | 实测 Prefill ms |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TP=1 |  |  |  |  |  |
| TP=2 |  |  |  |  |  |

**解读清单（对照原文 8.2 / 8.3）**

1. **Decode 覆盖率 ~75%（单卡）**：其余来自带宽利用率 <100%、中间激活、采样与 launch。原文单卡 16.8/22.0 ≈ 76%。
2. **Decode 覆盖率更低（双卡）**：再叠加 All-Reduce。原文 8.4/13.5 ≈ 62%；无 NVLink 时会更差。
3. **Prefill 慢于「512/231 × Decode」**：中等矩阵 MFU 只有约 50–75%，这是原文 48 ms 理论 vs 63 ms 实测的原因。
4. **vLLM vs FasterTransformer**：PagedAttention、CUDA Graph、FlashAttention 会改变激活访存；**不要期望毫秒级等于原文**，要看趋势是否同一套瓶颈。

---

## 8. 建议执行顺序（半天可做完）

1. **T0**：`nvidia-smi` + 算理论下界（15 min）
2. **T1**：装 vLLM、下模型、`collect-env`（视网络 20–90 min）
3. **T2**：跑 A1、A2（单卡主实验，约 10–20 min，含加载）
4. **T3**：填表，算 Decode/token 与覆盖率（10 min）
5. **T4**：若有双卡，跑 A3、A4（20 min）
6. **T5（可选）**：B1 + `vllm bench serve` 交叉验证 TTFT/ITL
7. **T6（可选）**：Nsight Systems 对单步 Decode 做 kernel 级拆解（对齐原文 profile）

```bash
# 可选 profile（只需几次 iter）
nsys profile -o "$OUT/nsys_tp1" \
  vllm bench latency --model "$MODEL" --input-len 512 --output-len 10 \
  --batch-size 1 --num-iters-warmup 1 --num-iters 3 --dtype bfloat16
```

---

## 9. 常见失败与处理

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| `gated repo` / 401 | 未同意 Llama 2 协议或 token 无效 | HF 网页同意 license，重新 `huggingface-cli login` |
| CUDA OOM | 24GB 卡 + 满 KV | 降 `--gpu-memory-utilization`，或 `--max-model-len 1024`，或 TP=2 |
| `vllm bench` 找不到 | 未装 bench extra | `pip install "vllm[bench]"` |
| 双卡极慢 / NCCL timeout | 无 NVLink 或未设 NCCL | `nvidia-smi topo -m`；`export NCCL_P2P_DISABLE=0`；确认 PCIe P2P |
| 延迟异常高 | 走了 eager / 编译中 | 去掉 `--enforce-eager`；看日志是否在 compile；warmup 加到 5+ |
| 下载极慢 | HF 被墙 | `HF_ENDPOINT` 镜像，或 ModelScope 转本地路径 |
| 结果抖动大 | 云主机被抢占 / 同卡有别的进程 | `nvidia-smi` 确认独占；iters ≥ 20 取中位数 |

---

## 10. 完成后应得到的结论

- 单卡 Batch=1 Decode 是否接近「读一遍 26GB 权重 / 显存带宽」。
- 实测 / 理论是否落在原文说的 **1.25–1.40×**。
- Prefill 是否因 MFU 不足而明显慢于 `Decode × 512 / 208`。
- TP=2 是否把 Decode 近似减半，并把差额主要记在通信上。

这四条成立，就相当于在你自己的云机器上复现了第八部分的论证，而不是复现 2022 年那一组绝对毫秒数。
