---
title: "LLM Inference Napkin Math: Formulas, Worked Examples and Tradeoff Points"
date: 2026-11-28 08:00:00 -0800
categories: [LLM Serving, Napkin Math]
tags: [ml-systems, serving, kv-cache, roofline, moe, mla, parallelism, offloading, speculative-decoding]
description: Back-of-the-envelope formulas for LLM inference, covering model weights, KV cache per token, KV capacity and effective capacity, prefill and decode roofline, parallelism communication (TP, PP, EP), PD disaggregation and KV transfer, KV offloading, weight offloading and speculative decoding. Each section gives the formula, a worked example and the tradeoff point.
image:
  path: /assets/img/posts/llm-inference-napkin-math.png
  alt: "LLM inference napkin math cheat sheet: five basics (how big, how long, compute per token, communication, KV per token), the tradeoff points they produce, and key H100 and model numbers"
---

> The unit conversions used throughout (KB vs KiB, bits vs bytes, FLOP vs FLOP/s, FLOP vs MAC) are collected in [Appendix A](#appendix-a-units).
{: .prompt-info }

## 1. Model weights

**Why it matters:** weights are the first thing that must fit, and whatever they leave over is all the room you have for KV. In decode, the time to read them once is also the floor on every step.

**When you use it:**
- Picking how many GPUs and which TP degree a model needs
- Deciding whether to quantize (BF16 → FP8 / INT4) and what you gain
- Explaining an OOM, or checking a vendor's "fits on one GPU" claim

### Formula

```
weight_bytes = num_params × bytes_per_param

Per layer:
  Attention (GQA):  W_q d×(h·hd) + W_k d×(kv·hd) + W_v d×(kv·hd) + W_o (h·hd)×d
  MLP (SwiGLU):     3 × d × ffn
Once per model:
  Embedding + LM head: 2 × V × d          (1 × V × d if tied)
Norms: negligible
```

| Symbol | Meaning |
|---|---|
| num_params | total parameter count |
| bytes_per_param | 2 for BF16, 1 for FP8, ~0.5 for INT4 (plus scales) |
| d | hidden size (`hidden_size`) |
| h | number of query heads (`num_attention_heads`) |
| kv | number of KV heads (`num_key_value_heads`); kv < h is GQA |
| hd | head dimension (`head_dim`, usually d / h) |
| ffn | MLP intermediate size (`intermediate_size`); SwiGLU has gate and up (both d×ffn) and down (ffn×d) |
| V | vocabulary size |
| tied | embedding and LM head share one matrix (`tie_word_embeddings`) |

### Example: Llama-3.1-70B

Model: 80 layers, d = 8192, h = 64, kv = 8, hd = 128, ffn = 28672, V = 128256, untied.

**Step 1: attention per layer**

| Matrix | Shape | Params |
|---|---|---|
| W_q | 8192 × (64·128) | 67.1M |
| W_k | 8192 × (8·128) | 8.4M |
| W_v | 8192 × (8·128) | 8.4M |
| W_o | (64·128) × 8192 | 67.1M |
| **Total** | | **151.0M** |

**Step 2: MLP per layer**

```
3 × 8192 × 28672 = 3 × 234.9M = 704.6M
```

**Step 3: add up**

```
Per layer   = 151.0M + 704.6M = 855.6M       (MLP is 82%)
80 layers   = 68.45B
Embedding   = 128256 × 8192 = 1.05B
LM head     = 1.05B                          (untied)
Total N     ≈ 70.55B                         (official: 70.6B)
```

**Step 4: multiply by precision**

| Precision | Calculation | Size |
|---|---|---|
| BF16 | 70.6B × 2 B | **141 GB** |
| FP8 | 70.6B × 1 B | **70.6 GB** |
| INT4 (AWQ/GPTQ, group 128) | see below | **~40 GB** |

INT4 stores one FP16 scale (2 B) and one 4-bit zero point (0.5 B) per group of 128 linear weights. Embedding and LM head usually stay BF16.

```
Linear weights  = 68.45B × 0.5 B        = 34.2 GB
Groups          = 68.45B / 128          = 535M
Scales          = 535M × 2 B            = 1.07 GB
Zero points     = 535M × 0.5 B          = 0.27 GB
Embed + LM head = 2.1B × 2 B            = 4.2 GB
Total                                   ≈ 39.7 GB
```

On 80 GB GPUs, 141 GB of BF16 weights fit on 2 GPUs (70.55 GB each), but that leaves ~4.5 GB per GPU for KV and workspace. In practice it needs TP4.

---

## 2. KV cache per token

**Why it matters:** KV is the memory that grows with every token of every request. Its size per token sets how many requests fit, how many bytes each decode step reads, and how much data PD transfer or offloading has to move.

**When you use it:**
- Comparing architectures (MHA vs GQA vs MLA) or KV precisions (BF16 vs FP8)
- Checking whether a long context fits at all
- Choosing a TP degree without replicating KV

### Formula

```
KV_bytes_per_token = L × (per-layer, per-token cache) × bytes
```

| Attention | Per layer, per token | Note |
|---|---|---|
| MHA | `2 × h × hd` | one K and one V per head |
| GQA | `2 × kv × hd` | one K and one V per KV head |
| MQA | `2 × hd` | one KV head |
| MLA | `kv_lora_rank + qk_rope_dim` | one shared latent + one shared RoPE key, **no ×2** |

| Symbol | Meaning |
|---|---|
| L | number of layers |
| bytes | bytes per KV element (2 for BF16, 1 for FP8) |
| 2 | one K and one V |
| h, kv, hd | query heads, KV heads, head dimension |
| kv_lora_rank | MLA latent size (512 in DeepSeek-V3) |
| qk_rope_dim | MLA shared RoPE key size (64 in DeepSeek-V3) |

### Example

Models: Llama-3.1-8B (32 layers, kv = 8, h = 32, hd = 128); DeepSeek-V3 (61 layers, latent 512 + RoPE 64).

```
Llama-3.1-8B (GQA): 2 × 32 × 8 × 128 × 2 B   = 131,072 B = 128 KiB
DeepSeek-V3 (MLA):  61 × (512 + 64) × 2 B    = 70,272 B
```

Under tensor parallelism, KV is split by head, so each GPU stores `KV_bytes_per_token / min(TP, kv)`. Llama-8B at TP8 stores 16,384 B per token per GPU(131,072 B/8), and TP16 stores the same 16,384 B because each KV head is copied twice. MLA has no head dimension in its cache, so every TP rank stores the full 70,272 B.

---

## 3. KV capacity and effective capacity

**Why it matters:** concurrency is what turns a GPU into throughput. Capacity tells you how many requests one GPU (or one deployment) can hold at once, and therefore its throughput and cost per token.

**When you use it:**
- Setting engine limits such as memory fraction and max concurrent sequences
- Diagnosing queueing or preemption under long contexts
- Deciding whether prefix caching or a different parallel layout (e.g. DP attention for MLA) is worth it

### Formula

```
free_mem        = GPU_mem × mem_fraction − weights_per_GPU − workspace
max_tokens      = free_mem / KV_bytes_per_token_per_GPU
max_concurrency = max_tokens / avg_seq_len
```

Prefix sharing:

```
without sharing:  N = max_tokens / (S + U)
with sharing:     N = (max_tokens − S) / U
multiplier        = (S + U) / (S/N + U)  -> how many more requests prefix sharing can fit
```

| Symbol | Meaning |
|---|---|
| GPU_mem | HBM per GPU |
| mem_fraction | share of HBM the engine may use (e.g. 0.9) |
| weights_per_GPU | weight bytes on this GPU (total / TP, or replicated parts) |
| workspace | activations, CUDA graphs, NCCL and cuBLAS buffers (2–5 GB) |
| KV_bytes_per_token_per_GPU | §2, after TP split or replication |
| avg_seq_len | input + output tokens per request |
| S | shared prefix tokens (e.g. a common system prompt), stored once |
| U | tokens unique to each request |
| N | number of concurrent requests |
| multiplier | how many more requests sharing lets you serve |

### Example 1: Llama-3.1-8B on one H100

Hardware: H100 SXM, 80 GB. Model: BF16 weights 16.06 GB, KV 131,072 B per token. Workspace 4 GB.

```
free_mem   = 80 × 0.9 − 16.06 − 4 ≈ 52 GB
max_tokens = 52e9 / 131,072 ≈ 397K tokens
```

Each request: 2K shared system prompt + 1K input + 1K output (S = 2048, U = 2048).

```
without sharing:  397K / 4096          ≈ 97 requests
with sharing:     (397K − 2048) / 2048 ≈ 192 requests
multiplier:       4096 / (2048/192 + 2048) ≈ 1.99
```

### Example 2: DeepSeek-V3 on 16 H100s

Hardware: 16 × H100 SXM, 72 GB usable each, 5 GB workspace. Model: FP8 weights ~690 GB, KV 70,272 B per token.

| Layout | Weights per GPU | Free | KV per token per GPU | Per GPU | System |
|---|---|---|---|---|---|
| TP16 | 690 / 16 ≈ 43 GB | 24 GB | 70,272 B (replicated) | 341K | **341K** (all GPUs hold the same tokens) |
| PP2 × TP8 | 43 GB | 24 GB | 35,136 B (30.5 layers) | 683K | **683K** |
| DP attention 16 + EP16 | 11.4 (attention, replicated) + 41 (experts / 16) + ~5 (shared expert, dense, embedding) ≈ 57 GB | 10 GB | 70,272 B (own requests only) | 142K | 16 × 142K ≈ **2.3M** |

DP attention gives ~7× the capacity of TP16 because each GPU stores different requests.

### Tradeoff point: how much prefix sharing can give

```
multiplier = (S + U) / (S/N + U) → approaches 1 + S/U as more requests share the prefix(N → ∞).
```

---

## 4. Prefill and decode roofline

**Why it matters:** it tells you whether a step is limited by memory bandwidth or by compute, and gives the lowest possible TTFT and TPOT. 

**When you use it:**
- Estimating TPOT, TTFT and throughput before running anything
- Choosing a batch size, or checking whether a bigger batch is still nearly free
- Judging whether an optimization (quantization, batching, a new kernel) attacks the actual bottleneck

### Formula

**FLOPs**

```
Linear, per token:            2 × N_active
Attention core, decode:       4 × L × ctx × h × hd       per new token
Attention core, prefill:      4 × L × s² × h × hd × 0.5  total for s tokens (causal)
```

Linear FLOPs do not depend on context: each token multiplies its own vector by the weights. Attention core (QKᵀ and PV) has no parameters and grows with context.

Where the attention formula comes from (one layer, one head, prefill):

```
S = Q @ Kᵀ   [s, hd] × [hd, s] → [s, s]     2 × s² × hd
O = P @ V    [s, s] × [s, hd] → [s, hd]     2 × s² × hd
total 4 × s² × hd; × h heads × L layers; × 0.5 because causal uses the lower triangle
```

**Bottleneck and time**

```
I = FLOPs / bytes_read
R = peak_FLOPS / HBM_BW
I < R → memory-bound;  I > R → compute-bound

t_mem     = bytes_read / (HBM_BW × MBU)
t_compute = FLOPs / (peak_FLOPS × MFU)
t ≥ max(t_mem, t_compute)
```

Decode, one step:

```
bytes_read = weight_bytes + B × ctx × KV_bytes_per_token
FLOPs      = B × (2 × N_active + 4 × L × ctx × h × hd)
TPOT ≈ t_step,  throughput = B / t_step
```

| Symbol | Meaning |
|---|---|
| N_active | parameters each token passes through (dense: all; MoE: active) |
| 2 | one multiply-add per parameter per token = 2 FLOP |
| L | layers |
| s | prompt tokens in this prefill |
| ctx | tokens already in the KV cache that a decode token attends to |
| h | **query** heads (GQA does not reduce attention FLOPs) |
| hd | head dimension |
| I | arithmetic intensity: FLOPs per byte read from HBM |
| R | ridge point of the GPU, in FLOP/byte |
| peak_FLOPS | GPU peak (dense, at the given precision) |
| HBM_BW | HBM bandwidth |
| MBU / MFU | achieved fraction of bandwidth / FLOPS (decode MBU ~60–85%, prefill MFU ~40–60%) |
| B | decode batch size (one new token per request per step) |
| weight_bytes | bytes of weights read per step |
| TPOT | time per output token |

### Example 1: Llama-3.1-8B decode, BF16, one H100

Hardware: H100 SXM, HBM 3.35 TB/s, BF16 989 TFLOPS → R = 989e12 / 3.35e12 ≈ 295. Model: 8.03B params (16.06 GB), L = 32, h = 32, hd = 128, KV 131,072 B per token.

| Case | bytes_read | t_mem | FLOPs | t_compute | t_step | Throughput |
|---|---|---|---|---|---|---|
| B = 1, short ctx | 16.06 GB | **4.8 ms** | 16 GFLOP | 0.016 ms | 4.8 ms | ~208 tok/s |
| B = 64, ctx = 4K | 16.06 + 34.4 = 50.4 GB | **15.0 ms** | 1.17 TFLOP | 1.2 ms | 15.0 ms | ~4.3K tok/s |

```
KV read at B = 64:  64 × 4096 × 131,072 B = 34.4 GB
FLOPs at B = 64:    64 × (2 × 8.03e9 + 4 × 32 × 4096 × 4096) = 64 × 18.2e9 ≈ 1.17e12
```

### Example 2: decode attention intensity

For each cached token, each KV head reads `2 × hd × 2 B` (BF16 K and V) and serves g = h / kv query heads, each doing `4 × hd` FLOPs:

```
I ≈ (g × 4 × hd) / (4 × hd) = g
```

| Attention | g | Intensity |
|---|---|---|
| MHA | 1 | ~1 |
| GQA (Llama-8B, 32 / 8) | 4 | ~4 |
| MQA | 32 | ~32 |
| MLA, absorbed (DeepSeek-V3, 128 heads share one latent) | 128 | 128 × (2·576 + 2·512) FLOP / 1152 B ≈ **242** |

Decode attention is memory-bound for every layout except absorbed MLA, which is close to the ridge.

### Example 3: MoE decode (DeepSeek-V3)

Hardware: H100, FP8 1979 TFLOPS → R ≈ 590. Model: E = 256 routed experts, k = 8, 58 MoE layers, each expert 44M params in FP8.

```
E_hit = E × (1 − (1 − k/E)^B)            experts touched per layer
t     = B × k / E                         tokens per expert
I     = 2 × t × (d × d_ff) / (d × d_ff × 1 B) = 2t      per expert matrix, FP8
```

| Symbol | Meaning |
|---|---|
| E | routed experts per MoE layer |
| k | experts each token picks (`num_experts_per_tok`) |
| B | tokens in this step across the EP group |
| t | tokens one expert receives on average |
| d_ff | expert intermediate size (2048) |

B = 8: E_hit = 256 × (1 − (31/32)⁸) ≈ 57 experts. B = 2048 (16 GPUs × 128 requests): E_hit ≈ 256, so all experts are read; t = 2048 × 8 / 256 = 64, I = 128 < 590 → memory-bound.

Per-GPU weight read per step (EP16, DP attention):

```
16 experts × 58 layers × 44M × 1 B  = 40.8 GB
shared expert 58 × 44M × 1 B        =  2.6 GB
MLA attention (replicated)          = 11.4 GB
dense layers + embed + LM head      =  3.0 GB
total ≈ 58 GB  →  58 GB / 3.35 TB/s ≈ 17 ms per step
```

### Tradeoff points

```
(a) Linear layers:   T* = R × bytes / 2
(b) KV vs weights:   (B × ctx)* = weight_bytes / KV_bytes_per_token
(c) MoE experts:     B* = R_FP8 / 2 × E / k
```

| Symbol | Meaning |
|---|---|
| R | ridge point = peak_FLOPS / HBM_BW: FLOPs the GPU can do per byte it reads from HBM. Below R a kernel is memory-bound, above it compute-bound. Depends only on the hardware and precision: H100 BF16 989 / 3.35 ≈ 295 FLOP/B |
| R_FP8 | the ridge point at FP8: 1979 / 3.35 ≈ 590 FLOP/B (DeepSeek-V3's experts are FP8) |
| T | tokens sharing one read of a weight matrix (decode: B; prefill: s) |
| bytes | bytes per weight; with BF16 (2) and FP8 (1, but R doubles) both give T* ≈ 295 on H100 |

**How to read them:**

- **(a)** When T < T* (~295), a layer is memory-bound: adding more tokens to the batch costs almost no extra time, so batching more is nearly free throughput. Once T > T*, it becomes compute-bound: every extra token adds time.
- **(b)** When B × ctx exceeds the crossover, reading KV costs more than reading weights. Past that point, KV-side optimizations (GQA, MLA, FP8 KV) save more time than weight quantization does.
- **(c)** When the global tokens per step reach B*, each expert gets enough tokens to be compute-bound. Below B*, gathering tokens from more GPUs (wide EP) is worth it.

---

## 5. Parallelism communication: TP, PP, EP

**Why it matters:** splitting a model across GPUs adds communication, and that communication can eat most of the speedup. These formulas tell you how much time each layout spends talking instead of computing.

**When you use it:**
- Choosing among TP, PP, EP and DP for a model and cluster
- Deciding whether TP will actually lower latency, or just cost throughput
- Explaining why a multi-GPU or multi-node deployment scales worse than expected

### Formula

Per-GPU traffic for ring collectives:

| Operation | Traffic per GPU | What it does | Used by |
|---|---|---|---|
| All-Reduce | `2 × (N−1)/N × M` | sum everyone's M; everyone gets the sum | TP (2 per layer) |
| All-Gather | `(N−1)/N × M` | everyone holds 1/N; everyone ends with all of M | TP LM head, CP |
| Reduce-Scatter | `(N−1)/N × M` | sum, then each keeps 1/N | |
| All-to-All | `(N−1)/N × M` | everyone sends different data to everyone | EP dispatch / combine |
| P2P | `M` | one GPU sends to one GPU | PP, PD transfer |

```
time ≈ α + traffic / BW
```

| Symbol | Meaning |
|---|---|
| N | GPUs in the collective |
| M | message size in bytes (for All-to-All: total bytes one GPU sends) |
| (N−1)/N | each GPU already has its own 1/N, so it doesn't send it |
| 2 | All-Reduce = Reduce-Scatter + All-Gather |
| traffic | bytes each GPU sends (or receives) |
| α | fixed cost per collective, independent of size (launch, synchronization, ring steps) |
| BW | per-GPU link bandwidth in one direction |

### 5.1 TP

```
2 All-Reduces per layer,  M = tokens × d × 2 B
```

| Symbol | Meaning |
|---|---|
| tokens | tokens in this forward pass (prefill: s; decode: B) |
| d | hidden size |
| 2 B | BF16 activations |

**Example 1: Llama-8B TP8, prefill 4K**

Hardware: 8 × H100 in one node, NVLink 450 GB/s per direction, BF16 989 TFLOPS. Model: d = 4096, 32 layers.

```
M          = 4096 × 4096 × 2 B = 33.5 MB
traffic    = 2 × 7/8 × 33.5 MB = 58.7 MB
one AR     = 58.7 MB / 450 GB/s ≈ 0.13 ms
per prefill = 0.13 ms × 2 × 32 layers ≈ 8.3 ms

compute    = linear 2 × 8B × 4096 ≈ 66 TFLOP
           + attention 4 × 32 × 4096² × 4096 × 0.5 ≈ 4.4 TFLOP
           = 70 TFLOP;  per GPU 70 / 8 / 989 TFLOPS ≈ 9 ms (ideal)
```

Without overlap: 9 + 8.3 ≈ 17.3 ms vs 71 ms on one GPU → 4.1× speedup on 8 GPUs.

**Example 2: Llama-8B TP8, decode B = 64**

Hardware: same node; HBM 3.35 TB/s; small 8-GPU All-Reduce α ≈ 15 µs (measured range 10–20 µs). Model: BF16 weights 16 GB.

```
M          = 64 × 4096 × 2 B = 512 KiB
traffic    = 2 × 7/8 × 512 KiB ≈ 0.9 MB → 0.9 MB / 450 GB/s ≈ 2 µs
one AR     ≈ α ≈ 15 µs
per step   = 64 All-Reduces × 15 µs ≈ 1 ms

weights    = 16 GB / 8 / 3.35 TB/s ≈ 0.6 ms per GPU
```

| Setup | TPOT | Throughput (B = 64 per replica) |
|---|---|---|
| 1 GPU | 16 GB / 3.35 TB/s ≈ 4.8 ms | 64 / 4.8 ms ≈ 13 tok/ms |
| TP8 | 0.6 + 1.0 ≈ 1.6 ms | 64 / 1.6 ms ≈ 40 tok/ms |
| DP8 | 4.8 ms | 8 × 64 / 4.8 ms ≈ 107 tok/ms |

**Tradeoff points**

```
(a) Small vs large message:   M* = α × BW / (2 × (N−1)/N)
(b) TP lowers latency iff:    t_comm < t_1 × (1 − 1/N)
(c) TP efficiency vs DP:      η = (t_1 / N) / (t_1 / N + t_comm)
```

| Symbol | Meaning |
|---|---|
| M* | message size at which α equals the bandwidth term |
| t_1 | step time on one GPU (no TP) |
| t_comm | total communication time per step under TP |
| η | fraction of TP time spent on useful work; TP throughput = η × DP throughput |

**How to read them:**

- **(a)** If M < M*, the All-Reduce is latency-bound: cut the number of collectives (fuse kernels, use DP instead of TP). If M > M*, it is bandwidth-bound: cut bytes or overlap with compute.
- **(b)** TP lowers latency only when the time it saves, t_1(1 − 1/N), is larger than the communication it adds. The bigger the gap, the more TP is worth. Large models (big t_1), NVLink (small t_comm) and moderate N help. Small models, cross-node links or very large N can make TP slower than one GPU.
- **(c)** η near 1 means TP costs little throughput. A small η means DP gives much more throughput for the same GPUs, so use TP only if you need the latency or the model doesn't fit.

### 5.2 PP

```
P2P message at each stage boundary:  M = tokens × d × 2 B
bubble fraction = (p − 1) / (m + p − 1)
```

| Symbol | Meaning |
|---|---|
| p | pipeline stages (groups of consecutive layers on different GPUs) |
| m | micro-batches the batch is split into |
| bubble | fraction of time a stage sits idle while the pipeline fills and drains |

**Example 1: where the bubble formula comes from** (p = 4, m = 4)

```
time →    1   2   3   4   5   6   7
stage 1  [1] [2] [3] [4]  .   .   .
stage 2   .  [1] [2] [3] [4]  .   .
stage 3   .   .  [1] [2] [3] [4]  .
stage 4   .   .   .  [1] [2] [3] [4]
```

Total 7 slots, each stage busy 4 and idle 3 → bubble = 3/7 ≈ 43%. With m = 16: 3/19 ≈ 16%.

**Example 2: DeepSeek-V3, PP2 across nodes × TP8 within each node**

Hardware: 2 nodes × 8 H100; InfiniBand NDR 400 Gb/s = 50 GB/s per GPU between nodes; BF16 989 TFLOPS, MFU 50%. Model: d = 7168, ~37B active. FP8 weights (~690 GB) don't fit in one node's 640 GB.

```
Prefill 4K:   M = 4096 × 7168 × 2 B = 58.7 MB → 58.7 MB / 50 GB/s ≈ 1.2 ms
              compute 2 × 37e9 × 4096 ≈ 303 TFLOP / (16 × 989 × 50%) ≈ 38 ms → 3%
Decode B=128: M = 128 × 7168 × 2 B ≈ 1.8 MB → ≈ 37 µs + α
```

Bandwidth is not the issue. Stages run one after another, so a token's latency does not improve with the second node:

| Layout | Reads per GPU | Order | TPOT |
|---|---|---|---|
| PP2 × TP8 | W/2/8 per stage | 2 stages in series | 2 × W/16/BW = W/8/BW |
| 16-way parallel (TP16 / EP16) | W/16 | all at once | W/16/BW |

(W = weight bytes read per step, BW = HBM bandwidth.)

**Tradeoff point: micro-batches needed for a target bubble x**

```
(p − 1) / (m + p − 1) ≤ x   ⇔   m ≥ (p − 1)(1 − x) / x
```

**How to read it:** with m above this number, the bubble stays under x. More stages need proportionally more micro-batches. Each micro-batch gets smaller, which lowers GEMM efficiency, so m can't grow without limit. In serving, continuous batching keeps several batches in flight, which plays the role of m.

### 5.3 EP

```
dispatch (send token to its experts):        k × d × 1 B
combine  (send results back, weighted sum):  k × d × 2 B
```

| Symbol | Meaning |
|---|---|
| k | routed experts per token (8 in DeepSeek-V3) |
| d | hidden size (7168) |
| 1 B / 2 B | dispatch in FP8 to save bandwidth; combine in BF16 for the weighted sum |

The shared expert is replicated on every GPU, so it needs no communication.

**Example: DeepSeek-V3, 2 nodes × 8 H100, EP16, 128 decode tokens per GPU**

Hardware: InfiniBand 50 GB/s per GPU across nodes, NVLink 450 GB/s within a node. Model: 256 routed experts → 16 per GPU, 128 per node; 58 MoE layers. Each GPU runs its own 128 requests (DP attention).

```
Step 1, per token per layer:  8 × 7168 + 8 × 14336 = 57,344 + 114,688 ≈ 172 KB
        per GPU per layer:    128 × 172 KB ≈ 22 MB

Step 2, naive (every expert copy sent separately): half the experts are on the other node
  IB per layer   = 22 MB / 2 = 11 MB → 11 MB / 50 GB/s = 0.22 ms
  per step       = 0.22 ms × 58 MoE layers ≈ 12.8 ms

Step 3, node-deduplicated (DeepEP): one IB copy per remote node, forwarded over NVLink
  P(token hits the other node) = 1 − 0.5⁸ ≈ 1
  IB per layer   = 128 × (7168 + 14336) B ≈ 2.75 MB → 55 µs
  per step       = 55 µs × 58 ≈ 3.2 ms
  NVLink part    ≈ 11 MB / 450 GB/s ≈ 24 µs per layer ≈ 1.4 ms per step,
                   pipelined with IB in token chunks → total ≈ max(3.2, 1.4) = 3.2 ms

Step 4, two-micro-batch overlap: split 128 tokens into 2 × 64;
  one micro-batch communicates while the other computes.
  Hidden if communication (3.2 ms) < compute (~17 ms, §4 Example 3).
```

| | DeepEP chunked pipeline | Two-micro-batch overlap |
|---|---|---|
| Hides | communication behind communication (IB ‖ NVLink) | communication behind compute |
| Level | inside one All-to-All kernel | model-level scheduling |
| What is split | the data to send, by token | the batch, into two halves |

**Tradeoff points**

```
(a) IB copies per token:  naive = k × (n − 1) / n
                          dedup = (n − 1) × (1 − (1 − 1/n)^k)
(b) Overlap hides communication iff  t_comm < t_compute
```

| Symbol | Meaning |
|---|---|
| n | nodes in the EP group |
| (n − 1)/n | chance one chosen expert is on a remote node |
| 1 − (1 − 1/n)^k | chance a token hits a given remote node at least once |

**How to read them:**

- **(a)** naive / dedup is how much IB traffic deduplication saves. The larger k is relative to n, the more copies collapse into one, and the more deduplication is worth. With n = 2, k = 8 it is ~4×. With many nodes and few hits per node, the two are close.
- **(b)** If t_comm < t_compute, overlap hides communication completely. If t_comm > t_compute, the excess shows up in TPOT, and you need fewer bytes (FP8 dispatch, node-limited routing) or more bandwidth.

### 5.4 Summary

| Parallelism | Main purpose | Communication | Where |
|---|---|---|---|
| TP | fit the model, lower latency | 2 All-Reduces per layer (frequent) | within a node (NVLink) |
| PP | fit the model, cross slow links | 1 P2P per stage boundary (rare) | across nodes (IB / PCIe) |
| EP | fit many experts, gather tokens per expert | 2 All-to-Alls per MoE layer | within or across nodes (needs DeepEP-style kernels) |
| DP | throughput | none | anywhere |

---

## 6. PD disaggregation: KV transfer

**Why it matters:** running prefill and decode on separate GPUs adds one step: shipping the prompt's KV from one to the other. That transfer lands on TTFT, so you need to know whether it is negligible or a bottleneck.

**When you use it:**
- Deciding whether PD disaggregation is worth it for a model
- Provisioning NICs between prefill and decode nodes
- Checking whether layer-wise transfer can hide the cost

### Formula

```
KV_transfer_bytes = prompt_len × KV_bytes_per_token
t_transfer        = KV_transfer_bytes / BW
```

| Symbol | Meaning |
|---|---|
| prompt_len | tokens prefilled on the P (prefill) side |
| KV_bytes_per_token | §2, all layers |
| BW | link between P and D (decode). Usually different nodes → InfiniBand, 50 GB/s per NIC. Same node → NVLink, 450 GB/s |

Multiple NICs add up only if each GPU sends a **different** slice of the KV.

### Example: 4K prompt

**Llama-3.1-8B, prefill on one H100**

Hardware: one NIC, 50 GB/s; BF16 989 TFLOPS, MFU 60%. Model: KV 131,072 B per token, prefill 70 TFLOP for 4K (§5.1).

```
KV        = 4096 × 131,072 B ≈ 537 MB
transfer  = 537 MB / 50 GB/s ≈ 10.7 ms
prefill   = 70 TFLOP / (989 × 60%) ≈ 118 ms
share     = 10.7 / 118 ≈ 9%
```

**DeepSeek-V3, prefill on 16 H100s**

Hardware: one NIC (50 GB/s) or 8 NICs (400 GB/s) per node; BF16 989 TFLOPS, MFU 50%. Model: KV 70,272 B per token, ~37B active.

```
KV        = 4096 × 70,272 B ≈ 288 MB
transfer  = 288 MB / 50 GB/s ≈ 5.8 ms           (one NIC)
          = 288 MB / 400 GB/s ≈ 0.7 ms          (8 NICs, each sends a different 1/8)
prefill   = 2 × 37e9 × 4096 / (16 × 989 × 50%) ≈ 303 / 7.9 PFLOP/s ≈ 38 ms
share     = 5.8 / 38 ≈ 15%  (one NIC);  0.7 / 38 ≈ 2%  (8 NICs)
```

Under TP8 every GPU holds the same MLA latent, so the 8 GPUs split the sending work (by layer or by token range). They must not each send a full copy.

**Layer-wise transfer:** send layer i's KV as soon as layer i finishes. The NIC sends while the GPU computes the next layer, so only the last layer's transfer is exposed. This is not PP: the same GPUs compute all layers, and only the finished KV streams out.

```
time →
GPU compute:  [L0] [L1] [L2] ... [L60]
NIC send:          [L0] [L1] ... [L59] [L60]   ← only this is exposed
```

### Tradeoff point: transfer share of prefill

Both KV size and linear compute grow linearly with prompt length, so prompt length cancels:

```
ρ = (s × KV_bytes_per_token / BW) / (2 × N_active × s / FLOPS_eff)
  = KV_bytes_per_token × FLOPS_eff / (2 × N_active × BW)
```

| Symbol | Meaning |
|---|---|
| ρ | transfer time as a fraction of prefill time |
| FLOPS_eff | achieved FLOP/s of the prefill GPUs (GPUs × peak × MFU) |
| N_active | active parameters per token |

Attention is ignored, so ρ is slightly overestimated (conservative).

**How to read it:** the smaller ρ, the cheaper PD disaggregation is. ρ < 1 means each layer's KV is sent faster than the next layer is computed, so layer-wise transfer hides almost all of it. ρ > 1 means the NIC can't keep up, and the transfer shows up in TTFT: add NICs (divide ρ by their count) or shrink the KV (FP8, MLA). Because ρ ∝ KV_bytes_per_token / N_active, small models with fat KV have the largest ρ.

---

## 7. KV offloading: speed and message count

**Why it matters:** moving KV to CPU memory or SSD extends the cache far beyond HBM, but a naive copy can be so slow that recomputing would have been faster. The math tells you which layout and which tier actually pay off.

**When you use it:**
- Designing prefix caching for multi-turn chat and agents (e.g. LMCache, HiCache)
- Choosing page/chunk sizes and copy layouts
- Deciding load vs recompute, and whether prefetch can hide the load

### Formula

```
Ideal:               t = total_bytes / BW
One message:         t_msg = α + msg_size / BW
Effective bandwidth: BW_eff = msg_size / (α + msg_size / BW)
Total:               t = #messages × α + total_bytes / BW

#messages = #pages × #layers × (2 if K and V are separate) × (#TP ranks if each copies its own)
msg_size  = page_size × (per-layer, per-token bytes of K or V)
```

| Symbol | Meaning |
|---|---|
| total_bytes | KV bytes to move |
| BW | link bandwidth (CPU ↔ GPU over PCIe) |
| α | fixed cost per copy (`cudaMemcpyAsync` over PCIe ≈ 5–10 µs) |
| msg_size | bytes in one contiguous copy |
| BW_eff | bandwidth you actually get for messages of this size |
| #pages | prompt tokens / page_size |
| page_size | tokens per KV page (block) |

Why messages are small: a paged KV cache is laid out as `[layer][K or V][page][token in page][kv_head][head_dim]`. Only one (layer, K/V, page) block is contiguous, and each contiguous block needs its own copy.

### Example 1: Llama-3.1-8B, load an 8K prefix from CPU

Hardware: H100, PCIe Gen5 x16 ≈ 50 GB/s measured, α = 5 µs, HBM 3.35 TB/s. Model: KV 131,072 B per token, 32 layers, kv = 8, hd = 128.

```
total = 8192 × 131,072 B = 1 GiB ≈ 1.07 GB → ideal 1.07 GB / 50 GB/s ≈ 21.5 ms
```

**Layout 1: page 16, K/V separate, one copy per page**

```
#messages = 512 pages × 32 layers × 2 = 32,768
msg_size  = 16 × 8 × 128 × 2 B = 32 KiB → 0.66 µs on the wire
BW_eff    = 32 KiB / (5 + 0.66) µs ≈ 5.8 GB/s (12% of PCIe)
time      = 1.07 GB / 5.8 GB/s ≈ 185 ms   (= 32,768 × 5.66 µs)
```

**Layout 2: gather 256 tokens into one contiguous buffer first (LMCache-style chunk)**

A GPU kernel gathers the 16 scattered pages into one buffer (an HBM-to-HBM copy, ~0.6 ms for the whole 1 GiB), then one copy crosses PCIe.

```
#messages = 32 chunks × 32 layers × 2 = 2,048
msg_size  = 256 × 8 × 128 × 2 B = 512 KiB → 10.5 µs on the wire
BW_eff    = 512 KiB / (5 + 10.5) µs ≈ 34 GB/s (68%)
time      = 1.07 GB / 34 GB/s ≈ 32 ms
```

Gathering larger blocks (MB-sized, across layers) approaches 50 GB/s but gives up per-layer prefetch.

### Example 2: load vs recompute (same 8K prefix)

Hardware: H100 BF16 989 TFLOPS, MFU 60%; NVMe SSD 7 GB/s. Model: 8.03B params, L = 32, h = 32, hd = 128.

```
Recompute:  linear 2 × 8.03e9 × 8192 ≈ 131.6 TFLOP
            attention 4 × 32 × 8192² × 4096 × 0.5 ≈ 17.6 TFLOP
            total 149 TFLOP / (989 × 60%) ≈ 252 ms

Load:       ideal 21.5 ms (12× faster);  Layout 1: 185 ms (1.4×);  SSD 1.07 GB / 7 GB/s ≈ 153 ms (1.6×)
```

### Example 3: layer-wise prefetch (8K prefix cached, 512 new suffix tokens)

Same hardware. Load layer i+1 while computing layer i:

```
load per layer     = 1.07 GB / 32 = 33.5 MB → 33.5 MB / 50 GB/s ≈ 0.67 ms
compute per layer  = 2 × 218M × 512 ≈ 0.22 TFLOP → / (989 × 60%) ≈ 0.38 ms
                     (218M = one Llama-8B layer: attention 41.9M + MLP 176.2M)
load > compute     → GPU waits (0.67 − 0.38) × 32 ≈ 9 ms
```

### Tradeoff points

```
(a) Half-bandwidth message size:  M½ = α × BW,   BW_eff / BW = msg_size / (msg_size + M½)
(b) Load beats recompute iff:     BW_eff > BW* = KV_bytes_per_token × FLOPS_eff / FLOP_per_token
(c) Prefetch hides loading iff:   T ≥ T* = (KV_per_layer / BW) × FLOPS_eff / (2 × P_layer)
                                  exposed time = total_load × (1 − T / T*)   for T < T*
```

| Symbol | Meaning |
|---|---|
| M½ | message size at which you get half of BW |
| BW* | break-even bandwidth: loading at BW* takes as long as recomputing |
| FLOPS_eff | achieved FLOP/s (peak × MFU) |
| FLOP_per_token | prefill FLOPs per cached token (linear + attention) |
| T | new suffix tokens computed this step |
| KV_per_layer | prefix KV bytes for one layer |
| P_layer | parameters in one layer |

**How to read them:**

- **(a)** Messages much larger than M½ get close to full bandwidth. Much smaller ones are dominated by α, so gather pages into bigger chunks first.
- **(b)** If your effective load bandwidth is above BW*, caching and loading beats recomputing, and the bigger BW_eff / BW*, the bigger the win. Below BW*, just recompute. BW* is low for models with small KV and heavy compute (e.g. MLA), so offloading pays off most there.
- **(c)** If the suffix has at least T* tokens, each layer's compute covers the next layer's load and loading is free. Short suffixes after long prefixes (multi-turn chat, agents) are the hardest case: start loading earlier, e.g. while the request waits in the queue.

---

## 8. Weight offloading

**Why it matters:** offloading weights is the obvious answer when a model doesn't fit, or when you want more room for KV. The math shows when it is free and when it makes every step many times slower.

**When you use it:**
- Running a model larger than GPU memory (single GPU, offline jobs)
- Evaluating "offload some layers to free KV space" ideas
- Comparing offloading against quantization or adding a GPU

Weights live in CPU memory and are copied to the GPU layer by layer every step (FlexGen, DeepSpeed ZeRO-Inference, Accelerate `device_map`). The data still lands in HBM, but the slowest link, PCIe, sets the pace.

### Formula

With layer-wise prefetch (copy layer i+1 while computing layer i):

```
load    = P_layer × bytes / BW_pcie
compute = 2 × T × P_layer / FLOPS
hidden  ⇔  compute ≥ load  ⇔  T ≥ FLOPS × bytes / (2 × BW_pcie)
```

| Symbol | Meaning |
|---|---|
| P_layer | parameters in one layer |
| bytes | bytes per weight (2 for BF16) |
| BW_pcie | CPU ↔ GPU bandwidth |
| T | tokens processed in this step (decode: B; prefill: total prompt tokens in the batch) |
| FLOPS | GPU FLOP/s |

P_layer cancels, so the threshold depends only on hardware and precision. On H100 (989 TFLOPS BF16, PCIe Gen5 50 GB/s): 989e12 × 2 / (2 × 50e9) ≈ 19.8K tokens. FP8 gives the same (twice the FLOPS, half the bytes). Attention core is left out: it adds compute but no weight bytes, so including it only lowers the threshold.

### Example: Qwen3-32B on one A100 80 GB, offload half the layers

Hardware: A100 80 GB SXM, HBM 2.04 TB/s, BF16 312 TFLOPS, PCIe Gen4 x16 ≈ 25 GB/s measured, no FP8 tensor cores. Model: 64 layers, d = 5120, h = 64, kv = 8, hd = 128, ffn = 25600, V = 151936, untied, BF16. Each request: 2K context. Workspace 5 GB.

**Step 0: weights and KV**

```
Per layer: attention 5120×8192 + 5120×1024 + 5120×1024 + 8192×5120 ≈ 94.4M
           MLP 3 × 5120 × 25600 ≈ 393.2M
           total ≈ 487.6M
64 layers ≈ 31.2B + embed/LM head 2 × 151,936 × 5120 ≈ 1.56B → 32.8B → BF16 65.5 GB

KV per token = 2 × 64 × 8 × 128 × 2 B = 262,144 B = 256 KiB
KV space     ≈ 80 − 65.5 − 5 ≈ 9.5 GB → 36K tokens → 18 requests at 2K
```

**Step 1: offload 32 layers**

```
freed     = 32 × 487.6M × 2 B ≈ 31.2 GB → +119K tokens
KV total  ≈ 155K tokens → 75 requests at 2K
```

**Step 2: cost per decode step**

```
PCIe     = 31.2 GB / 25 GB/s ≈ 1.25 s
baseline = 65.5 GB / 2.04 TB/s ≈ 32 ms of weight reads
```

**Step 3: throughput**

```
No offload, B = 18:   32 ms + KV (18 × 2048 × 256 KiB ≈ 9.7 GB → 4.7 ms) ≈ 37 ms
                      18 / 37 ms ≈ 490 tok/s
Offload, B = 75:      1.25 s + HBM weights (34.3 GB → 16.8 ms) + KV (≈ 40 GB → 19.6 ms) ≈ 1.28 s
                      75 / 1.28 s ≈ 58 tok/s
```

Four times the concurrency, ~35× slower steps, 1/8 of the throughput.

### Tradeoff point: tokens per step

```
t_step    ≈ max(t_load, t_compute)
t_load    = W_offload / BW_pcie
t_compute = 2 × T × N / (FLOPS × MFU)

T* = FLOPS × MFU × W_offload / (2 × N × BW_pcie)
   = FLOPS × MFU × bytes × f / (2 × BW_pcie)
   ≈ ridge point × (HBM_BW / BW_pcie) × f
```

| Symbol | Meaning |
|---|---|
| W_offload | weight bytes kept in CPU memory, copied every step |
| N | total parameters |
| f | offloaded fraction = W_offload / (N × bytes) |
| T* | tokens per step at which compute exactly covers the copy |

Whether a workload can reach T*:

```
decode:   T = B,  B_max = KV_space / (ctx × KV_bytes_per_token)
          → need KV_space ≥ T* × ctx × KV_bytes_per_token
prefill:  T = total prompt tokens in the batch; its KV is only T × KV_bytes_per_token
```

**How to read it:** if each step processes at least T* tokens, the GPU is compute-bound and the copy is hidden, so offloading costs nothing extra. Below T*, PCIe sets the step time: adding tokens is free until you reach T*, and throughput ≈ T / t_load. Decode pays ctx tokens of KV for every token of T, so it almost never reaches T*; prefill pays one, so it reaches T* easily.

So weight offloading barely hurts prefill and makes online decode unusable. To free memory for KV, quantize the weights (INT8 on A100), quantize the KV cache, add a GPU, or offload KV (§7) instead.

---

## 9. Speculative decoding

**Why it matters:** decode emits one token per step per request, and at small batch most of the GPU sits idle. Speculative decoding is the main way to turn that idle compute into lower latency for a single request, without changing the output.

**When you use it:**
- Low-concurrency, latency-sensitive serving (chat, coding assistants)
- Choosing a draft model and how many tokens to guess
- Deciding when to turn it off as load grows

A small **draft** model guesses γ tokens one by one. The large **target** model then checks all γ guesses in **one** forward pass. Guesses are kept up to the first wrong one; at that position the target's own token is used instead. If all γ are right, the same pass also yields token γ+1. So one round produces between 1 and γ+1 tokens.

The output is lossless: every kept token is one the target would have produced (exactly, under greedy decoding; in distribution, under sampling with rejection sampling). The draft only changes speed.

### Formula

```
Expected tokens per round:  E = 1 + α + α² + … + α^γ = (1 − α^(γ+1)) / (1 − α)
Time per round:             γ × t_draft + t_target = (γ × c + 1) × t_target
Speedup:                    S = E / (γ × c + 1)
TPOT with speculation:      TPOT_spec = t_target × (γ × c + 1) / E = t_target / S
```

| Symbol | Meaning |
|---|---|
| γ | tokens the draft guesses per round |
| α | probability each guess is accepted (assumed independent and equal across positions) |
| E | tokens kept per round on average: the accepted guesses plus the 1 token the target always adds |
| t_target | one decode step of the target model |
| t_draft | one decode step of the draft model |
| c | t_draft / t_target, how cheap the draft is |
| γ × c + 1 | the draft runs γ steps in sequence, then the target verifies once. Verifying γ+1 tokens costs about one decode step because decode is memory-bound: the extra tokens reuse the same weight read |

Where E comes from: token 1 always comes out (an accepted guess or the target's correction). Token 2 needs guess 1 right: probability α. Token 3 needs guesses 1 and 2 right: α². And so on up to token γ+1: α^γ. E is the sum. For γ = 2:

| Outcome | Probability | Tokens kept |
|---|---|---|
| guess 1 wrong | 1 − α | 1 |
| guess 1 right, guess 2 wrong | α(1 − α) | 2 |
| both right | α² | 3 |

```
E = (1 − α) + 2α(1 − α) + 3α² = 1 + α + α²
```

### Example: Llama-3.1-70B target, Llama-3.2-1B draft, H100

Hardware: H100 SXM, HBM 3.35 TB/s, BF16 989 TFLOPS. Target: Llama-3.1-70B BF16 (141 GB), TP4. Draft: Llama-3.2-1B BF16 (1.24B params, 2.5 GB), one GPU. Batch = 1; step time = time to read the weights (KV, compute and communication are small at batch 1 and short context).

**Step 1: one step of each model**

```
t_target = 141 GB / 4 / 3.35 TB/s ≈ 10.5 ms       (each of 4 GPUs reads its quarter)
t_draft  = 2.5 GB / 3.35 TB/s ≈ 0.74 ms → ~1 ms   (small kernels: launch overhead, low bandwidth use)
c        = 1 / 10.5 ≈ 0.095
```

c is 9.5%, not the 1.8% parameter ratio (1.24 / 70.6): the target is split over 4 GPUs and the draft pays fixed overheads. Estimate c from step times, not parameter counts.

**Step 2: α = 0.8, γ = 4**

```
E    = (1 − 0.8⁵) / 0.2 = 1 + 0.8 + 0.64 + 0.512 + 0.41 ≈ 3.36 tokens per round
time = 4 × 0.095 + 1 = 1.38 target steps ≈ 14.5 ms per round
S    = 3.36 / 1.38 ≈ 2.4×
TPOT = 14.5 ms / 3.36 ≈ 4.3 ms   (was 10.5 ms)
```

Each round is slower than one plain step (14.5 vs 10.5 ms) but yields 3.36 tokens. Of the 4 guesses, E − 1 = 2.36 are accepted on average; the rest are thrown away, and that waste is already inside E.

**Step 3: choosing γ**

| γ | E | Time per round | Speedup |
|---|---|---|---|
| 2 | (1 − 0.8³) / 0.2 = 2.44 | 1.19 | 2.05× |
| 4 | 3.36 | 1.38 | 2.43× |
| 6 | (1 − 0.8⁷) / 0.2 = 3.95 | 1.57 | 2.52× |
| 8 | (1 − 0.8⁹) / 0.2 = 4.33 | 1.76 | 2.46× |

Each extra guess adds α^(γ+1) to E (it only counts if all earlier guesses were right), but always adds c to the time. The gain shrinks while the cost doesn't, so there is an optimum, here around γ = 6. The curve is flat near the top, and larger γ wastes more verification compute:

| γ | Verified per round | Kept (E) | Wasted |
|---|---|---|---|
| 4 | 5 | 3.36 | 33% |
| 6 | 7 | 3.95 | 44% |
| 8 | 9 | 4.33 | 52% |

**Step 4: larger batches**

The target verifies B × (γ + 1) tokens per round:

- B × (γ + 1) ≤ 295 (H100's BF16 ridge point, a hardware property): still memory-bound, so verification costs about one step.
- B × (γ + 1) > 295: compute-bound, so verification time grows with the token count.

Step time of the target for n tokens, ignoring KV:

```
t(n) = max(10.5 ms, n × 35.7 µs)        35.7 µs = 2 × 70.6e9 / (4 × 989e12), one token's compute on TP4
without speculation:  t(B) per step, 1 token per request
with speculation:     4 × 1 ms + t(5B) per round, E tokens per request
S = E × t(B) / (4 ms + t(5B))
```

| B | Verified tokens 5B | t(5B) | t(B) | Speedup |
|---|---|---|---|---|
| 1 | 5 | 10.5 ms | 10.5 ms | 3.36 × 10.5 / 14.5 ≈ 2.43× |
| 32 | 160 | 10.5 ms | 10.5 ms | 2.43× |
| 64 | 320 | 11.4 ms | 10.5 ms | 3.36 × 10.5 / 15.4 ≈ 2.29× |
| 128 | 640 | 22.8 ms | 10.5 ms | 3.36 × 10.5 / 26.8 ≈ 1.32× |
| 256 | 1280 | 45.7 ms | 10.5 ms | 3.36 × 10.5 / 49.7 ≈ 0.71× (slower) |

At very large B both sides are compute-bound and S → E / (γ + 1) = 3.36 / 5 ≈ 0.67: the wasted verification turns directly into time.

### Tradeoff points

```
(a) Worth it at all:       S > 1  ⇔  α + α² + … + α^γ > γ × c        (γ = 1: α > c)
(b) Verification is free:  B ≤ B* = 295 / (γ + 1)
(c) One more guess helps:  α^(γ+1) > c × S(γ)
```

How (a) is derived: S > 1 ⇔ E > γc + 1. Expand E = 1 + α + … + α^γ and cancel the 1 on both sides. The left side is the extra tokens the draft earns per round; the right side is the draft's time per round, in target steps.

How (c) is derived: going from γ to γ+1 adds α^(γ+1) to E and c to the time. S increases iff (E + α^(γ+1)) / (γc + 1 + c) > E / (γc + 1), which rearranges to α^(γ+1) > c × E / (γc + 1) = c × S(γ).

**How to read them:**

- **(a)** Speculation pays off only when α is above the threshold α*, and the further above, the bigger the speedup. A cheaper draft (smaller c) lowers α*. This is why drafts should "think like" the target: the same model family, distilled, or heads attached to the target itself (EAGLE, MTP).
- **(b)** With B ≤ B*, the extra verified tokens are free, and speculation helps the most. Above B*, every wasted guess costs compute; at high load speculation can make things slower, so reduce γ or turn it off. Speculation is a low-concurrency, latency-first tool.
- **(c)** Keep adding guesses while the next guess's expected gain α^(γ+1) beats what the same time c would earn at the current speed. Higher α or cheaper draft → larger optimal γ. In practice pick the smallest γ near the flat top (e.g. 4 instead of 6), and adjust γ to the measured acceptance rate, since α varies by task: at α = 0.5, γ = 2 gives 1.47× while γ = 6 gives only 1.26×.

---

## Appendix A: units

### A.1 Decimal vs binary bytes

| Decimal (SI) | Bytes | Binary (IEC) | Bytes | Difference |
|---|---|---|---|---|
| 1 KB | 10³ | 1 KiB | 2¹⁰ = 1,024 | 2.4% |
| 1 MB | 10⁶ | 1 MiB | 2²⁰ = 1,048,576 | 4.9% |
| 1 GB | 10⁹ | 1 GiB | 2³⁰ = 1,073,741,824 | 7.4% |
| 1 TB | 10¹² | 1 TiB | 2⁴⁰ | 10% |

### A.2 Bits vs bytes

```
1 Byte = 8 bit      lowercase b = bit, uppercase B = Byte
```

| Spec | In GB/s |
|---|---|
| InfiniBand NDR 400 **Gb/s** | 400 / 8 = **50 GB/s** |
| Ethernet 100 GbE | 12.5 GB/s |
| PCIe Gen5 x16 | 32 GT/s × 128/130 × 16 lanes ≈ 504 Gb/s / 8 ≈ 63 GB/s per direction (~50 measured) |
| NVLink 4 (H100) | 900 GB/s bidirectional = 450 GB/s per direction |

NICs are quoted in bits; GPU links and memory in bytes. Check whether a spec is bidirectional: use 450, not 900, for NVLink transfer times.

### A.3 Prefixes

| Prefix | Value | Typical use |
|---|---|---|
| K | 10³ | "4K context" usually means 4096 (2¹²) |
| M | 10⁶ | 44M params (one DeepSeek expert) |
| G | 10⁹ | 16 GB of weights, GFLOP |
| T | 10¹² | 989 TFLOPS, 3.35 TB/s |
| P | 10¹⁵ | 1.15 PFLOP (70B, 8K prefill) |

### A.4 FLOP vs FLOP/s, FLOP vs MAC

| Term | Meaning | Example |
|---|---|---|
| FLOP (amount) | total operations | Llama-8B 4K prefill ≈ 70 TFLOP |
| FLOP/s (rate) | operations per second | H100 BF16 = 989 TFLOPS |
| MAC | one multiply + one add | 1 MAC = 2 FLOP |

```
time = amount / rate:   70 TFLOP / 989 TFLOPS ≈ 71 ms
[m,k] × [k,n] matmul = m·k·n MACs = 2·m·k·n FLOP
dense model per token ≈ N MACs = 2N FLOP
```

Some profilers (`thop`, `ptflops`) report MACs under the name "FLOPs" — half the real FLOP count.

### A.5 Time

| Unit | Seconds | Typical |
|---|---|---|
| 1 ms | 10⁻³ | one decode step, TTFT |
| 1 µs | 10⁻⁶ | kernel launch (~5 µs), small NCCL collective (~10–20 µs) |
| 1 ns | 10⁻⁹ | one HBM access (~hundreds of ns) |

### A.6 Shortcuts

- GB ÷ (TB/s) = ms: 16 GB / 3.35 TB/s ≈ 4.8 ms.
- GB ÷ (GB/s) = s: 1 GB / 50 GB/s = 20 ms.
- TFLOP ÷ TFLOPS = s: 70 TFLOP / 989 TFLOPS ≈ 71 ms.
- 1B params = 2 GB (BF16) = 1 GB (FP8) = 0.5 GB (INT4, before scales).
- 2¹⁰ ≈ 10³, but the error grows with each prefix: GiB vs GB is 7%.

---

## References

### Suggested reading order

1. The Roofline and Inference chapters of *How to Scale Your Model*. Redo the exercises with H100 numbers.
2. kipply and Baseten, once each.
3. The LMSYS large-scale EP post. Use its measured numbers to check the DeepSeek-V3 estimates in §3, §4 and §5.3.

### Derivations (read first)

| Source | Why it is useful | Sections |
|---|---|---|
| [How to Scale Your Model — Inference](https://jax-ml.github.io/scaling-book/inference) and [Roofline](https://jax-ml.github.io/scaling-book/roofline) | The most systematic treatment, with exercises and answers; examples use TPUs, so swap in H100 numbers | §4, §5 |
| [kipply — Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) | The classic introduction: KV, FLOPs, latency model | §1, §2, §4 |
| [Baseten — A guide to LLM inference and performance](https://baseten.co/blog/llm-transformer-inference-guide) | Uses ops:byte to find the bottleneck, then compares with benchmarks | §4 |
| [zeux — LLM inference speed of light](https://zeux.io/2024/03/15/llm-inference-sol/) | Derives the theoretical minimum time per decode token from first principles | §4 |

### MoE, EP and MLA

| Source | Why it is useful |
|---|---|
| [LMSYS — DeepSeek with PD disaggregation and large-scale EP on 96 H100s](https://lmsys.org/blog/2025-05-05-large-scale-ep/) | Real deployment numbers: 22.3K output tok/s per node at 2K input, 5× pure TP |
| [LMSYS — Kimi K2 on 128 H200s](https://lmsys.org/blog/2025-07-20-k2-large-scale-ep), [GB200 Part I](https://lmsys.org/blog/2025-06-16-gb200-part-1), [GB200 Part II](https://lmsys.org/blog/2025-09-25-gb200-part-2) | The same recipe on other models and hardware |
| [Insights into DeepSeek-V3 (ISCA)](https://arxiv.org/pdf/2505.09343) | 70 KB/token MLA KV, node-limited routing, how IB and NVLink bandwidth are provisioned |
| [Meta — Scaling LLM Inference: TP, CP and EP](https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/) | Communication patterns and tradeoffs of the three in production |

### Speculative decoding

- [Leviathan et al. — Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192): the expected-tokens and speedup formulas used in §9, and the rejection-sampling proof that the output is lossless.
- [Chen et al. — Accelerating LLM Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318): the same idea, developed independently.
- [EAGLE](https://arxiv.org/abs/2401.15077): a draft head attached to the target model, which raises acceptance.

### Quick references and tools

- [Ray — Numbers every LLM developer should know](https://github.com/ray-project/llm-numbers): rule-of-thumb numbers (A100 era; good for order-of-magnitude intuition).
- [ApX VRAM calculator](https://apxml.com/tools/vram-calculator): to check hand calculations.
- [Alibaba Cloud — Qwen2.5-7B KV by hand, checked against vLLM logs](https://developer.aliyun.com/article/1668044) (Chinese): a rare write-up that validates the math against measurements.

I couldn't find a systematic treatment of KV-offload message counts and effective bandwidth (§7), or of whether weight offloading can hide PCIe (§8); those two sections are my own derivations.

### Other sources

- [Eitan Turok — 30 Interview Questions on LLM Inference](https://eitanturok.github.io/blog/2025/llm-inference-interview-questions): a list of interview questions.
- [Sebastian Raschka — KV cache calculations](https://sebastianraschka.com/llm-architecture-gallery/kv-cache-calculations/): KV sizes across architectures.
- [gangmuk — Memory bandwidth and latency for KV load](https://gangmuk.github.io/blog/2025/11/21/kv): Llama-3-8B KV and roofline quick reference; HBM vs PCIe vs NVMe.
- [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437): model config, MLA and MoE structure.
- [DeepSeek-V3 Notes Part 1: MLA](https://latentcall145.github.io/mla/index.html): the MLA absorption derivation.
- [vLLM — KV Offloading Connector](https://vllm.ai/blog/kv-offloading-connector): TTFT gains from offloading.
- [arXiv 2601.19910](https://arxiv.org/abs/2601.19910v1): KV offload bottlenecks over PCIe (load vs recompute).
- [AI Infra Interviews — Napkin Math](https://aiinfrainterviews.com/c/napkin-math) and [formula sheet](https://aiinfrainterviews.com/formulas): practice questions; the free ones are good warm-ups (some need login or payment).
- [KTransformers](https://github.com/kvcache-ai/ktransformers): MoE experts on CPU, attention on GPU.
- [FlexGen](https://arxiv.org/abs/2303.06865): scheduling weights, KV and activations across GPU, CPU and disk.
