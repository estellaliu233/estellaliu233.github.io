---
title: "LLM Inference Napkin Math: Formulas, Worked Examples and Tradeoff Points"
date: 2026-11-28 08:00:00 -0800
categories: [LLM Serving, Napkin Math]
tags: [ml-systems, serving, kv-cache, roofline, moe, mla, parallelism, offloading]
description: Back-of-the-envelope formulas for LLM inference — weights, KV cache, capacity, roofline, TP/PP/EP communication, PD transfer, KV offloading and weight offloading. Each section gives the formula, a worked example, the tradeoff point, and then re-derives the example from the tradeoff point.
---

Every section follows the same order:

1. **Formula** — what to compute.
2. **Example** — the formula applied step by step.
3. **Tradeoff point** — the threshold where the answer flips (fits / doesn't fit, memory-bound / compute-bound, worth it / not worth it).
4. **Check** — the same example, answered directly from the tradeoff point. It must give the same result.

**Hardware and models used throughout**

| | Value |
|---|---|
| H100 SXM (default GPU) | 80 GB HBM, 3.35 TB/s, BF16 dense 989 TFLOPS, FP8 1979 TFLOPS |
| H100 interconnect | NVLink 450 GB/s per GPU per direction (within a node); InfiniBand NDR 400 Gb/s = 50 GB/s per GPU (across nodes); PCIe Gen5 x16 ≈ 50 GB/s measured |
| A100 80 GB SXM (§8 only) | 2.04 TB/s, BF16 dense 312 TFLOPS, PCIe Gen4 x16 ≈ 25 GB/s measured, no FP8 tensor cores |
| Llama-3.1-8B (small dense, GQA) | 32 layers, d = 4096, 32 Q heads / 8 KV heads, head_dim 128, 8.03B params |
| Llama-3.1-70B | 80 layers, d = 8192, 64 Q heads / 8 KV heads, ffn 28672, vocab 128256 |
| DeepSeek-V3 (large MoE, MLA) | 61 layers (3 dense + 58 MoE), d = 7168, 256 routed + 1 shared expert, top-8, 671B total / ~37B active |
| Qwen3-32B (§8 only) | 64 layers, d = 5120, 64 Q heads / 8 KV heads, ffn 25600, vocab 151936 |

Units: GB = 10⁹ B, GiB = 2³⁰ B, FLOP = an amount, FLOP/s = a rate. See [Appendix A](#appendix-a-units).

---

## 1. Model weights

### Formula

```
weight_bytes = num_params × bytes_per_param

Per layer:
  Attention (GQA):  W_q d×(h·hd) + W_k d×(kv·hd) + W_v d×(kv·hd) + W_o (h·hd)×d
  MLP (SwiGLU):     3 × d × ffn          (gate and up are both d×ffn, down is ffn×d)
Once per model:
  Embedding + LM head: 2 × V × d          (1 × V × d if tied)
Norms: negligible
```

### Example: Llama-3.1-70B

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

**DeepSeek-V3: total vs active parameters**

| Part | Calculation | Params |
|---|---|---|
| Experts | 58 MoE layers × 257 experts × 44M (3 × 7168 × 2048) | 656.5B |
| MLA attention | 187.1M per layer × 61 layers | 11.4B |
| Dense FFN (first 3 layers) + embedding + LM head | | 3.0B |
| **Total** | | **671B** |
| **Active per token** | attention + dense + 9 experts per MoE layer (8 routed + 1 shared) + LM head | **~37B** |

### Tradeoff point: the minimum TP degree that leaves room for KV

Weights, KV and workspace are all split across TP GPUs (KV splits by head as long as TP ≤ KV heads):

```
Per GPU:  weights / TP + KV_total / TP + reserve ≤ GPU_mem
→  TP* = (weights + KV_total) / (GPU_mem − reserve)        round up to a power of 2
```

### Check: Llama-3.1-70B BF16 on H100

Target: 32 concurrent requests at 4K context. Reserve 5 GB per GPU.

```
KV per token  = 2 × 80 × 8 × 128 × 2 B = 327,680 B
KV_total      = 32 × 4096 × 327,680 B ≈ 42.9 GB
TP*           = (141 + 42.9) / (80 − 5) = 2.45  →  TP4
```

TP2 looks like it fits (141 GB < 160 GB), but leaves almost nothing for KV:

```
Per GPU free  = 80 − 70.55 − 5 ≈ 4.45 GB
KV per GPU    = 327,680 / 2 = 163,840 B per token
Capacity      = 4.45e9 / 163,840 ≈ 27K tokens ≈ 6 requests at 4K
```

Same conclusion as the example: the weights fit at TP2, but serving needs TP4.

---

## 2. KV cache per token

### Formula

```
KV_bytes_per_token = L × (per-layer, per-token cache) × bytes
```

| Attention | Per layer, per token | Note |
|---|---|---|
| MHA | `2 × h × hd` | one K and one V per head |
| GQA | `2 × kv_heads × hd` | one K and one V per KV head |
| MQA | `2 × hd` | one KV head |
| MLA | `kv_lora_rank + qk_rope_dim` | one shared latent + one shared RoPE key, **no ×2** |

### Example

```
Llama-3.1-8B (GQA): 2 × 32 × 8 × 128 × 2 B   = 131,072 B = 128 KiB
  same model as MHA: 2 × 32 × 32 × 128 × 2 B = 524,288 B (4×)
DeepSeek-V3 (MLA):  61 × (512 + 64) × 2 B    = 70,272 B
```

MLA has no head dimension in its cache: all 128 heads share the 576-dim latent.

### Tradeoff point: TP degree beyond which KV gets replicated

TP splits KV by head. Each GPU needs at least one KV head, so:

```
KV per GPU per token = KV_bytes_per_token / min(TP, kv_heads)
→  TP* = kv_heads      (beyond it, KV is copied, not split)
MLA behaves like kv_heads = 1: every TP rank stores the full latent.
```

### Check

| | TP2 | TP8 | TP16 |
|---|---|---|---|
| Llama-8B, kv_heads = 8 → TP* = 8 | 65,536 B | 16,384 B | 16,384 B (2 copies of each head) |
| DeepSeek-V3, MLA → TP* = 1 | 70,272 B | 70,272 B | 70,272 B (TP copies) |

Above TP*, adding GPUs adds no KV capacity. This is why MLA models use DP attention instead of TP for attention (§3).

---

## 3. KV capacity and effective capacity

### Formula

```
free_mem        = GPU_mem × mem_fraction − weights_per_GPU − workspace
max_tokens      = free_mem / KV_bytes_per_token_per_GPU
max_concurrency = max_tokens / avg_seq_len          (seq_len = input + output)
```

Prefix sharing (S = shared prefix, U = unique tokens per request, N = requests):

```
without sharing:  N = max_tokens / (S + U)
with sharing:     N = (max_tokens − S) / U
multiplier        = (S + U) / (S/N + U)
```

### Example 1: Llama-3.1-8B, one H100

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

FP8 weights ~690 GB; 72 GB usable per GPU; 5 GB workspace.

| Layout | Weights per GPU | Free | KV per token per GPU | Per GPU | System |
|---|---|---|---|---|---|
| TP16 | 690 / 16 ≈ 43 GB | 24 GB | 70,272 B (replicated) | 341K | **341K** (all GPUs hold the same tokens) |
| PP2 × TP8 | 43 GB | 24 GB | 35,136 B (30.5 layers) | 683K | **683K** |
| DP attention 16 + EP16 | 11.4 (attention, replicated) + 41 (experts / 16) + ~5 (shared expert, dense, embedding) ≈ 57 GB | 10 GB | 70,272 B (own requests only) | 142K | 16 × 142K ≈ **2.3M** |

DP attention gives ~7× the capacity of TP16 because each GPU stores different requests.

### Tradeoff point: when prefix sharing pays off

```
As N → ∞:  multiplier → (S + U) / U = 1 + S/U
To get a multiplier M you need  S/U ≥ M − 1
```

### Check

S/U = 2048 / 2048 = 1, so the multiplier can be at most 2. The example got 1.99 (192 vs 97 requests). Sharing is only worth a lot when the shared prefix is long relative to each request's own tokens.

---

## 4. Prefill and decode roofline

### Formula

**FLOPs**

```
Linear, per token:            2 × N_active             (1 MAC = 2 FLOP per parameter)
Attention core, decode:       4 × L × ctx × h × hd     per new token
Attention core, prefill:      4 × L × s² × h × hd × 0.5   total for s tokens (causal)
```

Linear FLOPs do not depend on context: each token multiplies its own vector by the weights. Attention core (QKᵀ and PV) has no parameters and grows with context. `h` is the number of **query** heads; GQA does not reduce attention FLOPs.

Where the attention formula comes from (one layer, one head, prefill):

```
S = Q @ Kᵀ   [s, hd] × [hd, s] → [s, s]     2 × s² × hd
O = P @ V    [s, s] × [s, hd] → [s, hd]     2 × s² × hd
total 4 × s² × hd; × h heads × L layers; × 0.5 because causal uses the lower triangle
```

**Bottleneck and time**

```
Arithmetic intensity  I = FLOPs / bytes_read
Ridge point           R = peak_FLOPS / HBM_BW         H100: BF16 ≈ 295, FP8 ≈ 590 FLOP/B
I < R → memory-bound;  I > R → compute-bound

t_mem     = bytes_read / (HBM_BW × MBU)
t_compute = FLOPs / (peak_FLOPS × MFU)
t ≥ max(t_mem, t_compute)
```

Decode, one step with batch B:

```
bytes_read = weight_bytes + B × ctx × KV_bytes_per_token
FLOPs      = B × (2 × N_active + 4 × L × ctx × h × hd)
TPOT ≈ t_step,  throughput = B / t_step
```

### Example 1: Llama-3.1-8B decode, BF16, one H100

| Case | bytes_read | t_mem | FLOPs | t_compute | t_step | Throughput |
|---|---|---|---|---|---|---|
| B = 1, short ctx | 16.06 GB | **4.8 ms** | 16 GFLOP | 0.016 ms | 4.8 ms | ~208 tok/s |
| B = 64, ctx = 4K | 16.06 + 34.4 = 50.4 GB | **15.0 ms** | 1.17 TFLOP | 1.2 ms | 15.0 ms | ~4.3K tok/s |

```
KV read at B = 64:  64 × 4096 × 131,072 B = 34.4 GB
FLOPs at B = 64:    64 × (2 × 8.03e9 + 4 × 32 × 4096 × 4096) = 64 × 18.2e9 ≈ 1.17e12
```

### Example 2: decode attention intensity

For each cached token, each KV head reads `2 × hd × 2 B` and serves g = h / kv_heads query heads, each doing `4 × hd` FLOPs:

```
I ≈ (g × 4 × hd) / (4 × hd) = g
```

| Attention | g | Intensity |
|---|---|---|
| MHA | 1 | ~1 |
| GQA (Llama-8B) | 4 | ~4 |
| MQA | 32 | ~32 |
| MLA, absorbed (DeepSeek-V3) | 128 heads share one latent | 128 × (2·576 + 2·512) FLOP / 1152 B ≈ **242** |

Decode attention is memory-bound for every layout except absorbed MLA, which is close to the ridge.

### Example 3: MoE decode (DeepSeek-V3)

```
Experts touched per layer:   E_hit = E × (1 − (1 − k/E)^B)
Tokens per expert:           t = B × k / E
Expert intensity (FP8):      I = 2 × t × (d × d_ff) / (d × d_ff × 1 B) = 2t
```

B = 8: E_hit = 256 × (1 − (31/32)⁸) ≈ 57 experts. B = 2048 (DP16 + EP16, 128 per GPU): E_hit ≈ 256, so all experts are read; t = 2048 × 8 / 256 = 64, I = 128 < 590 → memory-bound.

Per-GPU weight read per step:

```
16 experts × 58 layers × 44M × 1 B  = 40.8 GB
shared expert 58 × 44M × 1 B        =  2.6 GB
MLA attention (replicated)          = 11.4 GB
dense layers + embed + LM head      =  3.0 GB
total ≈ 58 GB  →  58 GB / 3.35 TB/s ≈ 17 ms per step
```

### Tradeoff points

```
(a) Linear layers:   T* = R × bytes / 2 ≈ 295 tokens sharing one weight read (BF16 and FP8 alike)
(b) KV vs weights:   (B × ctx)* = weight_bytes / KV_bytes_per_token
(c) MoE experts:     B* = 295 × E / k        (global tokens per step)
```

### Check

**(a)** Decode has T = B = 64 < 295 → memory-bound. The example agrees: t_compute (1.2 ms) is an order of magnitude below t_mem (15.0 ms).

**(b)** For Llama-8B: (B × ctx)* = 16.06e9 / 131,072 ≈ 122K tokens. At B = 64, ctx = 4K, B × ctx = 262K > 122K, so KV should dominate the bytes. The example agrees: 34.4 GB of KV vs 16.06 GB of weights.

**(c)** For DeepSeek-V3: B* = 295 × 256 / 8 ≈ 9.4K tokens per step. With 128 requests per GPU:

| Deployment | Tokens per step | t per expert | ≥ 295? |
|---|---|---|---|
| 8 GPUs | 1024 | 32 | No |
| 16 GPUs | 2048 | 64 | No (matches Example 3) |
| 96 GPUs | 12,288 | 384 | Yes (12,288 > 9.4K) |

This is why large MoE models are served with wide EP: one node cannot gather enough tokens per expert.

---

## 5. Parallelism communication: TP, PP, EP

### Formula

Per-GPU traffic for ring collectives (N GPUs, message M):

| Operation | Traffic per GPU | What it does | Used by |
|---|---|---|---|
| All-Reduce | `2 × (N−1)/N × M` | sum everyone's M; everyone gets the sum | TP (2 per layer) |
| All-Gather | `(N−1)/N × M` | everyone holds 1/N; everyone ends with all of M | TP LM head, CP |
| Reduce-Scatter | `(N−1)/N × M` | sum, then each keeps 1/N | |
| All-to-All | `(N−1)/N × M` | everyone sends different data to everyone | EP dispatch / combine |
| P2P | `M` | one GPU sends to one GPU | PP, PD transfer |

All-Reduce = Reduce-Scatter + All-Gather, hence the 2.

```
time ≈ α + traffic / BW          α = fixed cost per collective (launch, sync, ring steps)
```

| Link | BW per GPU, one direction | α for a small collective |
|---|---|---|
| NVLink (H100, within node) | 450 GB/s | ~10–20 µs for an 8-GPU All-Reduce |
| InfiniBand NDR (across nodes) | 50 GB/s | a few to ~20 µs |

### 5.1 TP

Two All-Reduces per layer (after attention output, after MLP), each with `M = tokens × d × 2 B`.

**Example 1: Llama-8B TP8, prefill 4K**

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

```
M          = 64 × 4096 × 2 B = 512 KiB
traffic    = 2 × 7/8 × 512 KiB ≈ 0.9 MB → 0.9 MB / 450 GB/s ≈ 2 µs
one AR     ≈ α ≈ 15 µs (latency-bound)
per step   = 64 All-Reduces × 15 µs ≈ 1 ms

weights    = 16 GB / 8 / 3.35 TB/s ≈ 0.6 ms per GPU
```

| Setup | TPOT | Throughput (B = 64 per replica) |
|---|---|---|
| 1 GPU | 16 GB / 3.35 TB/s ≈ 4.8 ms | 64 / 4.8 ms ≈ 13 tok/ms |
| TP8 | 0.6 + 1.0 ≈ 1.6 ms | 64 / 1.6 ms ≈ 40 tok/ms |
| DP8 | 4.8 ms | 8 × 64 / 4.8 ms ≈ 107 tok/ms |

TP8 cuts latency ~3× but gives less than half the throughput of DP8.

**Tradeoff points**

```
(a) Small vs large message:  α = traffic / BW
    M* = α × BW / (2 × (N−1)/N)

(b) Does TP lower latency?   t_TP = t_1 / N + t_comm < t_1
    ⇔  t_comm < t_1 × (1 − 1/N)

(c) TP efficiency vs DP:     η = (t_1 / N) / (t_1 / N + t_comm)
    TP throughput = η × DP throughput
```

**Check**

(a) M* = 15 µs × 450 GB/s / 1.75 ≈ 3.9 MB. Decode's 512 KiB < 3.9 MB → latency-bound (the 2 µs bandwidth term is negligible next to α). Prefill's 33.5 MB > 3.9 MB → bandwidth-bound (130 µs ≫ 15 µs).

(b) Decode: t_1 × (1 − 1/8) = 4.8 × 7/8 = 4.2 ms > t_comm = 1 ms → TP8 lowers TPOT: 0.6 + 1.0 = 1.6 ms.

(c) Decode: η = 0.6 / 1.6 = 0.375 → 0.375 × 107 ≈ 40 tok/ms. Prefill: η = 9 / 17.3 = 0.52 → 0.52 × 8 ≈ 4.1× speedup. Both match the examples.

TP stops paying off when t_1 is small (small models), when α or BW get worse (across nodes), or when N is large (savings shrink as 1/N while t_comm does not).

### 5.2 PP

```
P2P message at each stage boundary:  M = tokens × d × 2 B
bubble fraction = (p − 1) / (m + p − 1)      p = stages, m = micro-batches
```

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

**Tradeoff point: micro-batches needed for a target bubble x**

```
(p − 1) / (m + p − 1) ≤ x   ⇔   m ≥ (p − 1)(1 − x) / x
```

**Check:** p = 4, x = 16% → m ≥ 3 × 0.84 / 0.16 ≈ 15.8 → m = 16, the same as Example 1.

### 5.3 EP

Per token per MoE layer, for k routed experts:

```
dispatch (send token to its experts):        k × d × 1 B   (FP8)
combine  (send results back, weighted sum):  k × d × 2 B   (BF16)
DeepSeek-V3: 8 × 7168 + 8 × 14336 = 57,344 + 114,688 ≈ 172 KB per token per layer
```

The shared expert is replicated on every GPU, so it needs no communication.

**Example: 2 nodes × 8 H100, EP16, 128 decode tokens per GPU**

256 routed experts → 16 per GPU, 128 per node. Each GPU runs its own 128 requests (DP attention).

```
Step 1, total per GPU per layer:  128 × 172 KB ≈ 22 MB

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
(a) IB copies per token, n nodes:
    naive  = k × (n − 1) / n
    dedup  = (n − 1) × (1 − (1 − 1/n)^k)
(b) Overlap hides communication iff  t_comm < t_compute
```

**Check**

(a) n = 2, k = 8: naive = 8 × 1/2 = 4 copies; dedup = 1 × (1 − 0.5⁸) ≈ 1 copy. Ratio ≈ 4 → 12.8 ms / 4 ≈ 3.2 ms, as in Step 3.

(b) 3.2 ms < 17 ms → hidden, as in Step 4.

### 5.4 Summary

| Parallelism | Main purpose | Communication | Where |
|---|---|---|---|
| TP | fit the model, lower latency | 2 All-Reduces per layer (frequent) | within a node (NVLink) |
| PP | fit the model, cross slow links | 1 P2P per stage boundary (rare) | across nodes (IB / PCIe) |
| EP | fit many experts, gather tokens per expert | 2 All-to-Alls per MoE layer | within or across nodes (needs DeepEP-style kernels) |
| DP | throughput | none | anywhere |

---

## 6. PD disaggregation: KV transfer

### Formula

```
KV_transfer_bytes = prompt_len × KV_bytes_per_token        (all layers)
t_transfer        = KV_transfer_bytes / BW
BW = 50 GB/s per NIC (IB). Multiple NICs add up only if each GPU sends a different slice.
```

Prefill and decode usually run on different nodes, so the transfer goes over IB. If both sit in one node it can use NVLink (450 GB/s).

### Example: 4K prompt

**Llama-3.1-8B (prefill on one GPU)**

```
KV        = 4096 × 131,072 B ≈ 537 MB
transfer  = 537 MB / 50 GB/s ≈ 10.7 ms
prefill   = 70 TFLOP / (989 × 60%) ≈ 118 ms
share     = 10.7 / 118 ≈ 9%
```

**DeepSeek-V3 (prefill on 16 GPUs)**

```
KV        = 4096 × 70,272 B ≈ 288 MB
transfer  = 288 MB / 50 GB/s ≈ 5.8 ms           (one NIC)
          = 288 MB / 400 GB/s ≈ 0.7 ms          (8 NICs, each sends a different 1/8)
prefill   = 2 × 37e9 × 4096 / (16 × 989 × 50%) ≈ 303 / 7.9 PFLOP/s ≈ 38 ms
share     = 5.8 / 38 ≈ 15%  (one NIC);  0.7 / 38 ≈ 2%  (8 NICs)
```

Under TP8 every GPU holds the same MLA latent, so the 8 GPUs split the sending work (by layer or by token range). They must not each send a full copy.

**Layer-wise transfer**: send layer i's KV as soon as layer i finishes. The NIC sends while the GPU computes the next layer, so only the last layer's transfer is exposed. This is not PP: the same GPUs compute all layers; only the finished KV streams out.

```
time →
GPU compute:  [L0] [L1] [L2] ... [L60]
NIC send:          [L0] [L1] ... [L59] [L60]   ← only this is exposed
```

### Tradeoff point: transfer share of prefill

Both KV size and linear compute grow linearly with prompt length, so s cancels:

```
share ρ = (s × KV_per_token / BW) / (2 × N_active × s / FLOPS_eff)
        = KV_per_token × FLOPS_eff / (2 × N_active × BW)
Layer-wise transfer hides fully iff  ρ < 1   (per-layer ratio = total ratio)
```

(Ignoring attention makes ρ slightly high, so it is a conservative estimate.)

### Check

```
Llama-8B, 1 GPU:     131,072 × 593e12 / (2 × 8.03e9 × 50e9) ≈ 9.7%
DeepSeek, 16 GPUs:   70,272 × 7.9e15 / (2 × 37e9 × 50e9)    ≈ 15%
DeepSeek, 8 NICs:    15% / 8                                 ≈ 1.9%
```

These match the example (9% with attention included, 15%, 2%). Since ρ = 15% < 1, layer-wise transfer hides it: per layer, 288 MB / 61 / 50 GB/s ≈ 94 µs to send vs 38 ms / 61 ≈ 0.62 ms to compute (94 / 620 ≈ 15%), leaving only ~0.1 ms exposed.

ρ is proportional to KV_per_token / N_active: 16.3 B per million params for Llama-8B vs 1.9 for DeepSeek-V3. Small models pay a relatively larger transfer cost.

---

## 7. KV offloading: speed and message count

### Formula

```
Ideal:               t = total_bytes / BW
One message:         t_msg = α + msg_size / BW       α ≈ 5–10 µs per cudaMemcpyAsync over PCIe
Effective bandwidth: BW_eff = msg_size / (α + msg_size / BW)
Total:               t = #messages × α + total_bytes / BW
```

Why messages are small: a paged KV cache is laid out as `[layer][K or V][page][token in page][kv_head][head_dim]`. Only one (layer, K/V, page) block is contiguous, and each contiguous block needs its own copy.

```
#messages = #pages × #layers × (2 if K and V are separate) × (#TP ranks if each copies its own)
msg_size  = page_size × (per-layer, per-token bytes of K or V)
```

### Example 1: Llama-3.1-8B, load an 8K prefix from CPU (PCIe 50 GB/s)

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

```
Recompute:  linear 2 × 8.03e9 × 8192 ≈ 131.6 TFLOP
            attention 4 × 32 × 8192² × 4096 × 0.5 ≈ 17.6 TFLOP
            total 149 TFLOP / (989 × 60%) ≈ 252 ms

Load:       ideal 21.5 ms (12× faster);  Layout 1: 185 ms (1.4×);  NVMe SSD 7 GB/s: 153 ms (1.6×)
```

### Example 3: layer-wise prefetch (8K prefix cached, 512 new suffix tokens)

Load layer i+1 while computing layer i:

```
load per layer     = 1.07 GB / 32 = 33.5 MB → 33.5 MB / 50 GB/s ≈ 0.67 ms
compute per layer  = 2 × 218M × 512 ≈ 0.22 TFLOP → / (989 × 60%) ≈ 0.38 ms
                     (218M = one Llama-8B layer: attention 41.9M + MLP 176.2M)
load > compute     → GPU waits (0.67 − 0.38) × 32 ≈ 9 ms
```

### Tradeoff points

```
(a) Half-bandwidth message size:  M½ = α × BW
    BW_eff / BW = msg_size / (msg_size + M½)

(b) Load beats recompute iff BW_eff > BW*,
    BW* = KV_per_token × FLOPS_eff / FLOP_per_token

(c) Prefetch hides loading iff suffix tokens T ≥ T*,
    T* = (KV_per_layer / BW) × FLOPS_eff / (2 × P_layer)
    exposed time = total_load × (1 − T / T*)       for T < T*
```

### Check

(a) M½ = 5 µs × 50 GB/s = 250 KB.

```
32 KiB:   32,768 / (32,768 + 250,000)   = 11.6% → 5.8 GB/s
512 KiB:  524,288 / (524,288 + 250,000) = 67.7% → 34 GB/s
```

Same as Layouts 1 and 2.

(b) FLOP per token = 149 TFLOP / 8192 ≈ 18.2 GFLOP.

```
BW* = 131,072 × 593e12 / 18.2e9 ≈ 4.3 GB/s
Layout 1:  5.8 / 4.3 ≈ 1.4× faster than recompute
SSD:       7 / 4.3   ≈ 1.6×
Ideal:     50 / 4.3  ≈ 12×
```

Same as Example 2.

(c)

```
T* = 0.67 ms × 593e12 / (2 × 218e6) ≈ 0.67e-3 × 1.36e6 ≈ 910 tokens
T = 512 < 910 → not hidden
exposed = 21.5 ms × (1 − 512 / 910) ≈ 9.4 ms
```

Same as Example 3. A suffix longer than ~900 tokens would hide the load completely.

---

## 8. Weight offloading

Weights live in CPU memory and are copied to the GPU layer by layer every step (FlexGen, DeepSpeed ZeRO-Inference, Accelerate `device_map`). The data still lands in HBM, but the slowest link — PCIe — sets the pace.

### Formula

With layer-wise prefetch (copy layer i+1 while computing layer i):

```
load    = P_layer × bytes / BW_pcie
compute = 2 × T × P_layer / FLOPS               (T = tokens in this step; linear only)
hidden  ⇔  compute ≥ load  ⇔  T ≥ FLOPS × bytes / (2 × BW_pcie)
```

P_layer cancels, so the threshold depends only on hardware and precision. On H100: BF16 989e12 × 2 / (2 × 50e9) ≈ 19.8K tokens; FP8 1979e12 × 1 / 1e11 ≈ 19.8K (twice the FLOPS, half the bytes).

Attention core is left out: it adds compute but no weight bytes, so including it only lowers the threshold.

### Example: Qwen3-32B on one A100 80 GB, offload half the layers

**Step 0: weights and KV**

```
Per layer: attention 5120×8192 + 5120×1024 + 5120×1024 + 8192×5120 ≈ 94.4M
           MLP 3 × 5120 × 25600 ≈ 393.2M
           total ≈ 487.6M
64 layers ≈ 31.2B + embed/LM head 2 × 151,936 × 5120 ≈ 1.56B → 32.8B → BF16 65.5 GB

KV per token = 2 × 64 × 8 × 128 × 2 B = 262,144 B = 256 KiB
KV space     ≈ 80 − 65.5 − 5 ≈ 9.5 GB → 36K tokens → 18 requests at 2K context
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

**Step 3: throughput at 2K context**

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
t_load    = W_offload / BW_pcie                    (fixed per step)
t_compute = 2 × T × N / (FLOPS × MFU)              (grows with T)

T* = FLOPS × MFU × W_offload / (2 × N × BW_pcie)
   = FLOPS × MFU × bytes × f / (2 × BW_pcie)       f = offloaded fraction
   ≈ ridge point × (HBM_BW / PCIe_BW) × f
```

Below T*, PCIe sets the step time and the GPU idles. Above T*, the GPU is compute-bound and offloading costs nothing extra.

Whether you can reach T*:

```
decode:   T = B,  B_max = KV_space / (ctx × KV_per_token)
          → need KV_space ≥ T* × ctx × KV_per_token
prefill:  T = total prompt tokens in the batch; its KV is only T × KV_per_token
```

Decode pays ctx tokens of KV for every token of T; prefill pays one.

### Check

f = 31.2 / 65.5 ≈ 0.48:

```
T* = 312e12 × 0.6 × 2 × 0.48 / (2 × 25e9) ≈ 3.6K tokens per step
```

**Decode, B = 75 < 3.6K → PCIe-bound**

```
t_compute = 2 × 75 × 32.8e9 / (312e12 × 0.6) ≈ 26 ms
t_step    = max(1.25 s, 26 ms) = 1.25 s → 75 / 1.25 s ≈ 60 tok/s
```

Same as the example (58 tok/s; the example also added the HBM reads serially, 1.28 s). Reaching T* would need 3.6K × 2048 × 256 KiB ≈ 1.9 TB of KV space, against 40 GB available.

**Prefill, two 2K prompts, T = 4096 > 3.6K → compute-bound**

```
t_compute = 2 × 4096 × 32.8e9 / (312e12 × 0.6) ≈ 1.43 s > t_load = 1.25 s → load is hidden
KV for the batch = 4096 × 256 KiB ≈ 1 GB, which fits easily
```

So weight offloading barely hurts prefill and makes online decode unusable. To free memory for KV, quantize the weights (INT8 on A100, which has no FP8 tensor cores), quantize the KV cache, add a GPU, or offload KV (§7) instead.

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
