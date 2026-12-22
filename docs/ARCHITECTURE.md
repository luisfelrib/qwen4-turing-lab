# Qwen4-35B-A3B Architecture & Memory-Bandwidth Physics

This document explains, in direct engineering terms, **what makes `Qwen4-35B-A3B` architecturally unique**, how `qwen4-turing-lab` routes across hardware tracks, and **where real speed gains come from** on consumer hardware (6–24 GB GPUs + 32 GB DDR4 + NVMe + Apple Silicon).

<p align="center">
  <img src="assets/architecture.svg" alt="qwen4-turing-lab multi-hardware auto engine routing and 3-tier ClassLRU architecture" width="880" />
</p>

---

## 0. System & Repository Architecture (Mermaid)

```mermaid
flowchart TB
    USER["User / Coding Agent<br/>OpenCode v2 · Web UI · chat_tui.py · Tray"] --> LAUNCH["scripts/run_safe.py<br/>VRAM Pre-flight + cgroup v2 (Swap=0) + choom +900"]
    DOCK["local-llm-dock<br/>(Multi-Engine GNOME Tray)"] -.->|"dock-profile.json"| LAUNCH

    LAUNCH -->|"RTX Ampere+ (SM >= 8.0)"| MAIN["mainline llama.cpp<br/>-ub 2048 · MTP u=32 · --kv-offload-dir"]
    LAUNCH -->|"GTX Turing (SM 7.5 · 6 GB)"| IK["ik_llama.cpp + SM75 patch<br/>-dple -dexp · IQ4_NL + -ictk q8_0"]
    LAUNCH -->|"macOS Apple Silicon"| METAL["mainline llama.cpp (Metal)<br/>Unified Working Set + Lazy mmap"]
    LAUNCH -->|"Non-Qwen4 GGUF"| GEN["Auto Generic Mode<br/>Zero Qwen4 Flags · -ngl 99"]

    subgraph TIERS["3-Tier Memory Hierarchy (Qwen4-35B-A3B)"]
        T1["Tier 1 · VRAM (GDDR6 / Metal)<br/>30x DeltaNet + 10x QSA + ClassLRU Hot Experts + Optional Vision/MTP"]
        T2["Tier 2 · Host RAM (DDR4, Swap=0)<br/>256 MoE Experts (--moe-cache-cpu-share 0.92) + Optional Sparse KV"]
        T3["Tier 3 · NVMe SSD (Zero Duplication)<br/>20.5B Engram (10.7 GiB IQ4_NL) via ~/.local/share/llm-models"]
    end

    MAIN --> T1
    IK --> T1
    T1 <-->|"ClassLRU promotions · 92% miss on DDR4"| T2
    T2 <-->|"Sparse ~16 rows/tok (~KB/tok)"| T3
```

---

## 1. Anatomy of `Qwen4-35B-A3B`

The model has ~56–57B total parameters split into three components with radically different memory access patterns:

```text
Input token
   │
   ▼
[1] Engram Table (~20.5B | 10.7–11.5 GiB in IQ4_NL)
    └─ Sparse bigram/trigram lookup (~16 rows per token = a few KB)
    └─ Almost ZERO compute -> ideal for direct NVMe SSD streaming!
   │
   ▼
[2] 40 Decoder Layers (10 blocks × [3× Gated DeltaNet + 1× QSA])
    ├─ Attention / Recurrence:
    │   ├─ Gated DeltaNet (30 layers): fixed-size recurrent state (no KV bloat)
    │   └─ Qwen Sparse Attention (10 layers): sparse top-K look-back
    │
    └─ Mixture-of-Experts FFN (256 routed experts + 1 shared expert)
        └─ Activates only Top-8 experts + shared (~3B active parameters/token)
```

### The Physical Law Governing LLM Decode

During **decode** (token-by-token generation, batch = 1), LLMs are almost never compute-bound (FLOPS) — they are **memory-bandwidth bound (GB/s)**:

```text
Theoretical max tok/s ≈ Memory Bandwidth (GB/s) ÷ Bytes Read per Token (GB)
```

That is why `Qwen4-35B-A3B` flies compared to a dense 35B model:
- **Dense 35B at 4-bit:** must read **~18–20 GB per token**. On DDR4 (~25–40 GB/s), that yields ~2 tok/s.
- **35B-A3B (MoE) at 4-bit:** reads only **~3B active parameters ≈ ~0.51–1.6 GB per token** (`510 MiB` of routed experts in `UD-IQ4_XS`). On DDR4 that jumps to **~23–33 tok/s**, and once hot experts hit GDDR6 (336–360 GB/s) via dynamic **ClassLRU VRAM caching** (+ **Adaptive MTP `u=32`** & **`--kv-offload-dir`** on Ampere+), throughput reaches **41.8 tok/s on 6 GB Turing** and **68–96 tok/s (`95.7 tok/s` 256K coding avg, up to `500K` / `328.7K` real filled) on 12 GB Ampere**!

---

## 2. Where Specialization Helps (and Where Dynamic Caching Wins)

Generic runtimes like `llama.cpp` support hundreds of architectures across dozens of backends (CUDA, Metal, Vulkan, ROCm, SYCL, AVX2, ARM NEON). Specialized tuning targets three levers:

### 1. Kernel Fusion & On-Chip SRAM
- Unfused paths write and re-read intermediate tensors (`RMSNorm → Projection → Gate/Activation → Residual`) in global VRAM.
- Fusing **Gated DeltaNet** recurrent state updates in SM shared memory / registers and doing on-the-fly dequantization (`IQ4` / `Q4` / `INT8 dp4a`) eliminates unnecessary VRAM round-trips.

### 2. Hybrid 3-Tier Memory Hierarchy (VRAM + RAM + NVMe)
Static layer splitting (`--n-cpu-moe N`: "pin layers `0..K` on GPU, rest on CPU") wastes VRAM on cold experts inside pinned layers while leaving upper layers completely uncached. Because MoE routing exhibits strong domain locality (coding, prose, JSON repeatedly activate the same subset of experts):
- **Pinned in VRAM (~2.6–3.4 GB):** 30× Gated DeltaNet + 10× QSA attention, routers, norms, embeddings, and *shared experts* running at full GDDR6 bandwidth (336–360 GB/s).
- **Dynamic ClassLRU Expert Cache in remaining VRAM:** keeps the hottest experts across **all 40 layers** resident in GDDR6; cache misses fall back to CPU/DDR4 (`--moe-cache-cpu-share 0.92`) instead of flooding PCIe.
- **Engram streamed from NVMe (`-dple` / `--load-mode mmap --lazy-mode on`):** reads only ~16 rows (~1–2 KB/token) directly from SSD without pinning 11 GiB of system RAM.

### 3. Hardware-Aware Micro-Architecture Tuning
- **Turing (`SM 7.5`, GTX 1660 SUPER):** lacks Tensor Cores, has `336 GB/s` GDDR6, fast FP16, and `__dp4a` (4× INT8 MAC/cycle). Uses `ik_llama.cpp` + `patches/ik_llama_sm75_bf16.patch` + `-ictk q8_0` + `IQ4_NL` KV cache ([GTX_TURING_IK_LLAMA.md](GTX_TURING_IK_LLAMA.md)).
- **Ampere+ (`SM >= 8.0`, RTX 3060 12 GB+):** has Tensor Cores, `360 GB/s` GDDR6, and PCIe 4.0. Auto-selects mainline `llama.cpp` with `-ub 2048 -b 2048` (3×+ prefill), native ClassLRU, 94–99% LCP prefix-cache reuse, and **Adaptive MTP** ([RTX_AMPERE_MAINLINE.md](RTX_AMPERE_MAINLINE.md)).

---

## 3. Hard Physical Limits (Where Code Cannot Cheat Silicon)

Honest engineering means respecting physical ceilings (measured directly via `make roofline` in [PHASE2_VERDICT.md](PHASE2_VERDICT.md)):

1. **DDR4 bandwidth ceiling:** any routed expert that misses the VRAM cache and runs on CPU can never exceed `Real DDR4 Bandwidth ÷ Active Miss Bytes`.
2. **PCIe bandwidth trap:** PCIe 3.0 x16 (~12 GB/s) — and even PCIe 4.0 x16 (~24 GB/s) — is slower than local dual-channel DDR4 (`24.4–32.6 GB/s` measured). Uploading every missed expert over PCIe (`cpu-share 0.0`) throttles decode; executing 92% of misses on DDR4 (`--moe-cache-cpu-share 0.92`) unlocks massive speedups while promoting only hot experts into GDDR6.
3. **Compute-bound long prefill without Tensor Cores:** on long prompts (`16K–197K` tokens), Ampere+ Tensor Cores (`884–1,572 tok/s`) decisively outpace Turing GTX cards (`92–123 tok/s`).
4. **Quality vs. Quantization:** aggressive 1–2 bit compression boosts `tok/s` at the cost of logic, math, and coding reliability — which is why this lab always pairs throughput with deterministic quality and executable coding benchmarks (`make quality`, `make quality-long`, `make quality-code`).
