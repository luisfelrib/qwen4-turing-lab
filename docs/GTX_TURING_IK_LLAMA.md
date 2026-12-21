# GTX / Turing (`SM 7.5`, 6 GB VRAM) + `ik_llama.cpp` Guide

**Auto-selected engine, patches, and benchmarks for 6–8 GB NVIDIA Turing GPUs (GTX 1660 SUPER, GTX 16xx, RTX 20xx, `SM 7.5`) running `Qwen4-35B-A3B` (`UD-IQ4_XS` + `20.5B Engram`) on `ik_llama.cpp`.**

---

## Why `ik_llama.cpp` Is Auto-Selected on Turing (`SM 7.5`) / 6 GB GPUs

On 6 GB Turing GPUs (`SM 7.5`, no Tensor Cores, PCIe 3.0 x16), every megabyte of VRAM matters. `scripts/run_safe.py` automatically selects **`ik_llama.cpp` + [`patches/ik_llama_sm75_bf16.patch`](../patches/ik_llama_sm75_bf16.patch)** because it unlocks four features critical for 6 GB cards:

1. **Turing SM 7.5 build patch (`patches/ik_llama_sm75_bf16.patch`):** guards Ampere-only `__bfloat1622float2` intrinsics in `mm-f8-lt.cuh` and `ggml-cuda.cu` so CUDA 12 builds cleanly on GTX 16xx / RTX 20xx.
2. **QSA Indexer Quantization (`-ictk q8_0`):** shrinks Qwen4's sparse attention indexer cache from F16 to Q8_0 (`-188 MiB` at 128K with 100% recall at 66K tokens).
3. **`IQ4_NL` KV Cache (`-ctk iq4_nl -ctv iq4_nl`):** cuts 128K KV+indexer from `1,827 MiB` down to `997 MiB`, unlocking **`128K + ClassLRU` (~38–39 tok/s)** and **`256K` inside 6 GB VRAM (31.5 tok/s)**!
4. **PCIe 3.0-Aware ClassLRU (`--moe-cache-cpu-share 0.92`):** jumps 32K warm decode by **`+79.9%`** (`23.2 → 41.8 tok/s`) while reducing PCIe 3.0 expert uploads by **9.2×** (`82.2 GB → 8.9 GB`).

*(Override engine anytime via `ENGINE=llama.cpp`.)*

---

## 3-Tier Memory Architecture (How 56B Fits in 6 GB VRAM)

```mermaid
flowchart LR
    subgraph NVMe["NVMe SSD (Cold / Sparse Lookup)"]
        E["20.5B Engram Table<br/>(10.7 GiB IQ4_NL)<br/>~16 rows/token via -dple<br/>0 GiB pinned in RAM"]
    end

    subgraph RAM["System RAM — 32 GB DDR4 (cgroup v2 capped, Swap=0)"]
        M["MoE Routed Experts<br/>(40/40 layers via --n-cpu-moe 40)<br/>~17.9 GiB discardable mmap + ~2.1 GiB anon<br/>Only Top-8 experts active/token (~3B)"]
    end

    subgraph GPU["GTX 1660 SUPER — 6 GB GDDR6 (336 GB/s, SM 7.5)"]
        A["30× Gated DeltaNet (O(1) fixed state)<br/>10× QSA Sparse Attention + Shared Experts<br/>KV Cache (F16 @ 32K or IQ4_NL @ 128K–256K)<br/>~4.6–5.0 GB used | ~1.0–1.4 GB free for Display"]
    end

    E -->|"sparse pread/mmap (~KB/tok)"| A
    M <-->|"Top-8 active experts (AVX2/FMA)"| A
```

```text
GTX 1660 SUPER 6 GB (~5.40 GB free on live desktop)
 ├─ ~2.70 GB  Model core (30x DeltaNet + 10x QSA + shared experts + compute)
 ├─ ~1.00 GB  Display & desktop headroom (never starved)
 └─ ~1.70 GB  Flexible budget (KV + ClassLRU):
      ├─ 32K  F16 + -ictk q8_0:    ~1.5–2.0G ClassLRU (~39.4–41.8 tok/s, 8/8 quality)
      ├─ 128K IQ4_NL + -ictk q8_0: ~1.0–1.3G ClassLRU (~37.9–39.3 tok/s, 6/6 @ 66.1K)
      └─ 256K IQ4_NL + -ictk q8_0: 0G ClassLRU        (~31.55 tok/s, 4.77 GB peak VRAM)
```

---

## Live 6 GB Previews (256K TUI Session & Glass Control Center)

![make big-ctx answering a question at 256K context on a GTX 1660 SUPER](assets/make-chat-256k.gif)

*Real `make big-ctx` session at **256K context** (`iq4_nl` KV + `-ictk q8_0`) on the 6 GB GTX 1660 SUPER (warm page cache; model-load wait trimmed, token streaming is real time).*

<p align="center">
  <img src="assets/tray-glass-256k.png" alt="Qwen4-35B Local Glass Control Center on Ubuntu GNOME running 256K context in 4.68 GB VRAM on GTX 1660 SUPER" width="400" />
</p>

---

## Verified Benchmarks (GTX 1660 SUPER 6 GB + Ryzen 5 5600X + 32 GB DDR4)

### 1. Context & ClassLRU Matrix (`UD-IQ4_XS` + `Engram IQ4_NL`, `cs=0.92`)

| Context & KV (auto) | ClassLRU (`cs=0.92`) | Prefill | **Decode** | Peak VRAM | Free VRAM (Display) | Quality |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **32K** `F16` + `-ictk q8_0` | `1536–2048 MiB` | `92.2 tok/s` | **39.4–41.8 tok/s** | `~4.6–4.9 GB` | `~1.0–1.4 GB` | **8/8 (100%)** |
| **128K** `IQ4_NL` + `-ictk q8_0` | `1024–1280 MiB` | `122.8 tok/s` | **37.9–39.3 tok/s** | `4.75–5.00 GB` | `~0.9–1.1 GB` | **6/6 @ 66.1K** |
| **256K** `IQ4_NL` + `-ictk q8_0` | `0 MiB` | `122.6 tok/s` | **31.55 tok/s** | `4.77 GB` | `~1.1 GB` | — |

### 2. Why `--moe-cache-cpu-share 0.92` Unlocked +79.9% on PCIe 3.0 (`TG=512`, warm)

| Configuration (`32K F16`, warm 512 tokens) | VRAM Hit-Rate | Prefill | **Decode** | Speedup | PCIe 3.0 Uploads |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `nocache` (`--moe-cache-mib 0`) | `0.0%` | `65.97 tok/s` | `23.24 tok/s` | baseline | `0 GB` |
| `classlru 2048 MiB`, `cpu-share 0.00` *(naive default)* | `70.48%` | `91.66 tok/s` | `29.15 tok/s` | `+25.4%` | `82.2 GB` *(chokes PCIe 3.0!)* |
| **`classlru 1536 MiB`, `cpu-share 0.92`** | **`62.30%`** | **`92.50 tok/s`** | **`39.41 tok/s`** | **`+69.6%`** | `9.9 GB` |
| **`classlru 2048 MiB`, `cpu-share 0.92`** | **`69.02%`** | **`92.17 tok/s`** | **`41.81 tok/s`** | **`+79.9%`** | `8.9 GB` |

### 3. Optional Features on 6 GB VRAM

- **Native Vision (`make download-mmproj`):** automatically runs on **CPU (`--no-mmproj-offload`)** on `<= 8.5 GB` GPUs — **0 MiB VRAM cost**, **9/9 accuracy**, preserving ClassLRU and 256K headroom (`~3.7s` at `640×360`, `~13s` at `1280×720`). Toggleable via the **Vision (Images)** switch in the Glass Control Center (defaults to OFF).
- **Cybersec Mode (`make download-cyber-lora`):** 71 MB LoRA hot-toggle (`~34–37 tok/s` OFF → `~18–19.4 tok/s` ON, **8/8** short quality, **3/3 A/B PASS**). Full details: [CYBERSEC_MODE.md](CYBERSEC_MODE.md).
- **Adaptive MTP:** auto-disabled on `<= 8.5 GB` / `ik_llama.cpp` (only gained `+2.4%` on `ik_llama.cpp` and takes ~1.4 GiB VRAM).

---

## Recommended Daily Presets & Deep Dives

```bash
make fast-ctx   # 32K F16 + max ClassLRU (~39-41.8 tok/s)
make cli        # 128K IQ4_NL + -ictk q8_0 + ClassLRU (~38-39 tok/s)
make big-ctx    # 256K IQ4_NL + -ictk q8_0 (~31.5 tok/s in 4.77 GB VRAM)
```

- Full `IQ4_NL` KV + QSA indexer study & 66.1K needle/multi-hop results: [KV_CACHE_EXPLORATION.md](KV_CACHE_EXPLORATION.md).
- SM 7.5 bare-metal CUDA/DDR4/NVMe roofline PoC (`make roofline`): [PHASE2_VERDICT.md](PHASE2_VERDICT.md).
- Upgrading later to an RTX 30/40/50 GPU? Just run `make rebuild` — no model re-download needed!
