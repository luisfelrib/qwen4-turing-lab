# RTX Ampere+ (`SM >= 8.0`) + Mainline `llama.cpp` Guide

**Auto-selected engine and benchmarks for modern NVIDIA RTX GPUs (12 GB RTX 3060, RTX 30/40/50 series, `SM >= 8.0`) running `Qwen4-35B-A3B` (`UD-IQ4_XS` + `20.5B Engram`) on mainline `llama.cpp`.**

---

## Why Mainline `llama.cpp` Is Auto-Selected on Ampere+ (`SM >= 8.0`)

Empirical A/B testing on an **RTX 3060 12 GB (`SM 8.6`, PCIe 4.0 x16, 360 GB/s)** with **Ryzen 5 5600X + 32 GB DDR4 + NVMe** proved that mainline `llama.cpp` outperforms `ik_llama.cpp` across every metric on Ampere+:

- **Adaptive MTP (`draft-mtp`, `n_max=3`, `probabilistic`, `p_min=0.00`, `--spec-draft-n-ubatch 32`):** uses Qwen4's built-in `blk.40` NextN head with exact rejection sampling and a compact `32`-token draft compute buffer (freeing **`540 MiB` at 128K** and **`1.0–1.65 GiB` at 256K–500K**!) so both WebUI chat (`temp=0.8`) and deterministic coding (`temp=0.0`) hit **`67.7–92.8 tok/s`** at 128K, **`68.7–95.7 tok/s`** at 256K (coding peaks **`101.2 tok/s`**), and **`61.7–84.2 tok/s`** at **500K**.
- **Sparse KV Offload (`--kv-offload-dir`, PR `#34174`, auto at `>= 256K` on `>= 24 GB` RAM):** maps the 10 QSA sparse-attention K/V layers to host RAM page-cache while keeping the QSA indexer and 30 Gated DeltaNet states on GPU — freeing **`~2.54 GiB` of VRAM at 256K** (`1,664 → 4,864 MiB` ClassLRU, **`+22.0%` warm / `+24.0%` @ 4K filled**), unlocking **`256K + Vision GPU + MTP` together** (`71.4 tok/s` avg, `1.2–1.4 GiB` free), and scaling cleanly to **`384K–500K`** (**`328,716` real filled tokens**, **99.4% LCP reuse**, **`Code=PASS`**, **`Recall=OK`**, **0 swap**!).
- **3×+ Long-Context Prefill (`-ub 2048 -b 2048`):** **`875–951 tok/s`** prefill (up to **`1,572 tok/s`** with `-ub 8192`) by amortizing DDR4 MoE reads across large micro-batches.
- **94–99.4% Real LCP Prefix-Cache Reuse:** critical for multi-turn coding agents (OpenCode, Pi, Crush, Aider), avoiding re-prefilling 30K–328K tokens every turn.

*(Override engine anytime via `ENGINE=ik_llama.cpp`, disable MTP via `MTP=off`, or force pure-VRAM KV via `KV_OFFLOAD=off`.)*

---

## Glass Control Center Preview (RTX 3060 12 GB)

<p align="center">
  <img src="assets/tray-glass-panel.png" alt="Qwen4-35B Local Glass Control Center on RTX 3060 12 GB showing 32K, 128K, 256K, and 500K Adaptive MTP presets, Cybersec Mode, and Vision toggle" width="420" />
</p>

- **Ampere+ 2×2 Context Grid (`32K / 128K / 256K / 500K` on `>= 24 GB` RAM):** `32K` (lossless `F16` KV + max `~5.8G` ClassLRU), `128K` (pure-VRAM `Q8` KV + max prefill, `~4.4G` ClassLRU), `256K` (`Q8 RAM` sparse KV offload + `~4.9G` ClassLRU, **`~69–96 tok/s`**), and `500K` (`512,000` ctx, `Q8 RAM` + `~2.9G` ClassLRU, **`~62–84 tok/s`**). Hosts with `< 24 GB` RAM stay on `32K / 64K / 128K / 256K` pure-VRAM presets automatically.
- **Vision (Images) defaults to OFF (`--vision off`, 0 MiB VRAM/RAM):** keeps maximum ClassLRU + Adaptive MTP. With `--kv-offload-dir` + `--spec-draft-n-ubatch 32`, flipping **Vision** ON now keeps **GPU Vision + Adaptive MTP active together through 256K (`~64–86 tok/s`, `1.4 GiB` free) and even 500K (`~69 tok/s`, `1.4 GiB` free)** while auto-syncing `capabilities.input` (`["text"]` ↔ `["text", "image"]`) in `~/.config/opencode/opencode.json`.
- **Cybersec Mode:** supports both the 71 MB LoRA (`~23 tok/s` ON, hot-toggle) and the auto-detected 29.7 GiB merged `IQ4_XS` GGUF (`~50 tok/s` ON; lacks `blk.40` so MTP auto-skips cleanly). Full details: [CYBERSEC_MODE.md](CYBERSEC_MODE.md).

---

## 12 GB VRAM Budget Breakdown (RTX 3060, `~11.4 GB` Free)

```text
RTX 3060 12 GB (~11.40 GB free on live desktop; --spec-draft-n-ubatch 32 active)
 ├─ ~3.35 GB  Model core (30x DeltaNet + 10x QSA + shared experts + -ub 2048 compute)
 ├─ ~1.00 GB  Display & desktop headroom (never starved)
 └─ ~7.05 GB  Flexible budget (KV/Indexer + Adaptive MTP u=32 + ClassLRU + optional Vision GPU):
      ├─  32K  F16 VRAM + MTP (~0.8G):      ~5.8G ClassLRU  (~62–85 tok/s, ~1.3 GB free)
      ├─ 128K  Q8  VRAM + MTP (~1.0G):      ~4.4G ClassLRU  (~68–93 tok/s, ~1.2 GB free)
      │    └─ + Vision GPU (+1.2G):         ~3.2G ClassLRU  (~72+ tok/s,   ~1.3 GB free)
      ├─ 256K  Q8  RAM  + MTP (~1.0G):      ~4.9G ClassLRU  (~69–96 tok/s, ~1.3 GB free)
      │    └─ + Vision GPU (+1.2G):         ~3.7G ClassLRU  (~64–86 tok/s, ~1.4 GB free — MTP stays ON!)
      ├─ 384K  Q8  RAM  + MTP (~1.1G):      ~4.0G ClassLRU  (~68–89 tok/s, ~1.2 GB free)
      └─ 500K  Q8  RAM  + MTP (~1.2G):      ~2.9G ClassLRU  (~62–84 tok/s, ~1.3 GB free)
           └─ + Vision GPU (+1.2G):         ~1.8G ClassLRU  (~57–69 tok/s, ~1.4 GB free — MTP stays ON!)
```

---

## Verified Benchmarks (RTX 3060 12 GB + Ryzen 5 5600X + 32 GB DDR4)

### 1. `--spec-draft-n-ubatch 32` + Sparse KV Offload (`--kv-offload-dir`) — `128K → 500K` Matrix

Without `--spec-draft-n-ubatch 32`, the draft context inherited `-ub 2048` from the main model, wasting `627 MiB` (128K MTP) to `1,603 MiB` (384K MTP) in idle draft compute buffers. Combining **`--spec-draft-n-ubatch 32`** with mainline `llama.cpp`'s **`--kv-offload-dir`** (PR `#34174`, mapping the 10 QSA K/V layers to RAM page-cache) delivers a massive jump across `128K–500K` (mainline `llama.cpp 71cc0a4`, `UD-IQ4_XS`, `-ub 2048 -b 2048`, `cs=0.92`, `MTP n=3 probabilistic p=0.00`):

| Config (`RTX 3060 12 GB`) | ClassLRU | PT Chat (`t=0.8`, Think ON) | Code (`t=0.8`) | Code (`t=0.0`) | Prose (`t=0.0`) | **Avg** | Peak VRAM (Free) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `128K Q8` VRAM (old, no `u=32`) | `3,968 MiB` | `64.14` | `74.95` | `83.05` | `59.43` | `74.03`* | `10,613` (`1,298`) |
| **`128K Q8` VRAM + `u=32` (default)** | **`4,608 MiB`** | **`67.66`** (`+5.5%`) | **`78.39`** | **`86.45`** | **`62.38`** | **`77.53`* (`+4.7%`)** | **`10,715` (`1,196`)** |
| `256K Q8` VRAM (old, no `u=32`) | `1,664 MiB` | `50.81` | `67.32` | `73.63` | `56.56` | `62.08` | `10,960` (`950`) |
| `256K Q8` VRAM + `u=32` (`KV_OFFLOAD=off`) | `2,688 MiB` | `64.11` | `68.94` | `74.02` | `58.76` | `66.46` (`+7.1%`) | `11,104` (`806`) |
| **`256K Q8` `--kv-offload-dir` + `u=32` (default)** | **`4,864 MiB`** | **`68.72`** (`+35.2%`) | **`81.66`** | **`85.09`** | **`67.38`** | **`75.71` (`+22.0%`)** | **`10,564` (`1,346`)** |
| **`256K` `--kv-offload-dir` + Vision GPU + MTP** | **`3,840 MiB`** | **`63.51`** | **`74.54`** | **`86.09`** | **`61.26`** | **`71.35`** | **`10,692` (`1,218`)** |
| **`384K Q8` `--kv-offload-dir` + `u=32`** | **`4,096 MiB`** | **`68.02`** | **`80.55`** | **`89.22`** | **`72.11`** | **`77.48`** | **`10,774` (`1,136`)** |
| **`500K Q8` `--kv-offload-dir` + `u=32`** | **`3,072 MiB`** | **`61.70`** | **`80.45`** | **`84.19`** | **`64.23`** | **`72.64`** | **`10,656` (`1,254`)** |

*\*128K Avg includes JSON/SQL `t=0.0` (`88.58 → 92.76 tok/s`). Built-in `draft-mtp` also decisively beat external `draft-dflash2` (`65.85 tok/s` best) in controlled A/B — see [PHASE2_VERDICT.md](PHASE2_VERDICT.md#8-dflash2-no-go-draft-ubatch-32--sparse-kv-offload-256k500k-dec-2026).*

### 2. Real Filled-Context Curve (`4K → 197K` in `256K` + `328.7K` Real Filled in `500K`)

Measured via `make context-curve` (`-ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 --moe-cache-cpu-share 0.92 --kv-offload-dir`, Adaptive MTP `n=3, probabilistic, p=0.00, u=32`) comparing **Old `256K` VRAM-KV (`1536 MiB` LRU)** vs. **New `256K / 500K` `--kv-offload-dir` (`4864 / 3072 MiB` LRU)**:

| Filled Context (`target → real`) | Prefill (`VRAM → Offload`) | **Filled Prose Decode (`VRAM → Offload`)** | **Filled Code Decode** | LCP Cache Hit | Recall | Exec Code | Peak VRAM (Free) |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: |
| **4K** (`4,174 tok`, `256K`) | `604 →` **`689.4`** | `57.1 →` **`70.8 tok/s`** (`+24.0%`) | **`72.8 tok/s`** | `2,126` | **OK** | **PASS** | `10,527` (`1,383`) |
| **32K** (`32,845 tok`, `256K`) | `839 →` **`875.0`** | `59.5 →` **`64.0 tok/s`** (`+7.6%`) | **`72.1 tok/s`** | `30,797` | **OK** | **PASS** | `10,529` (`1,381`) |
| **64K** (`65,772 tok`, `256K`) | `840 → 820.4` | `59.5 →` **`62.1 tok/s`** (`+4.4%`) | **`69.7 tok/s`** | `63,724` | **OK** | **PASS** | `10,565` (`1,345`) |
| **128K** (`131,511 tok`, `256K`) | `825 → 724.8` | `55.4 →` **`56.4 tok/s`** (`+1.8%`) | **`58.7 tok/s`** | `129,463` | **OK** | **PASS** | `10,645` (`1,265`) |
| **192K** (`197,259 tok`, `256K`) | `802 → 667.6` | `54.7 →` **`56.6 tok/s`** (`+3.5%`) | **`62.8 tok/s`** | `195,211` (**99.0%**) | **OK** | **PASS** | `10,645` (`1,265`) |
| **320K** (`328,716 tok`, **`500K`**) | **`593.6 tok/s`** | **`46.7 tok/s`** | **`49.8 tok/s`** | **`326,668` (99.4%)** | **OK** | **PASS** | **`10,661` (`1,249`)** |

*(Honest tradeoff: cold prefill above `128K` dips `~12–17%` vs VRAM-KV because QSA writes/gathers offloaded KV from RAM page-cache, while filled decode beats VRAM-KV at every single point `4K → 197K`, passes **5/5 executable code** + **5/5 factual recall**, preserves **99.0–99.4% LCP cache reuse**, keeps **1.25 GiB free VRAM** with **0 swap** on 32 GB RAM, and scales cleanly to **`328,716` real filled tokens inside `500K`**.)*

### 3. Mainline `llama.cpp` vs. `ik_llama.cpp` Head-to-Head A/B (`128K Q8_0`, No MTP)

| Engine & Config (`128K Q8_0`, `UD-IQ4_XS`) | Warm `TG=512` | `32K` Prefill | `32K` Filled Decode | LCP Prefix Cache Hit | Peak VRAM |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `ik_llama.cpp` (`6144 MiB`, `cs=0.92`, default `-ub`) | `62.8 tok/s` | `288.3 tok/s` | `51.1 tok/s` | `0%` | `11,021 MiB` |
| `llama.cpp` mainline (`5632 MiB`, `cs=0.92`, default `-ub`) | `62.5 tok/s` | `449.6 tok/s` | **`52.7 tok/s`** | **`98.4%`** *(32,329/32,845)* | `10,509 MiB` |
| `llama.cpp` mainline (`--moe-cache-fit`, `-ub 8192`, `cs=0.00`) | `57.9 tok/s` | **`1,572.7 tok/s`** | `44.9 tok/s` | `75.1%` | `11,032 MiB` |
| Matched `-ub 2048` (`5120 MiB`, `cs=0.92`) — `ik_llama.cpp` | — | `778.1 tok/s` | `47.3 tok/s` | `0%` | `11,502 MiB` |
| **Matched `-ub 2048` (`5120 MiB`, `cs=0.92`) — `llama.cpp` mainline** | — | **`884.1 tok/s`** *(+13.6%)* | **`50.6 tok/s`** *(+7.0%)* | **`93.8%`** *(30,761/32,809)* | **`10,252 MiB`** *(-1.25 GB!)* |

### 4. Execution-Verified Coding, Native Vision (`--mmproj`) & Concurrent WebUI Validation

- **Coding Suite (`make quality-code`, 8 isolated `python3 -I` unit-test tasks, `Thinking=OFF`):** **`95.67 tok/s`** average (peaks **`101.2 tok/s`**) at **`256K` (`--kv-offload-dir` + MTP `u=32`, `10,501 MiB` VRAM, `1,409 MiB` free)** — faster at 256K than our prior 128K record (`91.6 tok/s`).
- **Native Vision (`mmproj-BF16.gguf`, 861 MiB):** **9/9 accuracy** on GPU (`2.67s` HD `1280×720` encode+prefill vs `13.05s` CPU — **5× faster**), now running alongside Adaptive MTP through **256K (`63.5–86.1 tok/s`, `1.2–1.4 GiB` free)** and **500K (`57.1–69.4 tok/s`, `1.47 GiB` free)**.
- **Live WebUI Stress Validation (`stream=True`, `temp=0.8`, `top_p=0.95`, `thinking=ON`, multi-turn + concurrent title generation):** verified clean via `scripts/run_safe.py` across `256K` (`62.3 / 88.2 tok/s`, `1,279 MiB` free), `256K + Vision GPU` (`56.7 / 73.3 tok/s`, `1,413 MiB` free), `500K` (`56.8 / 76.7 tok/s`, `1,465 MiB` free), and `500K + Vision GPU` (`57.1 / 69.4 tok/s`, `1,471 MiB` free).

---

## Recommended Daily Presets

```bash
# Daily OpenCode / WebUI sweet spot (128K VRAM KV + MTP u=32 ~68-93 tok/s; Vision OFF by default in Tray):
make tray          # or: make server CTX=131072 VISION=off

# Ultra-long 256K with --kv-offload-dir + MTP u=32 (~69-96 tok/s; Vision GPU + MTP both fit!):
make server-big VISION=off    # or VISION=auto (keeps GPU Vision + MTP ON together!)

# Half-million context (500K / 512,000 tokens) with --kv-offload-dir + MTP u=32 (~62-84 tok/s):
make server-500k VISION=off

# Force pure-VRAM KV at 256K (maximum cold prefill) or disable MTP:
make server-big KV_OFFLOAD=off
make server CTX=131072 MTP=off
```

- Upgraded from a Turing GPU or older `llama.cpp` build? Run `make rebuild` to compile native `SM 8.6` kernels with PR `#34174` (`--kv-offload-dir`) cleanly without touching downloaded models (`scripts/run_safe.py` auto-warns on arch mismatch or missing `--kv-offload-dir`).
- Deep roofline analysis, DFlash2 `NO-GO`, and static-split vs ClassLRU proofs: [PHASE2_VERDICT.md](PHASE2_VERDICT.md).
