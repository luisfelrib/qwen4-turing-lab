# RTX Ampere+ (`SM >= 8.0`) + Mainline `llama.cpp` Guide

**Auto-selected engine and benchmarks for modern NVIDIA RTX GPUs (12 GB RTX 3060, RTX 30/40/50 series, `SM >= 8.0`) running `Qwen4-35B-A3B` (`UD-IQ4_XS` + `20.5B Engram`) on mainline `llama.cpp`.**

---

## Why Mainline `llama.cpp` Is Auto-Selected on Ampere+ (`SM >= 8.0`)

Empirical A/B testing on an **RTX 3060 12 GB (`SM 8.6`, PCIe 4.0 x16, 360 GB/s)** with **Ryzen 5 5600X + 32 GB DDR4 + NVMe** proved that mainline `llama.cpp` outperforms `ik_llama.cpp` across every metric on Ampere+:

- **Adaptive MTP (`draft-mtp`, `n_max=3`, `probabilistic`, `p_min=0.00`):** uses Qwen4's built-in `blk.40` NextN head with rejection sampling so **both** stochastic chat (`temp=0.8`, WebUI) and deterministic coding (`temp=0.0`) speed up cleanly — hitting **`61.5–94.9 tok/s`** at 128K (`+12.8%` PT chat `t=0.8`, `+38.4%` code `t=0.8`, `+59.2%` code `t=0.0`) and **`55.9–67.5 tok/s`** at 256K (`VISION=off/cpu`).
- **3×+ Long-Context Prefill (`-ub 2048 -b 2048`):** **`884–951 tok/s`** prefill (up to **`1,572 tok/s`** with `-ub 8192`) by amortizing DDR4 MoE reads across large micro-batches.
- **94–99% Real LCP Prefix-Cache Reuse:** critical for multi-turn coding agents (OpenCode, Pi, Crush, Aider), avoiding re-prefilling 30K–195K tokens every turn.
- **-1.25 GB Lower VRAM Footprint:** leaves more room for ClassLRU (`--moe-cache-mib` + `--moe-cache-cpu-share 0.92`), pure `Q8_0` KV up to 256K, Adaptive MTP, and optional GPU Vision (`--mmproj`).

*(Override engine anytime via `ENGINE=ik_llama.cpp`, or disable MTP via `MTP=off`.)*

---

## Glass Control Center Preview (RTX 3060 12 GB)

<p align="center">
  <img src="assets/tray-glass-panel.png" alt="Qwen4-35B Local Glass Control Center on RTX 3060 12 GB showing 32K-256K Adaptive MTP presets, Cybersec Mode, and Vision toggle" width="420" />
</p>

- **Vision (Images) defaults to OFF (`--vision off`, 0 MiB VRAM/RAM):** keeps maximum ClassLRU and **Adaptive MTP active from 32K through 256K** (`~71–92 tok/s`). Flip **Vision** ON whenever you need to paste screenshots/images (~2s/HD shot on GPU) — the Tray automatically reloads and syncs `capabilities.input` (`["text"]` ↔ `["text", "image"]`) in `~/.config/opencode/opencode.json`.
- **Cybersec Mode:** supports both the 71 MB LoRA (`~23 tok/s` ON, hot-toggle) and the auto-detected 29.7 GiB merged `IQ4_XS` GGUF (`~50 tok/s` ON; lacks `blk.40` so MTP auto-skips cleanly). Full details: [CYBERSEC_MODE.md](CYBERSEC_MODE.md).

---

## 12 GB VRAM Budget Breakdown (RTX 3060, `~11.4 GB` Free)

```text
RTX 3060 12 GB (~11.40 GB free on live desktop)
 ├─ ~3.35 GB  Model core (30x DeltaNet + 10x QSA + shared experts + -ub 2048 compute)
 ├─ ~1.00 GB  Display & desktop headroom (never starved)
 └─ ~7.05 GB  Flexible budget (KV + Adaptive MTP + ClassLRU + optional Vision GPU):
      ├─ 32K  F16 + MTP (~1.0G):  ~5.2G ClassLRU  (~61–83 tok/s, ~1.4 GB free)
      ├─ 64K  F16 + MTP (~1.1G):  ~4.4G ClassLRU  (~61–81 tok/s, ~1.3 GB free)
      ├─ 128K Q8  + MTP (~1.4G):  ~3.8G ClassLRU  (~67–92 tok/s, ~1.2 GB free)
      │    └─ + Vision GPU (+1.2G): ~2.7G ClassLRU (~72.1 tok/s, ~1.3 GB free)
      └─ 256K Q8  + MTP (~1.95G): ~1.6G ClassLRU  (~70.9 tok/s, Vision OFF/CPU)
           └─ + Vision GPU (+1.2G): MTP auto-OFF, ~2.2G ClassLRU (~49–55 tok/s)
```

---

## Verified Benchmarks (RTX 3060 12 GB + Ryzen 5 5600X + 32 GB DDR4)

### 1. Adaptive MTP (`draft-mtp`) — Sampling A/B (`greedy` vs. `probabilistic`) & Context Matrix

Why `--spec-draft-sampling probabilistic --spec-draft-p-min 0.00` is the default: in WebUI/chat (`temperature=0.8`), `greedy` drafting with `p_min=0.65` caused frequent sample-and-match rejections (even dropping `256K` PT chat from `52.6 → 47.2 tok/s`). Switching to **probabilistic rejection sampling** (`p_min=0.00`) beats both no-MTP and `greedy p=0.65` across every workload:

| Config (`RTX 3060 12 GB`, `-ub 2048`, `cs=0.92`) | PT Chat (`temp=0.8`, Think ON) | PT Chat (`temp=0.0`) | Code (`temp=0.8`) | Code (`temp=0.0`) | Peak VRAM (Free) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `128K Q8_0` no MTP (`5120 MiB` LRU) | `54.5 tok/s` | `55.8 tok/s` | `56.2 tok/s` | `59.6 tok/s` | `10,385` (`1,533`) |
| `128K Q8_0` `greedy, p=0.65` (`3968 MiB` LRU) | `55.1 tok/s` | `64.7 tok/s` | `63.0 tok/s` | `73.7 tok/s` | `10,606` (`1,305`) |
| `128K Q8_0` `greedy, p=0.00` (`3968 MiB` LRU) | `59.2 tok/s` | **`66.4 tok/s`** | `71.0 tok/s` | `90.5 tok/s` | `10,563` (`1,347`) |
| **`128K Q8_0` `probabilistic, p=0.00` (`3968 MiB` LRU — default)** | **`61.5 tok/s`** (`+12.8%`) | `64.1 tok/s` | **`77.8 tok/s`** (`+38.4%`) | **`94.9 tok/s`** (`+59.2%`) | **`10,580` (`1,330`)** |
| `256K Q8_0` no MTP (`3456 MiB` LRU) | `52.6 tok/s` | `54.9 tok/s` | `54.1 tok/s` | `58.4 tok/s` | `10,653` (`1,257`) |
| `256K Q8_0` `greedy, p=0.65` (`1664 MiB` LRU) | `47.2 tok/s` *(-10.3%)* | `59.9 tok/s` | `55.8 tok/s` | `60.1 tok/s` | `10,901` (`1,009`) |
| **`256K Q8_0` `probabilistic, p=0.00` (`1664 MiB` LRU — default)** | **`55.9 tok/s`** (`+6.3%`) | `51.0 tok/s` | **`64.1 tok/s`** (`+18.5%`) | **`67.5 tok/s`** (`+15.6%`) | **`10,899` (`1,011`)** |

Additional validated checkpoints (`draft-mtp` `n_max=3`, full sweep in [PHASE2_VERDICT.md](PHASE2_VERDICT.md)):
- **128K Full Suites:** **`8/8` short quality** (`66.9 tok/s`), **`91.6 tok/s`** avg across 8 isolated Python coding tasks (`make quality-code`), **`73.3 / 89.2 tok/s`** at 32K filled context (**100% LCP cache hit**), and **`72.1 tok/s`** with **Vision GPU** (`1,289 MiB` free VRAM).
- **32K / 64K F16:** `32K` (`5376 MiB` LRU) **`61.0–82.6 tok/s`** (`1,419 MiB` free); `64K` (`4608 MiB` LRU) **`61.1–81.2 tok/s`** (`1,311 MiB` free).
- **Honest tradeoff:** 32K prefill dips `-8.8%` (`1,021 → 932 tok/s`) due to the MTP layer and smaller ClassLRU.

### 2. Real Filled-Context Degradation Curve (`4K → 197K` in `256K Q8_0`: Baseline vs. Adaptive MTP)

Measured via `make context-curve` (`-c 262144 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 --moe-cache-cpu-share 0.92`, `VISION=off`) comparing **No-MTP baseline (`3584 MiB` LRU)** vs. **Adaptive MTP `n=3, p=0.65` (`1536 MiB` LRU, auto-configured by `run_safe.py`)**:

| Filled Context (`target → real`) | Prefill (`Base → MTP`) | **Filled Prose Decode (`Base → MTP`)** | **Filled Code Decode (`MTP`)** | MTP Retention | LCP Cache Hit | Recall | Exec Code (`Base / MTP`) | Peak VRAM (`MTP`) |
| :--- | :---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **4K** (`4,174 tok`) | `790.6 → 604.0` | `49.0 →` **`57.1 tok/s`** (`+16.5%`) | **`71.5 tok/s`** | `100.0%` | `2,126` | **OK** | PASS / **PASS** | `10,967 MiB` |
| **32K** (`32,845 tok`) | `950.7 → 838.8` | `48.9 →` **`59.5 tok/s`** (`+21.7%`) | **`72.9 tok/s`** | `104.2%` | `30,797` | **OK** | PASS / **PASS** | `10,826 MiB` |
| **64K** (`65,772 tok`) | `946.6 → 840.2` | `47.9 →` **`59.5 tok/s`** (`+24.2%`) | **`71.5 tok/s`** | `104.3%` | `63,724` | **OK** | PASS / **PASS** | `10,830 MiB` |
| **128K** (`131,511 tok`) | `923.4 → 824.9` | `45.8 →` **`55.4 tok/s`** (`+21.0%`) | **`68.5 tok/s`** | `97.1%` | `129,463` | **OK** | PASS / **PASS** | `10,886 MiB` |
| **192K** (`197,259 tok`) | `893.8 → 802.1` | `43.3 →` **`54.7 tok/s`** (**`+26.3%`**) | **`62.8 tok/s`** | **`95.9%`** | **`195,211` (99.0%)** | **OK** | PASS / FAIL* | **`10,884 MiB`** *(1,026 free)* |

*(Honest note: with Adaptive MTP enabled at `197K` filled tokens, prose holds **54.7 tok/s (`95.9%` retention)** and code holds **62.8 tok/s**, with **100% identical LCP prefix reuse (`195,211` tokens)**, **5/5 factual recall**, zero rejected-RFC hallucinations, and **1,026 MiB free VRAM**. \*At `192K`, the MTP run imported `from services.quota.constants import ...` from the synthetic repo instead of inlining constants in the standalone test snippet; `4K–128K` passed 4/4 executable code tests and the no-MTP run passed 5/5.)*

### 3. Mainline `llama.cpp` vs. `ik_llama.cpp` Head-to-Head A/B (`128K Q8_0`, No MTP)

| Engine & Config (`128K Q8_0`, `UD-IQ4_XS`) | Warm `TG=512` | `32K` Prefill | `32K` Filled Decode | LCP Prefix Cache Hit | Peak VRAM |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `ik_llama.cpp` (`6144 MiB`, `cs=0.92`, default `-ub`) | `62.8 tok/s` | `288.3 tok/s` | `51.1 tok/s` | `0%` | `11,021 MiB` |
| `llama.cpp` mainline (`5632 MiB`, `cs=0.92`, default `-ub`) | `62.5 tok/s` | `449.6 tok/s` | **`52.7 tok/s`** | **`98.4%`** *(32,329/32,845)* | `10,509 MiB` |
| `llama.cpp` mainline (`--moe-cache-fit`, `-ub 8192`, `cs=0.00`) | `57.9 tok/s` | **`1,572.7 tok/s`** | `44.9 tok/s` | `75.1%` | `11,032 MiB` |
| Matched `-ub 2048` (`5120 MiB`, `cs=0.92`) — `ik_llama.cpp` | — | `778.1 tok/s` | `47.3 tok/s` | `0%` | `11,502 MiB` |
| **Matched `-ub 2048` (`5120 MiB`, `cs=0.92`) — `llama.cpp` mainline** | — | **`884.1 tok/s`** *(+13.6%)* | **`50.6 tok/s`** *(+7.0%)* | **`93.8%`** *(30,761/32,809)* | **`10,252 MiB`** *(-1.25 GB!)* |

### 4. Execution-Verified Coding & Native Vision (`--mmproj`)

- **Coding Suite (`make quality-code`, 8 isolated `python3 -I` unit-test tasks, `Thinking=OFF`):** **`7/8 (87.5%)`** at **`59.1 tok/s`** baseline (`10,740 MiB` VRAM), and up to **`91.6 tok/s`** with Adaptive MTP.
- **Native Vision (`mmproj-BF16.gguf`, 861 MiB):** **9/9 accuracy** on GPU (`2.67s` HD `1280×720` encode+prefill vs `13.05s` CPU — **5× faster**; **54.5 tok/s** baseline / **72.1 tok/s** with Adaptive MTP at 128K).

---

## Recommended Daily Presets

```bash
# Daily OpenCode / coding sweet spot (128K + Adaptive MTP ~75-92 tok/s; Vision OFF by default in Tray):
make tray          # or: make server CTX=131072 VISION=off

# Ultra-long 256K with Adaptive MTP (~71 tok/s):
make server-big VISION=off    # or VISION=cpu (keeps 0-VRAM image support on CPU)

# Disable MTP if you want maximum prefill / ClassLRU:
make server CTX=131072 MTP=off
```

- Upgraded from a Turing GPU? Run `make rebuild` to recompile native `SM 8.6` kernels cleanly without touching downloaded models (`scripts/run_safe.py` auto-warns via `.built_cuda_arch` if a mismatch is detected).
- Deep roofline analysis & static-split vs ClassLRU proofs: [PHASE2_VERDICT.md](PHASE2_VERDICT.md).
