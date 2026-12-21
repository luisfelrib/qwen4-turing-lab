# Phase 2 Verdict: Why We Didn't Build a Custom C/CUDA Engine From Scratch (and When You Should)

Before writing thousands of lines of custom C/CUDA code for Phase 2, we measured the **physical hardware roofline** of our target machine (**GTX 1660 SUPER 6 GB SM 7.5 + Ryzen 5 5600X + 32 GB DDR4 + NVMe**) directly against the real tensor layout of `Qwen4-35B-A3B-UD-IQ4_XS`.

You can reproduce this exact measurement on your own machine with:

```bash
make roofline
```

---

## 1. Exact Model Anatomy (Extracted from the GGUF Shards)

| Component | Exact Shape / Precision | Size | Active per Token |
| :--- | :--- | ---: | ---: |
| **1 MoE Expert (`gate + up + down`)** | `3 × (2048 × 512)` in `IQ4_XS` (`4.25 bpw`) | `1.59 MiB` | — |
| **Active Routed Experts** | `40 layers × top-8` = `320 experts/token` | `16.25 GiB` total | **`510.0 MiB/tok`** |
| **Gated DeltaNet State** | `30 layers × 32 heads × (128 × 128)` FP16 | `30 MiB` (`32 KB/head`) | Fits inside 1 SM's 64 KB SRAM |
| **Engram Table (`per_layer_token_embd`)** | `128 × 160,003,584` in `IQ4_NL` (`72 B/row`) | `10.73 GiB` on NVMe | **`1.15 KB/tok`** (`16 rows`) |

---

## 2. Bare-Metal Roofline Measurements (`engine/poc/roofline_bench.cu`)

Compiled with `nvcc -arch=sm_75 -O3 -Xcompiler "-O3 -march=native -fopenmp"`:

| Hardware Component (per token) | Measured Time | Measured Bandwidth / Notes |
| :--- | ---: | :--- |
| **[1] CPU DDR4 pure read (`510 MiB`, 6 threads)** | **`21.92 ms`** | **`24.4 GB/s`** *(physical RAM ceiling!)* |
| **[2] GPU SM 7.5 `IQ4_XS` GEMV (`320 experts` on GDDR6)** | **`4.73 ms`** | **`113.0 GB/s`** *(4.6× faster than DDR4 even in a v1 kernel)* |
| **[3] GPU SM 7.5 fused Gated DeltaNet (`30 layers`)** | **`0.76 ms`** | `0.03 ms/layer` *(already negligible)* |
| **[4] Real NVMe Engram (`16 random pread()` on 10.73 GiB)** | **`2.71 ms`** | Hideable with async prefetch |
| **[5] 80× PCIe 3.0 GPU↔CPU syncs (`8 KB/layer`)** | **`0.44 ms`** | Negligible |

### Theoretical Ceiling vs. Baseline (`ik_llama.cpp` without MoE cache)
* Adding the fixed costs (`21.92 ms` DDR4 read + `0.76 ms` DeltaNet + `2.71 ms` Engram + `0.44 ms` PCIe + `~1.5 ms` QSA/routers/shared) yields a **0%-cache physical ceiling of `~30.6 ms/tok` (`~32.7 tok/s`)**.
* Our `ik_llama.cpp` baseline (`--n-cpu-moe 40`, no MoE cache) already hit **`31.41 tok/s` (`31.84 ms`)** on short warm runs — **~96% of the DDR4 physical ceiling**!
* **Conclusion #1:** Writing a bare-metal C/CUDA engine from scratch while keeping routed experts on DDR4 **cannot beat `ik_llama.cpp`** — the bottleneck is silicon RAM bandwidth (`24.4 GB/s`), not framework overhead.

---

## 3. The Breakthrough: Dynamic VRAM Expert Caching + PCIe 3.0 Balance

The roofline revealed the **only** physical lever left on a 6 GB GPU: using the **spare 1–2 GB of GDDR6 VRAM (336 GB/s)** as a **dynamic LRU/ClassLRU cache of hot experts** across all 40 layers, instead of statically pinning 4 full layers (`--n-cpu-moe 36`, which only gained `+0.6%`).

It turned out **`ik_llama.cpp` already ships a dynamic VRAM MoE cache** (`--moe-cache-mib`, `--moe-cache-policy classlru`, `--moe-cache-cpu-share`) — disabled by default (`0`).

When we benchmarked it on a **fair warm 512-token generation** (`Qwen4-35B-A3B-UD-IQ4_XS`):

| Configuration (512 tokens, warm) | VRAM Cache Hit-Rate | Prefill | **Decode** | **Speedup** | PCIe 3.0 Uploads |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `nocache` (`--moe-cache-mib 0`) | `0.0%` | `65.97 tok/s` | **`23.24 tok/s`** | baseline | `0 GB` |
| `classlru 2048 MiB`, `cpu-share 0.00` *(naive default)* | `70.48%` | `91.66 tok/s` | `29.15 tok/s` | +25.4% | `82.2 GB` *(chokes PCIe 3.0!)* |
| **`classlru 1536 MiB`, `cpu-share 0.92`** | **`62.30%`** | **`92.50 tok/s`** | **`39.41 tok/s`** | **+69.6%** | `9.9 GB` |
| **`classlru 2048 MiB`, `cpu-share 0.92`** | **`69.02%`** | **`92.17 tok/s`** | **`41.81 tok/s`** | **+79.9%** | `8.9 GB` |

### Why `--moe-cache-cpu-share 0.92` Unlocked +80% Speed
* **The trap:** PCIe 3.0 x16 (~12 GB/s) is **2× slower than DDR4 (24.4 GB/s)**. With `cpu-share 0.0`, every cache miss uploads the expert over PCIe (`82.2 GB` over 512 tokens!), throttling the GPU.
* **The fix:** Setting `--moe-cache-cpu-share 0.92` executes **92% of cache misses directly on DDR4** while using only 8% of misses (`8.9 GB` — **9.2× less PCIe traffic**) to promote hot experts into the **ClassLRU GDDR6 cache**.
* **Result:** **69% of expert calls hit 336 GB/s GDDR6** and decode jumps to **`41.81 tok/s`** — **~72% of the absolute silicon ceiling (`~55–60 tok/s`)**, with zero quality loss, full Jinja/thinking support, Web UI, and TUI.

### Verdict for x86 + NVIDIA Desktops
Writing and maintaining a 15,000-line single-model C/CUDA engine from scratch to chase the remaining `~10–15 tok/s` (mainly hiding `2.7 ms` of NVMe Engram reads and avoiding CUDA Graph disablement during dynamic cache hits) is **not worth the maintenance cost** when tuning `ik_llama.cpp` already delivers **`41.81 tok/s` (+80%)** out of the box.

Instead, `qwen4-turing-lab` now **auto-budgets `--moe-cache-mib` + `classlru` + `cpu-share 0.92`** inside [scripts/run_safe.py](../scripts/run_safe.py) using whatever free VRAM remains after your chosen context window and display headroom!

---

## 4. Important Caveat: When Bare-Metal Custom C *IS* Game-Changing (ARM / Mobile NPUs)

Why did Paolo Rosson's bare-metal C engine on a **Galaxy Z Fold 8 (Qualcomm Hexagon v81 NPU)** achieve a massive breakthrough where we concluded a custom engine isn't worth it on an x86 + NVIDIA PC?

| Dimension | x86 Desktop + NVIDIA GPU (this lab) | Mobile SoC / ARM NPU (Hexagon v81, Apple ANE, etc.) |
| :--- | :--- | :--- |
| **Mature open-source kernels?** | Yes — `ik_llama.cpp` already hits ~96% of DDR4 bandwidth + has CUDA SM 7.5 `dp4a` and ClassLRU VRAM caching. | **No** — `llama.cpp` does not run on Hexagon NPUs (falls back to slower ARM CPU/OpenCL). |
| **Vendor SDK overhead** | CUDA Driver/Runtime overhead is tiny (`< 0.5 ms/tok`). | Generic NPU SDKs (e.g. QNN) add heavy graph/memory overhead and lack custom ops like Gated DeltaNet or direct UFS Engram streaming. |
| **On-chip SRAM fusion** | L2/Shared memory helps (`0.76 ms` DeltaNet), but GDDR6 is already 336 GB/s. | Fusing an entire MoE layer inside **8 MB of on-chip NPU TCM/SRAM** avoids 5×–10× slower LPDDR5X round-trips. |
| **Gap to silicon ceiling** | **Small (~25–30% left)** after `ClassLRU + cpu-share 0.92`. | **Massive (5×–10×)** — custom bare-metal C is the *only* way to reach usable speeds. |

**Bottom line:** Always measure the hardware roofline first. On **mobile NPUs / exotic accelerators**, custom bare-metal engines are transformative; on **consumer x86 + NVIDIA GPUs**, understanding the memory hierarchy (DDR4 vs PCIe vs GDDR6 + NVMe) and configuring dynamic ClassLRU caching captures almost all of the hardware's real speed in minutes.

---

## 5. Ampere SM 8.6 & PCIe 4.0 Addendum (RTX 3060 12 GB on the Same Host)

When we swapped the GTX 1660 SUPER 6 GB (Turing SM 7.5, PCIe 3.0) for an **RTX 3060 12 GB (Ampere SM 8.6, PCIe 4.0 x16, Tensor Cores, 360 GB/s)** in the exact same Ryzen 5 5600X + 32 GB DDR4 + B550M DS3H machine and recompiled `ik_llama.cpp` for `sm_86`, we re-ran `make roofline` and a controlled sweep (`TG=512`, `CTX=32768`, `UD-IQ4_XS`).

### A. Side-by-Side Hardware Roofline (`make roofline`)

| Hardware Component (per token) | GTX 1660 SUPER (SM 7.5, PCIe 3.0) | RTX 3060 12 GB (SM 8.6, PCIe 4.0) | Delta |
| :--- | ---: | ---: | ---: |
| **CPU DDR4 pure read (`510 MiB`, 6 threads)** | `21.92 ms` (`24.4 GB/s`) | `16.41 ms` (`32.6 GB/s`) | Same host RAM |
| **GPU `IQ4_XS` GEMV (`320 experts` on GDDR6)** | `4.73 ms` (`113.0 GB/s`) | **`1.78 ms` (`300.4 GB/s`)** | **2.66× faster** |
| **GPU fused Gated DeltaNet (`30 layers`)** | `0.76 ms` | **`0.51 ms`** (`0.02 ms/layer`) | **1.49× faster** |
| **Real NVMe Engram (`16 preads / 10.73 GiB`)** | `2.71 ms` | **`1.65 ms`** | Warm NVMe |
| **80× PCIe GPU↔CPU syncs (`8 KB/layer`)** | `0.44 ms` | **`0.43 ms`** | Negligible |

### B. ClassLRU-First (`--ncmoe 40`) vs. Static Layer Offload (`--ncmoe 26`)

| Strategy (`32K F16`, `TG=512`, warm) | Prefill | **Decode** | Peak VRAM | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| `nocache` (`--ncmoe 40 --moe-cache-mib 0`) | `134.29 tok/s` | `33.85 tok/s` | `3,765 MiB` | Baseline |
| Static split (`--ncmoe 26`, 14 layers pinned, no LRU) | `132.92 tok/s` | `41.92 tok/s` | `9,568 MiB` | Pins cold experts |
| **`ClassLRU 6912 MiB` (`--ncmoe 40`, `cs=0.92`)** | **`135.28 tok/s`** | **`55.98 tok/s`** | `10,821 MiB` | **+33.5% over static split!** |

Pinning 14 layers statically wastes VRAM on cold experts in layers `0..13` while leaving layers `14..39` completely uncached. Dynamic **ClassLRU across all 40 layers** beats static layer pinning decisively (`55.98` vs `41.92 tok/s`).

### C. Empirical `--moe-cache-cpu-share` Sweep on PCIe 4.0 (`ClassLRU 6912 MiB`, `TG=512`)

| `--moe-cache-cpu-share` | Prefill | **Decode** | Notes |
| :---: | ---: | ---: | :--- |
| `0.00` *(all misses over PCIe 4.0)* | `128.43 tok/s` | `49.99 tok/s` | Still slower than DDR4 (`32.6 GB/s > ~24 GB/s` PCIe 4.0) |
| `0.50` | `126.50 tok/s` | `51.83 tok/s` | — |
| `0.75` *(3-rep avg)* | `134.10 tok/s` | `55.22 tok/s` | Close runner-up (`55.08 / 55.43 / 55.15`) |
| `0.85` | `130.96 tok/s` | `51.81 tok/s` | — |
| **`0.92` *(3-rep avg — winner)*** | **`135.28 tok/s`** | **`55.98 tok/s`** | **3/3 reps beat `0.75` (`56.44 / 55.58 / 55.92`)** |

**Key takeaway:** Even on **PCIe 4.0 x16 (~24 GB/s)**, local dual-channel DDR4 (`32.6 GB/s` measured) remains faster than uploading missed experts over PCIe. Keeping **`cpu-share 0.92`** alongside **ClassLRU-first** is the verified optimum on both PCIe 3.0 and PCIe 4.0 desktops. Meanwhile, Ampere's Tensor Cores pushed real **66,117-token long-context prefill** to **`277 tok/s`** (2.3× faster than Turing) with **8/8 short + 6/6 @ 66.1K quality** and **`11,126 MiB`** peak VRAM (`1.14 GiB` free for desktop display).

### D. Speculative Decoding at 256K (`MTP` & `ngram-mod`) — Honest Verdict

`Qwen4-35B-A3B-UD-IQ4_XS` includes a `566.4 MiB` NextN/MTP head. We tested both `--spec-type mtp:n_max=1,p_min=0.0` and `--spec-type ngram-mod:n_max=4` at `256K Q8_0` (`make quality`, 8/8 prompts):

| Configuration (`256K Q8_0`, RTX 3060 12 GB) | ClassLRU | Prefill | Decode avg | Peak VRAM | Quality |
| :--- | :---: | ---: | ---: | ---: | :---: |
| **Baseline (no spec, default)** | `4480 MiB` | `151.4 tok/s` | **`49.45 tok/s`** | `10,947 MiB` | **8/8** |
| `--spec-type mtp:n_max=1,p_min=0.0` *(82.6% accept)* | `3072 MiB` | `142.9 tok/s` | `50.63 tok/s` *(+2.4%)* | `11,437 MiB` | **8/8** |
| `--spec-type ngram-mod:n_max=4,n_min=2,ngram_size_n=8` | `3584 MiB` | `158.6 tok/s` | `47.89 tok/s` *(-3.2%)* | `10,369 MiB` | **8/8** |

**Verdict:** Even with an impressive **82.6% MTP token acceptance rate**, verifying 2 tokens in parallel on CPU-offloaded MoE reads nearly 2× as many distinct experts from DDR4 and steals `~1.4 GB` of VRAM from ClassLRU (MTP head + MTP KV + recurrent checkpoints) — yielding only **+2.4%** net decode gain while tightening VRAM margin. We keep speculative decoding **OFF by default** and reserve that VRAM for ClassLRU.

---

## 6. Mainline `llama.cpp` vs. `ik_llama.cpp` A/B on Ampere SM 8.6 (Dec 2026)

With mainline `ggml-org/llama.cpp` (`3ea58b1`) merging native ClassLRU (`--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit`), lazy NVMe Engram reading (`--load-mode mmap --lazy-mode on`), and CUDA optimizations for Qwen4's sparse `Q8_0` attention (QSA), we ran a controlled cgroup-protected A/B on the exact same **RTX 3060 12 GB + Ryzen 5 5600X + 32 GB DDR4** host (`UD-IQ4_XS`):

### A. Head-to-Head Engine Comparison (`128K Q8_0`)

| Configuration (`128K Q8_0`, `UD-IQ4_XS`) | Warm `TG=512` | `32K` Prefill | `32K` Filled Decode | LCP Prefix Cache Hit | Peak VRAM |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `ik_llama.cpp` (`6144 MiB`, `cs=0.92`, default `-ub`) | `62.8 tok/s` | `288.3 tok/s` | `51.1 tok/s` | `0` | `11,021 MiB` |
| `llama.cpp` mainline (`5632 MiB`, `cs=0.92`, default `-ub`) | `62.5 tok/s` | `449.6 tok/s` | **`52.7 tok/s`** | **`32,329 / 32,845` (98.4%)** | `10,509 MiB` |
| `llama.cpp` mainline (`--moe-cache-fit`, `-ub 8192`, `cs=0.00`) | `57.9 tok/s` | **`1,572.7 tok/s`** | `44.9 tok/s` | `24,653 / 32,845` | `11,032 MiB` |
| Matched `-ub 2048 -b 2048` (`5120 MiB`, `cs=0.92`) — `ik_llama.cpp` | — | `778.1 tok/s` | `47.3 tok/s` | `0` | `11,502 MiB` |
| **Matched `-ub 2048 -b 2048` (`5120 MiB`, `cs=0.92`) — `llama.cpp` mainline** | — | **`884.1 tok/s`** *(+13.6%)* | **`50.6 tok/s`** *(+7.0%)* | **`30,761 / 32,809` (93.8%)** | **`10,252 MiB`** *(-1.25 GB!)* |

**Why `-ub 2048 -b 2048` + `cs=0.92` is the sweet spot:** large micro-batches amortize CPU-offloaded MoE expert reads from DDR4 across 2,048 tokens at once (delivering **3×+ prefill** vs. default `-ub 512`), while costing only `~0.65 GiB` of compute VRAM (vs. `2.78 GiB` at `-ub 8192`) and preserving `cs=0.92` for fast ClassLRU decode.

### B. Filled-Context Speed Retention & Hallucination Curve (`4K → 197K` in `256K Q8_0`)

Measured live via `make context-curve` ([scripts/coding_eval.py](../scripts/coding_eval.py)) on mainline `llama.cpp` (`-c 262144 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 --moe-cache-mib 3584 --moe-cache-cpu-share 0.92`):

| Filled Context (`target → real`) | Prefill | **Decode (KV Filled)** | Retention vs 4K | Prefix Cache Hit | Executable Code | Recall / Hallucination | Peak VRAM |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **4K** (`4,174 tok`) | `790.6 tok/s` | **`49.0 tok/s`** | `100.0%` | `2,126` | **PASS** | **OK** | `10,802 MiB` |
| **32K** (`32,845 tok`) | `950.7 tok/s` | **`48.9 tok/s`** | `99.9%` | `30,797` | **PASS** | **OK** | `10,802 MiB` |
| **64K** (`65,772 tok`) | `946.6 tok/s` | **`47.9 tok/s`** | `97.8%` | `63,724` | **PASS** | **OK** | `10,802 MiB` |
| **128K** (`131,511 tok`) | `923.4 tok/s` | **`45.8 tok/s`** | `93.5%` | `129,463` | **PASS** | **OK** | `10,830 MiB` |
| **192K** (`197,259 tok`) | **`893.8 tok/s`** | **`43.3 tok/s`** | **`88.4%`** | **`195,211` (99.0%)** | **PASS** | **OK** | `10,830 MiB` |

### C. Execution-Verified Coding Suite (`make quality-code`)

Across 8 adversarial Python engineering tasks graded by isolated hidden unit tests (`python3 -I`, `Thinking=OFF`, 128K `Q8_0`):
- **Score: `7/8` (87.5%)** | **Avg Decode: `59.12 tok/s`** | **Peak VRAM: `10,740 MiB`** (~110s total).
- Passed on first shot: `code-lru-ttl`, `code-security-audit` (SQLi + IDOR + LIKE escape + `hmac.compare_digest`), `code-toposort-cycle`, `code-csv-stream` (RFC-4180 without `csv`), `code-rate-limiter`, `code-json-patch` (atomic RFC 6902 + `~01` + `True != 1`), and `code-log-window`; failed 1 late-fee edge case in `code-reconciler-cents`.

**Architecture Decision:** `scripts/run_safe.py` and `scripts/setup_wizard.py` now automatically select **mainline `llama.cpp` + `-ub 2048 -b 2048`** on **Ampere+ (`SM >= 8.0`)** and macOS Metal, while retaining **`ik_llama.cpp` + SM 7.5 patch + `-ictk q8_0`** on Turing (`SM 7.5`) / 6 GB GPUs (with `--engine` / `ENGINE=` override always available).

---

## 7. Adaptive MTP (`draft-mtp`, `n_max=3`, `p_min=0.65`) on Mainline `llama.cpp` — Re-Evaluated & Unlocked!

In Section 5.D, we rejected MTP on **`ik_llama.cpp`** at `256K` (`p_min=0.0`) because it gained only `+2.4%` (`49.45 → 50.63 tok/s`). After migrating Ampere+ GPUs to **mainline `llama.cpp`** (which saves `~1.25 GB` VRAM, uses native `dev_rows` for Qwen4's built-in `blk.40` NextN head, and verifies small draft batches much faster over ClassLRU), we re-tested **probability-gated Adaptive MTP** (`--spec-type draft-mtp --spec-draft-n-max N --spec-draft-p-min P --spec-draft-type-k q8_0 --spec-draft-type-v q8_0`, inspired by `Strata`'s `--mtp-floor 0.65`) on the same **RTX 3060 12 GB + Ryzen 5 5600X + 32 GB DDR4** host (`128K Q8_0`, `-ub 2048 -b 2048`, `cs=0.92`):

### A. Controlled Sweep (`p_min` & `n_max`, `128K Q8_0`)

| Config (`128K Q8_0`, `cs=0.92`) | Code (Python) | JSON/SQL | Prose | **Avg** | **Delta** | Accept % | Peak VRAM | Free VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_no_mtp` (`5248 MiB` LRU) | `57.83` | `55.88` | `54.45` | `56.05` | — | — | `10,409 MiB` | `1,501 MiB` |
| `mtp_n1_p000` (`4352 MiB` LRU) | `76.01` | `71.92` | **`64.37`** | `70.77` | `+26.3%` | `85.8%` | `10,963 MiB` | `947 MiB` |
| `mtp_n1_p050` (`4352 MiB` LRU) | `74.94` | `72.71` | `62.38` | `70.01` | `+24.9%` | `88.2%` | `10,994 MiB` | `917 MiB` |
| `mtp_n1_p065` (`4352 MiB` LRU) | `72.29` | `71.31` | `58.00` | `67.20` | `+19.9%` | `90.7%` | `10,994 MiB` | `917 MiB` |
| `mtp_n1_p080` (`4352 MiB` LRU) | `69.33` | `70.71` | `58.47` | `66.17` | `+18.1%` | `93.4%` | `10,993 MiB` | `917 MiB` |
| `mtp_n2_p065` (`4352 MiB` LRU) | `70.56` | `76.73` | `57.06` | `68.12` | `+21.5%` | `82.0%` | `11,001 MiB` | `909 MiB` |
| **`mtp_n3_p065`** (`4352 MiB` LRU) | **`75.67`** | **`88.58`** | `58.96` | **`74.40`** | **`+32.7%`** | `82.7%` | `11,007 MiB` | `903 MiB` |

### B. Full Quality, Execution-Verified Coding & 32K Filled-Context Validation (`4096 MiB` LRU → `>= 1.17 GiB` Free VRAM)

| Config (`128K Q8_0`) | Short (`8/8`) | Coding (`coding_eval`) | `4K` Filled (`TG / Code`) | `32K` Filled (`TG / Code`) | `32K` LCP Hit | Peak VRAM (Free) |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: |
| `base_128k` (`5248 MiB`) | `8/8` (`51.1`) | `5/8` (`58.3 tok/s`) | `51.2 / 55.5` PASS | `52.7 / 54.2` PASS | `30,797` | `10,385` (`1,533`) |
| `mtp_n1_p000` (`4096 MiB`) | `8/8` (`62.8`) | **`6/8`** (`76.7 tok/s`, `+31.6%`) | `61.6 / 72.0` PASS | `63.0 / 68.9` PASS | `30,797` | `10,728` (`1,182`) |
| `mtp_n2_p050` (`4096 MiB`) | `8/8` (`65.0`) | `4/8` (`86.2 tok/s`, `+47.9%`) | `65.8 / 84.5` PASS | `70.5 / 80.1` PASS | `30,797` | `10,742` (`1,168`) |
| **`mtp_n3_p065`** (`4096 MiB`) | **`8/8`** (`66.9`, `+30.9%`) | **`5/8`** (**`91.6 tok/s`, `+57.2%`**) | **`67.1 / 92.8`** PASS | **`73.3 / 89.2`** PASS | **`30,797`** | **`10,746` (`1,171`)** |

### C. Additional Compatibility Checks (`4K → 197K` Filled Curve, Vision GPU, `256K`, and Cyber Merged GGUF)

- **Full `4K → 197K` Filled-Context Curve in `256K Q8_0` (`VISION=off`, `--moe-cache-mib 1536`, `mtp_n3_p065` via `run_safe.py`):**

| Filled Context (`target → real`) | Prefill (`Base → MTP`) | Filled Prose (`Base → MTP`) | Filled Code (`MTP`) | Retention (`MTP`) | LCP Hit | Recall | Exec Code | Peak VRAM |
| :--- | :---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **4K** (`4,174 tok`) | `790.6 → 604.0` | `49.0 →` **`57.1`** (`+16.5%`) | **`71.5 tok/s`** | `100.0%` | `2,126` | **OK** | **PASS** | `10,967 MiB` |
| **32K** (`32,845 tok`) | `950.7 → 838.8` | `48.9 →` **`59.5`** (`+21.7%`) | **`72.9 tok/s`** | `104.2%` | `30,797` | **OK** | **PASS** | `10,826 MiB` |
| **64K** (`65,772 tok`) | `946.6 → 840.2` | `47.9 →` **`59.5`** (`+24.2%`) | **`71.5 tok/s`** | `104.3%` | `63,724` | **OK** | **PASS** | `10,830 MiB` |
| **128K** (`131,511 tok`) | `923.4 → 824.9` | `45.8 →` **`55.4`** (`+21.0%`) | **`68.5 tok/s`** | `97.1%` | `129,463` | **OK** | **PASS** | `10,886 MiB` |
| **192K** (`197,259 tok`) | `893.8 → 802.1` | `43.3 →` **`54.7`** (**`+26.3%`**) | **`62.8 tok/s`** | **`95.9%`** | `195,211` (99.0%) | **OK** | FAIL *(import)* | `10,884 MiB` *(1,026 free)* |

- **128K + Vision (`--mmproj` on GPU) + `mtp_n3_p065` (`2944 MiB` LRU):** **`72.10 tok/s`** (`82.4%` accept), **`10,621 MiB`** peak VRAM (**`1,289 MiB` free** — fits cleanly together!).
- **`32K / 64K F16` + `mtp_n3_p065`:** `32K` (`5376 MiB` LRU) **`82.6 tok/s`** code / `61.0` prose (`1,419 MiB` free); `64K` (`4608 MiB` LRU) **`81.2 tok/s`** code / `61.1` prose (`1,311 MiB` free).
- **`256K Q8_0` (`VISION=off`) + `mtp_n3_p065` (`1792 MiB` LRU):** **`70.91 tok/s`** vs `56.78 tok/s` baseline (**`+24.9%`** at 256K!).
- **Cyber Merged GGUF (`Qwen4-35B-A3B-Cyber-IQ4_XS.gguf`):** does **not** include `blk.40` `nextn` tensors (`llama_init_from_model: model doesn't contain MTP layers`).
- **Honest tradeoff:** prefill dips `-8.8%` to `-11.8%` (`1,021 → 932` @ 32K in 128K; `894 → 802` @ 197K in 256K) due to the MTP layer and smaller ClassLRU — an overwhelming win for **+16% to +65% decode speedup** (`91.6 tok/s` avg coding @ 128K, `54.7–62.8 tok/s` @ 197K filled, 100% LCP cache reuse).

**Integration & Sampling Refinement (`probabilistic` + `p_min=0.00`):** Follow-up WebUI testing at `temperature=0.8` (Portuguese conversational chat + Python coding) exposed a real trap in `llama.cpp`'s default `--spec-draft-sampling greedy` + `p_min=0.65`: sample-and-match rejected too many stochastic drafts (`256K` PT chat dipped `52.6 → 47.2 tok/s`). Switching to **`--spec-draft-sampling probabilistic --spec-draft-p-min 0.00`** (exact rejection sampling) won across every workload:
- **128K Q8_0 (`3968 MiB` LRU):** PT chat `t=0.8` **`61.5 tok/s`** (vs `54.5` no-MTP / `55.1` greedy `p=0.65`), Code `t=0.8` **`77.8 tok/s`** (vs `56.2` / `63.0`), Code `t=0.0` **`94.9 tok/s`** (vs `59.6` / `73.7`).
- **256K Q8_0 (`1664 MiB` LRU):** PT chat `t=0.8` **`55.9 tok/s`** (vs `52.6` no-MTP / `47.2` greedy `p=0.65`), Code `t=0.8` **`64.1 tok/s`** (vs `54.1` / `55.8`), Code `t=0.0` **`67.5 tok/s`** (vs `58.4` / `60.1`).

`scripts/run_safe.py` now includes `--mtp auto|on|off` (`MTP=auto|on|off` in `Makefile`), scanning the GGUF header in `< 15 ms` (`detect_gguf_mtp_head`) and auto-enabling `draft-mtp` (`n_max=3, --spec-draft-sampling probabilistic, p_min=0.00, --spec-draft-n-ubatch 32`, Q8_0 draft KV) **only** on mainline `llama.cpp` + CUDA `> 8.5 GB` + Qwen4 GGUFs containing `nextn.eh_proj.weight` + `>= 1.50 GiB` spare VRAM for ClassLRU after display headroom (auto-disabling cleanly on 6 GB Turing, `ik_llama.cpp`, Cyber merged GGUF, and generic GGUFs).

---

## 8. `DFlash2` (`NO-GO`), `--spec-draft-n-ubatch 32` (`GO`), & Sparse KV Offload (`--kv-offload-dir`, `GO`) (Dec 2026)

Inspired by JetBrains' Dec 2026 Strata optimizations (DFlash2 block drafting + host-RAM sparse KV offload) and upstream `ggml-org/llama.cpp` merging **PR `#35371`** (DFlash2 buffer cleanup) and **PR `#34174`** (`--kv-offload-dir` for sparse attention layers), we ran a full cgroup-protected A/B on the same **RTX 3060 12 GB + Ryzen 5 5600X + 32 GB DDR4** host (`llama.cpp 71cc0a4`, `UD-IQ4_XS`):

### A. `--spec-draft-n-ubatch 32` Discovery (`-540 MiB` to `-2.0 GiB` Free VRAM!)

Verbose `sched_reserve` logs revealed that draft contexts (`draft-mtp` and `draft-dflash2`) inherited `-ub 2048` from the main model, wasting massive idle CUDA compute buffers (`627 MiB` on 128K MTP, `1,167 MiB` on 256K MTP, `1,603 MiB` on 384K MTP, `2,028 MiB` on DFlash2). Passing `--spec-draft-n-ubatch 32` collapses draft compute to `31–87 MiB` and hands that VRAM straight to ClassLRU:

- **128K MTP (`3,968 → 4,608 MiB` LRU):** average across 5 workloads jumped **`74.03 → 77.53 tok/s` (`+4.7%` free!)**, hitting `67.7 tok/s` PT chat `t=0.8`, `86.5 tok/s` code `t=0.0`, and `92.8 tok/s` JSON (`1,196 MiB` free VRAM).
- **256K MTP (VRAM KV, `1,664 → 2,688 MiB` LRU):** jumped `62.08 → 66.46 tok/s` (`+7.1%`).

### B. `draft-dflash2` vs. Built-in `draft-mtp` (`128K Q8_0`, all with `u=32`) — **`NO-GO`**

| Config (`128K Q8_0`, `cs=0.92`, `u=32`) | ClassLRU | PT `t=0.8` | Code `t=0.8` | Code `t=0.0` | JSON `t=0.0` | Prose `t=0.0` | **Avg** | Accept | Peak VRAM (Free) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`draft-mtp` `n=3` prob (built-in — winner)** | **`4,608 MiB`** | **`67.66`** | **`78.39`** | **`86.45`** | **`92.76`** | **`62.38`** | **`77.53`** | **`61.3%`** | **`10,715` (`1,196`)** |
| `draft-dflash2` `Q8_0` `n=3` prob (`412 MiB`) | `4,864 MiB` | `55.87` | `66.11` | `72.07` | `79.33` | `55.85` | `65.85` *(-15.1%)* | `39.7%` | `10,939` (`972`) |
| `draft-dflash2` `Q8_0` `n=5` prob / greedy | `4,864 MiB` | `49.29 / 45.55` | `53.58 / 61.14` | `70.88 / 60.07` | `81.75 / 77.25` | `51.48 / 47.60` | `61.39 / 58.32` | `26.2% / 24.8%` | `10,933` (`977`) |
| `draft-dflash2` `Q8_0` `n=7` `p=0.50` prob | `4,864 MiB` | `48.81` | `52.14` | `61.31` | `72.69` | `53.23` | `57.63` | `44.7%` | `10,964` (`946`) |
| `draft-dflash2` `Q4_K_M` `n=7` `p=0.35` (`230 MiB`) | `5,120 MiB` | `47.21` | `48.84` | `57.57` | `74.16` | `46.13` | `54.78` | `27.5%` | `11,038` (`872`) |

**Root cause of `NO-GO` on mainline `llama.cpp`:** (1) `draft-dflash2` triggers `borrow_prepare` warnings (`the MoE cache banks moved in the compute buffer between small ubatches`), thrashing borrowed ClassLRU banks; (2) RadixArk's DFlash2 checkpoint achieves lower acceptance (`39.7%` / `mean len 1.87–2.87`) than Qwen4's native `blk.40` MTP (`61.3%` / `mean len 2.42–3.70`); (3) larger blocks (`n=5/7`) multiply cold-expert misses over `32.6 GB/s` DDR4.

### C. Sparse KV Offload (`--kv-offload-dir`, PR `#34174`) at `256K–500K` — **OVERWHELMING `GO`**

Because 30/40 Qwen4 layers are fixed-state Gated DeltaNet and only 10 are sparse QSA layers, `--kv-offload-dir` maps those 10 K/V buffers into host RAM page-cache (unlinked sparse file) while keeping the QSA indexer and DeltaNet states in VRAM — freeing **`~2.54 GiB` at 256K**:

- **`256K` (`4,864 MiB` LRU):** warm avg jumped **`62.08 → 75.71 tok/s` (`+22.0%`)**, 8-task coding suite hit **`95.67 tok/s`** (peaks **`101.2 tok/s`**, `1,409 MiB` free), and the `4K → 197K` real filled curve beat VRAM-KV at every point (**`70.8 / 64.0 / 62.1 / 56.4 / 56.6 tok/s`** prose, **`62.8 tok/s`** code @ 197K, **5/5 `Code=PASS`**, **5/5 `Recall=OK`**, **99.0% LCP reuse**, `1,265 MiB` free).
- **`256K + Vision GPU + MTP` together (`3,840 MiB` LRU):** **`71.35 tok/s`** warm (`86.1 tok/s` code `t=0.0`), `1,218–1,413 MiB` free VRAM.
- **`500K` (`512,000` ctx, `3,072 MiB` LRU):** **`72.64 tok/s`** warm, and at **`328,716` real filled tokens**: **`593.6 tok/s` prefill**, **`46.7 tok/s` prose / `49.8 tok/s` code**, **`Code=PASS`**, **`Recall=OK`**, **`99.4%` LCP cache reuse (`326,668` tok)**, **`10,661 MiB` VRAM (`1,249 MiB` free)**, **0 swap**.

`scripts/run_safe.py` now enables `--spec-draft-n-ubatch 32` automatically with MTP and `--kv-offload-dir results/.kv_offload` (`--kv-offload auto|on|off`) automatically at `>= 256K` on mainline `llama.cpp` + CUDA hosts with `>= 24 GB` RAM (gracefully falling back with a `make rebuild` hint on older binaries).
