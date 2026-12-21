# KV Cache, QSA Indexer & 256K Context Exploration (6 GB & 12 GB VRAM)

Empirical summary of our experiments on **GTX 1660 SUPER 6 GB (`SM 7.5`, `ik_llama.cpp`)** and **RTX 3060 12 GB (`SM 8.6`, `ik_llama.cpp` & mainline `llama.cpp`)** with `Qwen4-35B-A3B-UD-IQ4_XS` to solve the tradeoff between **long context (`128K–256K`)** and **decode speed via ClassLRU** without adding VRAM or maintaining custom C++ patches.

---

## 1. The Original 6 GB Bottleneck

At `128K` with the initial setup (`-ctk q8_0 -ctv q8_0`, default `f16` indexer):
- KV + indexer consumed **1,826.5 MiB** (total peak **4,694 MiB**).
- No safe VRAM remained for **ClassLRU** → decode dropped to **31.5 tok/s** (vs ~41 tok/s at 32K) and **256K** did not fit in 6 GB VRAM.

---

## 2. What We Tested

### What Did NOT Work
- **Offloading KV cache to system RAM (`-nkvo`):** dropped `128K` decode from **31.27 → 19.61 tok/s**; even after re-enabling ClassLRU in the freed VRAM, decode remained **21.43 tok/s**. Keeping KV on GDDR6 is mandatory.

### Two Pure-Flag Levers That Worked (Zero C++ Patches)
1. **`-ictk q8_0` (Qwen4 QSA indexer quantization in `ik_llama.cpp`):** Qwen4's sparse attention indexer (`cache_kr` + `cache_kp`) defaulted to **`f16` (400.8 MiB at 128K)**. Setting `-ictk q8_0` cuts it to **212.9 MiB (-188 MiB)** while preserving sparse top-K selection accuracy (`top_k = 2048`).
2. **`-ctk iq4_nl -ctv iq4_nl` (non-linear 4-bit KV on the 10 QSA layers):** cuts K+V from **1,362.7 → 721.4 MiB** at 128K. Because **30 of 40 layers are Gated DeltaNet** (untouched fixed recurrent state) and the indexer stays in 8-bit, long-context recall remained **100%**.

**Total 128K savings:** KV + indexer dropped from **1,826.5 → 997.4 MiB (-829 MiB freed in VRAM)**.

---

## 3. Measured 6 GB Results (GTX 1660 SUPER, `ik_llama.cpp`)

### Throughput & VRAM (Warm 512-Token Decode)

| Configuration | CTX | KV + Indexer | Peak VRAM | Decode | Gain vs Old 128K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Previous (`q8_0/q8_0`, `f16` indexer) | 128K | 1,826.5 MiB | 4,694 MiB | **31.54 tok/s** | baseline |
| `q6_0/q4_0 + -ictk q8_0` + ClassLRU 768 MiB | 128K | 1,157.7 MiB | 4,783 MiB | **36.88 tok/s** | **+16.9%** |
| `q4_0/q4_0 + -ictk q8_0` + ClassLRU 1024 MiB | 128K | 997.4 MiB | 4,870 MiB | **37.88 tok/s** | **+20.1%** |
| **`iq4_nl/iq4_nl + -ictk q8_0` + ClassLRU 1024 MiB** | **128K** | **997.4 MiB** | **4,868 MiB** | **37.92 tok/s** | **+20.2%** |
| **`iq4_nl/iq4_nl + -ictk q8_0` + ClassLRU 1280 MiB** | **128K** | **997.4 MiB** | **5,124 MiB** | **39.28 tok/s** | **+24.5%** |
| **`iq4_nl/iq4_nl + -ictk q8_0` (no ClassLRU)** | **256K** | **~1,932 MiB** | **4,883 MiB** | **31.55 tok/s** | **2× context on same GPU** |

### Long-Context Degradation Validation (`make quality-long`)

To avoid false positives from short prompts, [scripts/long_context_suite.py](../scripts/long_context_suite.py) builds a non-repetitive technical dossier (well beyond QSA's `top_k = 2048` window) with 6 probes: early needle recall (4% and 8%), 4 near-identical distractor keys (K precision), temporal RFC rejection, 3-hop numeric sum (V fidelity), and cross-file debugging.

| Configuration | Short (8) + 16.6K (6) | 66.1K Stress Test (6 probes) |
| :--- | :---: | :---: |
| Baseline `q8_0/q8_0` (`f16` indexer) | **14/14 (100%)** | — |
| `q6_0/q4_0 + -ictk q8_0` + LRU 768 | **14/14 (100%)** | — |
| `q4_0/q4_0 + -ictk q8_0` + LRU 1024 | **14/14 (100%)** | — |
| **`iq4_nl/iq4_nl + -ictk q8_0` + LRU 1024** | **14/14 (100%)** | **6/6 (100%)** *(151 tok/s prefill, 27.8 tok/s decode, 5,021 MiB peak)* |

---

## 4. Auto-Integrated Presets (One Choice → Validated Combo)

Instead of exposing fragile KV micro-toggles, [scripts/run_safe.py](../scripts/run_safe.py) automatically maps your chosen context window (`make config` / `/config` / Glass Panel) to the validated KV + indexer + ClassLRU recipe:

| Context | Auto KV + Indexer (`<= 8.5 GB` GPU) | Auto ClassLRU (1660S) | Auto KV (`> 8.5 GB` GPU, RTX 3060+) |
| :---: | :--- | :---: | :--- |
| **32K** | `f16` + `-ictk q8_0` | **1024+ MiB** | Pure **`f16`** + ClassLRU + Adaptive MTP |
| **64K** | `q8_0/q8_0` + `-ictk q8_0` | **1024 MiB** | Pure **`f16`** + ClassLRU + Adaptive MTP |
| **128K** | `iq4_nl/iq4_nl` + `-ictk q8_0` | **768–1024 MiB** | Pure **`q8_0`** + ClassLRU + Adaptive MTP |
| **256K** | `iq4_nl/iq4_nl` + `-ictk q8_0` | `0 MiB` | Pure **`q8_0`** + ClassLRU (+ Adaptive MTP when `VISION=off/cpu`) |

---

## 5. Scaling to 12 GB VRAM (RTX 3060, `SM 8.6`, PCIe 4.0)

With **12 GB VRAM** (`> 8.5 GB`), [scripts/run_safe.py](../scripts/run_safe.py) drops 4-bit KV compression: **`32K` and `64K` run pure `F16`** and **`128K` and `256K` run pure `Q8_0`**, leaving generous VRAM for ClassLRU (`--n-cpu-moe 40`, `cs=0.92`) and **Adaptive MTP** on mainline `llama.cpp`.

On RTX 3060 at 256K, switching `Q8_0` → `IQ4_NL` gained only `+4.1%` (`52.04 → 54.19 tok/s` on `ik_llama.cpp`), so the auto-preset keeps **pure `Q8_0`** at `128K` and `256K` with **`>1.1 GB` free VRAM** even while filling **197K real tokens** (`10,830 MiB` peak on mainline `llama.cpp`).

### Filled-Context Curve (`4K → 197K` in `256K Q8_0`, Mainline `llama.cpp` + `-ub 2048`: Baseline vs. Adaptive MTP)

| Filled Context (`target → real`) | Prefill (`Base → MTP`) | Filled Prose (`Base → MTP`) | Filled Code (`MTP`) | Retention (`Base / MTP`) | Prefix Cache Hit | Recall | Peak VRAM (`MTP`) |
| :--- | :---: | :---: | ---: | :---: | ---: | :---: | ---: |
| **4K** (`4,174 tok`) | `790.6 → 604.0` | `49.0 →` **`57.1 tok/s`** | **`71.5 tok/s`** | `100.0%` / `100.0%` | `2,126` | **OK** | `10,967 MiB` |
| **32K** (`32,845 tok`) | `950.7 → 838.8` | `48.9 →` **`59.5 tok/s`** | **`72.9 tok/s`** | `99.9%` / `104.2%` | `30,797` | **OK** | `10,826 MiB` |
| **64K** (`65,772 tok`) | `946.6 → 840.2` | `47.9 →` **`59.5 tok/s`** | **`71.5 tok/s`** | `97.8%` / `104.3%` | `63,724` | **OK** | `10,830 MiB` |
| **128K** (`131,511 tok`) | `923.4 → 824.9` | `45.8 →` **`55.4 tok/s`** | **`68.5 tok/s`** | `93.5%` / `97.1%` | `129,463` | **OK** | `10,886 MiB` |
| **192K** (`197,259 tok`) | `893.8 → 802.1` | `43.3 →` **`54.7 tok/s`** | **`62.8 tok/s`** | `88.4%` / **`95.9%`** | **`195,211` (99.0%)** | **OK** | `10,884 MiB` |

*(Full 12 GB presets, executable code details, and Vision GPU benchmarks: [RTX_AMPERE_MAINLINE.md](RTX_AMPERE_MAINLINE.md).)*

### Daily Shortcuts
- `make cli` — launches with your saved default context (`make config` / `/config`)
- `make big-ctx` — launches directly at **256K** with the validated KV combo (without changing your saved default)
- `make fast-ctx` — launches directly at **32K** with maximum ClassLRU
- `make quality-long LONG_TOKENS=16384` *(or `65536`)* — runs the 6-probe long-context stress suite
- `make quality-code` / `make context-curve` — runs 8 executable Python coding tasks and measures the filled-context curve (`4K → 192K`)
