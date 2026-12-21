# qwen4-turing-lab

**Run a 56B-parameter MoE model (`Qwen4-35B-A3B` + `20.5B Engram`) at up to 41.8 tok/s on a 6 GB GTX 1660 SUPER or up to 91.6 tok/s coding / 73.3–89.2 tok/s at 32K filled context (via mainline Adaptive MTP `draft-mtp` + ClassLRU), 894–1,572 tok/s prefill, and 197K real filled context (43.3 tok/s, 88.4% retention, 5/5 executable code PASS) on a 12 GB RTX 3060 — with automatic mainline `llama.cpp` (Ampere+) / `ik_llama.cpp` (Turing) selection, kernel-level OOM protection, execution-verified coding benchmarks, and a zero-dependency terminal TUI.**

---

## Quick Start

```bash
git clone https://github.com/luisfelrib/qwen4-turing-lab.git
cd qwen4-turing-lab
make setup   # wizard: hardware check, quant/context picker, SM 7.5 build, model download (~30 GB)
make chat    # terminal chat — starts and stops the local server for you
```

![make big-ctx answering a question at 256K context on a GTX 1660 SUPER](docs/assets/make-chat-256k.gif)

*Real `make big-ctx` session at **256K context** (`iq4_nl` KV + `-ictk q8_0`) on the 6 GB GTX 1660 SUPER (warm page cache; model-load wait trimmed, token streaming is real time).*

The same commands work on **Linux (NVIDIA/CUDA or CPU-only)** and **macOS (Apple Silicon/Metal)** — the scripts detect the platform and pick the right engine and flags.

Prerequisites — Ubuntu/Debian: `sudo apt install -y cmake ninja-build nvidia-cuda-toolkit libcurl4-openssl-dev`; macOS: `xcode-select --install && brew install cmake`. Prefer a browser? `make web` opens the built-in Web UI, `make full` runs both.

**Lighter models (no 30 GB download):** if Qwen4-35B is too heavy for your machine (e.g. a 16 GB Mac or a small GPU), run any smaller GGUF from Hugging Face with the same launcher. A Qwen3.5 9B in `Q4_K_M` is a ~5.7 GB download:

```bash
make download REPO=unsloth/Qwen3.5-9B-GGUF FILE=Qwen3.5-9B-Q4_K_M.gguf
make cli MODEL=models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf CTX=16384
```

Need disk space? `make list-models` shows what is downloaded, and `make clean-models NAME=UD-IQ4_XS` frees the ~30 GB Qwen4 quant (asks for confirmation first). See [Running other GGUF models](#running-other-gguf-models-eg-a-9b-that-fits-a-16-gb-mac) for how the generic mode works.

---

## Latest Updates

- **Adaptive MTP (`draft-mtp`, `n_max=3`, `p_min=0.65`) Auto-Enabled on Mainline Ampere+ (`+31%` to `+65%` Decode!)** — re-evaluating Qwen4's built-in `blk.40` NextN/MTP head on **mainline `llama.cpp`** with probability gating (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.65`) unlocked **`91.6 tok/s`** avg coding decode (**`+57.2%`** over `58.3 tok/s`, peaks `>100 tok/s`), **`89.2 tok/s` coding / `73.3 tok/s` prose at 32K filled context** (**`+39%–65%`**, **100% LCP prefix-cache reuse**), **`72.1 tok/s`** with Vision GPU active (`1.29 GiB` free VRAM), and **`70.9 tok/s` at 256K** (`VISION=off`) — while auto-detecting `nextn.eh_proj.weight` in `<15 ms` (`MTP=auto|on|off`) so Cyber merged GGUF, 6 GB Turing, and generic GGUFs stay rock-solid · [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md) (also documented why additive `315 KiB` control vectors got an honest `NO-GO` in [docs/CYBERSEC_MODE.md](docs/CYBERSEC_MODE.md))
- **Mainline `llama.cpp` Auto-Upgrade for Ampere+ (`SM >= 8.0`) + 197K Filled-Context & Execution-Verified Coding Suite** — empirical A/B testing on RTX 3060 12 GB (`SM 8.6`) proved recent mainline `llama.cpp` (with native ClassLRU, `--load-mode mmap --lazy-mode on`, QSA `q8_0` CUDA kernels, and `-ub 2048 -b 2048`) beats `ik_llama.cpp` across every metric: **884–951 tok/s prefill** (up to **1,572 tok/s** with `-ub 8192`), **62.5 tok/s** warm decode / **50.6–52.7 tok/s** filled 32K decode, **-1.25 GB less VRAM**, and **94–99% real LCP prefix-cache reuse** (critical for OpenCode/Pi/Aider). At **197,259 real filled tokens** inside 256K `Q8_0`, decode holds **43.3 tok/s (88.4% retention)** with **5/5 executable code PASS** and zero context-rot hallucinations. Added `make quality-code` (**7/8 = 87.5%** @ **59.1 tok/s**, real isolated `python3 -I` unit-test execution) and `make context-curve` · [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)
- **Native Qwen4 Vision (`make download-mmproj`) + Glass Panel Toggle + Native OpenCode v2 Config (`opencode.example.json`)** — auto-detects `models/mmproj/mmproj-BF16.gguf` (861 MiB) and selects **GPU ViT offload** on `> 8.5 GB` GPUs with headroom (**9/9 accuracy**, **2.67s** HD `1280×720` encode+prefill vs **13.05s** CPU — **5× faster**, **54.5 tok/s** text decode) or **CPU `--no-mmproj-offload`** (**0 MiB VRAM cost**, **9/9 accuracy**) on 6 GB / VRAM-tight cards (`VISION=auto|gpu|cpu|off`). In the **Glass Control Center / Tray**, **Vision (Images)** defaults to **OFF** (`--vision off`, `0 MiB` VRAM/RAM) so ClassLRU and **Adaptive MTP stay active through 256K (`~71–91 tok/s`)**, and flipping it **ON** reloads cleanly with GPU/CPU Vision while auto-syncing `capabilities.input` (`["text"]` ↔ `["text", "image"]`) in `~/.config/opencode/opencode.json`. Upgraded [opencode.example.json](opencode.example.json) to native OpenCode v2 `providers` schema (`limit.output: 32768`, `compatibility.reasoningField: "reasoning_content"`, `high`/`low`/`xhigh`/`off` variants, 600s timeouts, strict offline privacy `policies`).
- **Transparent Dual-GPU Support (`6 GB Turing SM 7.5` + `12 GB Ampere SM 8.6` + `make rebuild`)** — auto-selects `ik_llama.cpp` (+ SM 7.5 patch) on Turing and mainline `llama.cpp` (+ `-ub 2048`) on Ampere+ (`ENGINE=ik_llama.cpp` override always available), applies **ClassLRU-first** budgeting across all 40 MoE layers with zero OOM, and keeps 100% of the GTX 1660 SUPER 6 GB tuning intact · [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)
- **Optional Cybersec Mode (`make download-cyber-lora` / `make download-cyber-merged`)** — toggle [Qwen4-35B-A3B-Cyber](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) ON/OFF live (<100 ms) via a verified **71 MB LoRA** (`--lora-scaled <path>:0.0` on mainline / `--lora-scaled <path> 0.0` on `ik_llama.cpp`) or auto-detected 29.7 GiB merged `IQ4_XS` GGUF at full speed · [docs/CYBERSEC_MODE.md](docs/CYBERSEC_MODE.md)
- **Ubuntu/GNOME Glass Control Center & OpenCode Ready (`make tray`, `make server`)** — native top-bar ON/OFF widget with live VRAM/RAM bars, blocking VRAM pre-flight guardrail, 1-click GPU-aware presets (32K–256K), and verified multi-turn `tool_calls` · [opencode.example.json](opencode.example.json)
- **KV `IQ4_NL` + QSA Indexer `Q8_0` (`-ictk q8_0`)** — 128K + ClassLRU (**37.9–39.3 tok/s** on 6 GB), **256K in 6 GB VRAM (31.5 tok/s)**, **256K pure `Q8_0` in 12 GB VRAM (49.0 → 43.3 tok/s up to 197K filled)** · [docs/KV_CACHE_EXPLORATION.md](docs/KV_CACHE_EXPLORATION.md)

---

## Why This Project Exists

Inspired by bare-metal edge experiments running `Qwen4-35B-A3B` on phones (e.g., streaming the 11.5 GB Engram table directly from flash storage), this repository is an **open, reproducible engineering lab** for modest desktop hardware:

1. **Zero guesswork (`make setup`):** An interactive step-by-step TUI wizard diagnoses your GPU (live free VRAM with display headroom), CPU ISA, RAM, and NVMe/SSD, lets you pick quantization, context length, and RAM headroom, compiles `ik_llama.cpp` with our **Turing SM 7.5 patch**, and downloads the right GGUF shards.
2. **Real safety guardrails:** Prevents CUDA OOM (display freeze) and Linux OOM killer crashes (tmux/session death) using `-dple -dexp`, `-ot per_layer_token_embd=CPU`, `choom -n +900`, and **rootless cgroup v2 `MemoryMax` + `MemorySwapMax=0`**.
3. **Honest measurements (`make bench` + `make quality`):** Always pairs throughput (`tok/s`) with deterministic quality checks (`eval/prompts.json`) — fast gibberish does not count.
4. **Phase 2 Verdict ([docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)):** Before writing a custom C/CUDA engine from scratch, we wrote a bare-metal SM 7.5 roofline PoC (`make roofline`), discovered why custom C/CUDA is *not* worth it on x86+NVIDIA (unlike ARM/mobile NPUs!), and unlocked **+79.9% decode speedup (`23.2 → 41.8 tok/s`)** via PCIe-balanced ClassLRU VRAM expert caching!

---

## Memory & Execution Architecture (How 56B Fits in 6 GB VRAM)

`Qwen4-35B-A3B` splits cleanly across three memory tiers according to each component's access pattern:

```mermaid
flowchart LR
    subgraph NVMe["NVMe SSD (Cold / Sparse Lookup)"]
        E["20.5B Engram Table<br/>(10.7 GiB IQ4_NL)<br/>~16 rows/token via -dple<br/>0 GiB pinned in RAM"]
    end

    subgraph RAM["System RAM — 32 GB DDR4 (cgroup v2 capped, Swap=0)"]
        M["MoE Routed Experts<br/>(40/40 layers via --n-cpu-moe 40)<br/>~17.9 GiB discardable mmap + ~2.1 GiB anon<br/>Only Top-8 experts active/token (~3B)"]
    end

    subgraph GPU["GTX 1660 SUPER — 6 GB GDDR6 (336 GB/s, SM 7.5)"]
        A["30× Gated DeltaNet (O(1) fixed state)<br/>10× QSA Sparse Attention + Shared Experts<br/>KV Cache (F16 @ 32K or Q8_0 @ 64K–128K)<br/>~3.5–4.6 GB used | 1.0–2.1 GB free for Display"]
    end

    E -->|"sparse pread/mmap (~KB/tok)"| A
    M <-->|"Top-8 active experts (AVX2/FMA)"| A
```

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  TIER 1 — GTX 1660 SUPER (6 GB VRAM @ 336 GB/s)                            │
│  ├─ 30× Gated DeltaNet layers  -> fixed-size recurrent state (no KV bloat) │
│  ├─ 10× QSA sparse attention   -> compact KV cache (809 MiB @ 32K F16;     │
│  │                                947 MiB @ 64K Q8_0; 1827 MiB @ 128K Q8_0)│
│  ├─ Routers, norms, shared exp -> always GPU-resident                      │
│  └─ Display headroom           -> 1.0 to 2.1 GB kept FREE for monitor/UI   │
├────────────────────────────────────────────────────────────────────────────┤
│  TIER 2 — System RAM (32 GB DDR4, protected by cgroup v2 MemoryMax)        │
│  ├─ 256 MoE routed experts     -> loaded lazily via mmap (-dexp)           │
│  ├─ Top-8 active per token     -> ~1.6 GB read/token -> ~31 tok/s decode   │
│  └─ OS Safety Guardrail        -> 6 GB guaranteed free, Swap=0, choom +900 │
├────────────────────────────────────────────────────────────────────────────┤
│  TIER 3 — NVMe SSD                                                         │
│  └─ 20.5B Engram N-gram table  -> 10.7 GiB stays on disk (-dple), streamed │
│                                   on demand (~16 rows/token = few KB)      │
└────────────────────────────────────────────────────────────────────────────┘
```

Deep dive into the math and why a custom engine can push this further: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Want to adapt this setup to your own GPU (4 GB–24 GB+), Apple Silicon, or CPU-only rig? See [docs/REPLICATE_GUIDE.md](docs/REPLICATE_GUIDE.md).

---

## Real Benchmarks (`ik_llama.cpp` Dual-GPU: Turing SM 7.5 vs. Ampere SM 8.6)

Measured on the exact same host (**AMD Ryzen 5 5600X + 32 GB DDR4 + B550M DS3H + NVMe**, driving a live desktop display), running **`unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` + `Engram IQ4_NL`)** across two consumer GPUs:

### Tier 1A — GTX 1660 SUPER 6 GB (SM 7.5, PCIe 3.0, 336 GB/s)

| Context & KV (auto) | ClassLRU (`cs=0.92`) | Prefill | **Decode** | Peak VRAM | Free VRAM (Display) | Quality |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **32K** `F16` + `-ictk q8_0` | `1536–2048 MiB` | `92.2 tok/s` | **39.4–41.8 tok/s** | `~4.6–4.9 GB` | `~1.0–1.4 GB` | **8/8 (100%)** |
| **128K** `IQ4_NL` + `-ictk q8_0` | `1024–1280 MiB` | `122.8 tok/s` | **37.9–39.3 tok/s** | `4.75–5.00 GB` | `~0.9–1.1 GB` | **6/6 @ 66.1K** |
| **256K** `IQ4_NL` + `-ictk q8_0` | `0 MiB` | `122.6 tok/s` | **31.55 tok/s** | `4.77 GB` | `~1.1 GB` | — |

*(Baseline without ClassLRU: `23.24 tok/s` warm 512-tok / `31.41 tok/s` short; naive `cpu-share 0.00`: `29.15 tok/s` with `82.2 GB` PCIe 3.0 uploads; `cpu-share 0.92`: `41.81 tok/s`, **+79.9%**, `8.9 GB` uploads.)*

### Tier 1B — RTX 3060 12 GB (SM 8.6, PCIe 4.0 x16, 360 GB/s, Tensor Cores)

| Configuration (`TG=512`, warm, `--n-cpu-moe 40`) | ClassLRU (`cs=0.92`) | Prefill | **Decode** | Peak VRAM | Free VRAM (Display) | Quality |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `nocache` (`32K F16`, `--moe-cache-mib 0`) | `0 MiB` | `134.3 tok/s` | `33.85 tok/s` | `3,765 MiB` | `~8.3 GB` | — |
| Static split (`32K F16`, `--ncmoe 26`, no LRU) | `0 MiB` | `132.9 tok/s` | `41.92 tok/s` | `9,568 MiB` | `~2.6 GB` | — |
| **`32K` `F16` pure** *(auto, 3-rep `cs=0.92` peak)* | **`6912 MiB`** | **`135.3 tok/s`** | **`54.55–55.98 tok/s`** | `10,791 MiB` | **`~1.46 GB`** | — |
| **`64K` `F16` pure** *(auto)* | **`6144 MiB`** | **`134.7 tok/s`** | **`54.41 tok/s`** | `10,806 MiB` | **`~1.45 GB`** | — |
| **`128K` `Q8_0` + `-ictk q8_0`** *(auto sweet spot)* | **`6144 MiB`** | **`131.3 tok/s`** *(277 @ 66K!)* | **`52.15–55.34 tok/s`** *(46.8 @ 66K)* | `11,000 MiB` *(11,126 @ 66K)* | **`~1.14–1.26 GB`** | **8/8 + 6/6 @ 66.1K** |
| **`256K` `Q8_0` + `-ictk q8_0`** *(auto ultra-long)* | **`4480 MiB`** | **`131.9 tok/s`** | **`52.04 tok/s`** *(+65% vs 1660S)* | `11,001 MiB` | **`~1.26 GB`** | — |
| `256K` `IQ4_NL` + `-ictk q8_0` *(optional)* | `5760 MiB` | `126.6 tok/s` | `54.19 tok/s` | `10,935 MiB` | `~1.32 GB` | — |

> **Auto-enabled in `make cli` / `make web` / `make full` / `make server`:** [scripts/run_safe.py](scripts/run_safe.py) automatically selects **mainline `llama.cpp` + `-ub 2048 -b 2048` + Adaptive MTP (`--mtp auto`, `draft-mtp`, `n_max=3`, `p_min=0.65`) on Ampere+ (`SM >= 8.0`)** when the GGUF includes `blk.40` `nextn` tensors and `>= 1.50 GiB` ClassLRU headroom remains (or `ik_llama.cpp` + `-ictk q8_0` on Turing `SM 7.5`; override anytime via `ENGINE=ik_llama.cpp` or `MTP=off`), uses **ClassLRU-first (`--n-cpu-moe 40`)**, picks validated KV precision (`IQ4_NL` on `<= 8.5 GB` vs. `F16`/`Q8_0` on `12 GB+`), and budgets `--moe-cache-mib <auto> --moe-cache-cpu-share 0.92` from live free VRAM while preserving display headroom.

### Tier 1C — Mainline `llama.cpp` vs. `ik_llama.cpp` A/B on RTX 3060 12 GB (`SM 8.6`)

| Engine & Config (`128K Q8_0`, `UD-IQ4_XS`) | Warm `TG=512` | `32K` Prefill | `32K` Filled Decode | LCP Prefix Cache Hit | Peak VRAM |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `ik_llama.cpp` (`6144 MiB`, `cs=0.92`, default `-ub`) | `62.8 tok/s` | `288.3 tok/s` | `51.1 tok/s` | `0%` | `11,021 MiB` |
| `llama.cpp` mainline (`5632 MiB`, `cs=0.92`, default `-ub`) | `62.5 tok/s` | `449.6 tok/s` | **`52.7 tok/s`** | **`98.4%`** *(32,329/32,845)* | `10,509 MiB` |
| `llama.cpp` mainline (`--moe-cache-fit`, `-ub 8192`, `cs=0.00`) | `57.9 tok/s` | **`1,572.7 tok/s`** | `44.9 tok/s` | `75.1%` | `11,032 MiB` |
| Matched `-ub 2048` (`5120 MiB`, `cs=0.92`) — `ik_llama.cpp` | — | `778.1 tok/s` | `47.3 tok/s` | `0%` | `11,502 MiB` |
| **Matched `-ub 2048` (`5120 MiB`, `cs=0.92`) — `llama.cpp` mainline** | — | **`884.1 tok/s`** *(+13.6%)* | **`50.6 tok/s`** *(+7.0%)* | **`93.8%`** *(30,761/32,809)* | **`10,252 MiB`** *(-1.25 GB!)* |

### Tier 1D — Adaptive MTP (`draft-mtp`, `n_max=3`, `p_min=0.65`) on Mainline `llama.cpp` (RTX 3060 12 GB)

Measured with Qwen4's built-in `blk.40` NextN head (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.65 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0`, `-ub 2048 -b 2048`, `cs=0.92`, full report in [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)):

| Config (`RTX 3060 12 GB`, mainline `llama.cpp`) | Short (`8/8`) | Coding (`coding_eval`) | `32K` Filled (`Prose / Code`) | `32K` LCP Hit | Peak VRAM (Free) |
| :--- | :---: | :---: | :---: | ---: | :---: |
| `128K Q8_0` baseline (`5248 MiB` LRU, no MTP) | `8/8` (`51.1`) | `5/8` (`58.3 tok/s`) | `52.7 / 54.2 tok/s` PASS | `30,797` | `10,385` (`1,533`) |
| `128K Q8_0` `draft-mtp` `n=1, p=0.00` (`4096 MiB` LRU) | `8/8` (`62.8`) | **`6/8`** (`76.7 tok/s`, `+31.6%`) | `63.0 / 68.9 tok/s` PASS | `30,797` | `10,728` (`1,182`) |
| **`128K Q8_0` `draft-mtp` `n=3, p=0.65` (`4096 MiB` LRU)** | **`8/8`** (`66.9`, `+30.9%`) | **`5/8`** (**`91.6 tok/s`, `+57.2%`**) | **`73.3 / 89.2 tok/s`** PASS | **`30,797`** | **`10,746` (`1,171`)** |
| `128K Q8_0` + **Vision GPU** (`--mmproj`) + `draft-mtp` (`2944 MiB` LRU) | — | **`72.1 tok/s`** *(82.4% accept)* | — | — | `10,621` (`1,289`) |
| `256K Q8_0` (`VISION=off/cpu`) + `draft-mtp` (`1792 MiB` LRU) | — | **`70.9 tok/s`** *(vs `56.8`, `+24.9%`)* | — | — | `10,999` (`911`) |

*(Honest tradeoff: 32K prefill dips `-8.8%` from `1,021 → 932 tok/s`; at `256K` with Vision on GPU, `run_safe.py` auto-disables MTP to keep ClassLRU + monitor safe—use `VISION=cpu` or `VISION=off` to keep MTP active at `256K`. Cyber merged GGUF lacks `blk.40` `nextn` tensors and skips MTP automatically.)*

### Real Filled-Context Degradation Curve (`4K → 197K` Tokens in `256K Q8_0`) & Coding Benchmark

Measured live on the RTX 3060 12 GB (`mainline llama.cpp`, `-c 262144 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 --moe-cache-mib 3584 --moe-cache-cpu-share 0.92`) using `make context-curve` and `make quality-code` ([scripts/coding_eval.py](scripts/coding_eval.py)):

| Filled Context (`target → real`) | Prefill | **Decode (KV Filled)** | Speed Retention | Prefix Cache Hit | Executable Code Test | Recall / Hallucination | Peak VRAM |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **4K** (`4,174 tok`) | `790.6 tok/s` | **`49.0 tok/s`** | `100.0%` | `2,126` | **PASS** | **OK** | `10,802 MiB` |
| **32K** (`32,845 tok`) | `950.7 tok/s` | **`48.9 tok/s`** | `99.9%` | `30,797` | **PASS** | **OK** | `10,802 MiB` |
| **64K** (`65,772 tok`) | `946.6 tok/s` | **`47.9 tok/s`** | `97.8%` | `63,724` | **PASS** | **OK** | `10,802 MiB` |
| **128K** (`131,511 tok`) | `923.4 tok/s` | **`45.8 tok/s`** | `93.5%` | `129,463` | **PASS** | **OK** | `10,830 MiB` |
| **192K** (`197,259 tok`) | **`893.8 tok/s`** | **`43.3 tok/s`** | **`88.4%`** | **`195,211` (99.0%)** | **PASS** | **OK** | `10,830 MiB` |

- **Execution-Verified Coding Suite (`make quality-code`, 8 adversarial Python tasks graded by hidden unit tests in isolated `python3 -I` subprocesses):** **`7/8 (87.5%)`** at **`59.1 tok/s`** avg decode (`Thinking=OFF`, `10,740 MiB` peak VRAM) — passes TTL-LRU cache, AppSec fix (SQLi + IDOR + LIKE escaping + `hmac.compare_digest`), lexicographical toposort with cycle detection, RFC-4180 CSV parser without `csv`, Token Bucket limiter, atomic RFC 6902 JSON Patch (`~01`, strict `bool != int`), and sliding-window log spike detector; misses 1 edge case on exact-cent late fees (`code-reconciler-cents`).
- **Want full multi-turn agentic sandboxing inside OpenCode?** Check out Fabio Akita's open-source coding agent benchmark ([akitaonrails/llm-opensource-benchmark](https://github.com/akitaonrails/llm-opensource-benchmark), `quality_canary` & `hard_canary` with `bwrap` + `socat`), which also benchmarks `Qwen4-35B-A3B` on mainline `llama.cpp`.

### Side-by-Side VRAM Budget: 6 GB vs. 12 GB

```text
GTX 1660 SUPER (6 GB -> ~5.40 GB free)        RTX 3060 (12 GB -> ~11.30 GB free)
 ├─ ~2.70 GB  Model core + compute             ├─ ~2.70 GB  Model core + compute
 ├─ ~1.00 GB  Display & browser headroom       ├─ ~1.00 GB  Display & browser headroom
 └─ ~1.70 GB  Flexible budget:                 └─ ~7.60 GB  Flexible budget:
      ├─ 32K F16+i8: ~1.0G LRU (~40 tok/s)          ├─ 32K–64K F16: 6.0–6.8G LRU (~54.5–56 tok/s)
      ├─ 128K IQ4+i8: ~0.9G LRU (~38–39 tok/s)      ├─ 128K Q8+i8:  6.0G LRU (~52–55 tok/s, 6/6 @ 66K)
      └─ 256K IQ4+i8: 0G LRU (~31.5 tok/s)          └─ 256K Q8+i8:  4.4G LRU (~52.0 tok/s!)
```

### Why We Didn't Build a Custom C/CUDA Engine From Scratch (Phase 2 Verdict)

Our bare-metal SM 7.5 roofline (`make roofline`, full report in [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)) measured our DDR4 ceiling at **`24.4 GB/s`** (`21.9 ms/tok` for `510 MiB` of active experts). `ik_llama.cpp` already achieves **~96% of DDR4 bandwidth** without caching, and **~72% of the absolute silicon ceiling (`41.8 tok/s` vs `~55–60 tok/s`)** once ClassLRU + `cpu-share 0.92` is enabled — making a 15k-line standalone C/CUDA rewrite poor ROI on **x86 + NVIDIA**.

**Crucial caveat for ARM / Mobile NPUs (e.g., Qualcomm Hexagon v81):** On mobile NPUs, `llama.cpp` cannot target the NPU and vendor SDKs add heavy overhead without DeltaNet/UFS-Engram fusion — leaving a **5×–10× gap** where bare-metal custom C *is* the decisive breakthrough.

### Real-World Engineering Lessons Baked Into This Repo

1. **Turing SM 7.5 build fix ([patches/ik_llama_sm75_bf16.patch](patches/ik_llama_sm75_bf16.patch)):** Guards `__bfloat1622float2` (Ampere+ only) in `mm-f8-lt.cuh` and `ggml-cuda.cu` so `ik_llama.cpp` compiles cleanly on GTX 16xx / RTX 20xx GPUs with CUDA 12.
2. **Kernel-enforced OOM protection:** Standard `llama-bench` lacks `-dple`, causing a 30 GB RAM spike on 32 GB machines. Our scripts use `-dple -dexp` + rootless `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0` + `choom -n +900`, guaranteeing free RAM for your desktop/tmux.
3. **PCIe-aware ClassLRU VRAM caching:** Automatically turns unused VRAM (in 16K/32K/64K modes) into a high-hit-rate GDDR6 expert cache with `cpu-share 0.92`, while turning off cleanly in 128K mode to protect display headroom.
4. **Automatic port conflict avoidance:** Detects if `8080` is occupied by another dev service (Docker, Node, Spring, etc.) and automatically falls back to the next free port (`8081`, `8082`, ...).

---

## TUI Preview

### 1. Interactive Step-by-Step Setup Wizard (`make setup`)

```text
╭─ qwen4-turing-lab — Setup Wizard ──────────────────────────────────────────────────╮
│ ✓ 1.Hardware ─ ✓ 2.Quant ─ ● 3.Contexto ─ ○ 4.RAM ─ ○ 5.Instalar                   │
╰────────────────────────────────────────────────────────────────────────────────────╯
╭─ Passo 3 — Contexto padrao (usado em make cli / web / full) ───────────────────────╮
│ 30/40 camadas sao Gated DeltaNet (estado fixo); >= 64k ativa KV Q8_0 automatico.   │
│                                                                                    │
│   ○ 32k  (F16)  | ~1.7GB livres | maxima folga pro monitor/jogos                   │
│   ○ 64k  (Q8_0) | ~1.6GB livres | sweet spot diario (~2 GB livres) [Rec.]          │
│ ▸ ● 128k (Q8_0) | ~0.7GB livres | contexto gigante (~1 GB livre) [Atual]           │
│                                                                                    │
│ ↑/↓ navegar   1-3 atalho   Enter confirmar   Esc cancelar                          │
╰────────────────────────────────────────────────────────────────────────────────────╯
```

### 2. Terminal Chat TUI with Live Telemetry & Tabbed `/config` (`make cli`)

```text
qwen4-turing-lab — Terminal Chat TUI
Modelo: Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf  |  Endpoint: http://127.0.0.1:8080
/config  /think on|off  /stats  /clear  /quit
──────────────────────────────────────────────────────────────────────────────────────────
Decode: 31.5 tok/s  |  Prefill: 186.5 tok/s  |  Ctx: 109/131,072 (0.1%)  |  Think: OFF
VRAM: 4.56/6.0GB (1.06GB free)  |  RAM: 5.3/31.2GB (25.9GB free)  |  LLM: 2.1GB + 17.9GB mmap
──────────────────────────────────────────────────────────────────────────────────────────

> /config
╭─ Configuracao (←/→ ou Tab entre abas) ─────────────────────────────────────╮
│ [● Contexto]    Folga RAM     Thinking     Porta                           │
│ ────────────────────────────────────────────────────────────────────────   │
│ 30/40 camadas sao DeltaNet (estado fixo); >= 64k usa KV Q8_0 automatico.   │
│                                                                            │
│   ○ 32k  (F16)  | ~1.7GB livres | maxima folga pro monitor/jogos           │
│   ○ 64k  (Q8_0) | ~1.6GB livres | sweet spot diario (~2 GB livres) [Rec.]  │
│ ▸ ● 128k (Q8_0) | ~0.7GB livres | contexto gigante (~1 GB livre) [Atual]   │
│                                                                            │
│ ←/→/Tab trocar aba   ↑/↓ opcao   Enter salvar & aplicar   Esc cancelar     │
╰────────────────────────────────────────────────────────────────────────────╯
```

### 3. Ubuntu/GNOME Glass Control Center & System Tray (`make tray` / `make tray-install`)

Don't want to open a terminal every time you start or stop your local LLM? Install the lightweight native GTK3 top-bar tray icon (`sudo apt install -y gir1.2-ayatanaappindicator3-0.1`, then `make tray-install`):

<p align="center">
  <img src="docs/assets/tray-glass-256k.png" alt="Qwen4-35B Local Glass Control Center on Ubuntu GNOME running 256K context in 4.68 GB VRAM" width="420" />
</p>

- **Zero-VRAM standby:** boots quietly next to Wi-Fi on login (0 MB VRAM) until you flip the switch ON.
- **1-click presets (32K / 64K / 128K / 256K):** automatically applies the validated KV + QSA indexer + ClassLRU recipe and keeps `~/.config/opencode/opencode.json` in sync.

### 4. Optional: Cybersec Mode (71 MB LoRA Hot-Toggle)

Need authorized AppSec, CTF, or red-team workflows without downloading another 30 GB model? Download the verified **71 MB** [Qwen4-35B-A3B-Cyber LoRA](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (Apache 2.0, SHA-256 checked):

```bash
make download-cyber-lora   # downloads 71 MB LoRA + verifies SHA256SUMS
make quality-cyber         # deterministic A/B golden test (OFF vs ON + strict JSON sanity)
```

- **Instant hot-toggle (defaults to OFF):** enable **Cybersec Mode** before starting or toggle it live (<100 ms via `POST /lora-adapters`) from the **Glass Control Center** or **top-bar tray menu**.
- **Honest speed tradeoff:** OFF keeps full ClassLRU speed (**~34–40 tok/s** on 1660S / **~53.4 tok/s** on RTX 3060, +0.93 MiB VRAM standby); ON runs at **~19 tok/s** (1660S) / **~22.9 tok/s** (RTX 3060) with the 71 MB LoRA (**8/8** quality, **3/3 A/B PASS**). Want full **~49.5 tok/s** at 256K with the exact same Glass Panel toggle? Run `make download-cyber-merged` (~29.7 GiB SHA-256-verified `IQ4_XS` merged GGUF — auto-detected by `run_safe.py` and the Tray). Full details & benchmarks: [docs/CYBERSEC_MODE.md](docs/CYBERSEC_MODE.md).

---

## macOS (Apple Silicon) Support

On a Mac, `make setup` builds **mainline `llama.cpp` with Metal** (`third_party/llama.cpp`) instead of `ik_llama.cpp` — Qwen4 support landed in mainline, and the Turing SM 7.5 patch / ClassLRU cache are CUDA-only. Everything else (`make doctor`, `make dry`, `make cli`, `make web`, `make full`, `make bench`, `make quality`) works unchanged.

What changes under the hood ([scripts/platform_utils.py](scripts/platform_utils.py)):

| Topic | Linux (CUDA) | macOS (Apple Silicon) |
| :--- | :--- | :--- |
| Engine | `ik_llama.cpp` + SM 7.5 patch | mainline `llama.cpp`, Metal on by default |
| Engram on SSD | `-dple -dexp -ot per_layer_token_embd=CPU` | `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (Unsloth Qwen4 guide) |
| GPU memory budget | free VRAM via `nvidia-smi` | Metal working set (~2/3 of unified RAM, or `iogpu.wired_limit_mb`) |
| Expert split | `--n-cpu-moe` from VRAM tiers | `--n-cpu-moe` computed from working set − core − KV cache |
| ClassLRU VRAM cache | auto (`--moe-cache-mib`) | disabled (CUDA-only) |
| KV cache Q8_0 | ≥ 64K on ≤ 8 GB GPUs | ≥ 32K on ≤ 24 GB working set |
| OOM protection | cgroup v2 `MemoryMax` + `choom` | not available on macOS → explicit warnings instead |
| Telemetry | `nvidia-smi`, `/proc` | `sysctl`, `vm_stat`, `ps` (unified memory) |

**Realistic expectations by Mac memory** (`make doctor` prints a per-machine estimate):

| Unified memory | Quant | Notes |
| :--- | :--- | :--- |
| **16 GB** | `UD-IQ2_XXS` | Tight: backbone (~13.8 GB) exceeds usable RAM, so some experts are paged from the SSD every token. Expect single-digit to low-teens tok/s, visible quality loss on code/JSON, and high memory pressure — close heavy apps and keep context at 8K. **Measured on an M1 16 GB with `UD-IQ4_XS` (19.1 GB backbone): ~3.3–4.0 tok/s decode, ~4–5 tok/s prefill** — it runs, but IQ4 is too big for daily use here. |
| **24 GB** | `UD-IQ3_XXS` | Usable; 16K context. |
| **32 GB+** | `UD-IQ4_XS` / `UD-Q4_K_XL` | Comfortable; 32K context with Q8_0 KV cache. |

### Running other GGUF models (e.g. a 9B that fits a 16 GB Mac)

Any GGUF works with the same launcher. When the file name doesn't contain `qwen4`, the scripts switch to a **generic mode**: no Engram/MoE flags (`-ot per_layer_token_embd=CPU`, `-dple`, `--load-mode/--lazy-mode`, `--n-cpu-moe`, ClassLRU), memory budget from the real file size, and `-ngl 99` when it fits.

```bash
make download REPO=unsloth/Qwen3.5-9B-GGUF FILE=Qwen3.5-9B-Q4_K_M.gguf
make cli MODEL=models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf CTX=16384
```

`make dry MODEL=...` shows whether the model fits entirely on the GPU; for models that don't, pass `--ngl` to `scripts/run_safe.py` or pick a smaller quant.

> Tip: on 16–24 GB Macs you can let the GPU use more of the unified memory with `sudo sysctl iogpu.wired_limit_mb=<MB>` (resets on reboot). `make doctor` picks the new limit up automatically. Leave at least ~4 GB for macOS.

---

### Using with OpenCode (or any OpenAI-compatible coding agent)

`make server` exposes an OpenAI-compatible API at `http://127.0.0.1:8080/v1` with `--jinja` (verified live multi-turn `tool_calls`, **94–99% LCP prefix-cache reuse** on mainline `llama.cpp`) and a clean `--alias qwen4-35b-a3b`.

1. Start the local API server (`128K` or `256K` — on RTX 3060 12 GB, `256K` holds **49.0 → 43.3 tok/s** even at **197K filled tokens**):
   ```bash
   make server      # 128K + ClassLRU (~53-62 tok/s on RTX 3060 / ~37-39 tok/s on 1660S)
   # or: make server-big   (256K pure Q8_0 on 12 GB / IQ4_NL on 6 GB)
   ```
2. Optional: enable native Qwen4 Vision (screenshot/image reading inside OpenCode) with a single 861 MiB projector download:
   ```bash
   make download-mmproj   # auto-uses GPU on >8.5 GB cards (~2.7s HD) or CPU 0-VRAM on 6 GB (override: VISION=gpu|cpu|off)
   ```
3. Copy [opencode.example.json](opencode.example.json) to `~/.config/opencode/opencode.json` (native OpenCode v2 `providers` schema with `limit.output: 32768`, `reasoningField: "reasoning_content"`, `high`/`low`/`xhigh`/`off` effort variants, `["text", "image"]` input, and strict zero-cloud `policies` allowing only `qwen4-local`), and optionally export in your shell for zero startup network calls:
   ```bash
   export OPENCODE_DISABLE_MODELS_FETCH=1
   export OPENCODE_DISABLE_AUTOUPDATE=1
   export OPENCODE_DISABLE_SHARE=1
   ```
   *(Lightweight alternatives that pair cleanly with the same `http://127.0.0.1:8080/v1` endpoint: **Pi (`pi-coding-agent`)**, **Crush**, **Aider**, **Qwen Code**, or **Kilo Code**.)*

---

## Make Commands Reference

| Command | Description |
| :--- | :--- |
| `make setup` *(alias `make install`)* | Interactive TUI wizard: checks hardware & `apt`/`brew` deps, picks quant/context/RAM headroom, compiles `ik_llama.cpp` (+ SM 7.5 guard patch) on Linux or `llama.cpp` with Metal on macOS, and downloads GGUF shards. |
| `make rebuild` | Recompiles `ik_llama.cpp` / `llama.cpp` cleanly for your current GPU architecture (e.g., swapping `SM 75` → `SM 86`) without touching models or saved preferences. |
| `make config` | Quick interactive config switcher (quant, context, RAM headroom) without rebuilding. |
| `make cli` *(alias `make chat`)* | Pure-stdlib terminal chat TUI with live `tok/s`, context `%`, VRAM, RAM, `LLM mmap`, and live `/config` tabbed panel. |
| `make big-ctx` / `make fast-ctx` | One-command chat shortcuts: **256K** in VRAM (`iq4_nl + -ictk q8_0`, ~31.5 tok/s) or **32K** with max ClassLRU (~40–41 tok/s). |
| `make web` | Starts the guardrail-protected server (auto-avoiding busy ports) and opens the Web UI. |
| `make full` | Launches both the browser Web UI and the terminal TUI against the same local server. |
| `make server` / `make server-big` | Runs the OpenAI-compatible local API (`127.0.0.1:8080/v1`, `--jinja`, `--alias qwen4-35b-a3b`; override engine with `ENGINE=ik_llama.cpp\|llama.cpp`) — ready for OpenCode, Pi, Crush, or Aider (`server-big` = 256K). |
| `make tray` / `make tray-install` | Opens the native Ubuntu/GNOME top-bar Glass Control Center (ON/OFF switch, 32K–256K presets, live VRAM/RAM) and optionally enables login autostart. |
| `make download` | Downloads the configured Qwen4 quant, or any GGUF with `REPO=<org/repo> FILE=<file.gguf>`. |
| `make download-mmproj` | Downloads Qwen4's native vision projector (`mmproj-BF16.gguf`, 861 MiB) into `models/mmproj/` (auto-enabled by `run_safe.py`; override with `VISION=auto\|gpu\|cpu\|off`). |
| `make download-cyber-lora` | Downloads the optional 71 MB `Qwen4-35B-A3B-Cyber` LoRA into `models/lora/` and verifies its official `SHA256SUMS`. |
| `make download-cyber-merged` | Downloads the full 29.7 GiB `Qwen4-35B-A3B-Cyber-IQ4_XS.gguf` merged model (+ SHA-256 check) so the Cybersec Mode switch runs at full ClassLRU speed (~49.5 tok/s on RTX 3060). |
| `make list-models` | Lists the models downloaded in `models/` and their disk usage. |
| `make clean-models` | Deletes every model in `models/`, or just one with `NAME=<folder>`. Asks `[s/N]` first (`YES=1` skips). |
| `make doctor` / `make estimate` | Non-interactive hardware diagnostics and quantization feasibility table. |
| `make dry` | Prints the exact safe command and explains every flag without launching anything. |
| `make bench` | Runs the cgroup-protected reproducible benchmark (`prefill`, `decode`, VRAM, RAM). |
| `make quality` / `make quality-long` | Runs the 8-prompt fast suite (`eval/prompts.json`) or the 6-probe long-context degradation suite (`LONG_TOKENS=16384\|65536`). |
| `make quality-code` | Runs 8 adversarial Python coding tasks graded by real isolated `python3 -I` hidden unit-test execution (`THINK=on` optional). |
| `make context-curve` | Fills context progressively (`4K → 32K → 64K → 128K → 192K`) and measures prefill, filled-KV decode retention, executable code pass rate, and hallucinations. |
| `make quality-cyber` | Runs the golden A/B test (LoRA OFF vs. ON + strict JSON sanity) via `/lora-adapters` and restores the original scale. |
| `make roofline` | Compiles and runs the SM 7.5 CUDA/DDR4/NVMe roofline micro-benchmark ([engine/poc/roofline_bench.cu](engine/poc/roofline_bench.cu)). Linux + NVIDIA only. |
| `make compare` | Prints a Markdown comparison table across benchmark JSON runs in `results/`. |
| `make privacy-check` | Scans all tracked files for accidental local user paths or secrets before pushing. |

---

## Repository Structure

```text
qwen4-turing-lab/
├── Makefile                        # Single-word entrypoints (setup, cli, web, full, bench, quality)
├── patches/
│   └── ik_llama_sm75_bf16.patch    # Turing SM 7.5 BF16 intrinsic compatibility patch
├── scripts/
│   ├── platform_utils.py           # Linux/macOS helpers (sysctl, vm_stat, Metal working set, /proc, browser)
│   ├── setup_wizard.py             # Horizontal stepper panel wizard + arrow-key/tabbed selectors
│   ├── doctor.py                   # Live VRAM/RAM/CPU/NVMe diagnostics & tok/s estimator
│   ├── run_safe.py                 # Safe launcher (cgroup v2, choom, -dple/-dexp, port auto-fallback)
│   ├── chat_tui.py                 # Zero-dependency streaming terminal TUI + live telemetry + /config
│   ├── tray_app.py                 # Native Ubuntu/GNOME Glass Control Center & top-bar ON/OFF tray
│   ├── bench_baseline.py           # Reproducible protected benchmark runner
│   ├── quality_eval.py             # Deterministic short + long-context degradation evaluator
│   ├── coding_eval.py              # Execution-verified 8-task coding bench + 4K-192K filled-context curve
│   ├── cyber_eval.py               # Golden A/B validator for Cybersec Mode LoRA (OFF vs ON + JSON sanity)
│   ├── long_context_suite.py       # 6-probe non-repetitive haystack generator (16K–64K+ tokens)
│   └── compare_runs.py             # Markdown benchmark comparison generator
├── eval/
│   └── prompts.json                # Curated reasoning, JSON, TypeScript, debug, and Engram tests
├── docs/
│   ├── ARCHITECTURE.md             # Qwen4 MoE + DeltaNet + Engram deep dive & memory hierarchy
│   ├── CYBERSEC_MODE.md            # Optional 71 MB Cybersec LoRA hot-toggle, A/B validation & merged GGUF guide
│   ├── KV_CACHE_EXPLORATION.md     # KV IQ4_NL + QSA indexer Q8_0: 128K+ClassLRU (~39 tok/s) & 256K in 6 GB VRAM
│   ├── PHASE2_VERDICT.md           # Bare-metal roofline report: why ClassLRU wins on x86 vs custom C on ARM NPUs
│   └── REPLICATE_GUIDE.md          # Adapting to 4 GB–24 GB+ GPUs, Apple Silicon, or other models
├── engine/
│   ├── README.md                   # Phase 2 PoC summary & roofline instructions
│   └── poc/roofline_bench.cu       # Reproducible CUDA SM 7.5 + DDR4 + NVMe roofline benchmark
├── models/                         # GGUF weights (git-ignored)
└── results/                        # Local profiles & benchmark JSONs (git-ignored)
```

---

## Roadmap

- [x] **Phase 0:** Diagnostics, feasibility estimator, privacy checks, and zero-dependency terminal TUI
- [x] **Phase 1:** Reproducible `ik_llama.cpp` baseline on GTX 1660 SUPER 6 GB (**31.4 tok/s** decode, **128K context**, **8/8 quality**, Turing SM 7.5 patch + kernel OOM guardrails)
- [x] **Phase 2:** Bare-metal SM 7.5 roofline PoC (`make roofline`), empirical verdict on custom C/CUDA vs. ARM NPUs ([docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)), and auto-budgeted **ClassLRU VRAM Expert Cache (`cpu-share 0.92`)** unlocking **41.81 tok/s (+79.9%)**
- [x] **Phase 3 (KV & QSA Indexer):** Auto `iq4_nl` KV + `-ictk q8_0` indexer ([docs/KV_CACHE_EXPLORATION.md](docs/KV_CACHE_EXPLORATION.md)) — cuts 128K KV from **1827 → 997 MiB**, re-enabling ClassLRU at 128K (**37.9–39.3 tok/s**), unlocking **256K in 6 GB VRAM (31.5 tok/s)**, validated **6/6 (100%)** at **66.1K tokens** (`make quality-long`)
- [x] **Cross-platform & Generic GGUFs:** macOS Apple Silicon support (mainline `llama.cpp` + Metal, unified-memory budgeting, SSD Engram via `--load-mode mmap --lazy-mode on`), generic GGUF launcher (`make download REPO=... FILE=...`), and `make list-models` / `make clean-models`
- [x] **Dual-GPU Ampere SM 8.6 & PCIe 4.0 Calibration:** Transparent ClassLRU-first VRAM budgeting (6 GB–16 GB), `make rebuild` + `.built_cuda_arch` mismatch detection, empirical RTX 3060 12 GB validation (**54.6–56.0 tok/s** decode, **52.0 tok/s at 256K pure `Q8_0`**, **277 tok/s 66K prefill**, **8/8 + 6/6 @ 66.1K** quality)
- [x] **Mainline `llama.cpp` Auto-Selection (Ampere+ `SM >= 8.0`) + Coding & 197K Filled-Context Suite:** Empirical A/B winner on SM 8.6 (**884–1,572 tok/s** prefill, **62.5 tok/s** warm decode, **-1.25 GB VRAM**, **94–99% LCP prefix cache**), **49.0 → 43.3 tok/s** up to **197,259 real filled tokens** (5/5 executable code PASS), `make quality-code` (**7/8 = 87.5%**), and hardened offline OpenCode v2 defaults
- [ ] **Future Experiments:** Async NVMe Engram prefetch (`io_uring`) & speculative drafting (`DFlash2`) evaluation

---

## License

MIT — fork it, run `make doctor` + `make bench`, and share your hardware numbers!
