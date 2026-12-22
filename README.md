<div align="center">

<img src="docs/assets/banner.svg" alt="qwen4-turing-lab — Universal Guarded Local LLM Lab" width="880" />

<br/><br/>

[![License: MIT](https://img.shields.io/badge/License-MIT-34d399?style=for-the-badge)](LICENSE)
[![Python 3 Stdlib](https://img.shields.io/badge/Python_3-Zero_Pip_Deps-38bdf8?style=for-the-badge&logo=python&logoColor=white)](scripts/run_safe.py)
[![Engines](https://img.shields.io/badge/Engines-llama.cpp_%2B_ik__llama.cpp-a78bfa?style=for-the-badge)](docs/RTX_AMPERE_MAINLINE.md)
[![Context](https://img.shields.io/badge/Context-Up_to_500K-f59e0b?style=for-the-badge)](docs/RTX_AMPERE_MAINLINE.md)

<p>
  <strong>Run <code>Qwen4-35B-A3B</code> (+ <code>20.5B Engram</code>, 56B total) and any generic GGUF safely on consumer hardware</strong><br/>
  6 GB GTX Turing (<code>41.8 tok/s</code>) · 12 GB RTX Ampere+ (<code>95.7 tok/s</code> coding @ 256K, <code>500K</code> context) · macOS Apple Silicon<br/>
  Automatic engine selection · ClassLRU VRAM caching · Kernel OOM guardrails (<code>Swap=0</code>) · Terminal TUI &amp; Glass Control Center
</p>

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="#local-llm-home-lab-family">Companion Labs</a> ·
  <a href="#hardware-tracks--highlights">Hardware Tracks</a> ·
  <a href="#common-architecture--kernel-guardrails">Architecture</a> ·
  <a href="#documentation-map">Docs</a>
</p>

</div>

---

## Local LLM Home Lab Family

This repo is part of a modular, zero-duplication open-source trio that shares one XDG weights directory (`~/.local/share/llm-models`):

| Project | Role | Best For |
| :--- | :--- | :--- |
| **`qwen4-turing-lab`** *(you are here)* | **Universal GGUF Lab** (`llama.cpp` + `ik_llama.cpp`) | 6 GB GTX Turing (`SM 7.5`), 12–24 GB RTX, macOS Metal, any generic GGUF, `<100 ms` Cybersec LoRA toggle |
| **[`strata-lab`](https://github.com/luisfelrib/strata-lab)** | **High-Throughput RTX Lab** (`JetBrains Strata` + Slim DFlash2) | Maximum Qwen4 speed on 12–32 GB RTX (`SM >= 8.0`): **`116–177 tok/s`** decode, **`2,318 tok/s`** prefill, **`101 tok/s` @ `328.7K` filled** + Vision ON |
| **[`local-llm-dock`](https://github.com/luisfelrib/local-llm-dock)** | **Multi-Engine Glass Control Center** (Ubuntu/GNOME Tray) | One configurable top-bar dock to switch between `qwen4-turing-lab`, `strata-lab`, or custom servers (`dock-profile.json`) with exclusive GPU handoff &amp; OpenCode sync |

---

## Quick Start

```bash
git clone https://github.com/luisfelrib/qwen4-turing-lab.git
cd qwen4-turing-lab
make setup   # wizard: hardware check, quant/context picker, native engine build, model download (~30 GB)
make chat    # terminal chat TUI — starts and stops the guarded local server automatically
```

Prefer a desktop widget or browser? Run `make tray` (GNOME top-bar Glass Control Center), `make web` (Web UI), `make server` (OpenCode / OpenAI API), or `make full`.

**Prerequisites:** Ubuntu/Debian: `sudo apt install -y cmake ninja-build nvidia-cuda-toolkit libcurl4-openssl-dev`; macOS: `xcode-select --install && brew install cmake`.

**Lighter models (no 30 GB download):** the same launcher runs any GGUF from Hugging Face in automatic generic mode (zero Qwen4-specific flags):

```bash
make download REPO=unsloth/Qwen3.5-9B-GGUF FILE=Qwen3.5-9B-Q4_K_M.gguf
make cli MODEL=models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf CTX=16384
```

Need disk space? `make list-models` shows downloaded models; `make clean-models NAME=UD-IQ4_XS` removes a folder with confirmation. `make setup` / `make config` also supports a shared XDG model folder (`~/.local/share/llm-models`) to reuse GGUFs, Engram, and `mmproj` with sibling labs like **[strata-lab](https://github.com/luisfelrib/strata-lab)** and plug into **[local-llm-dock](https://github.com/luisfelrib/local-llm-dock)** via `dock-profile.json`.

---

## Latest Updates

- **500K Context on 12 GB GPUs + `95.7 tok/s` 256K Coding (`--kv-offload-dir` + `--spec-draft-n-ubatch 32`)** — mainline `llama.cpp` sparse KV offload (PR `#34174`, auto at `>= 256K` on `>= 24 GB` RAM) + compact `32`-token MTP draft compute buffer frees **`~2.54 GiB` VRAM at 256K** (`4,864 MiB` ClassLRU, **`+22%` warm**, **`95.7 tok/s`** 8-task coding avg / **`101.2 tok/s`** peak, **5/5 PASS `4K → 197K` filled**), unlocks **`256K` & `500K` + Vision GPU + MTP together**, and passes **`328,716` real filled tokens inside `500K`** (**99.4% LCP reuse**, `Code=PASS`, `Recall=OK`, `1.25 GiB` free VRAM, 0 swap) · [docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md) · [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)
- **Adaptive MTP (`draft-mtp`, `probabilistic`, `p_min=0.00`, `u=32`) & Glass Control Center (`32K / 128K / 256K / 500K`)** — Qwen4's built-in `blk.40` NextN head with exact rejection sampling speeds up both WebUI chat (`temp=0.8`, concurrent streaming) and deterministic coding (`68–96 tok/s` @ `128K–256K`, `62–84 tok/s` @ `500K`), decisively outperforming external `DFlash2` on CPU-offloaded MoE; **Vision (Images)** defaults to **OFF** (`0 MiB` VRAM/RAM) and flips ON in 1 click while auto-syncing `capabilities.input` in `~/.config/opencode/opencode.json` · [opencode.example.json](opencode.example.json)
- **Mainline `llama.cpp` (Ampere+) + `ik_llama.cpp` (Turing) Auto-Split + Execution-Verified Coding Suite** — auto-selects the empirically fastest engine per GPU (`SM >= 8.0` → mainline `-ub 2048` + `--kv-offload-dir`; `SM 7.5` → `ik_llama.cpp` + SM 7.5 patch + `IQ4_NL` KV), plus `make quality-code` (isolated `python3 -I` hidden unit tests) and `make context-curve` · [docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md) · [docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)

---

## Hardware Tracks & Highlights

`scripts/run_safe.py` inspects your GPU, free VRAM, CPU cores, and RAM at launch and selects the validated engine, KV precision, ClassLRU cache budget, and Adaptive MTP recipe automatically. Click your hardware track for full benchmark tables, memory diagrams, and deep tuning:

| Hardware Track | Auto Engine | Best Context / KV | Measured Decode | Prefill / Long Ctx | Deep Guide & Full Tables |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **RTX Ampere+ (`SM >= 8.0`)**<br/>*e.g. RTX 3060 12 GB* | **mainline `llama.cpp`**<br/>`-ub 2048` + MTP `u=32` + `--kv-offload-dir` | `128K` `Q8` VRAM · `256K–500K`<br/>`Q8` RAM sparse KV (`F16` @ `32K`) | **`68–93 tok/s`** *(128K)*<br/>**`69–96`** *(256K)* · **`62–84`** *(500K)* | **`594–1,572 tok/s`**<br/>`328.7K` real filled (`99.4%` LCP) | **[docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md)** |
| **GTX Turing (`SM 7.5`, 6 GB)**<br/>*e.g. GTX 1660 SUPER 6 GB* | **`ik_llama.cpp`**<br/>SM 7.5 patch + `-ictk q8_0` | `32K F16` / `128K–256K`<br/>`IQ4_NL` + `-ictk q8_0` | **`39.4–41.8 tok/s`** *(32K)*<br/>**`37.9–39.3`** *(128K)* · **`31.5`** *(256K)* | **`92–123 tok/s`**<br/>66.1K recall **6/6 (100%)** | **[docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)** |
| **macOS Apple Silicon**<br/>*M1–M4 Unified Memory* | **mainline `llama.cpp`**<br/>Metal + lazy `mmap` | `8K–32K` (`Q8_0` KV) | Depends on RAM tier<br/>*(32 GB+ recommended)* | Unified working set<br/>(`--n-cpu-moe` auto) | **[docs/REPLICATE_GUIDE.md](docs/REPLICATE_GUIDE.md)** |
| **Any Other GGUF**<br/>*e.g. Qwen3.5 9B on 8–16 GB* | Auto generic mode<br/>*(zero Qwen4 flags)* | `16K` default<br/>*(or explicit `CTX=`)* | Full GPU `-ngl 99`<br/>when model fits VRAM | File-size VRAM check | See [Generic GGUF Mode](#macos-apple-silicon--generic-gguf-mode) |

*(Swapping GPUs later, e.g. GTX 1660S → RTX 3060? Run `make rebuild` — `.built_cuda_arch` auto-warns on SM mismatch and recompiles cleanly without touching models.)*

---

## Common Architecture & Kernel Guardrails

<p align="center">
  <img src="docs/assets/architecture.svg" alt="qwen4-turing-lab multi-hardware engine routing and 3-tier ClassLRU architecture" width="880" />
</p>

`Qwen4-35B-A3B` fits safely on 6–12 GB GPUs + 32 GB RAM by splitting tensors across three memory tiers according to access pattern ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — includes full Mermaid flowcharts & bandwidth physics):

```text
TIER 1 — GPU VRAM (GDDR6 / Metal)   : 30x Gated DeltaNet (fixed state) + 10x QSA + shared experts + KV + dynamic ClassLRU hot experts
TIER 2 — System RAM (DDR4, Swap=0)  : 256 MoE routed experts loaded lazily via mmap (--n-cpu-moe 40); only Top-8 active/token (~3B)
TIER 3 — NVMe / SSD (On-Demand)     : 20.5B Engram table (10.7 GiB IQ4_NL) streamed sparsely (~16 rows/tok = ~KB/tok, 0 GiB pinned)
```

Every launcher command enforces four safety layers out of the box:
1. **Kernel OOM protection (Linux):** rootless `systemd-run --user --scope` (`MemoryMax`, `MemorySwapMax=0`) + `choom -n +900` so your desktop/terminal never freezes or dies.
2. **Live VRAM pre-flight & display reserve:** measures live free VRAM (`nvidia-smi`), blocks unsafe combinations before launch, and keeps `~1.0 GB` free for monitor/browser.
3. **PCIe-aware ClassLRU (`--moe-cache-cpu-share 0.92`):** keeps hot experts in GDDR6 while running 92% of cache misses on local DDR4 instead of saturating PCIe 3.0/4.0.
4. **Auto port fallback:** defaults to high non-conflicting port `19240` and automatically moves to the next free port if another service occupies it.

---

## Glass Control Center, Terminal TUI & OpenCode

### 1. Ubuntu/GNOME Glass Control Center (`make tray` / `make tray-install`)

Install the lightweight native GTK3 top-bar tray (`sudo apt install -y gir1.2-ayatanaappindicator3-0.1`, then `make tray-install`):

<p align="center">
  <img src="docs/assets/tray-glass-panel.png" alt="Qwen4-35B Local Glass Control Center on Ubuntu GNOME showing RTX 3060 32K-256K Adaptive MTP presets, Cybersec Mode, Vision toggle, and live VRAM/RAM telemetry" width="420" />
</p>

- **Zero-VRAM standby:** starts quietly next to Wi-Fi on login (0 MB VRAM) until flipped ON.
- **GPU-aware presets (`32K / 128K / 256K / 500K` on Ampere+ `>= 24 GB` RAM; `32K / 64K / 128K / 256K` on 6 GB Turing):** displays measured speeds and live ClassLRU + MTP + sparse KV recipes for your GPU, with blocking VRAM pre-flight alerts.
- **Vision (Images) toggle (default OFF):** keeps `0 MiB` VRAM/RAM for maximum ClassLRU + Adaptive MTP; flip **ON** when pasting screenshots/images to reload with `mmproj-BF16.gguf` (now running alongside MTP through `256K–500K` on 12 GB!) and auto-sync `capabilities.input` in `~/.config/opencode/opencode.json`.
- **Cybersec Mode toggle (default OFF):** supports live `<100 ms` hot-toggle via the verified **71 MB LoRA** (`make download-cyber-lora`) or auto-detected **29.7 GiB merged `IQ4_XS`** (`make download-cyber-merged`, `~50 tok/s` full speed) · [docs/CYBERSEC_MODE.md](docs/CYBERSEC_MODE.md).

### 2. Terminal Chat TUI (`make cli`) & OpenCode v2 (`make server`)

- **`make cli` (alias `make chat`):** zero-dependency streaming terminal chat with live `tok/s`, context `%`, VRAM, RAM, `LLM mmap`, and tabbed `/config` (see the real 256K TUI session GIF in [docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)).
- **OpenCode / Coding Agents (`make server` / `make server-big`):** exposes `http://127.0.0.1:19240/v1` with `--jinja` (verified multi-turn `tool_calls`) and `--alias qwen4-35b-a3b`. Copy [opencode.example.json](opencode.example.json) to `~/.config/opencode/opencode.json` (native OpenCode v2 `providers` schema, `limit.output: 32768`, `reasoningField: "reasoning_content"`, `high`/`low`/`xhigh`/`off` variants, and strict zero-cloud `policies`). Pairs cleanly with **OpenCode**, **Pi**, **Crush**, **Aider**, or **Kilo Code**.

---

## macOS (Apple Silicon) & Generic GGUF Mode

- **macOS Apple Silicon:** `make setup` builds mainline `llama.cpp` with Metal and budgets `--n-cpu-moe` from the Metal working set (`~2/3` of unified RAM, or `sysctl iogpu.wired_limit_mb`), keeping Engram on SSD (`--load-mode mmap --lazy-mode on`). Realistic tiers: **32 GB+** (`UD-IQ4_XS`, 32K comfortable), **24 GB** (`UD-IQ3_XXS`, 16K), **16 GB** (`UD-IQ2_XXS` tight; `UD-IQ4_XS` measured `~3.3–4.0 tok/s` on M1 16 GB — prefer a 9B GGUF).
- **Generic GGUF Mode:** any model without `qwen4` in its filename automatically disables Qwen4-only flags (`-dple`, `-dexp`, `-ictk`, `--n-cpu-moe`, ClassLRU, `--spec-type draft-mtp`), budgets from the real file size, and uses `-ngl 99` when it fits.

---

## Key Make Commands

| Command | Purpose |
| :--- | :--- |
| `make setup` / `make rebuild` / `make config` | Interactive setup wizard · recompile after GPU swap · change saved quant/context/RAM |
| `make chat` / `make web` / `make full` | Terminal TUI · Web UI · both against one guarded server (`make fast-ctx` / `make big-ctx` shortcuts) |
| `make server` / `make server-big` / `make server-500k` | OpenAI-compatible API (`128K` / `256K` / `500K`; overrides: `CTX=`, `KV_OFFLOAD=auto\|on\|off`, `VISION=auto\|gpu\|cpu\|off`, `MTP=auto\|on\|off`, `CYBER=off\|standby\|on`, `ENGINE=`) |
| `make tray` / `make tray-install` | Launch Ubuntu/GNOME Glass Control Center · install login autostart |
| `make download` / `make download-mmproj` | Download configured Qwen4 quant (or `REPO=... FILE=...`) · download 861 MiB Vision projector |
| `make download-cyber-lora` / `make download-cyber-merged` | Download SHA-256-verified Cybersec 71 MB LoRA or 29.7 GiB merged GGUF |
| `make doctor` / `make dry` / `make list-models` / `make clean-models` | Hardware diagnostics · preview flags without launching · manage disk space in `models/` |
| `make bench` / `make compare` / `make roofline` | Protected throughput benchmark · compare JSON runs · bare-metal CUDA/DDR4/NVMe roofline |
| `make quality` / `make quality-long` / `make quality-code` / `make context-curve` / `make quality-cyber` | Deterministic quality (8), long-context (16K–64K+), execution-verified Python coding (8), 4K–192K curve, and Cybersec A/B |
| `make install-hooks` / `make privacy-check` | Activate Git hygiene hooks · audit repo against personal paths, secrets, and blocked artifacts |

---

## Documentation Map

| Document | What You'll Find |
| :--- | :--- |
| **[docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md)** | RTX Ampere+ (`SM >= 8.0`) + mainline `llama.cpp`: `--kv-offload-dir` + MTP `u=32` (`95.7 tok/s` 256K coding, `500K` / `328.7K` real filled), Vision GPU + MTP, 12 GB VRAM map |
| **[docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)** | GTX Turing (`SM 7.5`, 6 GB) + `ik_llama.cpp`: SM 7.5 patch, 6 GB memory diagram, 256K TUI GIF, `IQ4_NL` + `-ictk q8_0` & ClassLRU PCIe 3.0 benchmarks |
| **[docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)** | Bare-metal CUDA/DDR4/NVMe roofline PoC (`make roofline`), ClassLRU breakthrough, `DFlash2` `NO-GO`, `--spec-draft-n-ubatch 32` & `--kv-offload-dir` evaluation |
| **[docs/CYBERSEC_MODE.md](docs/CYBERSEC_MODE.md)** | Optional AppSec/red-team mode (71 MB LoRA hot-toggle vs 29.7 GiB merged GGUF), golden A/B results, and why additive `315 KiB` control vectors got a `NO-GO` |
| **[docs/KV_CACHE_EXPLORATION.md](docs/KV_CACHE_EXPLORATION.md)** | Deep dive into `IQ4_NL` KV + QSA indexer `Q8_0` (`-ictk q8_0`) and 66.1K long-context recall validation |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Qwen4-35B-A3B anatomy (Engram + Gated DeltaNet + QSA + 256-expert MoE) and memory-bandwidth physics |
| **[docs/REPLICATE_GUIDE.md](docs/REPLICATE_GUIDE.md)** | Adapting the lab to 4 GB–24 GB+ GPUs, macOS Apple Silicon, CPU-only machines, or other MoE/dense models |

---

## License

MIT — fork it, run `make doctor` + `make bench`, and share your hardware numbers!
