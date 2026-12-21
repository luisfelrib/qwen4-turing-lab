# qwen4-turing-lab

**Run `Qwen4-35B-A3B` (+ `20.5B Engram`, 56B total) and any generic GGUF safely on consumer hardware — from 6 GB GTX Turing (`41.8 tok/s`, 256K in VRAM) to 12 GB RTX Ampere+ (`up to 91.6 tok/s` coding with Adaptive MTP, `70.9 tok/s` at 256K, `197K` real filled context) and macOS Apple Silicon — with automatic engine selection, ClassLRU VRAM caching, kernel-level OOM protection, a zero-dependency terminal TUI, and a native GNOME Glass Control Center.**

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

Need disk space? `make list-models` shows downloaded models; `make clean-models NAME=UD-IQ4_XS` removes a folder with confirmation.

---

## Latest Updates

- **Adaptive MTP (`draft-mtp`, `n_max=3`, `probabilistic`, `p_min=0.00`) Auto-Enabled on Mainline Ampere+** — uses Qwen4's built-in `blk.40` NextN head with exact rejection sampling so **both** WebUI chat (`temp=0.8`) and deterministic coding speed up: **`61.5–94.9 tok/s`** at 128K (`+13%` PT chat to `+59%` Python coding), **`55.9–67.5 tok/s`** at 256K (`VISION=off/cpu`), and **`54.7–62.8 tok/s` even at 197K real filled tokens** (`95.9%` retention, **99% LCP cache reuse**), with `<15 ms` GGUF auto-detection (`MTP=auto|on|off`) · [docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md) · [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)
- **Glass Control Center Vision Toggle (Default OFF) + OpenCode v2 Auto-Sync** — **Vision (Images)** (`mmproj-BF16.gguf`, 861 MiB) defaults to **OFF** (`0 MiB` VRAM/RAM) in the Glass Panel so ClassLRU and **Adaptive MTP stay active through 256K**, and flips **ON** in 1 click (GPU `~2s`/HD shot on `>8.5 GB` cards or CPU 0-VRAM on 6 GB) while auto-syncing `capabilities.input` (`["text"]` ↔ `["text", "image"]`) in `~/.config/opencode/opencode.json` · [opencode.example.json](opencode.example.json)
- **Mainline `llama.cpp` (Ampere+) + `ik_llama.cpp` (Turing) Auto-Split + Execution-Verified Coding Suite** — auto-selects the empirically fastest engine per GPU (`SM >= 8.0` → mainline `-ub 2048`, **884–1,572 tok/s** prefill, **197K real filled context**; `SM 7.5` → `ik_llama.cpp` + SM 7.5 patch + `IQ4_NL` KV), plus `make quality-code` (isolated `python3 -I` hidden unit tests) and `make context-curve` · [docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md) · [docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)

---

## Hardware Tracks & Highlights

`scripts/run_safe.py` inspects your GPU, free VRAM, CPU cores, and RAM at launch and selects the validated engine, KV precision, ClassLRU cache budget, and Adaptive MTP recipe automatically. Click your hardware track for full benchmark tables, memory diagrams, and deep tuning:

| Hardware Track | Auto Engine | Best Context / KV | Measured Decode | Prefill / Long Ctx | Deep Guide & Full Tables |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **RTX Ampere+ (`SM >= 8.0`)**<br/>*e.g. RTX 3060 12 GB* | **mainline `llama.cpp`**<br/>`-ub 2048` + Adaptive MTP | `128K–256K` pure `Q8_0`<br/>(`F16` @ `32K–64K`) | **`62–94.9 tok/s`** *(128K)*<br/>**`56–67.5 tok/s`** *(256K, Vision OFF)* | **`802–1,572 tok/s`**<br/>197K filled (`95.9%` ret., `99%` LCP) | **[docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md)** |
| **GTX Turing (`SM 7.5`, 6 GB)**<br/>*e.g. GTX 1660 SUPER 6 GB* | **`ik_llama.cpp`**<br/>SM 7.5 patch + `-ictk q8_0` | `32K F16` / `128K–256K`<br/>`IQ4_NL` + `-ictk q8_0` | **`39.4–41.8 tok/s`** *(32K)*<br/>**`37.9–39.3`** *(128K)* · **`31.5`** *(256K)* | **`92–123 tok/s`**<br/>66.1K recall **6/6 (100%)** | **[docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)** |
| **macOS Apple Silicon**<br/>*M1–M4 Unified Memory* | **mainline `llama.cpp`**<br/>Metal + lazy `mmap` | `8K–32K` (`Q8_0` KV) | Depends on RAM tier<br/>*(32 GB+ recommended)* | Unified working set<br/>(`--n-cpu-moe` auto) | **[docs/REPLICATE_GUIDE.md](docs/REPLICATE_GUIDE.md)** |
| **Any Other GGUF**<br/>*e.g. Qwen3.5 9B on 8–16 GB* | Auto generic mode<br/>*(zero Qwen4 flags)* | `16K` default<br/>*(or explicit `CTX=`)* | Full GPU `-ngl 99`<br/>when model fits VRAM | File-size VRAM check | See [Generic GGUF Mode](#macos-apple-silicon--generic-gguf-mode) |

*(Swapping GPUs later, e.g. GTX 1660S → RTX 3060? Run `make rebuild` — `.built_cuda_arch` auto-warns on SM mismatch and recompiles cleanly without touching models.)*

---

## Common Architecture & Kernel Guardrails

`Qwen4-35B-A3B` fits safely on 6–12 GB GPUs + 32 GB RAM by splitting tensors across three memory tiers according to access pattern ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

```text
TIER 1 — GPU VRAM (GDDR6 / Metal)   : 30x Gated DeltaNet (fixed state) + 10x QSA + shared experts + KV + dynamic ClassLRU hot experts
TIER 2 — System RAM (DDR4, Swap=0)  : 256 MoE routed experts loaded lazily via mmap (--n-cpu-moe 40); only Top-8 active/token (~3B)
TIER 3 — NVMe / SSD (On-Demand)     : 20.5B Engram table (10.7 GiB IQ4_NL) streamed sparsely (~16 rows/tok = ~KB/tok, 0 GiB pinned)
```

Every launcher command enforces four safety layers out of the box:
1. **Kernel OOM protection (Linux):** rootless `systemd-run --user --scope` (`MemoryMax`, `MemorySwapMax=0`) + `choom -n +900` so your desktop/terminal never freezes or dies.
2. **Live VRAM pre-flight & display reserve:** measures live free VRAM (`nvidia-smi`), blocks unsafe combinations before launch, and keeps `~1.0 GB` free for monitor/browser.
3. **PCIe-aware ClassLRU (`--moe-cache-cpu-share 0.92`):** keeps hot experts in GDDR6 while running 92% of cache misses on local DDR4 instead of saturating PCIe 3.0/4.0.
4. **Auto port fallback:** automatically moves from `8080` to the next free port if Docker/Node/dev tools occupy it.

---

## Glass Control Center, Terminal TUI & OpenCode

### 1. Ubuntu/GNOME Glass Control Center (`make tray` / `make tray-install`)

Install the lightweight native GTK3 top-bar tray (`sudo apt install -y gir1.2-ayatanaappindicator3-0.1`, then `make tray-install`):

<p align="center">
  <img src="docs/assets/tray-glass-panel.png" alt="Qwen4-35B Local Glass Control Center on Ubuntu GNOME showing RTX 3060 32K-256K Adaptive MTP presets, Cybersec Mode, Vision toggle, and live VRAM/RAM telemetry" width="420" />
</p>

- **Zero-VRAM standby:** starts quietly next to Wi-Fi on login (0 MB VRAM) until flipped ON.
- **GPU-aware presets (32K / 64K / 128K / 256K):** displays measured speeds and live ClassLRU + MTP recipes for your GPU, with blocking VRAM pre-flight alerts.
- **Vision (Images) toggle (default OFF):** keeps `0 MiB` VRAM/RAM for maximum ClassLRU + Adaptive MTP through `256K`; flip **ON** when pasting screenshots/images to reload with `mmproj-BF16.gguf` and auto-sync `capabilities.input` in `~/.config/opencode/opencode.json`.
- **Cybersec Mode toggle (default OFF):** supports live `<100 ms` hot-toggle via the verified **71 MB LoRA** (`make download-cyber-lora`) or auto-detected **29.7 GiB merged `IQ4_XS`** (`make download-cyber-merged`, `~50 tok/s` full speed) · [docs/CYBERSEC_MODE.md](docs/CYBERSEC_MODE.md).

### 2. Terminal Chat TUI (`make cli`) & OpenCode v2 (`make server`)

- **`make cli` (alias `make chat`):** zero-dependency streaming terminal chat with live `tok/s`, context `%`, VRAM, RAM, `LLM mmap`, and tabbed `/config` (see the real 256K TUI session GIF in [docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)).
- **OpenCode / Coding Agents (`make server` / `make server-big`):** exposes `http://127.0.0.1:8080/v1` with `--jinja` (verified multi-turn `tool_calls`) and `--alias qwen4-35b-a3b`. Copy [opencode.example.json](opencode.example.json) to `~/.config/opencode/opencode.json` (native OpenCode v2 `providers` schema, `limit.output: 32768`, `reasoningField: "reasoning_content"`, `high`/`low`/`xhigh`/`off` variants, and strict zero-cloud `policies`). Pairs cleanly with **OpenCode**, **Pi**, **Crush**, **Aider**, or **Kilo Code**.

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
| `make server` / `make server-big` | OpenAI-compatible API (`128K` / `256K`; overrides: `CTX=`, `VISION=auto\|gpu\|cpu\|off`, `MTP=auto\|on\|off`, `CYBER=off\|standby\|on`, `ENGINE=`) |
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
| **[docs/RTX_AMPERE_MAINLINE.md](docs/RTX_AMPERE_MAINLINE.md)** | RTX Ampere+ (`SM >= 8.0`) + mainline `llama.cpp`: Adaptive MTP (`91.6 tok/s` coding, `70.9 tok/s` @ 256K), 197K filled curve, mainline vs `ik_llama.cpp` A/B, Vision GPU, 12 GB VRAM map |
| **[docs/GTX_TURING_IK_LLAMA.md](docs/GTX_TURING_IK_LLAMA.md)** | GTX Turing (`SM 7.5`, 6 GB) + `ik_llama.cpp`: SM 7.5 patch, 6 GB memory diagram, 256K TUI GIF, `IQ4_NL` + `-ictk q8_0` & ClassLRU PCIe 3.0 benchmarks |
| **[docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)** | Bare-metal CUDA/DDR4/NVMe roofline PoC (`make roofline`), ClassLRU breakthrough, why custom C/CUDA wasn't worth it on x86 (vs ARM NPUs), and Adaptive MTP evaluation |
| **[docs/CYBERSEC_MODE.md](docs/CYBERSEC_MODE.md)** | Optional AppSec/red-team mode (71 MB LoRA hot-toggle vs 29.7 GiB merged GGUF), golden A/B results, and why additive `315 KiB` control vectors got a `NO-GO` |
| **[docs/KV_CACHE_EXPLORATION.md](docs/KV_CACHE_EXPLORATION.md)** | Deep dive into `IQ4_NL` KV + QSA indexer `Q8_0` (`-ictk q8_0`) and 66.1K long-context recall validation |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Qwen4-35B-A3B anatomy (Engram + Gated DeltaNet + QSA + 256-expert MoE) and memory-bandwidth physics |
| **[docs/REPLICATE_GUIDE.md](docs/REPLICATE_GUIDE.md)** | Adapting the lab to 4 GB–24 GB+ GPUs, macOS Apple Silicon, CPU-only machines, or other MoE/dense models |

---

## License

MIT — fork it, run `make doctor` + `make bench`, and share your hardware numbers!
