# AGENTS.md — Repository Guide for AI Coding Agents

`qwen4-turing-lab` runs `Qwen4-35B-A3B` (+ 20.5B Engram) and generic GGUF models safely on consumer hardware (6 GB NVIDIA Turing SM 7.5 + 32 GB RAM + NVMe, plus macOS Apple Silicon / Metal).

## Core Constraints (Do Not Break)
- **Zero third-party Python dependencies** in core scripts (`scripts/doctor.py`, `run_safe.py`, `setup_wizard.py`, `chat_tui.py`, `quality_eval.py`, `long_context_suite.py`, `bench_baseline.py`, `compare_runs.py`, `platform_utils.py`, `git_guard.py`). Pure Python 3 stdlib only.
- **`scripts/tray_app.py`** uses only system GTK3 + `AyatanaAppIndicator3` + optional Pillow (no Electron, no PyQt, no `python3-gi-cairo`, no `pip` installs).
- **Never run `llama-bench` on Qwen4** on 32 GB RAM machines (lacks `-dple`, causing a 30+ GB RAM OOM spike). Use `scripts/bench_baseline.py` (`llama-cli` + `-dple -dexp` + cgroup v2 + `choom`).
- **Never pass `-rtr` with hybrid CUDA K-quants** in `ik_llama.cpp` (disables CUDA acceleration on repacked layers and tanks prefill).
- **Preserve both platforms & generic GGUF mode:**
  - Linux/CUDA: `ik_llama.cpp` + `patches/ik_llama_sm75_bf16.patch`, `-dple -dexp`, auto ClassLRU (`--moe-cache-policy classlru --moe-cache-cpu-share 0.92`), auto `-ictk q8_0` + `iq4_nl` KV at `>= 128K` on `<= 8.5 GB` GPUs.
  - macOS Apple Silicon: mainline `llama.cpp` + Metal, `--load-mode mmap --lazy-mode on`, unified-memory budgeting in `scripts/platform_utils.py`.
  - Generic (non-Qwen4) GGUFs: never emit `-dple`, `-dexp`, `-ictk`, `--n-cpu-moe`, or ClassLRU, and never inherit Qwen4's saved `128K`/`256K` context unless `--ctx` is explicitly passed.
- **UX philosophy:** One context choice → best validated KV + Indexer + ClassLRU preset. Avoid adding fragile micro-config toggles that allow broken VRAM combinations.
- **Language:** Keep `README.md`, `AGENTS.md`, commit messages, and new UI defaults in **English** (auto-detecting `pt_*` locale in GUI/tray components when appropriate).

## Key Files
- `scripts/run_safe.py` — VRAM/RAM guardrails, KV/indexer presets (`resolve_kv_types`), auto ClassLRU budget, `--alias`, cgroup v2 (`MemorySwapMax=0`), port fallback.
- `scripts/platform_utils.py` — OS/hardware helpers (`nvidia-smi`, `/proc`, `sysctl`, `vm_stat`, Metal working set, browser opener).
- `scripts/tray_app.py` — Ubuntu/GNOME top-bar AppIndicator + GTK3 CSS Glass Control Center (EN/PT auto-locale, OpenCode context sync).
- `scripts/quality_eval.py` & `scripts/long_context_suite.py` — Deterministic short (8) + long-context degradation (6 probes, `16K–64K+`) suites.
- `scripts/git_guard.py` & `.githooks/` — Deterministic privacy/hygiene guard (`pre-commit`, `commit-msg`, `pre-push`) blocking personal paths, secrets, weights, oversized files, and local/global `.private-denylist` terms.

## Privacy & Hygiene Rules (Non-Negotiable)
- **Public repository:** Never commit personal paths, secrets, personal/work project names, or local artifacts (`models/`, `results/`, `.env`, `.private-denylist`).
- **Never bypass Git hooks** (`--no-verify` is forbidden). Activate hooks once per clone via `make install-hooks`.

## Required Checks Before Commit / Push
1. `python3 -m py_compile scripts/*.py`
2. `make dry CTX=131072` and `make dry CTX=262144` (and `make dry MODEL=models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` if touching `run_safe.py`)
3. `make privacy-check` — runs `scripts/git_guard.py --head` (zero personal paths, API keys, blocked artifacts, or `.private-denylist` hits)
4. Keep executable permissions (`chmod +x`) on scripts in `scripts/` and `.githooks/`.
5. Any change to KV/indexer quantization, cache policy, or engine flags must be validated with **both** throughput (`make bench`) and long-context quality (`make quality-long LONG_TOKENS=16384` or `65536`).
