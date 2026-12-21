# AGENTS.md — Repository Guide for AI Coding Agents

`qwen4-turing-lab` runs `Qwen4-35B-A3B` (+ 20.5B Engram) and generic GGUF models safely on consumer hardware (6 GB NVIDIA Turing SM 7.5 and 12 GB NVIDIA Ampere SM 8.6 + 32 GB RAM + NVMe, plus macOS Apple Silicon / Metal).

## Core Constraints (Do Not Break)
- **Zero third-party Python dependencies** in core scripts (`scripts/doctor.py`, `run_safe.py`, `setup_wizard.py`, `chat_tui.py`, `quality_eval.py`, `coding_eval.py`, `long_context_suite.py`, `bench_baseline.py`, `compare_runs.py`, `platform_utils.py`, `git_guard.py`). Pure Python 3 stdlib only.
- **`scripts/tray_app.py`** uses only system GTK3 + `AyatanaAppIndicator3` + optional Pillow (no Electron, no PyQt, no `python3-gi-cairo`, no `pip` installs).
- **Never run `llama-bench` on Qwen4** on 32 GB RAM machines (lacks `-dple`, causing a 30+ GB RAM OOM spike). Use `scripts/bench_baseline.py` (`llama-cli` + `-dple -dexp` + cgroup v2 + `choom`).
- **Never pass `-rtr` with hybrid CUDA K-quants** in `ik_llama.cpp` (disables CUDA acceleration on repacked layers and tanks prefill).
- **Preserve both platforms & generic GGUF mode:**
  - Linux/CUDA: auto-selects **mainline `llama.cpp`** on **Ampere+ (`SM >= 8.0`)** with `--load-mode mmap --lazy-mode on`, `-ub 2048 -b 2048` (when `> 8.5 GB` VRAM & `>= 8 GB` free), native ClassLRU (`--moe-cache-mib` + `--moe-cache-cpu-share 0.92`, `--lora-scaled <path>:0.0` for standby LoRA), **Adaptive MTP** (`--mtp auto|on|off` → `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.00 --spec-draft-sampling probabilistic --spec-draft-n-ubatch 32 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0` when `detect_gguf_mtp_head()` confirms `nextn.eh_proj.weight` and `>= 1.50 GiB` ClassLRU headroom remains), and **Sparse KV Offload** (`--kv-offload auto|on|off` → `--kv-offload-dir results/.kv_offload` at `>= 256K` on CUDA hosts with `>= 24 GB` RAM when binary supports PR `#34174`, unlocking `256K–500K` + Vision GPU + MTP together), while keeping **`ik_llama.cpp` + `patches/ik_llama_sm75_bf16.patch`** (`-dple -dexp -ictk q8_0`) on **Turing (`SM 7.5`) / 6 GB GPUs** (`--engine` override always available). Preserves **ClassLRU-first** budgeting (`--n-cpu-moe 40` on `<= 16 GB` with exact static-layer deduction in `compute_auto_moe_cache_mib`), auto `-ictk q8_0` + `iq4_nl` KV at `>= 128K` on `<= 8.5 GB` GPUs vs. pure `f16` (`<= 64K`) and `q8_0` (`>= 128K`) on `> 8.5 GB` GPUs, and `make rebuild` + `.built_cuda_arch` mismatch detection when swapping GPUs.
  - macOS Apple Silicon: mainline `llama.cpp` + Metal, `--load-mode mmap --lazy-mode on`, unified-memory budgeting in `scripts/platform_utils.py`.
  - Generic (non-Qwen4) GGUFs: never emit `-dple`, `-dexp`, `-ictk`, `--n-cpu-moe`, ClassLRU, `--kv-offload-dir`, or `--spec-type draft-mtp`, and never inherit Qwen4's saved `128K`/`256K`/`500K` context unless `--ctx` is explicitly passed.
- **UX philosophy:** One context choice → best validated KV + Indexer + ClassLRU preset. Avoid adding fragile micro-config toggles that allow broken VRAM combinations.
- **Language:** Keep **all** repository Markdown documentation (`README.md`, `AGENTS.md`, `docs/*.md`, `engine/README.md`), commit messages, and new UI defaults in **English** (auto-detecting `pt_*` locale only inside interactive GUI/TUI components like `tray_app.py`, `setup_wizard.py`, `chat_tui.py`).

## Key Files
- `scripts/run_safe.py` — VRAM/RAM guardrails, KV/indexer presets (`resolve_kv_types`), Sparse KV Offload (`resolve_kv_offload_config`, `--kv-offload-dir`), ClassLRU-first + static-layer deduction (`compute_auto_moe_cache_mib`, `estimate_static_moe_gb`, `resolve_moe_cache_cpu_share`), Adaptive MTP (`detect_gguf_mtp_head`, `estimate_mtp_vram_gb`, `resolve_mtp_config`, `--spec-draft-n-ubatch 32`), Vision (`find_mmproj_path`, `resolve_vision_config`), `.built_cuda_arch` mismatch warnings (`detect_built_cuda_arch`), `--alias`, cgroup v2 (`MemorySwapMax=0`), port fallback.
- `tests/test_vram_budget.py` — Pure-stdlib `unittest` suite validating multi-GPU VRAM budgets (6 GB, 12 GB, 24 GB, Metal, generic GGUF), Adaptive MTP, Vision, OpenCode v2/v1 sync, profile merge, CUDA arch detection, and GPU-aware UI presets.
- `scripts/platform_utils.py` — OS/hardware helpers (`nvidia-smi`, `/proc`, `sysctl`, `vm_stat`, Metal working set, browser opener).
- `scripts/tray_app.py` — Ubuntu/GNOME top-bar AppIndicator + GTK3 CSS Glass Control Center (EN/PT auto-locale, Cybersec & Vision toggles, OpenCode context/input sync, `--screenshot PATH` self-capture).
- `scripts/quality_eval.py`, `scripts/coding_eval.py` & `scripts/long_context_suite.py` — Deterministic short (8), execution-verified coding (8 isolated Python unit-test tasks + 4K–192K filled-context curve), and long-context degradation (6 probes, `16K–64K+`) suites.
- `scripts/git_guard.py` & `.githooks/` — Deterministic privacy/hygiene guard (`pre-commit`, `commit-msg`, `pre-push`) blocking personal paths, secrets, weights, oversized files, and local/global `.private-denylist` terms.
- `docs/RTX_AMPERE_MAINLINE.md` & `docs/GTX_TURING_IK_LLAMA.md` — Dedicated GPU/engine guides holding full benchmark tables, diagrams, and tuning recipes so `README.md` stays concise and hardware-balanced.

## Glass Panel, Media & Documentation Sync Rules (Mandatory)
Whenever you change **runtime defaults/performance** (`scripts/run_safe.py` — e.g., MTP, ClassLRU, KV, Vision, Cybersec) **or Glass Panel UI/controls** (`scripts/tray_app.py`):
1. **Update Glass Panel numbers & labels in `scripts/tray_app.py`:** keep `BENCHMARKED_GPU_SPEEDS`, `BENCHMARKED_CYBER_SPEEDS`, `build_tray_ctx_presets()`, `build_tray_cyber_strings()`, and `build_tray_vision_strings()` aligned with **empirically measured** numbers (never fabricate `tok/s`), and update matching assertions in `tests/test_vram_budget.py`.
2. **Refresh the Glass Panel screenshot:** whenever cards, toggles, pills, badges, or telemetry layout change, regenerate `docs/assets/tray-glass-panel.png` in English via `python3 scripts/tray_app.py --lang en --screenshot docs/assets/tray-glass-panel.png` and inspect it visually before committing.
3. **Keep `README.md` concise & balanced across GPUs:** `README.md` holds only Quick Start, **at most top 3** items in **Latest Updates**, common architecture/guardrails, a compact Hardware Tracks table, the current Glass Panel preview, and links to deep guides. Put GPU/engine-specific tables, diagrams, and media in `docs/RTX_AMPERE_MAINLINE.md` (Ampere+ / mainline `llama.cpp`) and `docs/GTX_TURING_IK_LLAMA.md` (Turing / 6 GB / `ik_llama.cpp`).
4. **Reload live Tray when editing `scripts/tray_app.py` locally** (if already running on desktop) so the user sees UI changes immediately.

## Privacy & Hygiene Rules (Non-Negotiable)
- **Public repository:** Never commit personal paths, secrets, personal/work project names, or local artifacts (`models/`, `results/`, `.specs/`, `.env`, `.private-denylist`).
- **Never bypass Git hooks** (`--no-verify` is forbidden). Activate hooks once per clone via `make install-hooks`.

## Required Checks Before Commit / Push
1. `python3 -m py_compile scripts/*.py tests/*.py`
2. `python3 -m unittest discover -s tests -v`
3. `make dry CTX=131072` and `make dry CTX=262144` (and `make dry MODEL=models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` if touching `run_safe.py`)
4. `make privacy-check` — runs `scripts/git_guard.py --head` (zero personal paths, API keys, blocked artifacts, or `.private-denylist` hits)
5. Keep executable permissions (`chmod +x`) on scripts in `scripts/` and `.githooks/`.
6. Any change to KV/indexer quantization, cache policy, or engine flags must be validated with **both** throughput (`make bench`) and long-context quality (`make quality-long LONG_TOKENS=16384` or `65536`).
7. Any change to `scripts/tray_app.py` UI or default GPU presets/speeds must update Glass Panel badges/strings, regenerate `docs/assets/tray-glass-panel.png` (`--lang en --screenshot`), and keep GPU-specific benchmark tables in `docs/RTX_AMPERE_MAINLINE.md` / `docs/GTX_TURING_IK_LLAMA.md` (with `README.md` concise).
