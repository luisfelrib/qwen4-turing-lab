# Replication Guide: Adapting to Your Hardware & Model

This guide explains how to apply the `qwen4-turing-lab` methodology to **any GPU (4 GB–24 GB+), macOS Apple Silicon, CPU-only machine, or other GGUF models**.

---

## 1. Step 1 — Measure Your Real Hardware Bottlenecks

Run the built-in diagnostics first:

```bash
make doctor
make estimate
```

Focus on four numbers that dictate 90% of your configuration:
1. **Live free GPU VRAM** and architecture (**Ampere+ `SM >= 8.0`** with Tensor Cores → mainline `llama.cpp`; **Turing `SM 7.5`** / 6 GB → `ik_llama.cpp`).
2. **Available system RAM** (not just total — leave ~6 GB free for your OS/browser/IDE).
3. **Storage tier:** NVMe (PCIe 3/4/5) streams Qwen4's Engram table effortlessly; SATA SSD works with slight latency; mechanical HDDs are **not** viable for per-token Engram streaming.
4. **Free disk space:** reserve **28–40 GB** for `Qwen4-35B-A3B` depending on quant + Engram shard.

---

## 2. Recommended Profiles by Hardware Tier (`Qwen4-35B-A3B`)

| Hardware Tier | Recommended Quant | Placement & Auto Engine | Realistic Decode Expectation |
| :--- | :--- | :--- | :--- |
| **4–6 GB VRAM + 16 GB RAM + NVMe** | `UD-IQ2_XXS` (~13–15 GB) + `Engram IQ4_NL` | Attention + shared in VRAM; routed experts in RAM (`--n-cpu-moe 40`); Engram via `mmap` on NVMe (`ik_llama.cpp`) | ~12–25 tok/s (noticeable quality loss on code/logic) |
| **6–8 GB VRAM + 32 GB RAM + NVMe** *(e.g. GTX 1660 SUPER / RTX 3060 8 GB)* | **`UD-IQ4_XS`** (~21 GB) or `UD-IQ3_XXS` (~17 GB) + `Engram IQ4_NL` | `ik_llama.cpp` + SM 7.5 patch; `IQ4_NL` KV + `-ictk q8_0` (`>=128K`) + **ClassLRU (`cs=0.92`)**; Engram on NVMe (`-dple`) | **~31.5–41.8 tok/s** measured on GTX 1660 SUPER (256K → 32K), 8/8 + 6/6 @ 66K |
| **12–16 GB VRAM + 32 GB RAM + NVMe** *(e.g. RTX 3060 12 GB / 4060 Ti 16 GB)* | **`UD-IQ4_XS`** (~21 GB) + `Engram IQ4_NL` | **mainline `llama.cpp`** + `-ub 2048` + pure `F16`/`Q8_0` KV + **ClassLRU (`cs=0.92`)** + **Adaptive MTP (`draft-mtp`, `n=3, p=0.65`)**; Engram on NVMe | **~61–91.6 tok/s** measured on RTX 3060 12 GB (`128K` coding up to `91.6 tok/s`; `256K` `~71 tok/s` with `VISION=off/cpu`) |
| **24 GB VRAM + NVMe** *(RTX 3090 / 4090)* | `UD-IQ4_XS` (~21 GB) + `Engram IQ4_NL` | Full backbone resident in VRAM (`--n-cpu-moe 0`); Engram on NVMe/RAM | ~80–150+ tok/s |
| **Apple Silicon 16 GB Unified** | `UD-IQ2_XXS` + `Engram IQ4_NL` | Mainline `llama.cpp` Metal; backbone exceeds usable RAM so experts page from SSD (prefer a 9B GGUF on 16 GB) | ~3–13 tok/s (`UD-IQ4_XS` measured `3.3–4.0 tok/s` on M1 16 GB) |
| **Apple Silicon 24–32 GB Unified** | `UD-IQ3_XXS` (24 GB) / `UD-IQ4_XS` (32 GB+) | Mainline `llama.cpp` Metal working set + lazy SSD Engram (`--load-mode mmap --lazy-mode on`) | ~35–75 tok/s |
| **CPU-Only + 32 GB RAM + NVMe** | `UD-IQ4_XS` + `Engram IQ4_NL` | All layers in RAM (AVX2/AVX-512); Engram via `mmap` NVMe | ~8–18 tok/s (slow prefill) |

### macOS / Apple Silicon Details

`make setup` detects macOS and compiles **mainline `llama.cpp` with Metal** (`ik_llama.cpp` and the Turing SM 7.5 patch are CUDA-only). `scripts/run_safe.py` automatically translates:

- `-dple -dexp` → `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (on-demand SSD Engram streaming);
- VRAM budget → **Metal working set** (`~2/3` of unified RAM, or `sudo sysctl iogpu.wired_limit_mb=<MB>`), computing `--n-cpu-moe` automatically;
- Linux cgroup/`choom` → explicit warnings on macOS (monitor *Memory Pressure* in Activity Monitor and keep ~4 GB free for macOS).

Run `make doctor` and `make dry` to inspect the exact launch plan before downloading weights.

---

## 3. Replicating This Lab for Another Model

To evaluate another model (e.g. DeepSeek, Mixtral, Nemotron MoE, or a smaller dense GGUF):

### A. Quick Architectural Checklist
1. **Is it MoE (active parameters << total)?** Hybrid GPU+RAM offload + dynamic VRAM ClassLRU shines here. For **dense** models, gains come primarily from fitting in VRAM (`-ngl 99`), quantization, and kernel fusion.
2. **Does it have recurrent/linear attention layers (DeltaNet, Mamba/SSM, RWKV)?** Fixed-size state keeps long-context KV cache tiny even on 6–12 GB GPUs.
3. **Does it have sparse lookup tables (Engram / PLE)?** Offloading them to NVMe via `mmap` / `--lazy-mode on` saves 10+ GB of RAM immediately.

### B. Minimal Scientific Workflow
1. **Start with the right baseline:** `make setup` compiles mainline `llama.cpp` (`SM >= 8.0` / Metal) or `ik_llama.cpp` (`SM 7.5`) with your exact `CMAKE_CUDA_ARCHITECTURES` (`75` Turing, `86` Ampere, `89` Ada). If you swap GPUs later, run **`make rebuild`** to recompile native kernels without losing models or preferences.
2. **Always preview with `make dry`:** verify `-ot per_layer_token_embd=CPU`, lazy Engram flags, `--n-cpu-moe`, ClassLRU, and Adaptive MTP — and never combine `-rtr` with hybrid CUDA K-quants in `ik_llama.cpp`.
3. **Lock a deterministic quality suite first:** run `make quality` and `make quality-code` on the baseline before tuning.
4. **Change one variable at a time** (quantization, KV type, ClassLRU budget, `cpu-share`, Adaptive MTP `p_min`).
5. **Always compare all 3 axes together:** `prefill tok/s`, `decode tok/s`, and **verified quality / coding PASS rate**.

---

## 4. Safety Checklist Before Publishing a Fork

- Never commit `.gguf`, `.safetensors`, or `.bin` weights (blocked by `.gitignore` and `.githooks/`).
- Never commit `.env` or API tokens (`HF_TOKEN`, etc.).
- Activate repository hooks via `make install-hooks` and run `make privacy-check` before every push.
