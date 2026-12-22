#!/usr/bin/env python3
"""
qwen4-turing-lab — Safe Launcher & Flag Guardrails (ik_llama.cpp / llama.cpp)

Objetivo: evitar CUDA OOM, flags quebradas entre forks e armadilhas conhecidas
(como carregar o Engram de 11.5 GB na VRAM ou combinar `-rtr` com CUDA hibrido).

Uso tipico:
  make run-dry                          # Simula, explica cada flag e mostra o comando
  make run MODEL=models/<shard1>.gguf   # Sobe llama-server com guardrails ativos
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Reaproveita deteccao de hardware sanitizada do doctor.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from doctor import (  # noqa: E402
    QUANT_PROFILES,
    CPUInfo,
    GPUInfo,
    MemoryInfo,
    StorageInfo,
    default_metal_ctx,
    detect_cpu,
    detect_gpu,
    detect_memory,
    detect_storage,
)
import platform_utils as pu  # noqa: E402


QWEN4_TOTAL_LAYERS = 40


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    # 1) Se algum servico aceita conexao TCP, a porta esta realmente ocupada
    #    (inclusive servicos abertos com SO_REUSEPORT).
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as c:
            c.settimeout(0.2)
            if c.connect_ex((probe_host, port)) == 0:
                return False
    except OSError:
        pass

    # 2) Testa bind com SO_REUSEADDR + SO_REUSEPORT (mesmas opcoes do cpp-httplib no Linux)
    #    para nao disparar falso positivo durante os 60s de TIME-WAIT apos restart do llama-server.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(preferred: int, host: str = "127.0.0.1", max_tries: int = 50) -> int:
    for p in range(preferred, preferred + max_tries):
        if is_port_free(p, host):
            return p
    return preferred


def detect_built_cuda_arch(engine_dir: Path = Path("third_party/ik_llama.cpp")) -> Optional[str]:
    """Detecta CUDA_ARCH compilado lendo build/.built_cuda_arch ou CMakeCache.txt."""
    build_dir = engine_dir / "build"
    if not build_dir.exists():
        return None
    stamp = build_dir / ".built_cuda_arch"
    if stamp.exists():
        try:
            val = stamp.read_text(encoding="utf-8").strip()
            if val:
                return val
        except OSError:
            pass
    cache = build_dir / "CMakeCache.txt"
    if cache.exists():
        try:
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r"^CMAKE_CUDA_ARCHITECTURES(?::[A-Za-z0-9_]+)?=(.+)$", line.strip())
                if m:
                    val = m.group(1).strip()
                    if val:
                        return val
        except OSError:
            pass
    return None


def check_cuda_arch_mismatch(
    gpu: GPUInfo, engine_dir: Path = Path("third_party/ik_llama.cpp")
) -> Optional[str]:
    """Retorna aviso explicito se o binario CUDA foi compilado para outra arquitetura SM."""
    if not gpu.detected or gpu.backend != "cuda":
        return None
    if gpu.compute_cap in ("N/A", "0.0", "metal", ""):
        return None
    current_arch = gpu.compute_cap.replace(".", "").strip()
    built_arch = detect_built_cuda_arch(engine_dir)
    if not built_arch:
        return None
    built_list = [a.strip() for a in re.split(r"[;,]", built_arch) if a.strip()]
    if current_arch in built_list:
        return None
    return (
        f"Binario compilado para sm_{built_arch}, mas a GPU ativa ({gpu.name}) e sm_{current_arch}. "
        "Rode `make rebuild` para compilar kernels nativos (Tensor Cores/BF16) sem JIT."
    )


def preferred_engine_for_gpu(gpu: Optional[GPUInfo]) -> str:
    """
    Seleciona o motor padrao ideal para a GPU ativa:
      - macOS / Metal           -> llama.cpp (mainline)
      - Linux/CUDA SM >= 8.0    -> llama.cpp (mainline: -ub 2048 prefill 3x+, -1.25 GB VRAM, LCP prefix cache + ClassLRU)
      - Linux/CUDA SM < 8.0/CPU -> ik_llama.cpp (patch Turing SM 7.5 + -ictk q8_0 + 6 GB VRAM tuning)
    """
    if pu.is_macos() or (gpu is not None and gpu.backend == "metal"):
        return "llama.cpp"
    if gpu is not None and gpu.detected and gpu.backend == "cuda":
        cap = (gpu.compute_cap or "").strip()
        try:
            if float(cap) >= 8.0:
                return "llama.cpp"
        except ValueError:
            pass
    return "ik_llama.cpp"


def resolve_ubatch_size(gpu: GPUInfo, engine_kind: str, qwen4: bool) -> int:
    """
    No llama.cpp mainline em GPUs CUDA > 8.5 GB (com folga >= 8 GB livres), `-ub 2048 -b 2048`
    eleva o prefill de 32K-192K de ~288-450 para ~884-950 tok/s (+2x-3x) custando ~0.65 GiB de compute buffer.
    """
    if engine_kind == "llama.cpp" and qwen4 and gpu.detected and gpu.backend == "cuda":
        if gpu.vram_gb > 8.5 and gpu.vram_free_gb >= 8.0:
            return 2048
    return 0


def find_binary(
    mode: str,
    explicit_bin: Optional[str],
    preferred_engine: Optional[str] = None,
    strict_engine: bool = False,
) -> Tuple[Optional[str], str]:
    """Localiza o binario e tenta identificar se e ik_llama.cpp ou llama.cpp."""
    target = "llama-server" if mode == "server" else "llama-cli"

    candidates: List[Tuple[Path, str]] = []
    if explicit_bin:
        candidates.append((Path(explicit_bin), "custom"))

    pref = preferred_engine or ("llama.cpp" if pu.is_macos() else "ik_llama.cpp")
    local = [
        (Path("third_party/ik_llama.cpp/build/bin") / target, "ik_llama.cpp"),
        (Path("third_party/llama.cpp/build/bin") / target, "llama.cpp"),
    ]
    if pref == "llama.cpp":
        local.reverse()
    if strict_engine and pref in ("ik_llama.cpp", "llama.cpp"):
        local = [item for item in local if item[1] == pref]
    candidates.extend(local)

    for path, hint in candidates:
        if path.exists() and os.access(path, os.X_OK):
            return str(path), hint

    if not strict_engine:
        found = shutil.which(target)
        if found:
            return found, "path"

    return None, "not-installed"


def inspect_supported_flags(binary: Optional[str]) -> Tuple[Set[str], str]:
    """Le `--help` do binario real para nunca emitir flags inexistentes."""
    if not binary:
        return set(), "unknown"

    try:
        proc = subprocess.run(
            [binary, "--help"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return set(), "unknown"

    flags = set(re.findall(r"(?<!\w)(--?[a-zA-Z0-9][a-zA-Z0-9_-]*)", help_text))

    # Heuristica de identificacao do fork
    if "-rtr" in flags or "-dple" in flags or "--defer-ple" in flags or "-fmoe" in flags:
        engine_kind = "ik_llama.cpp"
    else:
        engine_kind = "llama.cpp"

    return flags, engine_kind


DISPLAY_HEADROOM_GB = 0.85  # Margem extra para monitor/desktop/compositor nao engasgar
VRAM_BLOCK_MARGIN_GB = 0.35  # Abaixo disso: bloqueia boot para evitar CUDA OOM / travar desktop
VRAM_WARN_MARGIN_GB = 0.70  # Entre 0.35 e 0.70 GB: avisa folga apertada (ainda roda sem ClassLRU)
DEFAULT_RAM_HEADROOM_GB = 6.0  # Folga obrigatoria de RAM pro SO/tmux/browser
MOE_CACHE_CPU_SHARE = "0.92"  # Fallback PCIe 3.0 (12 GB/s): mantem 92% dos misses na DDR4
MOE_CACHE_CPU_SHARE_PCIE4 = "0.92"  # Calibrado na RTX 3060 PCIe 4.0 (55.98 vs 55.22 tok/s em 0.75; DDR4 32.6 GB/s > PCIe 4.0 ~24 GB/s)
KV_PROFILE_CHOICES = ("auto", "iq4_nl", "q4_0", "q6_q4", "q8_0", "f16")
CYBER_MODE_CHOICES = ("off", "standby", "on")
CYBER_LORA_DEFAULT_PATH = Path("models/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf")
CYBER_MERGED_DEFAULT_PATH = Path("models/Qwen4-35B-A3B-Cyber-GGUF/Qwen4-35B-A3B-Cyber-IQ4_XS.gguf")
VISION_MODE_CHOICES = ("auto", "gpu", "cpu", "off")
MMPROJ_DEFAULT_DIR = Path("models/mmproj")
MMPROJ_DEFAULT_PATH = MMPROJ_DEFAULT_DIR / "mmproj-BF16.gguf"
# Medido na RTX 3060 12 GB: mmproj-BF16.gguf (861 MiB) + buffer ViT CUDA (~310 MiB) = ~1.15 GiB (~1.20 GiB seguro)
MMPROJ_VRAM_GB = 1.20
MTP_MODE_CHOICES = ("auto", "on", "off")
MTP_DEFAULT_N_MAX = 3
MTP_DEFAULT_P_MIN = "0.00"
MTP_DEFAULT_SAMPLING = "probabilistic"
MTP_DEFAULT_DRAFT_UBATCH = 32
KV_OFFLOAD_MODE_CHOICES = ("auto", "on", "off")
KV_OFFLOAD_DEFAULT_DIR = Path("results/.kv_offload")
KV_OFFLOAD_MIN_CTX = 262144  # >= 256K: libera ~2.2-2.5 GiB VRAM p/ ClassLRU e destrava 384K-500K
KV_OFFLOAD_MIN_RAM_GB = 24.0


def detect_gguf_mtp_head(model_path: Path, max_scan_bytes: int = 24 * 1024 * 1024) -> bool:
    """Detecta se o GGUF contem a cabeca embutida NextN/MTP (nextn.eh_proj.weight) em <15 ms (stdlib puro)."""
    try:
        if not model_path.is_file():
            return False
        needle = b"nextn.eh_proj.weight"
        overlap = len(needle) - 1
        prev_tail = b""
        remaining = max_scan_bytes
        with model_path.open("rb") as fh:
            while remaining > 0:
                chunk = fh.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                if needle in (prev_tail + chunk):
                    return True
                prev_tail = chunk[-overlap:] if len(chunk) >= overlap else (prev_tail + chunk)[-overlap:]
                remaining -= len(chunk)
    except OSError:
        return False
    return False


def resolve_kv_offload_config(
    gpu: GPUInfo,
    mem: MemoryInfo,
    ctx_size: int,
    engine_kind: str,
    supported_flags: Set[str],
    kv_offload_mode: str = "auto",
    kv_offload_dir: str = "",
    qwen4: bool = True,
) -> Tuple[bool, Optional[Path], str, Optional[str], Optional[str]]:
    """
    Resolve (enabled, offload_dir, effective_mode, warning_msg, error_msg) para --kv-offload-dir (PR #34174).
    Move o K/V das 10 camadas QSA esparsas do Qwen4 para arquivo mapeado em RAM/page-cache, mantendo o indexer
    e os 30 estados Gated DeltaNet na VRAM (~-2.2 a -2.5 GiB em 256K+, destravando 384K-500K em 12 GB).
    """
    mode = (kv_offload_mode or "auto").strip().lower()
    if mode == "off" or not qwen4:
        return False, None, "off", None, None

    dir_path = Path(kv_offload_dir.strip()) if kv_offload_dir.strip() else KV_OFFLOAD_DEFAULT_DIR
    simulated = len(supported_flags) == 0
    has_flag_support = simulated or ("--kv-offload-dir" in supported_flags)

    if mode == "on":
        if engine_kind != "llama.cpp":
            return False, None, "off", None, "--kv-offload on requer mainline llama.cpp (PR #34174)."
        if os.name == "nt":
            return False, None, "off", None, "--kv-offload-dir e suportado apenas no Linux e macOS."
        if not has_flag_support:
            return (
                False,
                None,
                "off",
                None,
                "Binario llama.cpp atual nao suporta --kv-offload-dir. Rode `make rebuild` para atualizar.",
            )
        return True, dir_path, "on", None, None

    # Modo 'auto': ativa em mainline llama.cpp + CUDA + >=256K + >=24 GB RAM (nunca em Metal unificado)
    if (
        engine_kind == "llama.cpp"
        and gpu.detected
        and gpu.backend == "cuda"
        and os.name != "nt"
        and ctx_size >= KV_OFFLOAD_MIN_CTX
        and mem.ram_total_gb >= KV_OFFLOAD_MIN_RAM_GB
    ):
        if has_flag_support:
            return True, dir_path, "auto-on", None, None
        return (
            False,
            None,
            "off",
            "Binario llama.cpp atual sem --kv-offload-dir (PR #34174): rode `make rebuild` para liberar ~2.5 GiB em 256K+ e destravar 384K-500K.",
            None,
        )
    return False, None, "off", None, None


def estimate_mtp_vram_gb(
    ctx_size: int,
    draft_ubatch: int = MTP_DEFAULT_DRAFT_UBATCH,
    kv_offload: bool = False,
) -> float:
    """
    Estima VRAM extra do built-in draft-mtp (Qwen4 blk.40 + KV q8_0 + compute draft) no mainline llama.cpp.
    Calibrado na RTX 3060 12 GB:
      - Com --spec-draft-n-ubatch 32: compute draft cai de 627-1603 MiB para 87-331 MiB:
        * VRAM KV: ~1.00 GiB (128K) / ~1.30 GiB (256K)
        * --kv-offload-dir (blk.40 KV tambem vai p/ mmap): ~0.96 GiB (256K) / ~1.09 GiB (384K) / ~1.21 GiB (500K)
      - Sem --spec-draft-n-ubatch (binario legado): ~1.40 GiB (128K) / ~1.95 GiB (256K).
    """
    scale = max(1, ctx_size) / 131072.0
    if 0 < draft_ubatch <= 64:
        if kv_offload:
            return round(0.70 + 0.13 * scale, 2)
        return round(0.70 + 0.30 * scale, 2)
    return round(0.85 + 0.55 * scale, 2)


def resolve_mtp_config(
    gpu: GPUInfo,
    ctx_size: int,
    kv_profile: str,
    n_cpu_moe: int,
    backbone_gb: float,
    engine_kind: str,
    ubatch_size: int,
    has_mtp_head: bool,
    mtp_mode: str = "auto",
    qwen4: bool = True,
    cyber_mode: str = "off",
    base_extra_core_gb: float = 0.0,
    kv_offload: bool = False,
    draft_ubatch: int = MTP_DEFAULT_DRAFT_UBATCH,
) -> Tuple[bool, float, str, Optional[str]]:
    """
    Resolve (mtp_enabled, mtp_vram_gb, effective_mode, error_msg) para Adaptive MTP no mainline llama.cpp.
    - 'auto': ativa draft-mtp (n_max=3, probabilistic, p_min=0.00, --spec-draft-n-ubatch 32, KV q8_0)
      apenas no mainline llama.cpp + CUDA > 8.5 GB + Qwen4 com blk.40 nextn presente + folga confortavel
      (>= DISPLAY_HEADROOM + 1.50 GiB p/ ClassLRU).
    - 'on'  : forca Adaptive MTP (retorna error_msg se GGUF nao tiver blk.40 ou engine nao suportar).
    - 'off' : desativa MTP, devolvendo 100% da VRAM extra ao ClassLRU.
    """
    mode = (mtp_mode or "auto").strip().lower()
    if mode == "off" or not qwen4:
        return False, 0.0, "off", None

    mtp_vram = (
        estimate_mtp_vram_gb(ctx_size, draft_ubatch=draft_ubatch, kv_offload=kv_offload)
        if (gpu.detected and gpu.backend == "cuda")
        else 0.0
    )

    if mode == "on":
        if engine_kind != "llama.cpp":
            return (
                False,
                0.0,
                "off",
                "Adaptive MTP (--mtp on) requer mainline llama.cpp (no ik_llama.cpp o ganho medido foi apenas +2.4%).",
            )
        if not has_mtp_head:
            return (
                False,
                0.0,
                "off",
                "Modelo GGUF selecionado nao contem tensores NextN/MTP (nextn.eh_proj.weight) — desative com --mtp off.",
            )
        return True, mtp_vram, "on", None

    # Modo 'auto'
    if engine_kind != "llama.cpp" or not has_mtp_head or cyber_mode == "on":
        return False, 0.0, "off", None
    if not gpu.detected or gpu.backend != "cuda" or gpu.vram_gb <= 8.5:
        return False, 0.0, "off", None

    ubatch_extra_gb = 0.65 if ubatch_size >= 2048 else 0.0
    base_gb = (2.70 if ctx_size >= 131072 else 2.60) + ubatch_extra_gb + max(0.0, base_extra_core_gb)
    est_kv = estimate_kv_cache_gb(
        ctx_size,
        gpu.vram_gb,
        kv_profile=kv_profile,
        backend=gpu.backend,
        has_ictk=False,
        kv_offload=kv_offload,
    )
    static_moe_gb = estimate_static_moe_gb(n_cpu_moe, backbone_gb)
    spare_after_mtp = gpu.vram_free_gb - (base_gb + static_moe_gb + est_kv + mtp_vram)
    # Garante pelo menos ~1.50 GiB livres para ClassLRU alem da reserva do monitor
    if spare_after_mtp >= DISPLAY_HEADROOM_GB + 1.50:
        return True, mtp_vram, "auto-on", None
    return False, 0.0, "off", None


def find_mmproj_path(
    model_path: Path,
    qwen4: bool,
    explicit_mmproj: str = "",
    default_dir: Path = MMPROJ_DEFAULT_DIR,
) -> Optional[Path]:
    """Localiza mmproj GGUF para visao multimodal (pasta do modelo ou models/mmproj/ para Qwen4)."""
    if explicit_mmproj.strip():
        return Path(explicit_mmproj.strip())

    def _pick_from_dir(directory: Path) -> Optional[Path]:
        if not directory.is_dir():
            return None
        matches = sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() == ".gguf" and "mmproj" in p.name.lower()
        )
        if not matches:
            return None
        for pref in ("bf16", "f16"):
            for p in matches:
                if pref in p.name.lower():
                    return p
        return matches[0]

    local_hit = _pick_from_dir(model_path.parent)
    if local_hit is not None:
        return local_hit
    if qwen4:
        return _pick_from_dir(default_dir)
    return None


def resolve_vision_config(
    gpu: GPUInfo,
    ctx_size: int,
    kv_profile: str,
    n_cpu_moe: int,
    backbone_gb: float,
    engine_kind: str,
    ubatch_size: int,
    mmproj_path: Optional[Path],
    vision_mode: str = "auto",
    qwen4: bool = True,
    base_extra_core_gb: float = 0.0,
    kv_offload: bool = False,
) -> Tuple[Optional[Path], bool, float, str]:
    """
    Resolve (effective_mmproj_path, offload_to_gpu, mmproj_vram_gb, effective_mode).
    - 'auto': GPU em placas > 8.5 GB quando sobrar folga confortavel (>= DISPLAY_HEADROOM + 0.35 GB),
      senao CPU (--no-mmproj-offload, 0 MiB de VRAM, seguro em 6 GB / VRAM apertada).
    - 'gpu' : forca ViT na GPU (~1.20 GiB VRAM em CUDA; 5x mais rapido em screenshots HD).
    - 'cpu' : forca ViT na CPU (--no-mmproj-offload, 0 MiB de VRAM).
    - 'off' : desativa visao mesmo com mmproj baixado.
    """
    mode = (vision_mode or "auto").strip().lower()
    if mode == "off" or mmproj_path is None:
        return None, False, 0.0, "off"
    if mode == "cpu" or not gpu.detected:
        return mmproj_path, False, 0.0, "cpu"
    if mode == "gpu":
        vram_cost = MMPROJ_VRAM_GB if gpu.backend == "cuda" else 0.0
        return mmproj_path, True, vram_cost, "gpu"

    # Modo 'auto'
    if gpu.backend == "metal":
        return mmproj_path, True, 0.0, "gpu"
    if gpu.backend == "cuda" and gpu.vram_gb > 8.5:
        has_ictk = engine_kind == "ik_llama.cpp"
        ubatch_extra_gb = 0.65 if (engine_kind == "llama.cpp" and ubatch_size >= 2048) else 0.0
        if qwen4:
            base_gb = (2.70 if ctx_size >= 131072 else 2.60) + ubatch_extra_gb + max(0.0, base_extra_core_gb)
            est_kv = estimate_kv_cache_gb(
                ctx_size,
                gpu.vram_gb,
                kv_profile=kv_profile,
                backend=gpu.backend,
                has_ictk=has_ictk,
                kv_offload=kv_offload,
            )
            static_moe_gb = estimate_static_moe_gb(n_cpu_moe, backbone_gb)
            spare_after_mmproj = gpu.vram_free_gb - (base_gb + static_moe_gb + est_kv + MMPROJ_VRAM_GB)
        else:
            spare_after_mmproj = gpu.vram_free_gb - (backbone_gb + 1.0 + MMPROJ_VRAM_GB)
        if spare_after_mmproj >= DISPLAY_HEADROOM_GB + 0.35:
            return mmproj_path, True, MMPROJ_VRAM_GB, "gpu"
    return mmproj_path, False, 0.0, "cpu"


def resolve_cyber_model_and_mode(
    explicit_model: str,
    cyber_mode: str,
    default_model: Path,
    merged_path: Path = CYBER_MERGED_DEFAULT_PATH,
) -> Tuple[Path, str, bool]:
    """
    Resolve (model_path, effective_lora_mode, using_merged_cyber).
    Quando --cyber-mode on (sem --model explicito) e o GGUF merged estiver baixado,
    usa o GGUF merged em velocidade total (sem --lora). Caso contrario, usa o LoRA de 71 MB.
    """
    if explicit_model:
        return Path(explicit_model), cyber_mode, False
    if cyber_mode == "on" and merged_path.exists():
        return merged_path, "off", True
    return default_model, cyber_mode, False


METAL_OS_HEADROOM_GB = 1.0  # Margem no working set Metal p/ WindowServer/apps
QWEN4_CORE_GB = 2.85  # Atencao DeltaNet/QSA + shared experts + compute buffer (~2.85 GiB medidos)


def resolve_kv_types(
    ctx_size: int,
    vram_gb: float,
    kv_profile: str = "auto",
    backend: str = "cuda",
    qwen4: bool = True,
) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    """
    Resolve (type_k, type_v, indexer_type_k, resumo) para Qwen4 (30x DeltaNet + 10x QSA) ou GGUF generico.
    - Linux/CUDA + Qwen4: mantem o indexer QSA em Q8_0 (-ictk q8_0, -188 MiB em 128k sem perda de recall);
      em GPUs <= 8.5 GB e ctx >= 128k, 'auto' usa iq4_nl + ictk q8_0 (validado 6/6 em 66k tokens).
    - macOS/Metal: usa Q8_0 >= 32k ate 24 GB de working set (llama.cpp mainline, sem -ictk).
    - Modelos genericos (nao-Qwen4): nunca emite -ictk; em 'auto' usa Q8_0 apenas em contextos longos.
    """
    prof = (kv_profile or "auto").strip().lower()
    idx_type = "q8_0" if (qwen4 and backend != "metal") else None
    if prof == "f16":
        return None, None, None, "f16"
    if prof == "q8_0":
        return "q8_0", "q8_0", idx_type, "q8_0 + ictk q8_0" if idx_type else "q8_0"
    if prof == "q6_q4":
        return "q6_0", "q4_0", idx_type, "q6_0/q4_0 + ictk q8_0" if idx_type else "q6_0/q4_0"
    if prof == "q4_0":
        return "q4_0", "q4_0", idx_type, "q4_0 + ictk q8_0" if idx_type else "q4_0"
    if prof == "iq4_nl":
        return "iq4_nl", "iq4_nl", idx_type, "iq4_nl + ictk q8_0" if idx_type else "iq4_nl"

    # Modo 'auto'
    if backend == "metal":
        if ctx_size >= 32768 and vram_gb <= 24.0:
            return "q8_0", "q8_0", None, "q8_0 (auto Metal >=32k)"
        return None, None, None, "f16"

    if not qwen4:
        if ctx_size >= 32768 and vram_gb <= 8.5:
            return "q8_0", "q8_0", None, "q8_0 (auto generico >=32k)"
        return None, None, None, "f16"

    # Modo 'auto' calibrado empiricamente no laboratorio (Qwen4 + CUDA)
    if vram_gb <= 8.5:
        if ctx_size >= 131072:
            return "iq4_nl", "iq4_nl", "q8_0", "iq4_nl + ictk q8_0 (auto >=128k)"
        if ctx_size >= 65536:
            return "q8_0", "q8_0", "q8_0", "q8_0 + ictk q8_0 (auto 64k)"
        if ctx_size >= 32768:
            return None, None, "q8_0", "f16 + ictk q8_0 (auto 32k)"
        return None, None, None, "f16"

    if ctx_size >= 131072:
        return "q8_0", "q8_0", "q8_0", "q8_0 + ictk q8_0 (auto >=128k)"
    return None, None, None, "f16"


def estimate_kv_cache_gb(
    ctx_size: int,
    vram_gb: float,
    kv_profile: str = "auto",
    backend: str = "cuda",
    has_ictk: bool = True,
    kv_offload: bool = False,
) -> float:
    """Estima footprint real (GiB) na VRAM do KV + indexer QSA + estado fixo DeltaNet."""
    # 30 camadas Gated DeltaNet fixas: ~63 MiB (0.062 GiB)
    fixed_deltanet_gb = 0.062
    scale = max(1, ctx_size) / 131072.0

    if kv_offload:
        # --kv-offload-dir (PR #34174): os 10 K/V QSA vao p/ arquivo mmap em RAM;
        # permanecem na VRAM apenas o indexer QSA (0.332 GiB / 128K medido: 680 MiB @ 256K,
        # 1020 MiB @ 384K, 1328 MiB @ 500K) + crescimento do compute buffer QSA acima de 128K (+0.55 GiB / 128K).
        idx_gb = scale * 0.332
        extra_compute_gb = max(0.0, scale - 1.0) * 0.55
        return round(fixed_deltanet_gb + idx_gb + extra_compute_gb, 2)

    ctk, ctv, ictk, _ = resolve_kv_types(ctx_size, vram_gb, kv_profile=kv_profile, backend=backend, qwen4=True)

    # Tamanho medido por 131072 tokens para cada tensor (K ou V) das 10 camadas QSA
    per_128k_half = {
        None: 1.331,      # f16 (~1363 MiB por K ou V)
        "f16": 1.331,
        "q8_0": 0.665,    # 681.33 MiB medidos
        "q6_0": 0.509,    # 521.02 MiB medidos
        "q5_0": 0.431,
        "q4_0": 0.352,    # 360.70 MiB medidos
        "iq4_nl": 0.352,  # 360.70 MiB medidos
    }
    # Indexer QSA (cache_kr + cache_kp) por 131072 tokens: f16 = 400.78 MiB, q8_0 = 212.92 MiB (ik_llama -ictk)
    per_128k_idx = 0.208 if (has_ictk and ictk == "q8_0") else 0.391

    per_128k_total = per_128k_half.get(ctk, 0.665) + per_128k_half.get(ctv, 0.665) + per_128k_idx
    return round(fixed_deltanet_gb + scale * per_128k_total, 2)


def estimate_static_moe_gb(n_cpu_moe: int, backbone_gb: float = 21.5) -> float:
    """Estima VRAM ocupada por camadas MoE fixadas estaticamente na GPU (40 - n_cpu_moe)."""
    clamped = max(0, min(QWEN4_TOTAL_LAYERS, int(n_cpu_moe)))
    gpu_moe_layers = max(0, QWEN4_TOTAL_LAYERS - clamped)
    if gpu_moe_layers == 0:
        return 0.0
    per_layer_gb = max(0.0, backbone_gb - QWEN4_CORE_GB) / float(QWEN4_TOTAL_LAYERS)
    return round(gpu_moe_layers * per_layer_gb, 2)


def resolve_moe_cache_cpu_share(gpu: GPUInfo, override: str = "auto") -> str:
    """Resolve --moe-cache-cpu-share: override explicito [0..1] ou adaptativo por geracao PCIe."""
    raw = (override or "auto").strip().lower()
    if raw in ("", "auto"):
        pcie_gen = int(getattr(gpu, "pcie_gen", 0) or 0)
        return MOE_CACHE_CPU_SHARE_PCIE4 if pcie_gen >= 4 else MOE_CACHE_CPU_SHARE
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Valor invalido para --moe-cache-cpu-share: '{override}' (use 'auto' ou 0.00..1.00)") from exc
    if (not math.isfinite(val)) or val < 0.0 or val > 1.0:
        raise ValueError(f"Valor fora da faixa [0.00, 1.00] para --moe-cache-cpu-share: '{override}'")
    return f"{val:.2f}"


def _parse_cpu_share_arg(value: str) -> str:
    raw = (value or "auto").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Valor invalido para --moe-cache-cpu-share: '{value}' (use 'auto' ou float entre 0.0 e 1.0)"
        ) from exc
    if (not math.isfinite(val)) or val < 0.0 or val > 1.0:
        raise argparse.ArgumentTypeError(
            f"Valor fora da faixa [0.0, 1.0] para --moe-cache-cpu-share: '{value}'"
        )
    return f"{val:.2f}"


def compute_auto_moe_cache_mib(
    gpu: GPUInfo,
    ctx_size: int,
    n_cpu_moe: int,
    safe_vram: bool,
    kv_profile: str = "auto",
    backbone_gb: float = 21.5,
    engine_kind: str = "ik_llama.cpp",
    ubatch_size: int = 0,
    extra_core_gb: float = 0.0,
    kv_offload: bool = False,
) -> int:
    """Calcula orcamento seguro para ClassLRU MoE Cache usando a VRAM livre que sobra apos modelo + camadas fixas + KV + monitor."""
    if not gpu.detected or n_cpu_moe <= 0 or gpu.backend != "cuda":
        # ClassLRU (--moe-cache-mib) e uma feature CUDA (ik_llama.cpp e llama.cpp mainline)
        return 0
    # Medido real na 1660 Super / RTX 3060: ~2.60-2.70 GiB base (+0.65 GiB no mainline com -ub 2048)
    has_ictk = engine_kind == "ik_llama.cpp"
    ubatch_extra_gb = 0.65 if (engine_kind == "llama.cpp" and ubatch_size >= 2048) else 0.0
    base_model_gb = (2.70 if ctx_size >= 131072 else 2.60) + ubatch_extra_gb + max(0.0, extra_core_gb)
    static_moe_gb = estimate_static_moe_gb(n_cpu_moe, backbone_gb)
    kv_gb = estimate_kv_cache_gb(
        ctx_size,
        gpu.vram_gb,
        kv_profile=kv_profile,
        backend=gpu.backend,
        has_ictk=has_ictk,
        kv_offload=kv_offload,
    )
    monitor_margin_gb = (DISPLAY_HEADROOM_GB + 0.45) if safe_vram else (DISPLAY_HEADROOM_GB + 0.15)
    spare_gb = gpu.vram_free_gb - (base_model_gb + static_moe_gb + kv_gb + monitor_margin_gb)
    if spare_gb < 0.35:
        return 0
    # Arredonda para baixo em multiplos de 128 MiB (limite seguro p/ nao encostar no monitor)
    mib = int((spare_gb * 1024) // 128) * 128
    return max(0, min(mib, 16384))


def supports_systemd_memory_cap() -> bool:
    if not pu.is_linux() or not shutil.which("systemd-run"):
        return False
    try:
        proc = subprocess.run(
            ["systemd-run", "--user", "--scope", "-p", "MemoryMax=1G", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=4,
        )
        return proc.returncode == 0
    except Exception:
        return False


def is_qwen4_model(model_path: Path) -> bool:
    """True para o Qwen4-35B-A3B (MoE + Engram). Outros GGUFs rodam em modo generico."""
    return "qwen4" in model_path.name.lower()


def quant_backbone_gb(model_path: Path) -> float:
    """Tamanho do backbone: arquivo real se existir (no Qwen4 o shard 1; o ultimo e o Engram), senao tabela do doctor."""
    try:
        if model_path.exists() and ("-00001-of-" in model_path.name or not is_qwen4_model(model_path)):
            return round(model_path.stat().st_size / (1024**3), 2)
    except OSError:
        pass
    if not is_qwen4_model(model_path):
        return 0.0  # desconhecido (arquivo ainda nao baixado)
    name = model_path.name
    for prof in QUANT_PROFILES:
        if prof["name"].split()[0] in name:
            return float(prof["backbone_gb"])
    return 21.5


def compute_metal_budget(
    gpu: GPUInfo, mem: MemoryInfo, safe_vram: bool, backbone_gb: float, ctx_hint: int
) -> Dict[str, object]:
    """
    Apple Silicon: tudo vive na memoria unificada, mas o Metal so pode alocar o working set
    (~2/3 da RAM). Coloca atencao+shared+o maximo de experts no Metal e manda o resto dos
    experts para a CPU (--n-cpu-moe), que le os mesmos bytes via mmap sem copiar.
    """
    ctx_size = ctx_hint if ctx_hint > 0 else default_metal_ctx(mem.ram_total_gb)
    headroom = METAL_OS_HEADROOM_GB + (0.5 if safe_vram else 0.0)
    # O que o Metal pode usar sem brigar com o macOS (working set e RAM fisica menos ~3 GB)
    usable = round(max(0.0, min(gpu.vram_gb, mem.ram_total_gb - 3.0) - headroom), 2)
    kv_gb = estimate_kv_cache_gb(ctx_size, gpu.vram_gb, kv_profile="auto", backend="metal")
    experts_gb = max(0.1, backbone_gb - QWEN4_CORE_GB)
    room = usable - QWEN4_CORE_GB - kv_gb

    if room >= experts_gb:
        n_cpu_moe = 0
        profile = f"Apple Silicon: backbone inteiro no Metal (~{usable:.1f} GB uteis); Engram no SSD"
    elif room <= 0.3:
        n_cpu_moe = QWEN4_TOTAL_LAYERS
        profile = f"Apple Silicon apertado: atencao+shared no Metal, todos os experts na CPU; Engram no SSD"
    else:
        n_cpu_moe = min(QWEN4_TOTAL_LAYERS, math.ceil(QWEN4_TOTAL_LAYERS * (1.0 - room / experts_gb)))
        profile = (
            f"Apple Silicon: atencao+shared+{QWEN4_TOTAL_LAYERS - n_cpu_moe} camadas de experts no Metal, "
            f"{n_cpu_moe} na CPU; Engram no SSD"
        )
    if backbone_gb > mem.ram_total_gb - 3.0:
        profile += " | backbone > RAM: experts paginados do SSD (lento)"

    return {
        "ngl": 99,
        "n_cpu_moe": n_cpu_moe,
        "ctx_size": ctx_size,
        "usable_vram_gb": usable,
        "profile": profile,
    }


def compute_generic_budget(
    gpu: GPUInfo, mem: MemoryInfo, safe_vram: bool, model_gb: float, ctx_hint: int
) -> Dict[str, object]:
    """
    Modelo denso/qualquer GGUF que nao e o Qwen4: sem experts nem Engram para mover.
    Tudo na GPU (-ngl 99) quando cabe; senao avisa e sugere --ngl menor.
    """
    if gpu.backend == "metal":
        ctx_size = ctx_hint if ctx_hint > 0 else min(32768, default_metal_ctx(mem.ram_total_gb) * 2)
        usable = round(max(0.0, min(gpu.vram_gb, mem.ram_total_gb - 3.0) - METAL_OS_HEADROOM_GB), 2)
    elif gpu.detected:
        ctx_size = ctx_hint if ctx_hint > 0 else 16384
        usable = round(max(0.0, gpu.vram_free_gb - DISPLAY_HEADROOM_GB - (0.45 if safe_vram else 0.0)), 2)
    else:
        return {
            "ngl": 0,
            "n_cpu_moe": 0,
            "ctx_size": ctx_hint if ctx_hint > 0 else 8192,
            "usable_vram_gb": 0.0,
            "profile": "Modelo generico em CPU-only",
        }
    if model_gb <= 0:
        fits = "tamanho desconhecido (baixe o arquivo para o calculo exato)"
    elif model_gb + 1.0 <= usable:
        fits = f"cabe inteiro na GPU ({model_gb:.1f} GB de ~{usable:.1f} GB uteis)"
    else:
        fits = f"NAO cabe inteiro na GPU ({model_gb:.1f} GB vs ~{usable:.1f} GB uteis) — use --ngl menor ou um quant menor"
    return {
        "ngl": 99,
        "n_cpu_moe": 0,
        "ctx_size": ctx_size,
        "usable_vram_gb": usable,
        "profile": f"Modelo generico (sem MoE/Engram do Qwen4): {fits}",
    }


def compute_safe_budget(
    gpu: GPUInfo,
    mem: MemoryInfo,
    safe_vram: bool,
    backbone_gb: float = 21.5,
    ctx_hint: int = 0,
    qwen4: bool = True,
    prefer_classlru: bool = True,
) -> Dict[str, object]:
    """Calcula distribuicao segura usando VRAM LIVRE real (preservando saida de video)."""
    if not qwen4:
        return compute_generic_budget(gpu, mem, safe_vram, backbone_gb, ctx_hint)
    if gpu.backend == "metal":
        return compute_metal_budget(gpu, mem, safe_vram, backbone_gb, ctx_hint)
    if not gpu.detected or gpu.vram_free_gb < 2.5:
        return {
            "ngl": 0,
            "n_cpu_moe": QWEN4_TOTAL_LAYERS,
            "ctx_size": 4096,
            "usable_vram_gb": 0.0,
            "profile": "CPU-only (sem GPU ou VRAM livre insuficiente para manter desktop fluido)",
        }

    headroom = DISPLAY_HEADROOM_GB + (0.45 if safe_vram else 0.0)
    usable_vram = round(max(0.0, gpu.vram_free_gb - headroom), 2)

    if usable_vram >= 21.0:
        return {
            "ngl": 99,
            "n_cpu_moe": 0,
            "ctx_size": 32768,
            "usable_vram_gb": usable_vram,
            "profile": "High-VRAM: backbone inteiro na GPU; Engram fora da VRAM",
        }
    if usable_vram >= 13.5:
        if prefer_classlru:
            return {
                "ngl": 99,
                "n_cpu_moe": QWEN4_TOTAL_LAYERS,
                "ctx_size": 65536 if safe_vram else 131072,
                "usable_vram_gb": usable_vram,
                "profile": "Mid-High VRAM (~16 GB): atencao + ClassLRU dinamico (40 camadas) + folga p/ video",
            }
        return {
            "ngl": 99,
            "n_cpu_moe": 20 if safe_vram else 16,
            "ctx_size": 16384,
            "usable_vram_gb": usable_vram,
            "profile": "Mid-High VRAM (~16 GB): metade+ dos experts na GPU + folga p/ video",
        }
    if usable_vram >= 9.5:
        if prefer_classlru:
            return {
                "ngl": 99,
                "n_cpu_moe": QWEN4_TOTAL_LAYERS,
                "ctx_size": 65536 if safe_vram else 131072,
                "usable_vram_gb": usable_vram,
                "profile": "Mid VRAM (~12 GB): atencao + ClassLRU dinamico (40 camadas) + folga p/ video",
            }
        return {
            "ngl": 99,
            "n_cpu_moe": 30 if safe_vram else 26,
            "ctx_size": 16384,
            "usable_vram_gb": usable_vram,
            "profile": "Mid VRAM (~12 GB): atencao + bloco de experts na GPU + folga p/ video",
        }
    if usable_vram >= 6.0:
        if prefer_classlru:
            return {
                "ngl": 99,
                "n_cpu_moe": QWEN4_TOTAL_LAYERS,
                "ctx_size": 32768 if safe_vram else 65536,
                "usable_vram_gb": usable_vram,
                "profile": "Compact VRAM (~8 GB): atencao/DeltaNet + ClassLRU dinamico (40 camadas); experts na RAM",
            }
        return {
            "ngl": 99,
            "n_cpu_moe": 36 if safe_vram else 34,
            "ctx_size": 8192,
            "usable_vram_gb": usable_vram,
            "profile": "Compact VRAM (~8 GB): atencao/DeltaNet + shared na GPU, experts na RAM",
        }

    # ~3.0 GB a 5.9 GB livres uteis (inclui GTX 1660 Super 6 GB com monitor ligado!)
    # Com Gated DeltaNet (30/40 camadas de estado fixo), 32k de contexto usa apenas ~809 MiB de KV
    # e deixa >2.0 GB de VRAM livres pro monitor (total ~3.6 GB usados de 6.0 GB)!
    return {
        "ngl": 99,
        "n_cpu_moe": QWEN4_TOTAL_LAYERS,
        "ctx_size": 8192 if (safe_vram or usable_vram < 3.6) else 32768,
        "usable_vram_gb": usable_vram,
        "profile": "6 GB VRAM c/ Monitor (Turing): atencao DeltaNet/QSA + shared na GPU (32k ctx); routed experts na RAM; Engram no NVMe",
    }


def check_vram_fit(
    gpu: GPUInfo,
    ctx_size: int,
    kv_profile: str = "auto",
    n_cpu_moe: int = QWEN4_TOTAL_LAYERS,
    backbone_gb: float = 21.5,
    qwen4: bool = True,
    has_ictk: bool = True,
    ubatch_size: int = 0,
    extra_core_gb: float = 0.0,
    kv_offload: bool = False,
) -> Tuple[str, float, float, str]:
    """
    Verifica se o contexto + KV + camadas estaticas cabem na VRAM livre atual (com apps paralelos).
    Retorna (status, required_gb, spare_gb, message):
      - 'ok'    : spare_gb >= VRAM_WARN_MARGIN_GB (0.70 GB)
      - 'warn'  : VRAM_BLOCK_MARGIN_GB <= spare_gb < VRAM_WARN_MARGIN_GB
      - 'block' : spare_gb < VRAM_BLOCK_MARGIN_GB (risco real de CUDA OOM / travar desktop)
    """
    if (not qwen4) or (not gpu.detected) or gpu.backend != "cuda":
        return "ok", 0.0, gpu.vram_free_gb, ""
    ubatch_extra_gb = 0.65 if ((not has_ictk) and ubatch_size >= 2048) else 0.0
    base_model_gb = (2.70 if ctx_size >= 131072 else 2.60) + ubatch_extra_gb + max(0.0, extra_core_gb)
    est_kv = estimate_kv_cache_gb(
        ctx_size,
        gpu.vram_gb,
        kv_profile=kv_profile,
        backend=gpu.backend,
        has_ictk=has_ictk,
        kv_offload=kv_offload,
    )
    static_moe_gb = estimate_static_moe_gb(n_cpu_moe, backbone_gb)
    required_gb = round(base_model_gb + static_moe_gb + est_kv, 2)
    spare_gb = round(gpu.vram_free_gb - required_gb, 2)
    extra_static = f" + {static_moe_gb:.2f} GB experts fixos" if static_moe_gb > 0 else ""

    if spare_gb < VRAM_BLOCK_MARGIN_GB:
        needed_total = round(required_gb + VRAM_BLOCK_MARGIN_GB, 2)
        msg = (
            f"VRAM livre insuficiente para {ctx_size:,} com KV '{kv_profile}': "
            f"{gpu.vram_free_gb:.2f} GB livres (outros apps usando {gpu.vram_used_gb:.2f} GB), "
            f"mas precisa de ~{needed_total:.2f} GB (~{required_gb:.2f} GB modelo+KV{extra_static} + "
            f"{VRAM_BLOCK_MARGIN_GB:.2f} GB folga display). "
            "Feche apps GPU paralelos, reduza --ctx, use --kv-profile iq4_nl ou passe --allow-unsafe."
        )
        return "block", required_gb, spare_gb, msg

    if spare_gb < VRAM_WARN_MARGIN_GB:
        msg = (
            f"Contexto ({ctx_size:,}) com KV '{kv_profile}' (~{est_kv:.2f} GB{extra_static}) deixa apenas "
            f"~{max(0.0, spare_gb):.2f} GB livres na VRAM para monitor/browser. "
            "Use --kv-profile iq4_nl (ou auto), aumente --ncmoe ou reduza --ctx."
        )
        return "warn", required_gb, spare_gb, msg

    return "ok", required_gb, spare_gb, ""


def check_guardrails(
    gpu: GPUInfo,
    mem: MemoryInfo,
    storage: StorageInfo,
    model_path: Path,
    ctx_size: int,
    kv_profile: str,
    extra_args: List[str],
    allow_unsafe: bool,
    qwen4: bool = True,
    n_cpu_moe: int = QWEN4_TOTAL_LAYERS,
    backbone_gb: float = 21.5,
    engine_kind: str = "ik_llama.cpp",
    ubatch_size: int = 0,
    extra_core_gb: float = 0.0,
    kv_offload: bool = False,
) -> Tuple[List[str], List[str]]:
    """Retorna (warnings, blocking_errors)."""
    warnings: List[str] = []
    errors: List[str] = []

    # 1. Bloqueia -rtr em modo hibrido CUDA com K-quant (armadilha conhecida do ik_llama.cpp)
    if gpu.backend == "cuda" and "-rtr" in extra_args:
        msg = (
            "Flag '-rtr' detectada com GPU ativa: no ik_llama.cpp, '-rtr' em K-quants "
            "pode desativar aceleracao CUDA nas camadas repacked e derrubar o prefill. "
            "Remova '-rtr' ou passe --allow-unsafe se souber exatamente o que esta testando."
        )
        if allow_unsafe:
            warnings.append(msg)
        else:
            errors.append(msg)

    # 2. Alerta se disco for HDD mecanico
    if storage.storage_class == "HDD":
        warnings.append(
            "Armazenamento detectado como HDD mecanico: o streaming do Engram (11.5 GB) "
            "por token ficara muito lento. Prefira NVMe ou SSD SATA."
        )

    # 2b. macOS: nao existe cgroup/choom — sem teto rigido de RAM
    if pu.is_macos():
        warnings.append(
            "macOS nao tem cgroup v2/choom: nao ha teto rigido de RAM para o llama-server. "
            "Feche apps pesados (navegador, IDEs, Docker) e acompanhe a 'Pressao de memoria' no Monitor de Atividade."
        )

    # 3. Contexto alto demais para GPU de 6 GB + aviso se desktop/apps ja ocupam muita VRAM
    if gpu.backend == "cuda" and gpu.vram_used_gb >= 1.2 and gpu.vram_gb <= 8.0:
        warnings.append(
            f"Desktop/apps ja estao consumindo {gpu.vram_used_gb:.2f} GB de VRAM "
            f"(restam {gpu.vram_free_gb:.2f} GB livres). Se notar engasgos no monitor, "
            "feche abas/apps com aceleracao GPU ou use --safe-vram."
        )

    if qwen4 and gpu.backend == "cuda":
        fit_status, _req_gb, _spare_gb, fit_msg = check_vram_fit(
            gpu,
            ctx_size,
            kv_profile=kv_profile,
            n_cpu_moe=n_cpu_moe,
            backbone_gb=backbone_gb,
            qwen4=qwen4,
            has_ictk=(engine_kind == "ik_llama.cpp"),
            ubatch_size=ubatch_size,
            extra_core_gb=extra_core_gb,
            kv_offload=kv_offload,
        )
        if fit_status == "block":
            if allow_unsafe:
                warnings.append(fit_msg)
            else:
                errors.append(fit_msg)
        elif fit_status == "warn":
            warnings.append(fit_msg)

    # 4. Verifica tamanho do arquivo de modelo vs RAM disponivel (quando arquivo existe)
    if model_path.exists() and gpu.unified_memory:
        size_gb = backbone_gb if (qwen4 and "-00001-of-" not in model_path.name) else (model_path.stat().st_size / (1024**3))
        if size_gb > mem.ram_total_gb - 3.0:
            warnings.append(
                f"O backbone '{model_path.name}' tem {size_gb:.1f} GB, mais que a RAM util do Mac "
                f"(~{mem.ram_total_gb - 3.0:.1f} GB): parte dos experts sera lida do SSD a cada token (decode lento, "
                "pressao de memoria alta). Prefira um quant menor ou contexto curto."
            )
        elif size_gb > mem.ram_available_gb:
            warnings.append(
                f"O backbone tem {size_gb:.1f} GB e so ha {mem.ram_available_gb:.1f} GB livres agora: "
                "feche apps pesados antes de subir para evitar swap."
            )
    elif model_path.exists():
        size_gb = backbone_gb if (qwen4 and "-00001-of-" not in model_path.name) else (model_path.stat().st_size / (1024**3))
        headroom = mem.ram_available_gb + max(0.0, gpu.vram_gb - 1.2)
        if size_gb > headroom:
            warnings.append(
                f"O shard '{model_path.name}' tem {size_gb:.1f} GB, acima da memoria livre "
                f"combinada estimada ({headroom:.1f} GB). Feche apps pesados (ex: navegador) "
                "ou use um quant menor (UD-IQ3_XXS / UD-IQ2_XXS) para evitar swap/OOM."
            )

    return warnings, errors


def build_command(
    binary_display: str,
    supported_flags: Set[str],
    engine_kind: str,
    model_path: Path,
    mode: str,
    host: str,
    port: int,
    gpu: GPUInfo,
    cpu: CPUInfo,
    ngl: int,
    n_cpu_moe: int,
    ctx_size: int,
    threads: int,
    moe_cache_mib: int,
    kv_profile: str,
    extra_args: List[str],
    qwen4: bool = True,
    cyber_mode: str = "off",
    cyber_lora_path: Optional[Path] = None,
    moe_cache_cpu_share: str = "auto",
    ubatch_size: int = 0,
    mmproj_path: Optional[Path] = None,
    mmproj_offload: bool = True,
    mtp_enabled: bool = False,
    mtp_n_max: int = MTP_DEFAULT_N_MAX,
    mtp_p_min: str = MTP_DEFAULT_P_MIN,
    mtp_sampling: str = MTP_DEFAULT_SAMPLING,
    mtp_draft_ubatch: int = MTP_DEFAULT_DRAFT_UBATCH,
    kv_offload_dir: Optional[Path] = None,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Monta comando seguro + lista explicativa (flag, motivo)."""
    # Quando o binario ainda nao existe (dry-run), usa conjunto padrao do engine alvo
    simulated = len(supported_flags) == 0

    def has_flag(flag: str) -> bool:
        if not simulated:
            return flag in supported_flags
        if engine_kind == "ik_llama.cpp":
            return flag in {
                "-m",
                "-ngl",
                "-t",
                "-c",
                "-ot",
                "-ncmoe",
                "--n-cpu-moe",
                "-fa",
                "--flash-attn",
                "-ctk",
                "-ctv",
                "-ictk",
                "-dple",
                "-dexp",
                "--moe-cache-mib",
                "--moe-cache-policy",
                "--moe-cache-cpu-share",
                "--lora",
                "--lora-scaled",
                "--lora-init-without-apply",
                "--mmproj",
                "--no-mmproj-offload",
                "--jinja",
                "--alias",
                "--reasoning",
                "--reasoning-budget",
                "--host",
                "--port",
            }
        return flag in {
            "-m",
            "-ngl",
            "-t",
            "-c",
            "-ot",
            "-ncmoe",
            "--n-cpu-moe",
            "-fa",
            "--flash-attn",
            "--load-mode",
            "--lazy-mode",
            "-ctk",
            "-ctv",
            "-ub",
            "-b",
            "--moe-cache-mib",
            "--moe-cache-cpu-share",
            "--spec-type",
            "--spec-draft-n-max",
            "--spec-draft-p-min",
            "--spec-draft-sampling",
            "--spec-draft-n-ubatch",
            "--spec-draft-type-k",
            "--spec-draft-type-v",
            "--kv-offload-dir",
            "--lora",
            "--lora-scaled",
            "--lora-init-without-apply",
            "--mmproj",
            "--no-mmproj-offload",
            "--jinja",
            "--alias",
            "--reasoning",
            "--host",
            "--port",
        }

    cmd: List[str] = [binary_display]
    explanations: List[Tuple[str, str]] = []

    cmd.extend(["-m", str(model_path)])
    explanations.append(
        ("-m <modelo.gguf>", "Shard principal do Qwen4-35B-A3B (o 2o shard Engram e carregado automaticamente na mesma pasta)."
         if qwen4 else f"Modelo GGUF generico: {model_path.name}.")
    )

    if mode == "server":
        cmd.extend(["--host", host, "--port", str(port)])
        explanations.append(
            (f"--host {host} --port {port}", "Expoe API OpenAI-compatible localmente (usada pelo `make quality-check` e OpenCode/Cline).")
        )
        already_alias = any(f in extra_args for f in ("-a", "--alias"))
        if (not already_alias) and has_flag("--alias"):
            if qwen4:
                alias = "qwen4-35b-a3b"
            else:
                stem = re.sub(r"-\d{5}-of-\d{5}$", "", model_path.stem, flags=re.IGNORECASE)
                alias = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).strip("-").lower() or "local-model"
            cmd.extend(["--alias", alias])
            explanations.append(
                (f"--alias {alias}", "Define um ID limpo em /v1/models (facilita plugar OpenCode, Aider, Cline e clientes OpenAI).")
            )
        if has_flag("--jinja"):
            cmd.append("--jinja")
            explanations.append(
                ("--jinja", "Habilita o template Jinja oficial do modelo (suporte a tool calling e controle de thinking).")
            )

    cmd.extend(["-ngl", str(ngl)])
    explanations.append(
        (f"-ngl {ngl}", "Mantem camadas de atencao (Gated DeltaNet + QSA), normas e shared experts na GPU"
         + (" (Metal)." if gpu.backend == "metal" else "."))
    )

    # Guardrail #1: Engram NUNCA vai para a VRAM em placas consumer (< 48 GB) — so existe no Qwen4
    if qwen4 and (not gpu.detected or gpu.vram_gb < 48.0):
        if has_flag("-ot"):
            cmd.extend(["-ot", "per_layer_token_embd=CPU"])
            explanations.append(
                ("-ot per_layer_token_embd=CPU", "GUARDRAIL: impede a tabela Engram (11.5 GB) de tentar entrar na VRAM e causar CUDA OOM.")
            )
        if has_flag("-dple"):
            cmd.append("-dple")
            explanations.append(
                ("-dple", "GUARDRAIL RAM: mantem a tabela Engram (10.7 GiB) no NVMe em vez de carregar na RAM.")
            )
        elif has_flag("--load-mode"):
            cmd.extend(["--load-mode", "mmap"])
            explanations.append(
                ("--load-mode mmap", "Mapeia o Engram direto do NVMe/SSD sem copiar 11.5 GB inteiros para a RAM.")
            )
            if has_flag("--lazy-mode"):
                cmd.extend(["--lazy-mode", "on"])
                explanations.append(
                    ("--lazy-mode on", "GUARDRAIL RAM: le as linhas do Engram sob demanda do SSD (llama.cpp mainline, guia Unsloth).")
                )
        if has_flag("-dexp"):
            cmd.append("-dexp")
            explanations.append(
                ("-dexp", "Carrega experts sob demanda via mmap no Linux (evita pico de RAM na inicializacao).")
            )

    # Guardrail #2: Offload dos experts MoE para a RAM conforme budget de VRAM
    if qwen4 and n_cpu_moe > 0 and gpu.detected and ngl > 0:
        if has_flag("--n-cpu-moe"):
            cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
            explanations.append(
                (f"--n-cpu-moe {n_cpu_moe}", f"Mantem experts MoE de {n_cpu_moe}/{QWEN4_TOTAL_LAYERS} camadas "
                 + (f"na CPU para caber nos {gpu.vram_gb:.0f} GB de working set Metal." if gpu.backend == "metal"
                    else f"na RAM para caber nos {gpu.vram_gb:.0f} GB de VRAM."))
            )
        elif has_flag("-ncmoe"):
            cmd.extend(["-ncmoe", str(n_cpu_moe)])
            explanations.append(
                (f"-ncmoe {n_cpu_moe}", f"Mantem experts MoE de {n_cpu_moe}/{QWEN4_TOTAL_LAYERS} camadas na RAM para caber nos {gpu.vram_gb:.0f} GB de VRAM.")
            )
        elif has_flag("-ot"):
            cmd.extend(["-ot", ".ffn_.*_exps.=CPU"])
            explanations.append(
                ("-ot .ffn_.*_exps.=CPU", "Fallback universal: mantem todos os routed experts na RAM/CPU e atencao na GPU.")
            )

    cmd.extend(["-c", str(ctx_size)])
    explanations.append(
        (f"-c {ctx_size}", "Janela de contexto calibrada para a VRAM disponivel (Gated DeltaNet mantem KV leve).")
    )

    cmd.extend(["-t", str(threads)])
    explanations.append(
        (f"-t {threads}", f"Usa os {threads} nucleos "
         + ("de performance do Apple Silicon" if gpu.backend == "metal" else "fisicos da CPU")
         + (" para calcular os experts offloaded sem thrashing." if gpu.backend == "metal"
            else " para calcular os experts offloaded sem thrashing de SMT."))
    )

    # Flash Attention + KV Cache & Indexer QSA calibrados para VRAM disponivel
    if gpu.detected and ngl > 0:
        if has_flag("-fa"):
            cmd.extend(["-fa", "on"])
            explanations.append(
                ("-fa on", "Ativa Flash Attention nas camadas QSA para economizar VRAM no contexto.")
            )
        ctk, ctv, ictk, kv_desc = resolve_kv_types(
            ctx_size, gpu.vram_gb, kv_profile=kv_profile, backend=gpu.backend, qwen4=qwen4
        )
        already_kv = any(f in extra_args for f in ("-ctk", "--cache-type-k", "-ctv", "--cache-type-v"))
        already_ictk = any(f in extra_args for f in ("-ictk", "--indexer-cache-type-k"))
        if (not already_kv) and ctk and ctv and has_flag("-ctk") and has_flag("-ctv"):
            cmd.extend(["-ctk", ctk, "-ctv", ctv])
            if qwen4:
                has_ictk_flag = has_flag("-ictk")
                kv_off_active = (
                    kv_offload_dir is not None
                    and engine_kind == "llama.cpp"
                    and has_flag("--kv-offload-dir")
                    and ("--kv-offload-dir" not in extra_args)
                )
                kv_est = estimate_kv_cache_gb(
                    ctx_size,
                    gpu.vram_gb,
                    kv_profile=kv_profile,
                    backend=gpu.backend,
                    has_ictk=has_ictk_flag,
                    kv_offload=kv_off_active,
                )
                kv_label = kv_desc if has_ictk_flag else kv_desc.replace(" + ictk q8_0", "")
                if kv_off_active:
                    kv_note = f"Perfil KV ({kv_label}, QSA em RAM): mantem apenas indexer + compute na VRAM (~{kv_est:.2f} GB), liberando ClassLRU maximo."
                else:
                    kv_note = f"Perfil KV ({kv_label}): encolhe o KV das 10 camadas QSA (~{kv_est:.2f} GB total c/ indexer), liberando ClassLRU ou 256k."
            else:
                kv_note = f"Perfil KV ({kv_desc}): reduz uso de VRAM/memoria no contexto longo."
            explanations.append((f"-ctk {ctk} -ctv {ctv}", kv_note))
        if qwen4 and (not already_ictk) and ictk and has_flag("-ictk"):
            cmd.extend(["-ictk", ictk])
            explanations.append(
                (
                    f"-ictk {ictk}",
                    "Quantiza o indexer K-cache do Qwen4 (QSA) de f16 para 8-bit (-188 MiB em 128k, 100% recall em 66k tokens).",
                )
            )
        already_kv_offload = "--kv-offload-dir" in extra_args
        if (
            qwen4
            and (not already_kv_offload)
            and kv_offload_dir is not None
            and engine_kind == "llama.cpp"
            and has_flag("--kv-offload-dir")
        ):
            cmd.extend(["--kv-offload-dir", str(kv_offload_dir)])
            explanations.append(
                (
                    f"--kv-offload-dir {kv_offload_dir}",
                    "TURBO SPARSE KV (mainline PR #34174): move o K/V das 10 camadas QSA p/ page-cache em RAM (-2.2 a -2.5 GiB VRAM em 256K+, destravando 384K-500K + ClassLRU maximo).",
                )
            )

    # Batch/ubatch otimizado no llama.cpp mainline (Ampere+ > 8.5 GB): 3x prefill (884-950 tok/s) em contexto longo
    already_ub = any(f in extra_args for f in ("-ub", "--ubatch-size", "-b", "--batch-size"))
    if qwen4 and (not already_ub) and ubatch_size > 0 and has_flag("-ub") and has_flag("-b"):
        cmd.extend(["-ub", str(ubatch_size), "-b", str(ubatch_size)])
        explanations.append(
            (
                f"-ub {ubatch_size} -b {ubatch_size}",
                f"TURBO PREFILL (mainline): micro-batch {ubatch_size} amortiza leitura MoE na DDR4 (884-950 tok/s prefill + 99% LCP cache).",
            )
        )

    # Descoberta Roofline: ClassLRU MoE VRAM Cache + cpu-share adaptativo por geracao PCIe
    already_cache = any(f == "--moe-cache-mib" for f in extra_args)
    if qwen4 and (not already_cache) and moe_cache_mib > 0 and has_flag("--moe-cache-mib"):
        eff_cpu_share = resolve_moe_cache_cpu_share(gpu, moe_cache_cpu_share)
        pcie_gen = int(getattr(gpu, "pcie_gen", 0) or 0)
        pcie_label = f"PCIe {pcie_gen}.0" if pcie_gen > 0 else "PCIe"
        cmd.extend(["--moe-cache-mib", str(moe_cache_mib)])
        if has_flag("--moe-cache-policy"):
            cmd.extend(["--moe-cache-policy", "classlru"])
        if has_flag("--moe-cache-cpu-share"):
            cmd.extend(["--moe-cache-cpu-share", eff_cpu_share])
        explanations.append(
            (
                f"--moe-cache-mib {moe_cache_mib} (classlru, cs={eff_cpu_share})",
                f"TURBO ROOFLINE: mantem experts mais quentes na GDDR6 (~{gpu.est_bandwidth_gbs:.0f} GB/s) sem saturar {pcie_label}.",
            )
        )

    # Adaptive MTP (draft-mtp embutido blk.40 no mainline llama.cpp): probabilistic + p_min=0.00 acelera chat temp=0.8 e coding
    already_spec = any(f in extra_args for f in ("--spec-type", "-md", "--model-draft", "--spec-draft-model"))
    if (
        qwen4
        and mtp_enabled
        and (not already_spec)
        and engine_kind == "llama.cpp"
        and has_flag("--spec-type")
        and has_flag("--spec-draft-n-max")
        and has_flag("--spec-draft-p-min")
    ):
        cmd.extend(
            [
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                str(mtp_n_max),
                "--spec-draft-p-min",
                str(mtp_p_min),
            ]
        )
        if mtp_sampling and has_flag("--spec-draft-sampling"):
            cmd.extend(["--spec-draft-sampling", str(mtp_sampling)])
        if mtp_draft_ubatch > 0 and has_flag("--spec-draft-n-ubatch"):
            cmd.extend(["--spec-draft-n-ubatch", str(mtp_draft_ubatch)])
        if has_flag("--spec-draft-type-k") and has_flag("--spec-draft-type-v"):
            cmd.extend(["--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"])
        ub_sfx = f", u={mtp_draft_ubatch}" if (mtp_draft_ubatch > 0 and has_flag("--spec-draft-n-ubatch")) else ""
        explanations.append(
            (
                f"--spec-type draft-mtp (n={mtp_n_max}, {mtp_sampling}, p>={mtp_p_min}{ub_sfx})",
                "TURBO ADAPTIVE MTP (mainline): blk.40 embutido + draft ubatch enxuto (68-96 tok/s em 128K-256K; 62-84 tok/s em 500K; LCP intacto).",
            )
        )

    # Cybersec Mode LoRA (opcional, somente Qwen4): on (ativo no boot) ou standby (hot-toggle via POST /lora-adapters)
    already_lora = any(f in extra_args for f in ("--lora", "--lora-scaled"))
    if qwen4 and (not already_lora) and cyber_lora_path is not None and has_flag("--lora"):
        if cyber_mode == "on":
            cmd.extend(["--lora", str(cyber_lora_path)])
            explanations.append(
                (
                    f"--lora {cyber_lora_path.name}",
                    "Cybersec Mode ATIVO no boot (LoRA AppSec/Red-team, +0.9 MiB VRAM; reduz decode para ~19-23 tok/s).",
                )
            )
        elif cyber_mode == "standby" and mode == "server":
            if engine_kind == "ik_llama.cpp" and has_flag("--lora-scaled"):
                cmd.extend(["--lora-scaled", str(cyber_lora_path), "0.0"])
                explanations.append(
                    (
                        f"--lora-scaled {cyber_lora_path.name} 0.0",
                        "Cybersec Mode em standby (scale=0.0 real em /lora-adapters, velocidade total; hot-toggle via POST /lora-adapters).",
                    )
                )
            elif has_flag("--lora-scaled"):
                cmd.extend(["--lora-scaled", f"{cyber_lora_path}:0.0"])
                explanations.append(
                    (
                        f"--lora-scaled {cyber_lora_path.name}:0.0",
                        "Cybersec Mode em standby (scale=0.0 real em /lora-adapters, velocidade total; hot-toggle via POST /lora-adapters).",
                    )
                )
            elif has_flag("--lora-init-without-apply"):
                cmd.extend(["--lora", str(cyber_lora_path), "--lora-init-without-apply"])
                explanations.append(
                    (
                        f"--lora {cyber_lora_path.name} --lora-init-without-apply",
                        "Cybersec Mode em standby (velocidade total; hot-toggle instantaneo via POST /lora-adapters).",
                    )
                )

    # Visao multimodal (--mmproj): habilita leitura nativa de imagens/screenshots (GPU ou CPU --no-mmproj-offload)
    already_mmproj = any(f in extra_args for f in ("-mm", "--mmproj", "--no-mmproj"))
    if (not already_mmproj) and mmproj_path is not None and has_flag("--mmproj"):
        cmd.extend(["--mmproj", str(mmproj_path)])
        if (not mmproj_offload) and has_flag("--no-mmproj-offload"):
            cmd.append("--no-mmproj-offload")
            explanations.append(
                (
                    f"--mmproj {mmproj_path.name} --no-mmproj-offload",
                    "Visao multimodal na CPU (0 MiB VRAM extra; mantem ClassLRU intacto; ~3.7s em 640x360 / ~13s em 1280x720).",
                )
            )
        else:
            explanations.append(
                (
                    f"--mmproj {mmproj_path.name}",
                    "Visao multimodal nativa na GPU (~1.15 GiB VRAM; ~1.9-2.7s por screenshot HD, 5x mais rapido que CPU).",
                )
            )

    if extra_args:
        cmd.extend(extra_args)
        explanations.append((" ".join(extra_args), "Flags extras informadas manualmente pelo usuario."))

    return cmd, explanations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launcher seguro com guardrails de VRAM/Engram para ik_llama.cpp e llama.cpp"
    )
    parser.add_argument("--model", default="", help="Caminho do shard principal .gguf (vazio = usa quant do perfil salvo)")
    parser.add_argument("--mode", choices=["server", "cli"], default="server")
    parser.add_argument("--bin", dest="explicit_bin", default=None, help="Caminho explicito do binario")
    parser.add_argument("--engine", choices=["auto", "ik_llama.cpp", "llama.cpp"], default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 = usa porta do perfil (padrao 19240) ou proxima livre")
    parser.add_argument("--strict-port", action="store_true", help="Falha se a porta solicitada estiver ocupada em vez de alternar para outra")
    parser.add_argument("--open-browser", action="store_true", help="Abre a interface Web na porta real assim que o servidor subir")
    parser.add_argument("--ctx", type=int, default=0, help="Sobrescreve contexto salvo no perfil")
    parser.add_argument("--ncmoe", type=int, default=-1, help="Sobrescreve camadas MoE na CPU")
    parser.add_argument("--ngl", type=int, default=-1, help="Sobrescreve camadas na GPU (-ngl); util em modelos genericos grandes")
    parser.add_argument("--threads", type=int, default=0, help="Sobrescreve threads CPU (padrao: nucleos fisicos)")
    parser.add_argument("--safe-vram", action="store_true", help="Modo ultra-conservador de VRAM (evita OOM em uso paralelo)")
    parser.add_argument("--kv-profile", choices=list(KV_PROFILE_CHOICES) + [""], default="", help="Perfil de quantizacao do KV+indexer (vazio = perfil salvo ou auto)")
    parser.add_argument("--moe-cache-mib", type=int, default=-1, help="-1 = automatico (usa VRAM sobrando apos ctx+monitor); 0 = desativado")
    parser.add_argument(
        "--moe-cache-cpu-share",
        type=_parse_cpu_share_arg,
        default="auto",
        help="Fracao dos misses do ClassLRU executada na CPU ('auto' adapta por PCIe gen, ou 0.00..1.00)",
    )
    parser.add_argument("--ram-headroom", type=float, default=-1.0, help="Folga minima de RAM livre (GiB; padrao: perfil ou 6.0)")
    parser.add_argument("--no-cgroup", action="store_true", help="Desativa teto rigido via systemd-run cgroup v2")
    parser.add_argument(
        "--cyber-mode",
        choices=list(CYBER_MODE_CHOICES),
        default="off",
        help="Cybersec LoRA (Qwen4): off (padrao), standby (carrega scale=0 p/ hot-toggle) ou on (ativo no boot)",
    )
    parser.add_argument(
        "--cyber-lora",
        default=str(CYBER_LORA_DEFAULT_PATH),
        help="Caminho do arquivo GGUF do Cybersec LoRA",
    )
    parser.add_argument(
        "--vision",
        "--mmproj-mode",
        dest="vision_mode",
        choices=list(VISION_MODE_CHOICES),
        default="auto",
        help="Visao multimodal (mmproj): auto (GPU se >8.5GB c/ folga, senao CPU 0 VRAM), gpu, cpu ou off",
    )
    parser.add_argument(
        "--mmproj",
        default="",
        help="Caminho explicito para o arquivo mmproj GGUF (vazio = auto-detecta pasta do modelo ou models/mmproj/)",
    )
    parser.add_argument(
        "--mtp",
        dest="mtp_mode",
        choices=list(MTP_MODE_CHOICES),
        default="auto",
        help="Adaptive MTP (Qwen4 blk.40 no mainline): auto (ativa em GPUs >8.5GB c/ folga), on ou off",
    )
    parser.add_argument(
        "--kv-offload",
        dest="kv_offload_mode",
        choices=list(KV_OFFLOAD_MODE_CHOICES),
        default="auto",
        help="Sparse KV offload p/ RAM (--kv-offload-dir, mainline PR #34174): auto (ativa em >=256K c/ >=24 GB RAM), on ou off",
    )
    parser.add_argument(
        "--kv-offload-dir",
        dest="kv_offload_dir",
        default="",
        help="Diretorio para arquivo mapeado do KV esparso (padrao: results/.kv_offload)",
    )
    parser.add_argument("--extra-args", default="", help="Flags extras opcionais")
    parser.add_argument("--allow-unsafe", action="store_true", help="Permite continuar mesmo com combinacoes bloqueadas")
    parser.add_argument("--dry-run", action="store_true", help="Apenas exibe o plano, guardrails e comando sem executar")
    args = parser.parse_args()

    gpu = detect_gpu()
    cpu = detect_cpu()
    mem = detect_memory(cpu)
    storage = detect_storage(".")

    # Carrega preferencias salvas pelo make setup / make doctor / make config
    profile_file = Path("results/.hardware_profile.json")
    saved_profile: Dict[str, object] = {}
    if profile_file.exists():
        try:
            saved_profile = json.loads(profile_file.read_text(encoding="utf-8"))
        except Exception:
            saved_profile = {}

    # Se nao passou --ctx e ainda nao escolheu um contexto default (e e terminal interativo), pergunta 1x e salva!
    if (
        args.ctx <= 0
        and (not args.dry_run)
        and (not saved_profile.get("configured_by_user"))
        and sys.stdin.isatty()
    ):
        from setup_wizard import ask_choice, build_ctx_options  # noqa: E402
        print("\n[Configuracao inicial rapida] Qual contexto padrao voce quer salvar?")
        ctx_opts, rec_idx = build_ctx_options(
            gpu.vram_free_gb,
            gpu.detected,
            backend=gpu.backend,
            ram_total_gb=mem.ram_total_gb,
            vram_total_gb=gpu.vram_gb,
        )
        chosen_ctx = int(ask_choice("Contexto padrao", ctx_opts, default_idx=rec_idx))
        saved_profile["recommended_ctx"] = chosen_ctx
        saved_profile["configured_by_user"] = True
        profile_file.parent.mkdir(parents=True, exist_ok=True)
        profile_file.write_text(json.dumps(saved_profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[OK] Contexto padrao {chosen_ctx} salvo em {profile_file} (altere depois com `make config` ou `/config`).\n")

    pref_engine = args.engine if args.engine != "auto" else preferred_engine_for_gpu(gpu)
    binary, bin_source = find_binary(
        args.mode,
        args.explicit_bin,
        preferred_engine=pref_engine,
        strict_engine=(args.engine != "auto"),
    )
    supported_flags, detected_engine = inspect_supported_flags(binary)

    if args.engine != "auto":
        engine_kind = args.engine
    elif detected_engine != "unknown":
        engine_kind = detected_engine
    else:
        engine_kind = pref_engine

    q = str(saved_profile.get("recommended_quant", "UD-IQ4_XS") or "UD-IQ4_XS")
    default_model_path = Path(f"models/{q}/Qwen4-35B-A3B-{q}-00001-of-00002.gguf")
    model_path, resolved_cyber_mode, using_merged_cyber = resolve_cyber_model_and_mode(
        args.model, args.cyber_mode, default_model_path, CYBER_MERGED_DEFAULT_PATH
    )
    backbone_gb = quant_backbone_gb(model_path)
    qwen4 = is_qwen4_model(model_path)
    ubatch_size = resolve_ubatch_size(gpu, engine_kind, qwen4)
    has_moe_cache_support = (
        engine_kind == "ik_llama.cpp"
        or "--moe-cache-mib" in supported_flags
        or (not supported_flags and gpu.backend == "cuda")
    )

    saved_ctx = int(saved_profile.get("recommended_ctx", 0) or 0)
    # Em modelos genericos (nao-Qwen4), nao herda o 128k/256k salvo do Qwen4 (DeltaNet) sem --ctx explicito
    requested_ctx = args.ctx if args.ctx > 0 else (saved_ctx if qwen4 else 0)
    budget = compute_safe_budget(
        gpu,
        mem,
        args.safe_vram,
        backbone_gb=backbone_gb,
        ctx_hint=requested_ctx,
        qwen4=qwen4,
        prefer_classlru=has_moe_cache_support,
    )
    ngl = args.ngl if args.ngl >= 0 else int(budget["ngl"])
    n_cpu_moe = args.ncmoe if args.ncmoe >= 0 else int(budget["n_cpu_moe"])
    ctx_size = requested_ctx if requested_ctx > 0 else int(budget["ctx_size"])
    ram_headroom = (
        args.ram_headroom
        if args.ram_headroom >= 0
        else float(saved_profile.get("ram_headroom_gb", DEFAULT_RAM_HEADROOM_GB) or DEFAULT_RAM_HEADROOM_GB)
    )
    threads = args.threads if args.threads > 0 else max(1, cpu.physical_cores)
    extra_list = shlex.split(args.extra_args) if args.extra_args.strip() else []

    saved_kv_profile = str(saved_profile.get("kv_profile", "auto") or "auto")
    kv_profile = args.kv_profile if args.kv_profile else saved_kv_profile

    # GGUF Cybersec merged (arquivo unico) ocupa ~0.55 GiB a mais nos tensores core na GPU que o UD-IQ4_XS
    base_extra_core_gb = 0.55 if (using_merged_cyber or ("cyber" in model_path.name.lower() and qwen4)) else 0.0

    # Sparse KV offload (--kv-offload-dir, mainline PR #34174): libera ~2.2-2.5 GiB VRAM em >=256K
    kv_offload_enabled, kv_offload_dir_path, _eff_kv_offload_mode, kv_offload_warn, kv_offload_err = (
        resolve_kv_offload_config(
            gpu=gpu,
            mem=mem,
            ctx_size=ctx_size,
            engine_kind=engine_kind,
            supported_flags=supported_flags,
            kv_offload_mode=args.kv_offload_mode,
            kv_offload_dir=args.kv_offload_dir,
            qwen4=qwen4,
        )
    )
    eff_draft_ubatch = (
        MTP_DEFAULT_DRAFT_UBATCH
        if (len(supported_flags) == 0 or "--spec-draft-n-ubatch" in supported_flags)
        else 0
    )

    # Visao multimodal (--mmproj): detecta arquivo e escolhe GPU vs CPU (--no-mmproj-offload) com seguranca de VRAM
    detected_mmproj = find_mmproj_path(model_path, qwen4=qwen4, explicit_mmproj=args.mmproj)
    mmproj_missing_err: Optional[str] = None
    if args.mmproj.strip() and detected_mmproj is not None and not detected_mmproj.exists():
        mmproj_missing_err = (
            f"Arquivo --mmproj nao encontrado em '{detected_mmproj}'. "
            "Baixe o projetor oficial do Qwen4 (861 MiB) com: make download-mmproj"
        )
        detected_mmproj = None
    eff_mmproj_path, mmproj_offload, mmproj_vram_gb, _eff_vision_mode = resolve_vision_config(
        gpu=gpu,
        ctx_size=ctx_size,
        kv_profile=kv_profile,
        n_cpu_moe=n_cpu_moe,
        backbone_gb=backbone_gb,
        engine_kind=engine_kind,
        ubatch_size=ubatch_size,
        mmproj_path=detected_mmproj,
        vision_mode=args.vision_mode,
        qwen4=qwen4,
        base_extra_core_gb=base_extra_core_gb,
        kv_offload=kv_offload_enabled,
    )
    # Adaptive MTP (draft-mtp embutido blk.40 no mainline llama.cpp): auto-detecta tensores nextn e folga de VRAM
    has_mtp_head = detect_gguf_mtp_head(model_path) if qwen4 else False
    mtp_enabled, mtp_vram_gb, _eff_mtp_mode, mtp_err = resolve_mtp_config(
        gpu=gpu,
        ctx_size=ctx_size,
        kv_profile=kv_profile,
        n_cpu_moe=n_cpu_moe,
        backbone_gb=backbone_gb,
        engine_kind=engine_kind,
        ubatch_size=ubatch_size,
        has_mtp_head=has_mtp_head,
        mtp_mode=args.mtp_mode,
        qwen4=qwen4,
        cyber_mode=resolved_cyber_mode,
        base_extra_core_gb=round(base_extra_core_gb + mmproj_vram_gb, 2),
        kv_offload=kv_offload_enabled,
        draft_ubatch=eff_draft_ubatch,
    )
    total_extra_core_gb = round(base_extra_core_gb + mmproj_vram_gb + mtp_vram_gb, 2)

    warnings, errors = check_guardrails(
        gpu,
        mem,
        storage,
        model_path,
        ctx_size,
        kv_profile,
        extra_list,
        args.allow_unsafe,
        qwen4=qwen4,
        n_cpu_moe=n_cpu_moe,
        backbone_gb=backbone_gb,
        engine_kind=engine_kind,
        ubatch_size=ubatch_size,
        extra_core_gb=total_extra_core_gb,
        kv_offload=kv_offload_enabled,
    )
    if kv_offload_warn:
        warnings.append(kv_offload_warn)
    if kv_offload_err:
        if args.dry_run:
            warnings.append(kv_offload_err)
        else:
            errors.append(kv_offload_err)
    if mmproj_missing_err:
        if args.dry_run:
            warnings.append(mmproj_missing_err)
        else:
            errors.append(mmproj_missing_err)
    if mtp_err:
        if args.dry_run:
            warnings.append(mtp_err)
        else:
            errors.append(mtp_err)
    if engine_kind in ("ik_llama.cpp", "llama.cpp") and gpu.backend == "cuda":
        arch_warn = check_cuda_arch_mismatch(gpu, Path(f"third_party/{engine_kind}"))
        if arch_warn:
            warnings.append(arch_warn)

    cyber_lora_path = Path(args.cyber_lora) if args.cyber_lora else CYBER_LORA_DEFAULT_PATH
    effective_cyber_mode = resolved_cyber_mode
    if effective_cyber_mode != "off" and not qwen4:
        warnings.append("Cybersec LoRA e exclusivo do Qwen4-35B-A3B — ignorado em modelo GGUF generico.")
        effective_cyber_mode = "off"
    elif effective_cyber_mode == "standby" and (not cyber_lora_path.exists()) and (not args.dry_run):
        effective_cyber_mode = "off"
    elif effective_cyber_mode == "on" and (not cyber_lora_path.exists()):
        msg = (
            f"Cybersec LoRA nao encontrado em '{cyber_lora_path}'. "
            "Baixe com verificacao SHA256 usando: make download-cyber-lora"
        )
        if args.dry_run:
            warnings.append(msg)
        else:
            errors.append(msg)

    # Resolve porta: perfil/CLI -> se ocupada por outro processo, pega a proxima livre (ou bloqueia com --strict-port)
    requested_port = args.port if args.port > 0 else int(saved_profile.get("preferred_port", 19240) or 19240)
    effective_port = requested_port
    if args.mode == "server" and (not args.dry_run) and (not is_port_free(requested_port, args.host)):
        # Breve tolerancia (ate 3s) caso o servidor anterior ainda esteja liberando a porta no shutdown
        for _ in range(15):
            time.sleep(0.2)
            if is_port_free(requested_port, args.host):
                break
    if args.mode == "server" and (not args.dry_run) and (not is_port_free(requested_port, args.host)):
        if args.strict_port:
            errors.append(
                f"Porta {requested_port} esta ocupada por outro servico (--strict-port). "
                "Encerre o processo nessa porta ou selecione outra porta."
            )
        else:
            effective_port = find_free_port(requested_port + 1, args.host)
            warnings.append(
                f"Porta {requested_port} ja esta em uso por outro servico — alternando automaticamente para porta livre {effective_port}."
            )

    saved_cache_mode = str(saved_profile.get("moe_cache_mode", "auto") or "auto")
    if args.moe_cache_mib >= 0:
        moe_cache_mib = args.moe_cache_mib
    elif saved_cache_mode == "off":
        moe_cache_mib = 0
    else:
        moe_cache_mib = compute_auto_moe_cache_mib(
            gpu,
            ctx_size,
            n_cpu_moe,
            args.safe_vram,
            kv_profile=kv_profile,
            backbone_gb=backbone_gb,
            engine_kind=engine_kind,
            ubatch_size=ubatch_size,
            extra_core_gb=total_extra_core_gb,
            kv_offload=kv_offload_enabled,
        )

    binary_display = binary or (
        f"third_party/{engine_kind}/build/bin/{'llama-server' if args.mode == 'server' else 'llama-cli'}"
    )
    cmd, explanations = build_command(
        binary_display=binary_display,
        supported_flags=supported_flags,
        engine_kind=engine_kind,
        model_path=model_path,
        mode=args.mode,
        host=args.host,
        port=effective_port,
        gpu=gpu,
        cpu=cpu,
        ngl=ngl,
        n_cpu_moe=n_cpu_moe,
        ctx_size=ctx_size,
        threads=threads,
        moe_cache_mib=moe_cache_mib,
        kv_profile=kv_profile,
        extra_args=extra_list,
        qwen4=qwen4,
        cyber_mode=effective_cyber_mode,
        cyber_lora_path=cyber_lora_path if effective_cyber_mode != "off" else None,
        moe_cache_cpu_share=args.moe_cache_cpu_share,
        ubatch_size=ubatch_size,
        mmproj_path=eff_mmproj_path,
        mmproj_offload=mmproj_offload,
        mtp_enabled=mtp_enabled,
        mtp_draft_ubatch=eff_draft_ubatch,
        kv_offload_dir=kv_offload_dir_path if kv_offload_enabled else None,
    )

    print("=" * 76)
    print("  qwen4-turing-lab — Safe Launcher & Flag Guardrails")
    print("=" * 76)
    print(f"  Perfil HW  : {budget['profile']}")
    print(f"  Engine     : {engine_kind} ({'binario detectado' if binary else 'simulacao / ainda nao compilado'})")
    if gpu.backend == "metal":
        print(
            f"  GPU / Mem  : {gpu.name} | working set Metal ~{gpu.vram_gb:.1f} GB de {mem.ram_total_gb:.0f} GB "
            f"(orcamento util: ~{budget['usable_vram_gb']} GB | modelo: "
            f"{f'~{backbone_gb:.1f} GB' if backbone_gb > 0 else 'nao baixado'})"
        )
    else:
        print(
            f"  GPU / VRAM : {gpu.name} | {gpu.vram_free_gb:.2f}/{gpu.vram_gb:.2f} GB livres "
            f"(orcamento util: ~{budget['usable_vram_gb']} GB | reserva p/ monitor: ~{DISPLAY_HEADROOM_GB:.2f} GB)"
        )
    print(f"  RAM / Disk : {mem.ram_available_gb:.1f} GB RAM livres | {storage.storage_class}")

    if warnings:
        print("\n[AVISOS DE SEGURANCA]")
        for w in warnings:
            print(f"  ! {w}")

    if errors:
        print("\n[BLOQUEADO PELO GUARDRAIL]")
        for e in errors:
            print(f"  X {e}")
        return 2

    # Protecao de sessao no Linux:
    # 1) choom -n +900: se OOM atuar, mata apenas o LLM
    # 2) systemd-run cgroup v2 MemoryHigh/MemoryMax: teto fisico de RAM deixando --ram-headroom livre!
    exec_cmd = cmd
    if pu.is_linux() and shutil.which("choom"):
        exec_cmd = ["choom", "-n", "+900", "--"] + exec_cmd
        explanations.insert(
            0,
            ("choom -n +900 --", "GUARDRAIL SO: protege seu tmux/terminal/desktop caso o OOM killer precise atuar (mata so o LLM)."),
        )

    ram_cap_gib = int(max(4.0, mem.ram_available_gb - ram_headroom))
    ram_high_gib = max(4, ram_cap_gib - 2)
    if (not args.no_cgroup) and supports_systemd_memory_cap():
        exec_cmd = [
            "systemd-run",
            "--user",
            "--scope",
            "-p",
            f"MemoryHigh={ram_high_gib}G",
            "-p",
            f"MemoryMax={ram_cap_gib}G",
            "-p",
            "MemorySwapMax=0",
            "--",
        ] + exec_cmd
        explanations.insert(
            0,
            (
                f"cgroup MemoryMax={ram_cap_gib}G (Swap=0)",
                f"GUARDRAIL KERNEL: teto rigido de RAM garantindo ~{ram_headroom:.0f} GiB livres pro sistema (zero swap).",
            ),
        )

    print("\n[POR QUE CADA FLAG ESTA AQUI]")
    for flag_str, reason in explanations:
        print(f"  {flag_str:<32} -> {reason}")

    print("\n[COMANDO GERADO]")
    print("  " + " ".join(shlex.quote(tok) for tok in exec_cmd))

    if args.dry_run:
        if not binary:
            print("\n[INFO] Binario ainda nao compilado. Rode: make setup")
        return 0

    if not binary:
        print("\n[ERRO] Binario nao encontrado. Compile primeiro com: make setup")
        return 1

    if not model_path.exists():
        print(f"\n[ERRO] Modelo nao encontrado: {model_path}")
        print("Baixe com: make download (ou veja opcoes em: make download-help)")
        return 1

    if kv_offload_enabled and kv_offload_dir_path is not None:
        kv_offload_dir_path.mkdir(parents=True, exist_ok=True)

    if args.open_browser and args.mode == "server":
        url = f"http://{args.host}:{effective_port}"
        opener_cmd = pu.browser_open_cmd()
        if opener_cmd:
            # Dispara helper leve em sessao separada que espera /health na porta real e abre o browser
            wait_open = (
                "import time, urllib.request, subprocess; "
                "op = urllib.request.build_opener(urllib.request.ProxyHandler({})); "
                f"url = {url!r}; "
                "ok = False\n"
                "for _ in range(600):\n"
                "  try:\n"
                "    r = op.open(url + '/health', timeout=1)\n"
                "    if r.status == 200: ok = True; break\n"
                "  except Exception: time.sleep(0.5)\n"
                f"if ok: subprocess.Popen({opener_cmd!r} + [url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            )
            subprocess.Popen(
                [sys.executable, "-c", wait_open],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        else:
            print(f"[INFO] Interface Web disponivel em: {url}")

    print(f"\n[INFO] Iniciando execucao segura em http://{args.host}:{effective_port} (Ctrl+C para encerrar)...", flush=True)
    # Usa os.execvp para substituir o processo Python diretamente pelo comando,
    # garantindo propagacao limpa de Ctrl+C / SIGTERM sem deixar filhos orfaos.
    os.execvp(exec_cmd[0], exec_cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
