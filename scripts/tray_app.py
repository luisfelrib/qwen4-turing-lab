#!/usr/bin/env python3
"""
qwen4-turing-lab — Glass Control Center & System Tray (Ubuntu/GNOME)

Icone nativo na barra superior (perto do Wi-Fi) + painel flutuante Glassmorphism
em GTK3 (100% CSS nativo, sem Electron e sem python3-gi-cairo) com:
  - Switch ON/OFF estilizado com brilho roxo -> azul -> esmeralda
  - Cards de modo (32K / 64K / 128K / 256K) e botoes com efeito Gemini Glass:
    ao passar o mouse, uma luz radial roxo-azul-ciano acompanha o ponteiro
    iluminando a borda e o fundo de vidro
  - Telemetria ao vivo de VRAM e RAM + atalhos para Web UI, API (:1708/v1) e log

Pre-requisito (Ubuntu/Debian):
  sudo apt install -y gir1.2-ayatanaappindicator3-0.1

Uso:
  make tray              # Abre o icone na barra e exibe o painel Glass
  make tray-install      # Instala no autostart do login + menu de aplicativos
  make tray-uninstall    # Remove do autostart e do menu de aplicativos
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PROFILE_PATH = REPO_ROOT / "results" / ".hardware_profile.json"
LOG_PATH = REPO_ROOT / "results" / "_tray_server.log"
CYBER_LORA_PATH = REPO_ROOT / "models" / "lora" / "Qwen4-35B-A3B-Cyber-LoRA.gguf"
CYBER_MERGED_PATH = REPO_ROOT / "models" / "Qwen4-35B-A3B-Cyber-GGUF" / "Qwen4-35B-A3B-Cyber-IQ4_XS.gguf"
VISION_MMPROJ_DIR = REPO_ROOT / "models" / "mmproj"
LOCK_PATH = Path(f"/tmp/qwen4-turing-lab-tray-{os.getuid()}.lock")
PID_PATH = Path(f"/tmp/qwen4-turing-lab-tray-{os.getuid()}.pid")
ICON_DIR = Path(f"/tmp/qwen4-turing-lab-tray-icons-{os.getuid()}")

AUTOSTART_DESKTOP = Path.home() / ".config" / "autostart" / "qwen4-turing-lab-tray.desktop"
APP_MENU_DESKTOP = Path.home() / ".local" / "share" / "applications" / "qwen4-turing-lab-tray.desktop"
OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.json"

# (ctx_tokens, key_prefix, speed_tag) — fallback se deteccao de GPU nao estiver disponivel
CTX_PRESETS: List[Tuple[int, str, str]] = [
    (32768, "ctx_32k", "~40 tok/s"),
    (65536, "ctx_64k", "~39 tok/s"),
    (131072, "ctx_128k", "~38 tok/s"),
    (262144, "ctx_256k", "~31.5 tok/s"),
]

# Presets 2x2 para GPUs Ampere+ (>8.5 GB, mainline llama.cpp) com >=24 GB RAM (--kv-offload-dir em 256K-500K)
CTX_PRESETS_AMP_500K: List[Tuple[int, str, str]] = [
    (32768, "ctx_32k", "~62-85 t/s"),
    (131072, "ctx_128k", "~68-93 t/s"),
    (262144, "ctx_256k", "~69-96 t/s"),
    (512000, "ctx_500k", "~62-84 t/s"),
]

# Velocidades medidas reais no laboratorio por GPU (Qwen4-35B-A3B UD-IQ4_XS, ClassLRU auto, cs=0.92).
# RTX 3060 12 GB usa mainline llama.cpp + Adaptive MTP (n=3, probabilistic, p=0.00, --spec-draft-n-ubatch 32)
# + --kv-offload-dir em >=256K: faixa honesta medida (chat temp=0.8 -> coding temp=0.0) em PT/EN.
# Apenas GPUs efetivamente benchmarkadas entram aqui; outras GPUs exibem o orcamento real de KV + ClassLRU.
BENCHMARKED_GPU_SPEEDS: List[Tuple[str, float, float, Dict[int, str]]] = [
    (
        "rtx 3060",
        10.0,
        14.0,
        {
            32768: "~62-85 t/s",
            65536: "~61-84 t/s",
            131072: "~68-93 t/s",
            262144: "~69-96 t/s",
            393216: "~68-89 t/s",
            512000: "~62-84 t/s",
        },
    ),
    (
        "1660 super",
        5.0,
        7.0,
        {
            32768: "~40 tok/s",
            65536: "~39 tok/s",
            131072: "~38 tok/s",
            262144: "~31.5 tok/s",
        },
    ),
]


def lookup_benchmarked_speeds(gpu: Any) -> Optional[Dict[int, str]]:
    """Retorna mapa {ctx: '~XX tok/s'} se a GPU ativa tiver benchmarks reais registrados no lab."""
    if gpu is None or not getattr(gpu, "detected", False) or getattr(gpu, "backend", "") != "cuda":
        return None
    name_low = str(getattr(gpu, "name", "") or "").lower()
    vram = float(getattr(gpu, "vram_gb", 0.0) or 0.0)
    for pattern, min_vram, max_vram, speeds in BENCHMARKED_GPU_SPEEDS:
        if pattern in name_low and min_vram <= vram <= max_vram:
            return speeds
    return None


# Velocidades medidas do Cybersec Mode por GPU benchmarkada:
# (pattern, min_vram, max_vram, lora_on_spd, stock_off_spd, merged_on_spd)
BENCHMARKED_CYBER_SPEEDS: List[Tuple[str, float, float, str, str, str]] = [
    ("rtx 3060", 10.0, 14.0, "~23 tok/s", "~53", "~50 tok/s"),
    ("1660 super", 5.0, 7.0, "~19 tok/s", "~36", "~36 tok/s"),
]


def lookup_benchmarked_cyber_speed(gpu: Any) -> Optional[Tuple[str, str, str]]:
    """Retorna (lora_on_speed, stock_off_speed, merged_on_speed) para GPUs benchmarkadas no lab."""
    if gpu is None or not getattr(gpu, "detected", False) or getattr(gpu, "backend", "") != "cuda":
        return None
    name_low = str(getattr(gpu, "name", "") or "").lower()
    vram = float(getattr(gpu, "vram_gb", 0.0) or 0.0)
    for pattern, min_vram, max_vram, on_spd, off_spd, merged_spd in BENCHMARKED_CYBER_SPEEDS:
        if pattern in name_low and min_vram <= vram <= max_vram:
            return on_spd, off_spd, merged_spd
    return None


def build_tray_cyber_strings(gpu: Any, lang: str = "en", merged_available: bool = False) -> Dict[str, str]:
    """Gera textos de aviso do Cybersec Mode coerentes com a GPU ativa e backend (merged vs LoRA)."""
    is_pt = str(lang).lower().startswith("pt")
    bench = lookup_benchmarked_cyber_speed(gpu)

    if merged_available:
        full_spd = bench[2] if bench is not None else ("Veloc. total" if is_pt else "Full speed")
        if is_pt:
            return {
                "cyber_warn_pill": f"⚡ {full_spd}",
                "cyber_sub_off": "AppSec / Red-team · Merged IQ4_XS",
                "cyber_sub_on": f"⚡ Ativo · Velocidade total ({full_spd})",
                "cyber_tooltip": (
                    "Modo Cybersec (Qwen4-35B-A3B-Cyber-IQ4_XS merged, velocidade total).\n"
                    "• Ao alternar com o servidor ligado, recarrega em ~2s sem overhead de LoRA.\n"
                    "• Sempre inicia em OFF por padrao.\n"
                    f"⚡ ClassLRU 100% ativo ({full_spd})."
                ),
                "menu_cyber_off": f"Modo Cybersec · [OFF] (⚡ {full_spd})",
                "menu_cyber_on": f"Modo Cybersec · [ON] (⚡ {full_spd})",
                "notif_cyber_on_hot": f"Trocado para Cyber IQ4_XS merged em velocidade total ({full_spd}).",
                "notif_cyber_on_armed": f"Armado p/ proximo boot usando Cyber IQ4_XS merged ({full_spd}).",
                "notif_cyber_off_hot": "De volta ao Qwen4 stock (velocidade total).",
            }
        return {
            "cyber_warn_pill": f"⚡ {full_spd}",
            "cyber_sub_off": "AppSec / Red-team · Merged IQ4_XS",
            "cyber_sub_on": f"⚡ Active · Full speed ({full_spd})",
            "cyber_tooltip": (
                "Cybersec Mode (Qwen4-35B-A3B-Cyber-IQ4_XS merged, full speed).\n"
                "• Toggling while running reloads cleanly in ~2s with zero LoRA overhead.\n"
                "• Always defaults to OFF.\n"
                f"⚡ Full ClassLRU speed ({full_spd})."
            ),
            "menu_cyber_off": f"Cybersec Mode · [OFF] (⚡ {full_spd})",
            "menu_cyber_on": f"Cybersec Mode · [ON] (⚡ {full_spd})",
            "notif_cyber_on_hot": f"Switched to merged Cyber IQ4_XS at full speed ({full_spd}).",
            "notif_cyber_on_armed": f"Armed for next start using merged Cyber IQ4_XS ({full_spd}).",
            "notif_cyber_off_hot": "Back to full-speed stock Qwen4.",
        }

    if bench is not None:
        on_spd, off_spd, _merged_spd = bench
        if is_pt:
            return {
                "cyber_warn_pill": f"⚠ {on_spd}",
                "cyber_sub_on": f"⚠ Ativo · Velocidade reduzida ({on_spd})",
                "cyber_tooltip": (
                    "Modo Cybersec (Qwen4-35B-A3B-Cyber LoRA, 71 MB).\n"
                    "• Hot-toggle instantaneo ON/OFF com o servidor rodando (ou ative antes de ligar).\n"
                    "• Sempre inicia em OFF por padrao.\n"
                    f"⚠ Aviso: reduz a velocidade de geracao ({off_spd} → {on_spd}) enquanto ativo."
                ),
                "menu_cyber_off": f"Modo Cybersec · [OFF] (⚠ {on_spd})",
                "menu_cyber_on": f"Modo Cybersec · [ON] (⚠ {on_spd})",
                "notif_cyber_on_hot": f"Aplicado ao vivo sem reiniciar. Aviso: {on_spd} enquanto ativo.",
                "notif_cyber_on_armed": f"Armado para o proximo boot (aviso: {on_spd} enquanto ativo).",
            }
        return {
            "cyber_warn_pill": f"⚠ {on_spd}",
            "cyber_sub_on": f"⚠ Active · Reduced speed ({on_spd})",
            "cyber_tooltip": (
                "Cybersec Mode (Qwen4-35B-A3B-Cyber LoRA, 71 MB).\n"
                "• Instant hot-toggle ON/OFF while server is running (or enable before start).\n"
                "• Always defaults to OFF.\n"
                f"⚠ Warning: lowers decode speed ({off_spd} → {on_spd}) while active."
            ),
            "menu_cyber_off": f"Cybersec Mode · [OFF] (⚠ {on_spd})",
            "menu_cyber_on": f"Cybersec Mode · [ON] (⚠ {on_spd})",
            "notif_cyber_on_hot": f"Applied live without restart. Warning: {on_spd} while active.",
            "notif_cyber_on_armed": f"Armed for next start (warning: {on_spd} while active).",
        }
    if is_pt:
        return {
            "cyber_warn_pill": "⚠ LoRA",
            "cyber_sub_on": "⚠ Ativo · Velocidade reduzida (LoRA)",
            "cyber_tooltip": (
                "Modo Cybersec (Qwen4-35B-A3B-Cyber LoRA, 71 MB).\n"
                "• Hot-toggle instantaneo ON/OFF com o servidor rodando (ou ative antes de ligar).\n"
                "• Sempre inicia em OFF por padrao.\n"
                "⚠ Aviso: reduz a velocidade de geracao enquanto ativo (rode `make quality-cyber` para medir)."
            ),
            "menu_cyber_off": "Modo Cybersec · [OFF] (⚠ LoRA)",
            "menu_cyber_on": "Modo Cybersec · [ON] (⚠ LoRA)",
            "notif_cyber_on_hot": "Aplicado ao vivo sem reiniciar (velocidade reduzida enquanto ativo).",
            "notif_cyber_on_armed": "Armado para o proximo boot (velocidade reduzida enquanto ativo).",
        }
    return {
        "cyber_warn_pill": "⚠ LoRA",
        "cyber_sub_on": "⚠ Active · Reduced LoRA speed",
        "cyber_tooltip": (
            "Cybersec Mode (Qwen4-35B-A3B-Cyber LoRA, 71 MB).\n"
            "• Instant hot-toggle ON/OFF while server is running (or enable before start).\n"
            "• Always defaults to OFF.\n"
            "⚠ Warning: lowers decode speed while active (run `make quality-cyber` to measure)."
        ),
        "menu_cyber_off": "Cybersec Mode · [OFF] (⚠ LoRA)",
        "menu_cyber_on": "Cybersec Mode · [ON] (⚠ LoRA)",
        "notif_cyber_on_hot": "Applied live without restart (reduced decode speed while active).",
        "notif_cyber_on_armed": "Armed for next start (reduced decode speed while active).",
    }


def has_vision_mmproj(mmproj_dir: Path = VISION_MMPROJ_DIR) -> bool:
    """Retorna True se houver um arquivo mmproj GGUF baixado em models/mmproj/."""
    if not mmproj_dir.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() == ".gguf" and "mmproj" in p.name.lower()
        for p in mmproj_dir.iterdir()
    )


def build_tray_vision_strings(
    gpu: Any,
    ctx_size: int = 131072,
    lang: str = "en",
    available: bool = True,
    ram_total_gb: float = 32.0,
) -> Dict[str, Any]:
    """
    Gera strings do toggle Vision (Imagens/Screenshots) adaptadas a GPU e ao contexto ativo (pure-Python).
    Default sempre OFF (--vision off: 0 MiB VRAM/RAM, libera ClassLRU maximo + Adaptive MTP ate 500K).
    Com --kv-offload-dir (>=256K em >=24 GB RAM), Vision GPU + MTP funcionam juntos ate 256K (~64-86 t/s).
    """
    is_pt = str(lang).lower().startswith("pt")
    is_gpu_vision = (
        gpu is not None
        and getattr(gpu, "detected", False)
        and getattr(gpu, "backend", "") == "cuda"
        and float(getattr(gpu, "vram_gb", 0.0) or 0.0) > 8.5
    )
    has_kv_offload_ram = float(ram_total_gb or 0.0) >= 24.0
    ctx_int = int(ctx_size or 0)
    tight_mtp_ctx = (ctx_int >= 512000) or (ctx_int >= 262144 and not has_kv_offload_ram)
    ctx_label = f"{ctx_int // 1024}K" if ctx_int >= 1024 else str(ctx_int)

    if not available:
        if is_pt:
            return {
                "title": "Vision (Imagens)",
                "pill": "—",
                "pill_warn": False,
                "sub_off": "mmproj nao baixado · make download-mmproj",
                "sub_on": "mmproj nao baixado · make download-mmproj",
                "tooltip": "Projetor de visao (861 MiB) nao baixado.\nRode no terminal: make download-mmproj",
                "menu_off": "Vision (Imagens) · [nao baixado]",
                "menu_on": "Vision (Imagens) · [nao baixado]",
                "notif_on_title": "Vision indisponivel",
                "notif_on_hot": "Rode `make download-mmproj` para baixar o mmproj-BF16.gguf.",
                "notif_on_armed": "Rode `make download-mmproj` para baixar o mmproj-BF16.gguf.",
                "notif_off_title": "Vision DESLIGADO",
                "notif_off_hot": "Vision desativado.",
                "notif_off_armed": "Vision desativado.",
                "notif_ext_title": "Servidor externo detectado",
                "notif_ext_body": "Reinicie pelo Tray para alternar Vision (mmproj).",
                "notif_fail_title": "Falha ao alternar Vision",
            }
        return {
            "title": "Vision (Images)",
            "pill": "—",
            "pill_warn": False,
            "sub_off": "mmproj not downloaded · make download-mmproj",
            "sub_on": "mmproj not downloaded · make download-mmproj",
            "tooltip": "Vision projector (861 MiB) not downloaded.\nRun: make download-mmproj",
            "menu_off": "Vision (Images) · [not downloaded]",
            "menu_on": "Vision (Images) · [not downloaded]",
            "notif_on_title": "Vision unavailable",
            "notif_on_hot": "Run `make download-mmproj` to download mmproj-BF16.gguf.",
            "notif_on_armed": "Run `make download-mmproj` to download mmproj-BF16.gguf.",
            "notif_off_title": "Vision OFF",
            "notif_off_hot": "Vision disabled.",
            "notif_off_armed": "Vision disabled.",
            "notif_ext_title": "External server detected",
            "notif_ext_body": "Restart from the Tray to toggle Vision (mmproj).",
            "notif_fail_title": "Failed to toggle Vision",
        }

    if is_gpu_vision and tight_mtp_ctx:
        if is_pt:
            return {
                "title": "Vision (Imagens)",
                "pill": f"⚠ {ctx_label} apertado",
                "pill_warn": True,
                "sub_off": f"Prints/imagens · OFF mantem ClassLRU+MTP max ({ctx_label})",
                "sub_on": f"⚠ GPU (~1.2 GB) · ClassLRU reduzido em {ctx_label}",
                "tooltip": (
                    "Vision multimodal (mmproj-BF16.gguf) para ler imagens e screenshots.\n"
                    f"• OFF (padrao): 0 MiB VRAM/RAM, libera ClassLRU + MTP maximos em {ctx_label} e OpenCode somente texto.\n"
                    f"• ON: carrega na GPU (~1.20 GiB VRAM, ~2s/print) e ativa imagens no OpenCode.\n"
                    f"⚠ Em {ctx_label}, a margem de VRAM fica mais justa (prefira 128K/256K para Vision GPU + ClassLRU folgado)."
                ),
                "menu_off": f"Vision (Imagens) · [OFF] (⚠ {ctx_label} apertado)",
                "menu_on": "Vision (Imagens) · [ON] (GPU ~1.2 GB)",
                "notif_on_title": "Vision LIGADO (GPU)",
                "notif_on_hot": f"Recarregado com Vision na GPU (~1.2 GB) e OpenCode com imagens ({ctx_label}).",
                "notif_on_armed": f"Armado p/ proximo boot com Vision na GPU ({ctx_label}).",
                "notif_off_title": "Vision DESLIGADO",
                "notif_off_hot": f"Recarregado sem Vision (0 VRAM) — ClassLRU + MTP maximos em {ctx_label}.",
                "notif_off_armed": "Desativado — proximo boot sem Vision (MTP + ClassLRU maximos).",
                "notif_ext_title": "Servidor externo detectado",
                "notif_ext_body": "Reinicie pelo Tray para alternar Vision (mmproj).",
                "notif_fail_title": "Falha ao alternar Vision",
            }
        return {
            "title": "Vision (Images)",
            "pill": f"⚠ {ctx_label} tight",
            "pill_warn": True,
            "sub_off": f"Screenshots/images · OFF keeps max ClassLRU+MTP ({ctx_label})",
            "sub_on": f"⚠ GPU (~1.2 GB) · tighter ClassLRU @ {ctx_label}",
            "tooltip": (
                "Multimodal Vision (mmproj-BF16.gguf) for screenshots and images.\n"
                f"• OFF (default): 0 MiB VRAM/RAM, keeps max ClassLRU + MTP @ {ctx_label} and text-only OpenCode.\n"
                "• ON: loads on GPU (~1.20 GiB VRAM, ~2s/shot) and enables image input in OpenCode.\n"
                f"⚠ At {ctx_label}, VRAM headroom is tighter (use 128K/256K for GPU Vision + roomy ClassLRU)."
            ),
            "menu_off": f"Vision (Images) · [OFF] (⚠ {ctx_label} tight)",
            "menu_on": "Vision (Images) · [ON] (GPU ~1.2 GB)",
            "notif_on_title": "Vision ON (GPU)",
            "notif_on_hot": f"Reloaded with GPU Vision (~1.2 GB) and OpenCode image input ({ctx_label}).",
            "notif_on_armed": f"Armed for next start with GPU Vision ({ctx_label}).",
            "notif_off_title": "Vision OFF",
            "notif_off_hot": f"Reloaded without Vision (0 VRAM) — max ClassLRU + MTP @ {ctx_label}.",
            "notif_off_armed": "Disabled — next start runs without Vision (max ClassLRU + MTP).",
            "notif_ext_title": "External server detected",
            "notif_ext_body": "Restart from the Tray to toggle Vision (mmproj).",
            "notif_fail_title": "Failed to toggle Vision",
        }

    if is_gpu_vision:
        if is_pt:
            return {
                "title": "Vision (Imagens)",
                "pill": "📷 ~1.2 GB",
                "pill_warn": False,
                "sub_off": "Prints/imagens · OFF = ClassLRU + MTP max",
                "sub_on": "📷 Ativo na GPU (~2s/print · MTP ON)",
                "tooltip": (
                    "Vision multimodal (mmproj-BF16.gguf) para ler imagens e screenshots.\n"
                    "• OFF (padrao): 0 MiB VRAM/RAM, ClassLRU maximo + MTP (~68-96 tok/s em 128K-256K).\n"
                    "• ON: carrega na GPU (~1.20 GiB VRAM, ~2s/print HD, MTP segue ativo ~64-86 tok/s ate 256K) e ativa imagens no OpenCode."
                ),
                "menu_off": "Vision (Imagens) · [OFF] (📷 ~1.2 GB)",
                "menu_on": "Vision (Imagens) · [ON] (📷 GPU)",
                "notif_on_title": "Vision LIGADO (GPU)",
                "notif_on_hot": "Recarregado com Vision na GPU (~1.2 GB) e OpenCode com imagens.",
                "notif_on_armed": "Armado p/ proximo boot com Vision na GPU (~1.2 GB).",
                "notif_off_title": "Vision DESLIGADO",
                "notif_off_hot": "Recarregado sem Vision (0 VRAM) — ClassLRU + MTP maximos.",
                "notif_off_armed": "Desativado — proximo boot sem Vision (ClassLRU + MTP maximos).",
                "notif_ext_title": "Servidor externo detectado",
                "notif_ext_body": "Reinicie pelo Tray para alternar Vision (mmproj).",
                "notif_fail_title": "Falha ao alternar Vision",
            }
        return {
            "title": "Vision (Images)",
            "pill": "📷 ~1.2 GB",
            "pill_warn": False,
            "sub_off": "Screenshots/images · OFF = max ClassLRU + MTP",
            "sub_on": "📷 GPU active (~2s/shot · MTP ON)",
            "tooltip": (
                "Multimodal Vision (mmproj-BF16.gguf) for screenshots and images.\n"
                "• OFF (default): 0 MiB VRAM/RAM, max ClassLRU + MTP (~68-96 tok/s @ 128K-256K).\n"
                "• ON: loads on GPU (~1.20 GiB VRAM, ~2s HD shot, MTP stays ON ~64-86 tok/s through 256K) and enables image input in OpenCode."
            ),
            "menu_off": "Vision (Images) · [OFF] (📷 ~1.2 GB)",
            "menu_on": "Vision (Images) · [ON] (📷 GPU)",
            "notif_on_title": "Vision ON (GPU)",
            "notif_on_hot": "Reloaded with GPU Vision (~1.2 GB) and OpenCode image input.",
            "notif_on_armed": "Armed for next start with GPU Vision (~1.2 GB).",
            "notif_off_title": "Vision OFF",
            "notif_off_hot": "Reloaded without Vision (0 VRAM) — max ClassLRU + MTP.",
            "notif_off_armed": "Disabled — next start runs without Vision (max ClassLRU + MTP).",
            "notif_ext_title": "External server detected",
            "notif_ext_body": "Restart from the Tray to toggle Vision (mmproj).",
            "notif_fail_title": "Failed to toggle Vision",
        }

    # <= 8.5 GB GPU (e.g. 6 GB Turing) or CPU/other -> --vision auto selects CPU offload (0 MiB VRAM)
    if is_pt:
        return {
            "title": "Vision (Imagens)",
            "pill": "📷 CPU 0 GB",
            "pill_warn": False,
            "sub_off": "Prints/imagens · OFF (0 RAM / 0 VRAM)",
            "sub_on": "📷 Ativo na CPU (0 MiB VRAM)",
            "tooltip": (
                "Vision multimodal (mmproj-BF16.gguf) na CPU (--no-mmproj-offload, 0 MiB VRAM).\n"
                "• OFF (padrao): 0 RAM / 0 VRAM e OpenCode somente texto.\n"
                "• ON: ativa leitura de imagens no OpenCode sem consumir VRAM da GPU."
            ),
            "menu_off": "Vision (Imagens) · [OFF] (📷 CPU 0 GB)",
            "menu_on": "Vision (Imagens) · [ON] (📷 CPU)",
            "notif_on_title": "Vision LIGADO (CPU)",
            "notif_on_hot": "Recarregado com Vision na CPU (0 MiB VRAM) e OpenCode com imagens.",
            "notif_on_armed": "Armado p/ proximo boot com Vision na CPU (0 MiB VRAM).",
            "notif_off_title": "Vision DESLIGADO",
            "notif_off_hot": "Recarregado sem Vision (0 RAM / 0 VRAM).",
            "notif_off_armed": "Desativado — proximo boot sem Vision.",
            "notif_ext_title": "Servidor externo detectado",
            "notif_ext_body": "Reinicie pelo Tray para alternar Vision (mmproj).",
            "notif_fail_title": "Falha ao alternar Vision",
        }
    return {
        "title": "Vision (Images)",
        "pill": "📷 CPU 0 GB",
        "pill_warn": False,
        "sub_off": "Screenshots/images · OFF (0 RAM / 0 VRAM)",
        "sub_on": "📷 CPU active (0 MiB VRAM)",
        "tooltip": (
            "Multimodal Vision (mmproj-BF16.gguf) on CPU (--no-mmproj-offload, 0 MiB VRAM).\n"
            "• OFF (default): 0 RAM / 0 VRAM and text-only OpenCode.\n"
            "• ON: enables image input in OpenCode with zero GPU VRAM cost."
        ),
        "menu_off": "Vision (Images) · [OFF] (📷 CPU 0 GB)",
        "menu_on": "Vision (Images) · [ON] (📷 CPU)",
        "notif_on_title": "Vision ON (CPU)",
        "notif_on_hot": "Reloaded with CPU Vision (0 MiB VRAM) and OpenCode image input.",
        "notif_on_armed": "Armed for next start with CPU Vision (0 MiB VRAM).",
        "notif_off_title": "Vision OFF",
        "notif_off_hot": "Reloaded without Vision (0 RAM / 0 VRAM).",
        "notif_off_armed": "Disabled — next start runs without Vision.",
        "notif_ext_title": "External server detected",
        "notif_ext_body": "Restart from the Tray to toggle Vision (mmproj).",
        "notif_fail_title": "Failed to toggle Vision",
    }


def classify_gpu_temp(temp_c: Optional[int]) -> str:
    """Classifica temperatura da GPU em 'cool' (<65C), 'warm' (65-77C), 'hot' (>=78C) ou 'unknown'."""
    if temp_c is None:
        return "unknown"
    if temp_c >= 78:
        return "hot"
    if temp_c >= 65:
        return "warm"
    return "cool"


def check_tray_vram_preflight(
    gpu: Any,
    ctx_val: int,
    lang: str = "en",
    vision_on: bool = False,
    ram_total_gb: float = 32.0,
) -> Tuple[bool, str]:
    """
    Pre-flight de seguranca no Glass Panel: verifica se o contexto escolhido cabe na VRAM livre
    atual (considerando apps/jogos paralelos) usando a mesma regra de run_safe.check_vram_fit.
    Retorna (ok, alert_message).
    """
    if gpu is None or not getattr(gpu, "detected", False) or getattr(gpu, "backend", "") != "cuda":
        return True, ""
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from run_safe import (  # noqa: E402
        KV_OFFLOAD_MIN_CTX,
        KV_OFFLOAD_MIN_RAM_GB,
        MMPROJ_VRAM_GB,
        QWEN4_TOTAL_LAYERS,
        VRAM_BLOCK_MARGIN_GB,
        check_vram_fit,
        preferred_engine_for_gpu,
        resolve_ubatch_size,
    )

    pref_engine = preferred_engine_for_gpu(gpu)
    has_ictk = pref_engine == "ik_llama.cpp"
    ubatch_size = resolve_ubatch_size(gpu, pref_engine, qwen4=True)
    extra_gb = MMPROJ_VRAM_GB if (vision_on and float(getattr(gpu, "vram_gb", 0.0) or 0.0) > 8.5) else 0.0
    use_kv_offload = (
        pref_engine == "llama.cpp"
        and os.name != "nt"
        and ctx_val >= KV_OFFLOAD_MIN_CTX
        and float(ram_total_gb or 0.0) >= KV_OFFLOAD_MIN_RAM_GB
    )
    status, req_gb, _spare_gb, _msg = check_vram_fit(
        gpu,
        ctx_val,
        kv_profile="auto",
        n_cpu_moe=QWEN4_TOTAL_LAYERS,
        qwen4=True,
        has_ictk=has_ictk,
        ubatch_size=ubatch_size,
        extra_core_gb=extra_gb,
        kv_offload=use_kv_offload,
    )
    if status != "block":
        return True, ""

    needed = req_gb + VRAM_BLOCK_MARGIN_GB
    ctx_k = f"{ctx_val // 1024}K" if ctx_val >= 1024 else str(ctx_val)
    # Descobre qual maior preset cabe na VRAM livre atual para sugerir ao usuario
    suggested = ""
    for cand in (512000, 393216, 262144, 131072, 65536, 32768):
        if cand >= ctx_val:
            continue
        c_offload = (
            pref_engine == "llama.cpp"
            and os.name != "nt"
            and cand >= KV_OFFLOAD_MIN_CTX
            and float(ram_total_gb or 0.0) >= KV_OFFLOAD_MIN_RAM_GB
        )
        c_status, _, _, _ = check_vram_fit(
            gpu,
            cand,
            kv_profile="auto",
            n_cpu_moe=QWEN4_TOTAL_LAYERS,
            qwen4=True,
            has_ictk=has_ictk,
            ubatch_size=ubatch_size,
            kv_offload=c_offload,
        )
        if c_status != "block":
            suggested = f"{cand // 1024}K"
            break

    is_pt = str(lang).lower().startswith("pt")
    if is_pt:
        hint = f"Feche apps GPU ou mude para {suggested}." if suggested else "Feche apps usando a GPU antes de ligar."
        return (
            False,
            f"{ctx_k} precisa de ~{needed:.1f} GB livres, mas ha apenas {gpu.vram_free_gb:.1f} GB "
            f"({gpu.vram_used_gb:.1f} GB em uso). {hint}",
        )
    hint = f"Close GPU apps or switch to {suggested}." if suggested else "Close GPU apps before starting."
    return (
        False,
        f"{ctx_k} needs ~{needed:.1f} GB free, but only {gpu.vram_free_gb:.1f} GB is available "
        f"({gpu.vram_used_gb:.1f} GB in use). {hint}",
    )


def build_tray_ctx_presets(
    gpu: Any,
    lang: str = "en",
    ram_total_gb: float = 32.0,
) -> List[Tuple[int, str, str, str]]:
    """Retorna [(ctx_val, title, subtitle, badge)] dinamicos para a GPU detectada (pure-Python, testavel sem GTK)."""
    tr = STRINGS.get("pt" if str(lang).lower().startswith("pt") else "en", STRINGS["en"])
    if gpu is None or not getattr(gpu, "detected", False) or getattr(gpu, "backend", "") != "cuda":
        return [(ctx, tr[f"{kp}_title"], tr[f"{kp}_sub"], spd) for ctx, kp, spd in CTX_PRESETS]

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from run_safe import (  # noqa: E402
        KV_OFFLOAD_MIN_CTX,
        KV_OFFLOAD_MIN_RAM_GB,
        MTP_DEFAULT_DRAFT_UBATCH,
        QWEN4_TOTAL_LAYERS,
        compute_auto_moe_cache_mib,
        preferred_engine_for_gpu,
        resolve_kv_types,
        resolve_mtp_config,
        resolve_ubatch_size,
    )

    is_pt = str(lang).lower().startswith("pt")
    bench_speeds = lookup_benchmarked_speeds(gpu)
    presets: List[Tuple[int, str, str, str]] = []
    # Se o servidor ja estiver ocupando VRAM, projeta VRAM livre limpa (total - 0.65 GB desktop)
    eff_free = max(float(gpu.vram_free_gb), round(max(0.0, float(gpu.vram_gb) - 0.65), 2))
    sim_gpu = gpu
    if eff_free != gpu.vram_free_gb:
        from dataclasses import replace  # noqa: E402

        sim_gpu = replace(gpu, vram_free_gb=eff_free)

    pref_engine = preferred_engine_for_gpu(sim_gpu)
    ubatch_size = resolve_ubatch_size(sim_gpu, pref_engine, qwen4=True)
    eff_ram = float(ram_total_gb or 0.0)
    use_500k_grid = (
        pref_engine == "llama.cpp"
        and os.name != "nt"
        and float(sim_gpu.vram_gb) > 8.5
        and eff_ram >= KV_OFFLOAD_MIN_RAM_GB
    )
    active_list = CTX_PRESETS_AMP_500K if use_500k_grid else CTX_PRESETS

    for ctx_val, key_prefix, _legacy_speed in active_list:
        title = tr[f"{key_prefix}_title"]
        ctk, _ctv, _ictk, _ = resolve_kv_types(ctx_val, gpu.vram_gb, kv_profile="auto", backend="cuda", qwen4=True)
        use_kv_offload = (
            pref_engine == "llama.cpp"
            and os.name != "nt"
            and ctx_val >= KV_OFFLOAD_MIN_CTX
            and eff_ram >= KV_OFFLOAD_MIN_RAM_GB
        )
        mtp_on, mtp_gb, _mtp_mode, _mtp_err = resolve_mtp_config(
            sim_gpu,
            ctx_val,
            "auto",
            QWEN4_TOTAL_LAYERS,
            21.5,
            pref_engine,
            ubatch_size,
            has_mtp_head=(pref_engine == "llama.cpp"),
            mtp_mode="auto",
            qwen4=True,
            kv_offload=use_kv_offload,
            draft_ubatch=MTP_DEFAULT_DRAFT_UBATCH,
        )
        cache_mib = compute_auto_moe_cache_mib(
            sim_gpu,
            ctx_val,
            QWEN4_TOTAL_LAYERS,
            False,
            kv_profile="auto",
            engine_kind=pref_engine,
            ubatch_size=ubatch_size,
            extra_core_gb=mtp_gb,
            kv_offload=use_kv_offload,
        )

        kv_short = "F16" if ctk is None else ("Q8" if ctk == "q8_0" else ("IQ4" if ctk == "iq4_nl" else ctk.upper()))
        kv_tag = f"{kv_short} RAM" if use_kv_offload else kv_short
        lru_gb = cache_mib / 1024.0
        mtp_sfx = " + MTP" if mtp_on else ""

        if bench_speeds and ctx_val in bench_speeds:
            badge = bench_speeds[ctx_val]
            if cache_mib > 0:
                sub = f"{kv_tag} · {lru_gb:.1f}G{mtp_sfx}" if mtp_on else f"{kv_tag} · {lru_gb:.1f}G LRU"
            else:
                sub = f"{kv_tag} inteiro VRAM" if is_pt else f"Full {kv_tag} in VRAM"
        elif cache_mib > 0:
            sub = (
                f"KV {kv_tag} + LRU{mtp_sfx}" if is_pt else f"{kv_tag} KV + LRU{mtp_sfx}"
            ) if mtp_on else (f"KV {kv_tag} + ClassLRU" if is_pt else f"{kv_tag} KV + ClassLRU")
            badge = f"{kv_tag} · {lru_gb:.1f}G LRU"
        else:
            sub = f"{kv_tag} inteiro VRAM" if is_pt else f"Full {kv_tag} in VRAM"
            badge = f"{kv_tag} VRAM"
        presets.append((ctx_val, title, sub, badge))
    return presets

STRINGS: Dict[str, Dict[str, str]] = {
    "en": {
        "panel_title": "Qwen4-35B Local",
        "section_mode": "MODE / CONTEXT",
        "section_telemetry": "LIVE TELEMETRY",
        "ctx_32k_title": "32K Turbo",
        "ctx_32k_sub": "Max ClassLRU cache",
        "ctx_64k_title": "64K Balanced",
        "ctx_64k_sub": "Q8 KV + ClassLRU",
        "ctx_128k_title": "128K Sweet Spot",
        "ctx_128k_sub": "IQ4 KV + ClassLRU",
        "ctx_256k_title": "256K Ultra-Long",
        "ctx_256k_sub": "Full IQ4 in VRAM",
        "ctx_500k_title": "500K Max",
        "ctx_500k_sub": "Q8 RAM + MTP",
        "btn_web": "Web UI",
        "btn_copy": "Copy API",
        "btn_log": "Log",
        "btn_close": "Close",
        "menu_panel": "✦ Open Glass Panel",
        "menu_start": "Qwen4 Local · [OFF]",
        "menu_stop": "Qwen4 Local · [ON]",
        "menu_stop_ext": "Qwen4 Local · [ON] (external)",
        "menu_cancel": "Qwen4 Local · [Loading...]",
        "menu_web": "Open Web UI (127.0.0.1:{port})",
        "menu_quit": "Quit",
        "status_on": "● Online · {ctx} · 127.0.0.1:{port}/v1",
        "status_busy": "⚡ Processing · {ctx} · 127.0.0.1:{port}/v1",
        "status_ext": "● Online (external) · 127.0.0.1:{port}/v1",
        "status_ext_busy": "⚡ Processing (external) · 127.0.0.1:{port}/v1",
        "status_starting": "◐ Loading {ctx} on port {port}...",
        "status_off": "○ Offline · {ctx} · Port {port}",
        "tray_on": "● Online — {ctx} | :{port}{vram}",
        "tray_busy": "⚡ Processing — {ctx} | :{port}{vram}",
        "tray_ext": "● Online (external) — :{port}{vram}",
        "tray_ext_busy": "⚡ Processing (external) — :{port}{vram}",
        "tray_starting": "◐ Loading {ctx} on port {port}...",
        "tray_off": "○ Offline — {ctx} | :{port}{vram}",
        "ram_fmt": "{used:.1f} / {tot:.1f} GB ({avail:.1f}G free)",
        "notif_on_title": "Qwen4 Online",
        "notif_on_body": "Ready at 127.0.0.1:{port} ({ctx}). Use with OpenCode or browser!",
        "notif_fail_title": "Failed to start Qwen4",
        "notif_fail_body": "Check the log in {log}.",
        "notif_vram_block_title": "Insufficient VRAM",
        "notif_saved_vram_warn": "Saved {ctx}, but VRAM is tight now: {reason}",
        "notif_off_title": "Qwen4 Offline",
        "notif_off_body": "VRAM and RAM released.",
        "notif_saved_title": "Mode saved",
        "notif_saved_body": "Next start will use {ctx} (auto KV + ClassLRU).",
        "notif_reload_title": "Qwen4 Reloaded",
        "notif_reload_body": "Now running {ctx} on port {port}.",
        "notif_reload_fail_title": "Reload failed",
        "notif_copy_title": "API URL copied",
        "log_empty": "[No logs yet — start Qwen4 first]\n",
        "desktop_comment": "ON/OFF Glass Control Center for local Qwen4-35B-A3B",
        "cyber_title": "Cybersec Mode",
        "cyber_warn_pill": "⚠ ~19 tok/s",
        "cyber_sub_off": "AppSec / Red-team LoRA · Full speed",
        "cyber_sub_on": "⚠ Active · Reduced speed (~19 tok/s)",
        "cyber_sub_missing": "LoRA not downloaded · make download-cyber-lora",
        "cyber_tooltip": (
            "Cybersec Mode (Qwen4-35B-A3B-Cyber LoRA, 71 MB).\n"
            "• Instant hot-toggle ON/OFF while server is running (or enable before start).\n"
            "• Always defaults to OFF.\n"
            "⚠ Warning: lowers decode speed (~36 → ~19 tok/s) while active."
        ),
        "cyber_tooltip_missing": (
            "Cybersec LoRA (71 MB) is not downloaded yet.\n"
            "Run: make download-cyber-lora"
        ),
        "menu_cyber_off": "Cybersec Mode · [OFF] (⚠ ~19 tok/s)",
        "menu_cyber_on": "Cybersec Mode · [ON] (⚠ ~19 tok/s)",
        "menu_cyber_missing": "Cybersec Mode · [not downloaded]",
        "notif_cyber_on_title": "Cybersec Mode ON",
        "notif_cyber_on_hot": "Applied live without restart. Warning: ~19 tok/s while active.",
        "notif_cyber_on_armed": "Armed for next start (warning: ~19 tok/s while active).",
        "notif_cyber_off_title": "Cybersec Mode OFF",
        "notif_cyber_off_hot": "Back to full-speed stock Qwen4 (live hot-toggle).",
        "notif_cyber_off_armed": "Disabled — next start will run full-speed stock Qwen4.",
        "notif_cyber_ext_title": "Cybersec LoRA not loaded",
        "notif_cyber_ext_body": "External server started without the LoRA. Restart it from the Tray for hot-toggle.",
        "notif_cyber_fail_title": "Failed to toggle Cybersec Mode",
    },
    "pt": {
        "panel_title": "Qwen4-35B Local",
        "section_mode": "MODO / CONTEXTO",
        "section_telemetry": "TELEMETRIA AO VIVO",
        "ctx_32k_title": "32K Turbo",
        "ctx_32k_sub": "ClassLRU maximo",
        "ctx_64k_title": "64K Equilibrado",
        "ctx_64k_sub": "KV Q8 + ClassLRU",
        "ctx_128k_title": "128K Sweet Spot",
        "ctx_128k_sub": "IQ4 + ClassLRU",
        "ctx_256k_title": "256K Ultra-Longo",
        "ctx_256k_sub": "IQ4 inteiro VRAM",
        "ctx_500k_title": "500K Max",
        "ctx_500k_sub": "Q8 RAM + MTP",
        "btn_web": "Web UI",
        "btn_copy": "Copiar API",
        "btn_log": "Log",
        "btn_close": "Fechar",
        "menu_panel": "✦ Abrir Painel Glass",
        "menu_start": "Qwen4 Local · [OFF]",
        "menu_stop": "Qwen4 Local · [ON]",
        "menu_stop_ext": "Qwen4 Local · [ON] (externo)",
        "menu_cancel": "Qwen4 Local · [Carregando...]",
        "menu_web": "Abrir Web UI (127.0.0.1:{port})",
        "menu_quit": "Sair",
        "status_on": "● Online · {ctx} · 127.0.0.1:{port}/v1",
        "status_busy": "⚡ Processando · {ctx} · 127.0.0.1:{port}/v1",
        "status_ext": "● Online (externo) · 127.0.0.1:{port}/v1",
        "status_ext_busy": "⚡ Processando (externo) · 127.0.0.1:{port}/v1",
        "status_starting": "◐ Carregando {ctx} na porta {port}...",
        "status_off": "○ Desligado · {ctx} · Porta {port}",
        "tray_on": "● Ligado — {ctx} | :{port}{vram}",
        "tray_busy": "⚡ Processando — {ctx} | :{port}{vram}",
        "tray_ext": "● Ligado (externo) — :{port}{vram}",
        "tray_ext_busy": "⚡ Processando (externo) — :{port}{vram}",
        "tray_starting": "◐ Carregando {ctx} na porta {port}...",
        "tray_off": "○ Desligado — {ctx} | :{port}{vram}",
        "ram_fmt": "{used:.1f} / {tot:.1f} GB ({avail:.1f}G livres)",
        "notif_on_title": "Qwen4 Ligado",
        "notif_on_body": "Pronto em 127.0.0.1:{port} ({ctx}). Ja pode usar no OpenCode ou navegador!",
        "notif_fail_title": "Falha ao ligar Qwen4",
        "notif_fail_body": "Veja o log em {log}.",
        "notif_vram_block_title": "VRAM insuficiente",
        "notif_saved_vram_warn": "Modo {ctx} salvo, mas falta VRAM agora: {reason}",
        "notif_off_title": "Qwen4 Desligado",
        "notif_off_body": "VRAM e RAM liberadas.",
        "notif_saved_title": "Modo salvo",
        "notif_saved_body": "Proximo boot em {ctx} (KV + ClassLRU auto).",
        "notif_reload_title": "Qwen4 Recarregado",
        "notif_reload_body": "Agora em {ctx} na porta {port}.",
        "notif_reload_fail_title": "Falha ao recarregar",
        "notif_copy_title": "URL da API copiada",
        "log_empty": "[Sem logs ainda — ligue o Qwen4 primeiro]\n",
        "desktop_comment": "Controle ON/OFF e Painel Glass do Qwen4-35B-A3B",
        "cyber_title": "Modo Cybersec",
        "cyber_warn_pill": "⚠ ~19 tok/s",
        "cyber_sub_off": "LoRA AppSec / Red-team · Velocidade total",
        "cyber_sub_on": "⚠ Ativo · Velocidade reduzida (~19 tok/s)",
        "cyber_sub_missing": "LoRA nao baixado · make download-cyber-lora",
        "cyber_tooltip": (
            "Modo Cybersec (LoRA Qwen4-35B-A3B-Cyber, 71 MB).\n"
            "• Hot-toggle instantaneo ON/OFF com o servidor ligado (ou ative antes de ligar).\n"
            "• Sempre inicia desligado por padrao.\n"
            "⚠ Aviso: reduz a velocidade de geracao (~36 → ~19 tok/s) enquanto ligado."
        ),
        "cyber_tooltip_missing": (
            "LoRA Cybersec (71 MB) ainda nao foi baixado.\n"
            "Rode no terminal: make download-cyber-lora"
        ),
        "menu_cyber_off": "Modo Cybersec · [OFF] (⚠ ~19 tok/s)",
        "menu_cyber_on": "Modo Cybersec · [ON] (⚠ ~19 tok/s)",
        "menu_cyber_missing": "Modo Cybersec · [nao baixado]",
        "notif_cyber_on_title": "Modo Cybersec LIGADO",
        "notif_cyber_on_hot": "Aplicado ao vivo sem reiniciar. Aviso: ~19 tok/s enquanto ativo.",
        "notif_cyber_on_armed": "Armado para o proximo boot (aviso: ~19 tok/s enquanto ativo).",
        "notif_cyber_off_title": "Modo Cybersec DESLIGADO",
        "notif_cyber_off_hot": "Voltou ao Qwen4 puro em velocidade total (hot-toggle ao vivo).",
        "notif_cyber_off_armed": "Desativado — proximo boot usara Qwen4 puro em velocidade total.",
        "notif_cyber_ext_title": "LoRA Cybersec nao carregado",
        "notif_cyber_ext_body": "Servidor externo subiu sem o LoRA. Reinicie pelo Tray para usar hot-toggle.",
        "notif_cyber_fail_title": "Falha ao alternar Modo Cybersec",
    },
}


def detect_lang(override: str = "") -> str:
    """Detecta idioma do sistema (pt_* -> 'pt'; demais -> 'en')."""
    if override in ("en", "pt"):
        return override
    for env_key in ("LC_ALL", "LC_MESSAGES", "LANGUAGE", "LANG"):
        val = (os.environ.get(env_key) or "").strip().lower()
        if val:
            first = val.split(":")[0]
            return "pt" if first.startswith("pt") else "en"
    return "en"


def load_profile() -> Dict[str, Any]:
    if PROFILE_PATH.exists():
        try:
            return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_profile_fields(updates: Dict[str, Any]) -> Dict[str, Any]:
    prof = load_profile()
    prof.update(updates)
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps(prof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return prof


def sync_opencode_context(
    ctx_size: int,
    port: int,
    config_path: Path = OPENCODE_CONFIG,
    vision_enabled: Optional[bool] = None,
) -> None:
    """Se ~/.config/opencode/opencode.json apontar para nossa porta local, mantem limit.context e capabilities.input sincronizados (v2 providers e v1 provider)."""
    if not config_path.exists():
        return
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        changed = False
        target_url = f"http://127.0.0.1:{port}/v1"
        desired_input = (["text", "image"] if vision_enabled else ["text"]) if vision_enabled is not None else None
        for root_key, cfg_key in (("providers", "settings"), ("provider", "options")):
            providers = data.get(root_key)
            if not isinstance(providers, dict):
                continue
            for prov in providers.values():
                if not isinstance(prov, dict):
                    continue
                opts = prov.get(cfg_key) or prov.get("settings") or prov.get("options") or {}
                if isinstance(opts, dict) and opts.get("baseURL") == target_url:
                    models = prov.get("models") or {}
                    if isinstance(models, dict):
                        for m in models.values():
                            if isinstance(m, dict):
                                lim = m.setdefault("limit", {})
                                if isinstance(lim, dict) and lim.get("context") != ctx_size:
                                    lim["context"] = ctx_size
                                    changed = True
                                if desired_input is not None:
                                    caps = m.get("capabilities")
                                    if isinstance(caps, dict):
                                        if caps.get("input") != desired_input:
                                            caps["input"] = list(desired_input)
                                            changed = True
                                    elif root_key == "providers":
                                        m["capabilities"] = {"input": list(desired_input)}
                                        changed = True
        if changed:
            config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except Exception:
        pass


def get_gpu_telemetry() -> Tuple[Optional[float], Optional[float], Optional[int]]:
    """Retorna (vram_used_gb, vram_total_gb, gpu_temp_c) em uma unica chamada ao nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode("utf-8").strip()
        if not out:
            return None, None, None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        vram_u = round(float(parts[0]) / 1024.0, 2) if len(parts) > 0 else None
        vram_t = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 else None
        temp_c: Optional[int] = None
        if len(parts) > 2:
            try:
                temp_c = int(round(float(parts[2])))
            except ValueError:
                temp_c = None
        return vram_u, vram_t, temp_c
    except Exception:
        return None, None, None


def get_vram_usage_gb() -> Tuple[Optional[float], Optional[float]]:
    vu, vt, _ = get_gpu_telemetry()
    return vu, vt


def get_ram_usage_gb() -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Retorna (used_gb, avail_gb, total_gb) via /proc/meminfo."""
    try:
        mem: Dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0])
        tot_kb = mem.get("MemTotal", 0)
        avail_kb = mem.get("MemAvailable", 0)
        if tot_kb <= 0:
            return None, None, None
        used = round(max(0, tot_kb - avail_kb) / (1024 * 1024), 1)
        avail = round(avail_kb / (1024 * 1024), 1)
        tot = round(tot_kb / (1024 * 1024), 1)
        return used, avail, tot
    except Exception:
        return None, None, None


def is_tcp_port_open(port: int, timeout_s: float = 0.25) -> bool:
    """Verifica via TCP connect se o servidor segue em LISTEN (instantaneo mesmo durante prefill longo)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout_s)
            return s.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return False


def probe_server_status(port: int, timeout_s: float = 0.8) -> str:
    """
    Consulta GET /health do llama-server.
    Retorna:
      - 'idle' : HTTP 200 e slot livre (pronto)
      - 'busy' : HTTP 200 com slot em processamento (slots_processing > 0 / no slot available)
      - 'down' : conexao recusada, HTTP != 200 ou timeout (ex.: prefill longo segurando /health)
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=timeout_s) as resp:
            if resp.status != 200:
                return "down"
            raw = resp.read().decode("utf-8", errors="ignore").strip()
            if raw:
                try:
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        proc_slots = int(data.get("slots_processing", 0) or 0)
                        status_txt = str(data.get("status", "")).lower()
                        if proc_slots > 0 or status_txt == "no slot available":
                            return "busy"
                except Exception:
                    pass
            return "idle"
    except Exception:
        return "down"


def probe_server_health(port: int, timeout_s: float = 0.8) -> bool:
    return probe_server_status(port, timeout_s=timeout_s) != "down"


def probe_lora_state(port: int, timeout_s: float = 0.8) -> Tuple[Optional[int], bool]:
    """Consulta GET /lora-adapters. Retorna (adapter_id, active) ou (None, False)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/lora-adapters", timeout=timeout_s) as resp:
            if resp.status != 200:
                return None, False
            data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, list) or not data:
                return None, False
            chosen = next(
                (item for item in data if isinstance(item, dict) and "cyber" in str(item.get("path", "")).lower()),
                data[0] if isinstance(data[0], dict) else None,
            )
            if not isinstance(chosen, dict) or "id" not in chosen:
                return None, False
            return int(chosen["id"]), float(chosen.get("scale", 0.0) or 0.0) > 0.01
    except Exception:
        return None, False


def apply_lora_scale(port: int, adapter_id: int, scale: float, timeout_s: float = 2.0) -> bool:
    """Alterna o LoRA ao vivo via POST /lora-adapters sem reiniciar o servidor."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps([{"id": adapter_id, "scale": scale}]).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/lora-adapters",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return resp.status == 200
    except Exception:
        return False


def _draw_four_point_star(
    draw: Any, cx: float, cy: float, outer_r: float, inner_r: float, fill: Tuple[int, int, int, int]
) -> None:
    """Desenha uma estrela de 4 pontas (simbolo de IA + alusao ao Qwen4) com curvas suaves."""
    pts: List[Tuple[float, float]] = []
    steps = 16
    for q in range(4):
        a0 = q * (3.14159265 / 2.0) - (3.14159265 / 2.0)
        a1 = a0 + (3.14159265 / 2.0)
        # Curva bezier quadratica entre ponta externa -> vertice interno -> proxima ponta externa
        import math

        p0 = (cx + math.cos(a0) * outer_r, cy + math.sin(a0) * outer_r)
        amid = (a0 + a1) / 2.0
        p1 = (cx + math.cos(amid) * inner_r, cy + math.sin(amid) * inner_r)
        p2 = (cx + math.cos(a1) * outer_r, cy + math.sin(a1) * outer_r)
        for i in range(steps):
            t = i / float(steps)
            u = 1.0 - t
            x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
            y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
            pts.append((x, y))
    draw.polygon(pts, fill=fill)


def _render_icon_image(state: str, size: int = 64) -> Any:
    """
    Renderiza o emblema custom do Qwen4 Turing Lab em alta resolucao (256x256 -> LANCZOS):
      - Squircle de vidro escuro com pinos sutis de silicio (GPU Turing)
      - 3 arcos concentricos / camadas (hierarquia NVMe -> RAM -> GDDR6 ClassLRU)
      - Estrela 4-pontas luminosa no nucleo (IA + Qwen4) em gradiente roxo -> azul -> ciano
    """
    import math
    from PIL import Image, ImageDraw, ImageFilter  # type: ignore

    S = 256
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    palettes = {
        "off": {
            "bg": (20, 27, 42, 255),
            "ring": (100, 116, 139, 235),
            "pin": (100, 116, 139, 170),
            "arc1": (100, 116, 139, 140),
            "arc2": (148, 163, 184, 175),
            "glow": (100, 116, 139, 55),
            "star_outer": (148, 163, 184, 240),
            "star_inner": (226, 232, 240, 255),
            "dot": None,
        },
        "starting": {
            "bg": (34, 22, 16, 255),
            "ring": (251, 191, 36, 255),
            "pin": (245, 158, 11, 210),
            "arc1": (139, 92, 246, 210),
            "arc2": (251, 191, 36, 235),
            "glow": (245, 158, 11, 145),
            "star_outer": (251, 191, 36, 255),
            "star_inner": (255, 251, 235, 255),
            "dot": (251, 191, 36, 255),
        },
        "on": {
            "bg": (14, 18, 36, 255),
            "ring": (139, 92, 246, 255),
            "pin": (56, 189, 248, 220),
            "arc1": (139, 92, 246, 235),   # roxo (ClassLRU / GDDR6)
            "arc2": (59, 130, 246, 240),   # azul eletrico (KV IQ4)
            "glow": (124, 58, 237, 170),
            "star_outer": (56, 189, 248, 255),  # ciano luminoso
            "star_inner": (248, 250, 252, 255),
            "dot": (16, 185, 129, 255),    # esmeralda online
        },
        "busy": {
            "bg": (12, 26, 46, 255),
            "ring": (56, 189, 248, 255),        # ciano vivo (pulso ativo)
            "pin": (192, 132, 252, 255),        # violeta brilhante
            "arc1": (34, 211, 238, 255),
            "arc2": (168, 85, 247, 255),
            "glow": (34, 211, 238, 215),
            "star_outer": (224, 242, 254, 255),
            "star_inner": (255, 255, 255, 255),
            "dot": (56, 189, 248, 255),         # ponto ciano pulsante
        },
    }
    p = palettes.get(state, palettes["on"])

    # 1. Pinos discretos de chip GPU nos 4 lados (simbolizando otimizacao de silicio)
    pin_positions = (84, 128, 172)
    for pos in pin_positions:
        draw.rounded_rectangle((pos - 5, 10, pos + 5, 34), radius=4, fill=p["pin"])
        draw.rounded_rectangle((pos - 5, S - 34, pos + 5, S - 10), radius=4, fill=p["pin"])
        draw.rounded_rectangle((10, pos - 5, 34, pos + 5), radius=4, fill=p["pin"])
        draw.rounded_rectangle((S - 34, pos - 5, S - 10, pos + 5), radius=4, fill=p["pin"])

    # 2. Corpo squircle de vidro escuro com borda luminosa
    pad = 28
    draw.rounded_rectangle((pad, pad, S - pad, S - pad), radius=54, fill=p["bg"], outline=p["ring"], width=10)

    # 3. Backlight radial interno (efeito vidro + aurora)
    glow_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_layer)
    gdraw.ellipse((54, 54, S - 54, S - 54), fill=p["glow"])
    if state in ("on", "busy"):
        gdraw.ellipse((86, 46, S - 46, S - 86), fill=(34, 211, 238, 165 if state == "busy" else 115))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=22))
    img = Image.alpha_composite(img, glow_layer)
    draw = ImageDraw.Draw(img)

    # 4. Arcos orbitais duplos (aludindo ao 'Q' do Qwen4 + fluxo de memoria 3-tier otimizado)
    draw.arc((54, 54, S - 54, S - 54), start=210, end=350, fill=p["arc2"], width=10)
    draw.arc((54, 54, S - 54, S - 54), start=30, end=170, fill=p["arc1"], width=10)
    # Pequena "cauda" diagonal elegante no quadrante inferior direito (remetendo ao Q + seta de ganho)
    cx, cy = S / 2.0, S / 2.0
    draw.line((cx + 38, cy + 38, cx + 62, cy + 62), fill=p["arc2"], width=11)

    # 5. Estrela 4-pontas de IA (Qwen4) no centro — camada externa ciano/roxa + nucleo branco brilhante
    _draw_four_point_star(draw, cx, cy, outer_r=56.0, inner_r=15.0, fill=p["star_outer"])
    _draw_four_point_star(draw, cx, cy, outer_r=36.0, inner_r=10.0, fill=p["star_inner"])

    # 6. Ponto de status vivo no canto inferior direito quando ativo/carregando
    if p["dot"] is not None:
        r_dot = 26
        dx, dy = S - 40, S - 40
        draw.ellipse((dx - r_dot - 6, dy - r_dot - 6, dx + r_dot + 6, dy + r_dot + 6), fill=(10, 14, 26, 255))
        draw.ellipse((dx - r_dot, dy - r_dot, dx + r_dot, dy + r_dot), fill=p["dot"])

    # Re-desenha a borda do squircle se algum brilho vazou
    _ = math.pi
    return img.resize((size, size), Image.Resampling.LANCZOS)


def generate_tray_icons() -> Dict[str, str]:
    """Gera 4 icones PNG nitidos (off/starting/on/busy) + versao 128px para o menu de apps/painel."""
    fallback = {
        "off": "media-playback-stop",
        "starting": "emblem-synchronizing",
        "on": "emblem-default",
        "busy": "emblem-synchronizing",
    }
    try:
        import PIL  # noqa: F401
    except Exception:
        return fallback

    ICON_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    for state in ("off", "starting", "on", "busy"):
        out_path = ICON_DIR / f"qwen4-{state}.png"
        _render_icon_image(state, size=64).save(out_path)
        paths[state] = str(out_path)
    # Versao 128x128 nitida para o cabecalho do Painel Glass e icone do Ubuntu Dock
    for state in ("off", "starting", "on", "busy"):
        hd_path = ICON_DIR / f"qwen4-{state}-hd.png"
        _render_icon_image(state, size=128).save(hd_path)
        paths[f"{state}_hd"] = str(hd_path)
    return paths


def install_autostart(lang: str = "") -> int:
    tr = STRINGS[detect_lang(lang)]
    icons = generate_tray_icons()
    icon_dest_dir = Path.home() / ".local" / "share" / "icons"
    icon_dest_dir.mkdir(parents=True, exist_ok=True)
    icon_field = "utilities-terminal"
    src_icon = Path(icons.get("on_hd", icons.get("on", "")))
    if src_icon.exists():
        dst_icon = icon_dest_dir / "qwen4-turing-lab.png"
        dst_icon.write_bytes(src_icon.read_bytes())
        icon_field = str(dst_icon)

    autostart_content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Qwen4 Local AI (Tray)\n"
        f"Comment={tr['desktop_comment']}\n"
        f"Exec={sys.executable} {SCRIPT_DIR / 'tray_app.py'}\n"
        f"Path={REPO_ROOT}\n"
        f"Icon={icon_field}\n"
        "Terminal=false\n"
        "Categories=Development;Utility;\n"
        "X-GNOME-Autostart-enabled=true\n"
    )
    app_menu_content = autostart_content.replace(
        f"Exec={sys.executable} {SCRIPT_DIR / 'tray_app.py'}",
        f"Exec={sys.executable} {SCRIPT_DIR / 'tray_app.py'} --show",
    )
    AUTOSTART_DESKTOP.parent.mkdir(parents=True, exist_ok=True)
    AUTOSTART_DESKTOP.write_text(autostart_content, encoding="utf-8")
    APP_MENU_DESKTOP.parent.mkdir(parents=True, exist_ok=True)
    APP_MENU_DESKTOP.write_text(app_menu_content, encoding="utf-8")
    print(f"[OK] Autostart instalado em: {AUTOSTART_DESKTOP}")
    print(f"[OK] Atalho do painel criado em: {APP_MENU_DESKTOP}")
    print("[INFO] No login nasce discreto na barra (0 MB VRAM); clicar no app abre o Painel Glass.")
    return 0


def uninstall_autostart() -> int:
    removed = False
    for target in (AUTOSTART_DESKTOP, APP_MENU_DESKTOP):
        if target.exists():
            target.unlink()
            print(f"[OK] Removido: {target}")
            removed = True
    if not removed:
        print("[INFO] Nenhum arquivo de autostart encontrado.")
    return 0


def run_tray(
    show_on_start: bool = False,
    lang_override: str = "",
    screenshot_path: str = "",
    screenshot_ctx: int = 131072,
) -> int:
    active_lang = detect_lang(lang_override)
    try:
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        from doctor import detect_gpu as _detect_gpu  # noqa: E402

        detected_gpu_info = _detect_gpu()
    except Exception:
        detected_gpu_info = None
    host_ram_total_gb = float(get_ram_usage_gb()[2] or 0.0)
    has_cyber_merged = CYBER_MERGED_PATH.exists()
    tr = {
        **STRINGS[active_lang],
        **build_tray_cyber_strings(detected_gpu_info, active_lang, merged_available=has_cyber_merged),
    }
    lock_file = None
    if not screenshot_path:
        # Instancia unica: se ja estiver rodando e passou --show, sinaliza SIGUSR1 para abrir/alternar o painel!
        lock_file = open(LOCK_PATH, "w", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if show_on_start and PID_PATH.exists():
                try:
                    old_pid = int(PID_PATH.read_text(encoding="utf-8").strip())
                    os.kill(old_pid, signal.SIGUSR1)
                    return 0
                except Exception:
                    pass
            print("[INFO] O Qwen4 Tray ja esta rodando na barra superior.")
            return 0

        PID_PATH.write_text(str(os.getpid()), encoding="utf-8")

    try:
        import gi

        gi.require_version("Gtk", "3.0")
        gi.require_version("Gdk", "3.0")
        gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import Gdk, GdkPixbuf, GLib, Gtk  # type: ignore

        try:
            gi.require_version("AyatanaAppIndicator3", "0.1")
            from gi.repository import AyatanaAppIndicator3 as AppIndicator  # type: ignore
        except (ValueError, ImportError):
            gi.require_version("AppIndicator3", "0.1")
            from gi.repository import AppIndicator3 as AppIndicator  # type: ignore

        notify_ok = False
        try:
            gi.require_version("Notify", "0.7")
            from gi.repository import Notify  # type: ignore

            Notify.init("qwen4-turing-lab")
            notify_ok = True
        except Exception:
            Notify = None  # type: ignore
    except Exception as exc:
        print(f"[ERRO] Falha ao carregar GTK/AppIndicator3: {exc}")
        print("Instale no Ubuntu/Debian: sudo apt install -y gir1.2-ayatanaappindicator3-0.1")
        return 1

    icons = generate_tray_icons()

    base_css = b"""
    window.glass-window {
        background-color: transparent;
    }
    window.glass-window.shot-backdrop {
        background-color: #060913;
    }
    .glass-shell {
        background-color: rgba(10, 14, 26, 0.90);
        background-image:
            radial-gradient(circle at 18% 6%, rgba(139, 92, 246, 0.28), transparent 52%),
            radial-gradient(circle at 86% 10%, rgba(56, 189, 248, 0.22), transparent 50%),
            linear-gradient(180deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.0) 24%);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.62), 0 0 28px rgba(99, 102, 241, 0.20);
        padding: 18px;
    }
    .glass-shell.is-on {
        border: 1px solid rgba(139, 92, 246, 0.36);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.62), 0 0 34px rgba(99, 102, 241, 0.32), 0 0 18px rgba(34, 211, 238, 0.16);
    }
    .title-main {
        color: #f8fafc;
        font-family: "Ubuntu", "Inter", "Sans";
        font-size: 16px;
        font-weight: 700;
    }
    .title-sub {
        color: #94a3b8;
        font-family: "Ubuntu", "Inter", "Sans";
        font-size: 11px;
    }
    .title-sub.online {
        color: #6ee7b7;
    }
    .title-sub.busy {
        color: #38bdf8;
    }
    .title-sub.starting {
        color: #fcd34d;
    }
    .section-label {
        color: #64748b;
        font-family: "Ubuntu", "Inter", "Sans";
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1px;
    }
    .card-title {
        color: #f1f5f9;
        font-family: "Ubuntu", "Inter", "Sans";
        font-size: 12.5px;
        font-weight: 700;
    }
    .card-sub {
        color: #94a3b8;
        font-family: "Ubuntu", "Inter", "Sans";
        font-size: 10.5px;
    }
    .card-sub.cyber-active {
        color: #fcd34d;
    }
    .card-sub.vision-active {
        color: #67e8f9;
    }
    .cyber-warn-badge {
        color: #fbbf24;
        background-color: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(251, 191, 36, 0.34);
        border-radius: 999px;
        padding: 1px 7px;
        font-family: "Ubuntu Mono", "Monospace";
        font-size: 9.5px;
        font-weight: 700;
    }
    .cyber-warn-badge.active {
        color: #fef3c7;
        background-color: rgba(245, 158, 11, 0.30);
        border: 1px solid rgba(251, 191, 36, 0.80);
        box-shadow: 0 0 10px rgba(245, 158, 11, 0.35);
    }
    .cyber-warn-badge.fast {
        color: #67e8f9;
        background-color: rgba(34, 211, 238, 0.14);
        border: 1px solid rgba(34, 211, 238, 0.36);
    }
    .cyber-warn-badge.fast.active {
        color: #ecfeff;
        background-color: rgba(16, 185, 129, 0.28);
        border: 1px solid rgba(52, 211, 153, 0.82);
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.38);
    }
    switch.cyber-switch {
        min-width: 46px;
        min-height: 24px;
        border-radius: 999px;
        background-color: rgba(255, 255, 255, 0.10);
        background-image: none;
        border: 1px solid rgba(255, 255, 255, 0.20);
        color: transparent;
        font-size: 1px;
        transition: all 220ms ease;
    }
    switch.cyber-switch:hover {
        border: 1px solid rgba(251, 191, 36, 0.78);
        box-shadow: 0 0 12px rgba(245, 158, 11, 0.38);
    }
    switch.cyber-switch:checked {
        background-image: linear-gradient(135deg, #f59e0b, #ea580c 55%, #a855f7);
        border: 1px solid rgba(253, 224, 71, 0.80);
        box-shadow: 0 0 14px rgba(245, 158, 11, 0.50), 0 0 22px rgba(168, 85, 247, 0.26);
    }
    switch.cyber-switch slider {
        min-width: 18px;
        min-height: 18px;
        margin: 2px;
        border-radius: 999px;
        background-color: #f8fafc;
        background-image: none;
        border: none;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.40);
        transition: all 200ms ease;
    }
    switch.vision-switch {
        min-width: 46px;
        min-height: 24px;
        border-radius: 999px;
        background-color: rgba(255, 255, 255, 0.10);
        background-image: none;
        border: 1px solid rgba(255, 255, 255, 0.20);
        color: transparent;
        font-size: 1px;
        transition: all 220ms ease;
    }
    switch.vision-switch:hover {
        border: 1px solid rgba(56, 189, 248, 0.80);
        box-shadow: 0 0 12px rgba(34, 211, 238, 0.38);
    }
    switch.vision-switch:checked {
        background-image: linear-gradient(135deg, #06b6d4, #3b82f6 55%, #8b5cf6);
        border: 1px solid rgba(103, 232, 249, 0.85);
        box-shadow: 0 0 14px rgba(34, 211, 238, 0.50), 0 0 22px rgba(139, 92, 246, 0.26);
    }
    switch.vision-switch slider {
        min-width: 18px;
        min-height: 18px;
        margin: 2px;
        border-radius: 999px;
        background-color: #f8fafc;
        background-image: none;
        border: none;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.40);
        transition: all 200ms ease;
    }
    .card-badge {
        color: #7dd3fc;
        font-family: "Ubuntu Mono", "Monospace";
        font-size: 10.5px;
        font-weight: 700;
    }
    .temp-pill {
        color: #67e8f9;
        background-color: rgba(34, 211, 238, 0.13);
        border: 1px solid rgba(34, 211, 238, 0.32);
        border-radius: 999px;
        padding: 1px 7px;
        font-family: "Ubuntu Mono", "Monospace";
        font-size: 10px;
        font-weight: 700;
    }
    .temp-pill.warm {
        color: #fbbf24;
        background-color: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(251, 191, 36, 0.45);
    }
    .temp-pill.hot {
        color: #fca5a5;
        background-color: rgba(239, 68, 68, 0.22);
        border: 1px solid rgba(248, 113, 113, 0.65);
    }
    .metric-label {
        color: #cbd5e1;
        font-family: "Ubuntu", "Inter", "Sans";
        font-size: 11px;
        font-weight: 600;
    }
    .metric-val {
        color: #94a3b8;
        font-family: "Ubuntu Mono", "Monospace";
        font-size: 11px;
    }
    .pill-label {
        color: #e2e8f0;
        font-family: "Ubuntu", "Inter", "Sans";
        font-size: 11.5px;
        font-weight: 600;
    }
    /* Switch estilizado Gemini Glass */
    switch.qwen-switch {
        min-width: 56px;
        min-height: 30px;
        border-radius: 999px;
        background-color: rgba(255, 255, 255, 0.10);
        background-image: none;
        border: 1px solid rgba(255, 255, 255, 0.20);
        color: transparent;
        font-size: 1px;
        transition: all 220ms ease;
    }
    switch.qwen-switch:hover {
        border: 1px solid rgba(167, 139, 250, 0.85);
        box-shadow: 0 0 16px rgba(139, 92, 246, 0.45), 0 0 24px rgba(59, 130, 246, 0.25);
    }
    switch.qwen-switch:checked {
        background-image: linear-gradient(135deg, #8b5cf6, #3b82f6 58%, #10b981);
        border: 1px solid rgba(125, 211, 252, 0.72);
        box-shadow: 0 0 18px rgba(139, 92, 246, 0.55), 0 0 28px rgba(56, 189, 248, 0.30);
    }
    switch.qwen-switch.starting {
        background-image: linear-gradient(135deg, #8b5cf6, #f59e0b);
        border: 1px solid rgba(251, 191, 36, 0.85);
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.50);
    }
    switch.qwen-switch slider {
        min-width: 24px;
        min-height: 24px;
        margin: 2px;
        border-radius: 999px;
        background-color: #f8fafc;
        background-image: none;
        border: none;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.40);
        transition: all 200ms ease;
    }
    /* Barras de telemetria */
    progressbar.tel-bar trough {
        min-height: 7px;
        border-radius: 999px;
        background-color: rgba(255, 255, 255, 0.08);
        border: none;
    }
    progressbar.tel-bar.vram progress {
        min-height: 7px;
        border-radius: 999px;
        background-image: linear-gradient(90deg, #8b5cf6, #3b82f6, #22d3ee);
        border: none;
    }
    progressbar.tel-bar.vram-hot progress {
        min-height: 7px;
        border-radius: 999px;
        background-image: linear-gradient(90deg, #f59e0b, #ef4444);
        border: none;
    }
    progressbar.tel-bar.ram progress {
        min-height: 7px;
        border-radius: 999px;
        background-image: linear-gradient(90deg, #6366f1, #38bdf8);
        border: none;
    }
    """
    global_provider = Gtk.CssProvider()
    global_provider.load_from_data(base_css)
    Gtk.StyleContext.add_provider_for_screen(
        Gdk.Screen.get_default(), global_provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )

    class GlowGlassCard(Gtk.EventBox):
        """
        Card/Botao de vidro com borda e backlight radial roxo -> azul -> ciano
        que acompanha o ponteiro do mouse em tempo real (100% GTK3 CSS nativo).
        """

        def __init__(
            self,
            child: Gtk.Widget,
            on_click: Optional[Callable[[], None]] = None,
            radius: int = 14,
            active: bool = False,
        ) -> None:
            super().__init__()
            self.on_click = on_click
            self.radius = radius
            self.active = active
            self.hovered = False
            self._last_update = 0.0

            self.outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            self.inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            self.inner.pack_start(child, True, True, 0)
            self.outer.pack_start(self.inner, True, True, 0)
            self.add(self.outer)

            self.outer_css = Gtk.CssProvider()
            self.inner_css = Gtk.CssProvider()
            self.outer.get_style_context().add_provider(self.outer_css, Gtk.STYLE_PROVIDER_PRIORITY_USER)
            self.inner.get_style_context().add_provider(self.inner_css, Gtk.STYLE_PROVIDER_PRIORITY_USER)

            self.add_events(
                Gdk.EventMask.POINTER_MOTION_MASK
                | Gdk.EventMask.ENTER_NOTIFY_MASK
                | Gdk.EventMask.LEAVE_NOTIFY_MASK
                | Gdk.EventMask.BUTTON_PRESS_MASK
            )
            self.connect("motion-notify-event", self._on_motion)
            self.connect("enter-notify-event", self._on_enter)
            self.connect("leave-notify-event", self._on_leave)
            self.connect("button-press-event", self._on_press)

            self._apply_idle()

        def set_active(self, active: bool) -> None:
            if self.active != active:
                self.active = active
                if not self.hovered:
                    self._apply_idle()

        def _apply_idle(self) -> None:
            r = self.radius
            ri = max(4, r - 2)
            if self.active:
                outer_css = (
                    f"box {{ border-radius: {r}px; padding: 1.5px; "
                    "background-image: linear-gradient(135deg, rgba(167, 139, 250, 0.88), "
                    "rgba(59, 130, 246, 0.82) 55%, rgba(34, 211, 238, 0.85)); "
                    "box-shadow: 0 0 16px rgba(139, 92, 246, 0.30), 0 0 22px rgba(59, 130, 246, 0.16); }"
                )
                inner_css = (
                    f"box {{ border-radius: {ri}px; "
                    "background-color: rgba(17, 23, 42, 0.94); "
                    "background-image: linear-gradient(135deg, rgba(139, 92, 246, 0.18), rgba(59, 130, 246, 0.12)); }"
                )
            else:
                outer_css = (
                    f"box {{ border-radius: {r}px; padding: 1px; "
                    "background-color: rgba(255, 255, 255, 0.11); background-image: none; box-shadow: none; }"
                )
                inner_css = (
                    f"box {{ border-radius: {ri}px; "
                    "background-color: rgba(15, 20, 35, 0.88); background-image: none; }"
                )
            self.outer_css.load_from_data(outer_css.encode("utf-8"))
            self.inner_css.load_from_data(inner_css.encode("utf-8"))

        def _apply_hover(self, x: float, y: float) -> None:
            r = self.radius
            ri = max(4, r - 2)
            px, py = int(x), int(y)
            outer_css = (
                f"box {{ border-radius: {r}px; padding: 1.5px; "
                f"background-image: radial-gradient(circle at {px}px {py}px, "
                "rgba(196, 132, 252, 0.98), rgba(59, 130, 246, 0.92) 44%, "
                "rgba(34, 211, 238, 0.38) 76%, rgba(255, 255, 255, 0.12)); "
                "box-shadow: 0 0 18px rgba(139, 92, 246, 0.42), 0 0 28px rgba(59, 130, 246, 0.24); }"
            )
            inner_css = (
                f"box {{ border-radius: {ri}px; "
                "background-color: rgba(16, 22, 40, 0.92); "
                f"background-image: radial-gradient(circle at {px}px {py}px, "
                "rgba(139, 92, 246, 0.30), rgba(59, 130, 246, 0.16) 50%, transparent 84%); }"
            )
            self.outer_css.load_from_data(outer_css.encode("utf-8"))
            self.inner_css.load_from_data(inner_css.encode("utf-8"))

        def _on_enter(self, _w: Any, ev: Any) -> bool:
            self.hovered = True
            if self.on_click is not None:
                win = self.get_window()
                if win:
                    win.set_cursor(Gdk.Cursor.new_from_name(self.get_display(), "pointer"))
            self._apply_hover(ev.x, ev.y)
            return False

        def _on_motion(self, _w: Any, ev: Any) -> bool:
            if not self.hovered:
                return False
            now = time.monotonic()
            if now - self._last_update < 0.025:
                return False
            self._last_update = now
            self._apply_hover(ev.x, ev.y)
            return False

        def _on_leave(self, *_args: Any) -> bool:
            self.hovered = False
            win = self.get_window()
            if win:
                win.set_cursor(None)
            self._apply_idle()
            return False

        def _on_press(self, _w: Any, ev: Any) -> bool:
            if ev.button == 1 and self.on_click is not None:
                self.on_click()
                return True
            return False

    class GlassControlPanel(Gtk.Window):
        """Painel flutuante glassmorfico ancorado no topo direito (abaixo do Wi-Fi)."""

        def __init__(self, controller: Any) -> None:
            super().__init__(type=Gtk.WindowType.TOPLEVEL)
            self.ctrl = controller
            self._syncing_switch = False
            self._syncing_cyber = False
            self._syncing_vision = False

            self.set_title("Qwen4 Control Center")
            self.set_decorated(False)
            self.set_resizable(False)
            self.set_keep_above(True)
            self.set_skip_taskbar_hint(True)
            self.set_skip_pager_hint(True)
            self.set_app_paintable(True)
            self.set_size_request(408, -1)
            self.get_style_context().add_class("glass-window")

            screen = self.get_screen()
            visual = screen.get_rgba_visual()
            if visual is not None and screen.is_composited():
                self.set_visual(visual)

            self.add_events(Gdk.EventMask.KEY_PRESS_MASK | Gdk.EventMask.FOCUS_CHANGE_MASK)
            self.connect("key-press-event", self._on_key)
            self.connect("focus-out-event", self._on_focus_out)

            # Wrapper com margem externa para a sombra/glow do card aparecer sem corte
            outer_pad = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            outer_pad.set_margin_top(12)
            outer_pad.set_margin_bottom(14)
            outer_pad.set_margin_start(14)
            outer_pad.set_margin_end(14)
            self.add(outer_pad)

            self.shell = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=13)
            self.shell.get_style_context().add_class("glass-shell")
            outer_pad.pack_start(self.shell, True, True, 0)

            # ── Header: Emblema AI Chip + Titulo + Status + Switch Glass ───
            hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=11)
            self.header_icon = Gtk.Image()
            self._set_header_icon("off")
            hdr.pack_start(self.header_icon, False, False, 0)

            title_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            self.lbl_title = Gtk.Label(label=tr["panel_title"])
            self.lbl_title.set_xalign(0.0)
            self.lbl_title.get_style_context().add_class("title-main")

            self.lbl_sub = Gtk.Label(label=tr["status_off"].format(ctx="...", port=self.ctrl.port))
            self.lbl_sub.set_xalign(0.0)
            self.lbl_sub.get_style_context().add_class("title-sub")
            title_col.pack_start(self.lbl_title, False, False, 0)
            title_col.pack_start(self.lbl_sub, False, False, 0)

            self.switch = Gtk.Switch()
            self.switch.set_valign(Gtk.Align.CENTER)
            self.switch.get_style_context().add_class("qwen-switch")
            self.switch.connect("state-set", self._on_switch_toggled)

            hdr.pack_start(title_col, True, True, 0)
            hdr.pack_end(self.switch, False, False, 0)
            self.shell.pack_start(hdr, False, False, 0)

            # ── Modos (Grid 2x2 com Gemini Glow Hover) ─────────────────────
            lbl_m = Gtk.Label(label=tr["section_mode"])
            lbl_m.set_xalign(0.0)
            lbl_m.get_style_context().add_class("section-label")
            self.shell.pack_start(lbl_m, False, False, 0)

            grid = Gtk.Grid()
            grid.set_row_spacing(10)
            grid.set_column_spacing(10)
            grid.set_column_homogeneous(True)
            grid.set_margin_top(2)
            grid.set_margin_bottom(2)
            grid.set_margin_start(2)
            grid.set_margin_end(2)
            self.mode_cards: Dict[int, GlowGlassCard] = {}
            _gpu_info = detected_gpu_info
            dynamic_presets = build_tray_ctx_presets(_gpu_info, lang=active_lang, ram_total_gb=host_ram_total_gb)
            gpu_short_name = ""
            if _gpu_info is not None and getattr(_gpu_info, "detected", False):
                gpu_short_name = (
                    str(_gpu_info.name)
                    .replace("NVIDIA GeForce ", "")
                    .replace("NVIDIA ", "")
                    .strip()
                )
            for idx, (ctx_val, title_txt, sub_txt, badge_txt) in enumerate(dynamic_presets):
                box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
                box.set_margin_top(10)
                box.set_margin_bottom(10)
                box.set_margin_start(11)
                box.set_margin_end(11)

                top_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
                lt = Gtk.Label(label=title_txt)
                lt.set_xalign(0.0)
                lt.get_style_context().add_class("card-title")
                lb = Gtk.Label(label=badge_txt)
                lb.set_xalign(1.0)
                lb.get_style_context().add_class("card-badge")
                top_row.pack_start(lt, True, True, 0)
                top_row.pack_end(lb, False, False, 0)

                ls = Gtk.Label(label=sub_txt)
                ls.set_xalign(0.0)
                ls.get_style_context().add_class("card-sub")

                box.pack_start(top_row, False, False, 0)
                box.pack_start(ls, False, False, 0)

                card = GlowGlassCard(
                    box,
                    on_click=lambda c=ctx_val: self.ctrl.select_mode(c),
                    radius=13,
                    active=(ctx_val == self.ctrl.ctx),
                )
                self.mode_cards[ctx_val] = card
                grid.attach(card, idx % 2, idx // 2, 1, 1)
            self.shell.pack_start(grid, False, False, 0)

            # ── Cybersec Mode (LoRA hot-toggle + aviso de velocidade) ──────
            cyber_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            cyber_row.set_margin_top(9)
            cyber_row.set_margin_bottom(9)
            cyber_row.set_margin_start(12)
            cyber_row.set_margin_end(12)

            cyber_text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            cyber_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=7)
            self.lbl_cyber_title = Gtk.Label(label=tr["cyber_title"])
            self.lbl_cyber_title.set_xalign(0.0)
            self.lbl_cyber_title.get_style_context().add_class("card-title")

            self.lbl_cyber_warn = Gtk.Label(label=tr["cyber_warn_pill"])
            self.lbl_cyber_warn.get_style_context().add_class("cyber-warn-badge")
            if has_cyber_merged:
                self.lbl_cyber_warn.get_style_context().add_class("fast")
            self.lbl_cyber_warn.set_tooltip_text(tr["cyber_tooltip"])

            cyber_hdr.pack_start(self.lbl_cyber_title, False, False, 0)
            cyber_hdr.pack_start(self.lbl_cyber_warn, False, False, 0)

            self.lbl_cyber_sub = Gtk.Label(label=tr["cyber_sub_off"])
            self.lbl_cyber_sub.set_xalign(0.0)
            self.lbl_cyber_sub.get_style_context().add_class("card-sub")

            cyber_text.pack_start(cyber_hdr, False, False, 0)
            cyber_text.pack_start(self.lbl_cyber_sub, False, False, 0)

            self.cyber_switch = Gtk.Switch()
            self.cyber_switch.set_valign(Gtk.Align.CENTER)
            self.cyber_switch.get_style_context().add_class("cyber-switch")
            self.cyber_switch.set_tooltip_text(tr["cyber_tooltip"])
            self.cyber_switch.connect("state-set", self._on_cyber_toggled)

            cyber_row.pack_start(cyber_text, True, True, 0)
            cyber_row.pack_end(self.cyber_switch, False, False, 0)

            self.cyber_card = GlowGlassCard(cyber_row, on_click=None, radius=13, active=False)
            self.cyber_card.set_tooltip_text(tr["cyber_tooltip"])
            self.shell.pack_start(self.cyber_card, False, False, 0)

            # ── Vision (Imagens / Screenshots — padrao OFF p/ ClassLRU + MTP maximos) ──
            vtr_init = build_tray_vision_strings(
                detected_gpu_info,
                self.ctrl.ctx,
                active_lang,
                available=self.ctrl.vision_available,
                ram_total_gb=host_ram_total_gb,
            )
            vision_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            vision_row.set_margin_top(9)
            vision_row.set_margin_bottom(9)
            vision_row.set_margin_start(12)
            vision_row.set_margin_end(12)

            vision_text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            vision_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=7)
            self.lbl_vision_title = Gtk.Label(label=vtr_init["title"])
            self.lbl_vision_title.set_xalign(0.0)
            self.lbl_vision_title.get_style_context().add_class("card-title")

            self.lbl_vision_pill = Gtk.Label(label=vtr_init["pill"])
            self.lbl_vision_pill.get_style_context().add_class("cyber-warn-badge")
            if not vtr_init["pill_warn"]:
                self.lbl_vision_pill.get_style_context().add_class("fast")
            self.lbl_vision_pill.set_tooltip_text(vtr_init["tooltip"])

            vision_hdr.pack_start(self.lbl_vision_title, False, False, 0)
            vision_hdr.pack_start(self.lbl_vision_pill, False, False, 0)

            self.lbl_vision_sub = Gtk.Label(label=vtr_init["sub_off"])
            self.lbl_vision_sub.set_xalign(0.0)
            self.lbl_vision_sub.get_style_context().add_class("card-sub")

            vision_text.pack_start(vision_hdr, False, False, 0)
            vision_text.pack_start(self.lbl_vision_sub, False, False, 0)

            self.vision_switch = Gtk.Switch()
            self.vision_switch.set_valign(Gtk.Align.CENTER)
            self.vision_switch.get_style_context().add_class("vision-switch")
            self.vision_switch.set_tooltip_text(vtr_init["tooltip"])
            self.vision_switch.connect("state-set", self._on_vision_toggled)

            vision_row.pack_start(vision_text, True, True, 0)
            vision_row.pack_end(self.vision_switch, False, False, 0)

            self.vision_card = GlowGlassCard(vision_row, on_click=None, radius=13, active=False)
            self.vision_card.set_tooltip_text(vtr_init["tooltip"])
            self.shell.pack_start(self.vision_card, False, False, 0)

            # ── Telemetria ao vivo (VRAM + RAM) ────────────────────────────
            lbl_t = Gtk.Label(label=tr["section_telemetry"])
            lbl_t.set_xalign(0.0)
            lbl_t.get_style_context().add_class("section-label")
            self.shell.pack_start(lbl_t, False, False, 0)

            tel_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=7)
            tel_box.set_margin_top(10)
            tel_box.set_margin_bottom(11)
            tel_box.set_margin_start(12)
            tel_box.set_margin_end(12)

            v_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            lv = Gtk.Label(label=f"VRAM · {gpu_short_name}" if gpu_short_name else "VRAM")
            lv.set_xalign(0.0)
            lv.get_style_context().add_class("metric-label")
            self.lbl_vram = Gtk.Label(label="—")
            self.lbl_vram.set_xalign(1.0)
            self.lbl_vram.get_style_context().add_class("metric-val")
            self.lbl_gpu_temp = Gtk.Label(label="—°C")
            self.lbl_gpu_temp.get_style_context().add_class("temp-pill")
            v_right = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            v_right.pack_start(self.lbl_vram, False, False, 0)
            v_right.pack_end(self.lbl_gpu_temp, False, False, 0)
            v_row.pack_start(lv, False, False, 0)
            v_row.pack_end(v_right, False, False, 0)
            self.bar_vram = Gtk.ProgressBar()
            self.bar_vram.get_style_context().add_class("tel-bar")
            self.bar_vram.get_style_context().add_class("vram")

            r_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            lr = Gtk.Label(label="RAM")
            lr.set_xalign(0.0)
            lr.get_style_context().add_class("metric-label")
            self.lbl_ram = Gtk.Label(label="—")
            self.lbl_ram.set_xalign(1.0)
            self.lbl_ram.get_style_context().add_class("metric-val")
            r_row.pack_start(lr, False, False, 0)
            r_row.pack_end(self.lbl_ram, False, False, 0)
            self.bar_ram = Gtk.ProgressBar()
            self.bar_ram.get_style_context().add_class("tel-bar")
            self.bar_ram.get_style_context().add_class("ram")

            tel_box.pack_start(v_row, False, False, 0)
            tel_box.pack_start(self.bar_vram, False, False, 0)
            tel_box.pack_start(r_row, False, False, 0)
            tel_box.pack_start(self.bar_ram, False, False, 0)

            tel_card = GlowGlassCard(tel_box, on_click=None, radius=13, active=False)
            self.shell.pack_start(tel_card, False, False, 0)

            # ── Acoes rapidas (Pills com glow) ─────────────────────────────
            act_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            act_row.set_homogeneous(True)

            def make_pill(text: str, cb: Callable[[], None]) -> GlowGlassCard:
                lbl = Gtk.Label(label=text)
                lbl.set_margin_top(7)
                lbl.set_margin_bottom(7)
                lbl.set_margin_start(6)
                lbl.set_margin_end(6)
                lbl.get_style_context().add_class("pill-label")
                return GlowGlassCard(lbl, on_click=cb, radius=11, active=False)

            act_row.pack_start(make_pill(tr["btn_web"], self.ctrl.open_web), True, True, 0)
            act_row.pack_start(make_pill(tr["btn_copy"], self.ctrl.copy_api), True, True, 0)
            act_row.pack_start(make_pill(tr["btn_log"], self.ctrl.open_log), True, True, 0)
            act_row.pack_start(make_pill(tr["btn_close"], self.hide), True, True, 0)
            self.shell.pack_start(act_row, False, False, 0)

        def _set_header_icon(self, state: str) -> None:
            if state in ("busy", "external_busy"):
                icon_key = "busy_hd"
            elif state in ("on", "external"):
                icon_key = "on_hd"
            else:
                icon_key = f"{state}_hd"
            path = icons.get(icon_key) or icons.get("on", "")
            if path and Path(path).exists():
                try:
                    pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(path, 38, 38, True)
                    self.header_icon.set_from_pixbuf(pb)
                except Exception:
                    pass

        def _on_switch_toggled(self, _sw: Any, desired: bool) -> bool:
            if self._syncing_switch:
                return False
            if desired and self.ctrl.state == "off":
                self.ctrl.start_async()
            elif (not desired) and self.ctrl.state in ("on", "busy", "external", "external_busy", "starting"):
                self.ctrl.stop_async()
            return True

        def _on_cyber_toggled(self, _sw: Any, desired: bool) -> bool:
            if self._syncing_cyber:
                return False
            self.ctrl.set_cyber_mode_async(desired)
            return True

        def _on_vision_toggled(self, _sw: Any, desired: bool) -> bool:
            if self._syncing_vision:
                return False
            self.ctrl.set_vision_mode_async(desired)
            return True

        def position_top_right(self) -> None:
            display = Gdk.Display.get_default()
            mon = display.get_primary_monitor() or display.get_monitor(0)
            geo = mon.get_geometry()
            _min_w, nat_w = self.get_preferred_width()
            w = max(408, nat_w)
            x = geo.x + geo.width - w - 12
            y = geo.y + 38
            self.move(x, y)

        def toggle_visibility(self) -> None:
            if self.get_visible():
                self.hide()
            else:
                self.show_all()
                self.position_top_right()
                self.present()

        def update_view(
            self,
            state: str,
            ctx: int,
            port: int,
            vram_u: Optional[float],
            vram_t: Optional[float],
            ram_u: Optional[float],
            ram_a: Optional[float],
            ram_t: Optional[float],
            gpu_temp_c: Optional[int] = None,
            cyber_on: bool = False,
            cyber_available: bool = False,
            vision_on: bool = False,
            vision_available: bool = False,
        ) -> None:
            self._syncing_switch = True
            try:
                is_active = state in ("on", "busy", "external", "external_busy", "starting")
                self.switch.set_active(is_active)
                self.switch.set_state(is_active)
                sw_ctx = self.switch.get_style_context()
                if state == "starting":
                    sw_ctx.add_class("starting")
                else:
                    sw_ctx.remove_class("starting")
            finally:
                self._syncing_switch = False

            self._set_header_icon(state)
            sh_ctx = self.shell.get_style_context()
            sub_ctx = self.lbl_sub.get_style_context()
            sub_ctx.remove_class("online")
            sub_ctx.remove_class("busy")
            sub_ctx.remove_class("starting")

            ctx_k = f"{ctx // 1024}K" if ctx >= 1024 else str(ctx)
            cyber_tag = (" · Cyber ⚡" if has_cyber_merged else " · Cyber ⚠") if cyber_on else ""
            vision_tag = " · 📷" if (vision_on and vision_available) else ""
            extra_tag = cyber_tag + vision_tag
            if state == "on":
                sh_ctx.add_class("is-on")
                sub_ctx.add_class("online")
                self.lbl_sub.set_text(tr["status_on"].format(ctx=ctx_k, port=port) + extra_tag)
            elif state == "busy":
                sh_ctx.add_class("is-on")
                sub_ctx.add_class("busy")
                self.lbl_sub.set_text(tr["status_busy"].format(ctx=ctx_k, port=port) + extra_tag)
            elif state == "external":
                sh_ctx.add_class("is-on")
                sub_ctx.add_class("online")
                self.lbl_sub.set_text(tr["status_ext"].format(ctx=ctx_k, port=port) + extra_tag)
            elif state == "external_busy":
                sh_ctx.add_class("is-on")
                sub_ctx.add_class("busy")
                self.lbl_sub.set_text(tr["status_ext_busy"].format(ctx=ctx_k, port=port) + extra_tag)
            elif state == "starting":
                sh_ctx.add_class("is-on")
                sub_ctx.add_class("starting")
                self.lbl_sub.set_text(tr["status_starting"].format(ctx=ctx_k, port=port) + extra_tag)
            else:
                sh_ctx.remove_class("is-on")
                self.lbl_sub.set_text(tr["status_off"].format(ctx=ctx_k, port=port) + extra_tag)

            for c_val, card in self.mode_cards.items():
                card.set_active(c_val == ctx)

            # Atualiza card do Cybersec Mode (switch, aviso e tooltip)
            self._syncing_cyber = True
            try:
                eff_cyber = bool(cyber_on and cyber_available)
                self.cyber_switch.set_sensitive(cyber_available and state != "starting")
                self.cyber_switch.set_active(eff_cyber)
                self.cyber_switch.set_state(eff_cyber)
            finally:
                self._syncing_cyber = False

            self.cyber_card.set_active(bool(cyber_on and cyber_available))
            warn_ctx = self.lbl_cyber_warn.get_style_context()
            csub_ctx = self.lbl_cyber_sub.get_style_context()
            if not cyber_available:
                warn_ctx.remove_class("active")
                csub_ctx.remove_class("cyber-active")
                self.lbl_cyber_sub.set_text(tr["cyber_sub_missing"])
                self.cyber_card.set_tooltip_text(tr["cyber_tooltip_missing"])
                self.cyber_switch.set_tooltip_text(tr["cyber_tooltip_missing"])
                self.lbl_cyber_warn.set_tooltip_text(tr["cyber_tooltip_missing"])
            elif cyber_on:
                warn_ctx.add_class("active")
                csub_ctx.add_class("cyber-active")
                self.lbl_cyber_sub.set_text(tr["cyber_sub_on"])
                self.cyber_card.set_tooltip_text(tr["cyber_tooltip"])
                self.cyber_switch.set_tooltip_text(tr["cyber_tooltip"])
                self.lbl_cyber_warn.set_tooltip_text(tr["cyber_tooltip"])
            else:
                warn_ctx.remove_class("active")
                csub_ctx.remove_class("cyber-active")
                self.lbl_cyber_sub.set_text(tr["cyber_sub_off"])
                self.cyber_card.set_tooltip_text(tr["cyber_tooltip"])
                self.cyber_switch.set_tooltip_text(tr["cyber_tooltip"])
                self.lbl_cyber_warn.set_tooltip_text(tr["cyber_tooltip"])

            # Atualiza card do Vision (switch, pill dinamica 128K vs 256K e tooltip)
            vtr = build_tray_vision_strings(
                detected_gpu_info,
                ctx,
                active_lang,
                available=vision_available,
                ram_total_gb=host_ram_total_gb,
            )
            self._syncing_vision = True
            try:
                eff_vision = bool(vision_on and vision_available)
                self.vision_switch.set_sensitive(vision_available and state != "starting")
                self.vision_switch.set_active(eff_vision)
                self.vision_switch.set_state(eff_vision)
            finally:
                self._syncing_vision = False

            self.vision_card.set_active(bool(vision_on and vision_available))
            self.lbl_vision_pill.set_text(vtr["pill"])
            vp_ctx = self.lbl_vision_pill.get_style_context()
            vsub_ctx = self.lbl_vision_sub.get_style_context()
            if vtr["pill_warn"]:
                vp_ctx.remove_class("fast")
            else:
                vp_ctx.add_class("fast")
            if vision_on and vision_available:
                vp_ctx.add_class("active")
                if vtr["pill_warn"]:
                    vsub_ctx.remove_class("vision-active")
                    vsub_ctx.add_class("cyber-active")
                else:
                    vsub_ctx.remove_class("cyber-active")
                    vsub_ctx.add_class("vision-active")
                self.lbl_vision_sub.set_text(vtr["sub_on"])
            else:
                vp_ctx.remove_class("active")
                vsub_ctx.remove_class("vision-active")
                vsub_ctx.remove_class("cyber-active")
                self.lbl_vision_sub.set_text(vtr["sub_off"])
            self.vision_card.set_tooltip_text(vtr["tooltip"])
            self.vision_switch.set_tooltip_text(vtr["tooltip"])
            self.lbl_vision_pill.set_tooltip_text(vtr["tooltip"])

            if vram_u is not None and vram_t:
                ratio = max(0.0, min(1.0, vram_u / vram_t))
                self.lbl_vram.set_text(f"{vram_u:.2f} / {vram_t:.1f} GB")
                self.bar_vram.set_fraction(ratio)
                vc = self.bar_vram.get_style_context()
                if ratio >= 0.90:
                    vc.remove_class("vram")
                    vc.add_class("vram-hot")
                else:
                    vc.remove_class("vram-hot")
                    vc.add_class("vram")
            else:
                self.lbl_vram.set_text("N/A")
                self.bar_vram.set_fraction(0.0)

            tc = self.lbl_gpu_temp.get_style_context()
            tc.remove_class("warm")
            tc.remove_class("hot")
            if gpu_temp_c is not None:
                self.lbl_gpu_temp.set_text(f"{gpu_temp_c}°C")
                temp_cls = classify_gpu_temp(gpu_temp_c)
                if temp_cls in ("warm", "hot"):
                    tc.add_class(temp_cls)
                self.lbl_gpu_temp.show()
            else:
                self.lbl_gpu_temp.hide()

            if ram_u is not None and ram_t and ram_a is not None:
                self.lbl_ram.set_text(tr["ram_fmt"].format(used=ram_u, tot=ram_t, avail=ram_a))
                self.bar_ram.set_fraction(max(0.0, min(1.0, ram_u / ram_t)))
            else:
                self.lbl_ram.set_text("N/A")
                self.bar_ram.set_fraction(0.0)

        def _on_key(self, _w: Any, ev: Any) -> bool:
            if ev.keyval == Gdk.KEY_Escape:
                self.hide()
                return True
            return False

        def _on_focus_out(self, *_args: Any) -> bool:
            self.hide()
            return False

    class QwenTrayApp:
        def __init__(self) -> None:
            self.proc: Optional[subprocess.Popen] = None
            self.log_fp: Optional[Any] = None
            self.state: str = "off"
            self.busy: bool = False
            self.cyber_mode: bool = False  # Default sempre OFF (preserva velocidade maxima)
            self.cyber_merged: bool = CYBER_MERGED_PATH.exists()
            self.cyber_available: bool = self.cyber_merged or CYBER_LORA_PATH.exists()
            self.vision_mode: bool = False  # Default sempre OFF (0 VRAM; libera ClassLRU + MTP ate 256K)
            self.vision_available: bool = has_vision_mmproj()
            self._syncing_toggle_menu: bool = False
            self._syncing_cyber_menu: bool = False
            self._syncing_vision_menu: bool = False
            self._pulse_tid: Optional[int] = None
            self._pulse_phase: bool = False
            self._last_gpu_temp: Optional[int] = None
            self._last_block_reason: str = ""

            prof = load_profile()
            self.port: int = int(prof.get("preferred_port", 19240) or 19240)
            self.ctx: int = int(prof.get("recommended_ctx", 131072) or 131072)

            self.panel = GlassControlPanel(self)

            self.indicator = AppIndicator.Indicator.new(
                "qwen4-turing-lab-tray",
                icons["off"],
                AppIndicator.IndicatorCategory.APPLICATION_STATUS,
            )
            self.indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
            self.indicator.set_title("Qwen4 Local AI")

            self.menu = Gtk.Menu()

            self.item_panel = Gtk.MenuItem(label=tr["menu_panel"])
            self.item_panel.connect("activate", lambda *_: self.panel.toggle_visibility())
            self.menu.append(self.item_panel)
            self.indicator.set_secondary_activate_target(self.item_panel)

            self.menu.append(Gtk.SeparatorMenuItem())

            self.item_status = Gtk.MenuItem(label=tr["tray_off"].format(ctx=self._ctx_short(), port=self.port, vram=""))
            self.item_status.set_sensitive(False)
            self.menu.append(self.item_status)

            self.item_toggle = Gtk.CheckMenuItem(label=tr["menu_start"])
            self.item_toggle.set_active(False)
            self.item_toggle.connect("toggled", self._on_menu_server_toggled)
            self.menu.append(self.item_toggle)

            self.item_cyber = Gtk.CheckMenuItem(
                label=tr["menu_cyber_off"] if self.cyber_available else tr["menu_cyber_missing"]
            )
            self.item_cyber.set_active(False)
            self.item_cyber.set_sensitive(self.cyber_available)
            self.item_cyber.connect("toggled", self._on_menu_cyber_toggled)
            self.menu.append(self.item_cyber)

            vtr_menu = build_tray_vision_strings(
                detected_gpu_info,
                self.ctx,
                active_lang,
                available=self.vision_available,
                ram_total_gb=host_ram_total_gb,
            )
            self.item_vision = Gtk.CheckMenuItem(label=vtr_menu["menu_off"])
            self.item_vision.set_active(False)
            self.item_vision.set_sensitive(self.vision_available)
            self.item_vision.connect("toggled", self._on_menu_vision_toggled)
            self.menu.append(self.item_vision)

            self.menu.append(Gtk.SeparatorMenuItem())

            self.item_web = Gtk.MenuItem(label=tr["menu_web"].format(port=self.port))
            self.item_web.connect("activate", lambda *_: self.open_web())
            self.menu.append(self.item_web)

            self.item_quit = Gtk.MenuItem(label=tr["menu_quit"])
            self.item_quit.connect("activate", self.on_quit)
            self.menu.append(self.item_quit)

            self.menu.show_all()
            self.indicator.set_menu(self.menu)

            self.refresh_async()
            GLib.timeout_add_seconds(3, self.on_timer)

            if show_on_start:
                GLib.idle_add(self.panel.toggle_visibility)

        def notify(self, title: str, body: str) -> None:
            if notify_ok and Notify is not None:
                try:
                    n = Notify.Notification.new(title, body, icons.get(self.state if self.state in icons else "on"))
                    n.show()
                except Exception:
                    pass

        def _ctx_short(self) -> str:
            return f"{self.ctx // 1024}K" if self.ctx >= 1024 else str(self.ctx)

        def _on_menu_server_toggled(self, item: Any) -> None:
            if self._syncing_toggle_menu:
                return
            desired = bool(item.get_active())
            if desired and self.state == "off":
                self.start_async()
            elif (not desired) and self.state in ("on", "busy", "external", "external_busy", "starting"):
                self.stop_async()

        def _on_menu_cyber_toggled(self, item: Any) -> None:
            if self._syncing_cyber_menu:
                return
            self.set_cyber_mode_async(bool(item.get_active()))

        def _on_menu_vision_toggled(self, item: Any) -> None:
            if self._syncing_vision_menu:
                return
            self.set_vision_mode_async(bool(item.get_active()))

        def _start_pulse(self) -> None:
            if self._pulse_tid is None:
                self._pulse_phase = True
                self.indicator.set_icon_full(icons["busy"], "Qwen4 processing")
                self._pulse_tid = GLib.timeout_add(650, self._on_pulse_tick)

        def _stop_pulse(self) -> None:
            if self._pulse_tid is not None:
                try:
                    GLib.source_remove(self._pulse_tid)
                except Exception:
                    pass
                self._pulse_tid = None
                self._pulse_phase = False

        def _on_pulse_tick(self) -> bool:
            if self.state not in ("busy", "external_busy"):
                self._pulse_tid = None
                self._pulse_phase = False
                return False
            self._pulse_phase = not self._pulse_phase
            key = "busy" if self._pulse_phase else "on"
            self.indicator.set_icon_full(icons[key], f"Qwen4 {self.state}")
            return True

        def apply_ui(
            self,
            state: str,
            vram_u: Optional[float],
            vram_t: Optional[float],
            ram_u: Optional[float],
            ram_a: Optional[float],
            ram_t: Optional[float],
            gpu_temp_c: Optional[int] = None,
        ) -> bool:
            if gpu_temp_c is not None:
                self._last_gpu_temp = gpu_temp_c
            eff_temp = gpu_temp_c if gpu_temp_c is not None else self._last_gpu_temp
            self.state = state
            if state in ("busy", "external_busy"):
                self._start_pulse()
            else:
                self._stop_pulse()
                icon_key = "on" if state in ("on", "external") else state
                self.indicator.set_icon_full(icons[icon_key], f"Qwen4 {state}")

            temp_sfx = f" · {eff_temp}°C" if eff_temp is not None else ""
            vram_txt = f" | VRAM {vram_u:.2f}/{vram_t:.1f} GB{temp_sfx}" if (vram_u is not None and vram_t) else ""
            cyber_tray = (" | Cyber ⚡" if self.cyber_merged else " | Cyber ⚠") if (self.cyber_mode and self.cyber_available) else ""
            if state == "on":
                self.item_status.set_label(
                    tr["tray_on"].format(ctx=self._ctx_short(), port=self.port, vram=vram_txt) + cyber_tray
                )
                toggle_lbl = tr["menu_stop"]
                toggle_checked = True
                self.item_web.set_sensitive(True)
            elif state == "busy":
                self.item_status.set_label(
                    tr["tray_busy"].format(ctx=self._ctx_short(), port=self.port, vram=vram_txt) + cyber_tray
                )
                toggle_lbl = tr["menu_stop"]
                toggle_checked = True
                self.item_web.set_sensitive(True)
            elif state == "external":
                self.item_status.set_label(
                    tr["tray_ext"].format(ctx=self._ctx_short(), port=self.port, vram=vram_txt) + cyber_tray
                )
                toggle_lbl = tr["menu_stop_ext"]
                toggle_checked = True
                self.item_web.set_sensitive(True)
            elif state == "external_busy":
                self.item_status.set_label(
                    tr["tray_ext_busy"].format(ctx=self._ctx_short(), port=self.port, vram=vram_txt) + cyber_tray
                )
                toggle_lbl = tr["menu_stop_ext"]
                toggle_checked = True
                self.item_web.set_sensitive(True)
            elif state == "starting":
                self.item_status.set_label(
                    tr["tray_starting"].format(ctx=self._ctx_short(), port=self.port, vram=vram_txt) + cyber_tray
                )
                toggle_lbl = tr["menu_cancel"]
                toggle_checked = True
                self.item_web.set_sensitive(False)
            else:
                self.item_status.set_label(
                    tr["tray_off"].format(ctx=self._ctx_short(), port=self.port, vram=vram_txt) + cyber_tray
                )
                toggle_lbl = tr["menu_start"]
                toggle_checked = False
                self.item_web.set_sensitive(False)

            self._syncing_toggle_menu = True
            try:
                self.item_toggle.set_label(toggle_lbl)
                self.item_toggle.set_active(toggle_checked)
            finally:
                self._syncing_toggle_menu = False

            self._syncing_cyber_menu = True
            try:
                if not self.cyber_available:
                    cyber_lbl = tr["menu_cyber_missing"]
                elif self.cyber_mode:
                    cyber_lbl = tr["menu_cyber_on"]
                else:
                    cyber_lbl = tr["menu_cyber_off"]
                self.item_cyber.set_label(cyber_lbl)
                self.item_cyber.set_sensitive(self.cyber_available and state != "starting")
                self.item_cyber.set_active(bool(self.cyber_mode and self.cyber_available))
            finally:
                self._syncing_cyber_menu = False

            vtr_cur = build_tray_vision_strings(
                detected_gpu_info,
                self.ctx,
                active_lang,
                available=self.vision_available,
                ram_total_gb=host_ram_total_gb,
            )
            self._syncing_vision_menu = True
            try:
                vision_lbl = vtr_cur["menu_on"] if (self.vision_mode and self.vision_available) else vtr_cur["menu_off"]
                self.item_vision.set_label(vision_lbl)
                self.item_vision.set_sensitive(self.vision_available and state != "starting")
                self.item_vision.set_active(bool(self.vision_mode and self.vision_available))
            finally:
                self._syncing_vision_menu = False

            self.item_web.set_label(tr["menu_web"].format(port=self.port))
            self.panel.update_view(
                state,
                self.ctx,
                self.port,
                vram_u,
                vram_t,
                ram_u,
                ram_a,
                ram_t,
                gpu_temp_c=eff_temp,
                cyber_on=self.cyber_mode,
                cyber_available=self.cyber_available,
                vision_on=self.vision_mode,
                vision_available=self.vision_available,
            )
            return False

        def on_timer(self) -> bool:
            if not self.busy:
                self.refresh_async()
            return True

        def refresh_async(self) -> None:
            def worker() -> None:
                prof = load_profile()
                self.port = int(prof.get("preferred_port", self.port) or self.port)
                saved_ctx = int(prof.get("recommended_ctx", self.ctx) or self.ctx)
                if saved_ctx != self.ctx:
                    self.ctx = saved_ctx

                vu, vt, gtemp = get_gpu_telemetry()
                ru, ra, rt = get_ram_usage_gb()
                self.cyber_merged = CYBER_MERGED_PATH.exists()
                self.cyber_available = self.cyber_merged or CYBER_LORA_PATH.exists()
                self.vision_available = has_vision_mmproj()
                proc_alive = self.proc is not None and self.proc.poll() is None
                health_state = probe_server_status(self.port)
                tcp_listening = (health_state != "down") or is_tcp_port_open(self.port)

                if proc_alive:
                    if health_state == "idle":
                        new_state = "on"
                    elif health_state == "busy" or (self.state in ("on", "busy") and tcp_listening):
                        new_state = "busy"
                    else:
                        new_state = "starting"
                else:
                    if health_state == "idle":
                        new_state = "external"
                    elif health_state == "busy" or (self.state in ("external", "external_busy") and tcp_listening):
                        new_state = "external_busy"
                    else:
                        if self.proc is not None and self.proc.poll() is not None:
                            self._close_log()
                            self.proc = None
                        new_state = "off"

                if health_state == "idle":
                    lora_id, lora_active = probe_lora_state(self.port)
                    if lora_id is not None:
                        self.cyber_mode = lora_active
                    elif new_state == "external":
                        self.cyber_mode = False

                GLib.idle_add(self.apply_ui, new_state, vu, vt, ru, ra, rt, gtemp)

            threading.Thread(target=worker, daemon=True).start()

        def _close_log(self) -> None:
            if self.log_fp is not None:
                try:
                    self.log_fp.close()
                except Exception:
                    pass
                self.log_fp = None

        def _stop_server_sync(self) -> None:
            if self.proc is not None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except Exception:
                    try:
                        self.proc.terminate()
                    except Exception:
                        pass
                try:
                    self.proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except Exception:
                        try:
                            self.proc.kill()
                        except Exception:
                            pass
                    try:
                        self.proc.wait(timeout=2)
                    except Exception:
                        pass
                self.proc = None
                self._close_log()

            if probe_server_health(self.port, timeout_s=0.4) or is_tcp_port_open(self.port):
                subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
                for _ in range(25):
                    if not is_tcp_port_open(self.port):
                        break
                    time.sleep(0.25)

        def _start_server_sync(self) -> bool:
            self._last_block_reason = ""
            self.vision_available = has_vision_mmproj()
            eff_vision = bool(self.vision_mode and self.vision_available)
            try:
                if str(SCRIPT_DIR) not in sys.path:
                    sys.path.insert(0, str(SCRIPT_DIR))
                from doctor import detect_gpu as _detect_gpu_live  # noqa: E402

                ok_vram, block_msg = check_tray_vram_preflight(
                    _detect_gpu_live(),
                    self.ctx,
                    active_lang,
                    vision_on=eff_vision,
                    ram_total_gb=host_ram_total_gb,
                )
                if not ok_vram:
                    self._last_block_reason = block_msg
                    return False
            except Exception:
                pass

            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            self._close_log()
            self.log_fp = open(LOG_PATH, "w", encoding="utf-8")
            self.cyber_merged = CYBER_MERGED_PATH.exists()
            self.cyber_available = self.cyber_merged or CYBER_LORA_PATH.exists()
            if self.cyber_merged:
                # GGUF merged: ON troca direto p/ Cyber IQ4_XS em velocidade cheia; OFF roda stock puro
                cyber_arg = "on" if self.cyber_mode else "off"
            elif self.cyber_available:
                cyber_arg = "on" if self.cyber_mode else "standby"
            else:
                cyber_arg = "off"
            vision_arg = "auto" if eff_vision else "off"
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "run_safe.py"),
                "--port",
                str(self.port),
                "--strict-port",
                "--ctx",
                str(self.ctx),
                "--kv-profile",
                "auto",
                "--cyber-mode",
                cyber_arg,
                "--vision",
                vision_arg,
            ]
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=self.log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            for _ in range(180):
                if self.proc is None or self.proc.poll() is not None:
                    return False
                if probe_server_health(self.port, timeout_s=0.6):
                    sync_opencode_context(self.ctx, self.port, vision_enabled=eff_vision)
                    return True
                time.sleep(0.5)
            return False

        def toggle_server(self) -> None:
            if self.state in ("on", "busy", "external", "external_busy", "starting"):
                self.stop_async()
            else:
                self.start_async()

        def start_async(self) -> None:
            if self.busy:
                return
            self.busy = True
            vu, vt = get_vram_usage_gb()
            ru, ra, rt = get_ram_usage_gb()
            self.apply_ui("starting", vu, vt, ru, ra, rt)

            def worker() -> None:
                ok = self._start_server_sync()
                self.busy = False
                vu2, vt2 = get_vram_usage_gb()
                ru2, ra2, rt2 = get_ram_usage_gb()
                if ok:
                    GLib.idle_add(self.apply_ui, "on", vu2, vt2, ru2, ra2, rt2)
                    GLib.idle_add(
                        self.notify,
                        tr["notif_on_title"],
                        tr["notif_on_body"].format(port=self.port, ctx=self._ctx_short()),
                    )
                else:
                    self._stop_server_sync()
                    GLib.idle_add(self.apply_ui, "off", vu2, vt2, ru2, ra2, rt2)
                    if self._last_block_reason:
                        reason = self._last_block_reason
                        GLib.idle_add(self.panel.lbl_sub.set_text, f"⚠ {tr['notif_vram_block_title']} ({self._ctx_short()})")
                        GLib.idle_add(self.notify, tr["notif_vram_block_title"], reason)
                    else:
                        GLib.idle_add(self.notify, tr["notif_fail_title"], tr["notif_fail_body"].format(log=LOG_PATH.name))

            threading.Thread(target=worker, daemon=True).start()

        def stop_async(self) -> None:
            self.busy = True

            def worker() -> None:
                self._stop_server_sync()
                self.cyber_mode = False
                self.vision_mode = False
                sync_opencode_context(self.ctx, self.port, vision_enabled=False)
                self.busy = False
                vu2, vt2 = get_vram_usage_gb()
                ru2, ra2, rt2 = get_ram_usage_gb()
                GLib.idle_add(self.apply_ui, "off", vu2, vt2, ru2, ra2, rt2)
                GLib.idle_add(self.notify, tr["notif_off_title"], tr["notif_off_body"])

            threading.Thread(target=worker, daemon=True).start()

        def select_mode(self, ctx_val: int) -> None:
            if ctx_val == self.ctx:
                return
            self.ctx = ctx_val
            save_profile_fields({"recommended_ctx": ctx_val, "kv_profile": "auto", "configured_by_user": True})
            eff_vision = bool(self.vision_mode and self.vision_available)
            sync_opencode_context(ctx_val, self.port, vision_enabled=eff_vision)

            vu, vt = get_vram_usage_gb()
            ru, ra, rt = get_ram_usage_gb()
            was_running = self.state in ("on", "busy", "external", "external_busy")
            if not was_running:
                self.apply_ui(self.state, vu, vt, ru, ra, rt)
                vram_warn = ""
                try:
                    if str(SCRIPT_DIR) not in sys.path:
                        sys.path.insert(0, str(SCRIPT_DIR))
                    from doctor import detect_gpu as _detect_gpu_live  # noqa: E402

                    ok_vram, reason = check_tray_vram_preflight(
                        _detect_gpu_live(),
                        ctx_val,
                        active_lang,
                        vision_on=eff_vision,
                        ram_total_gb=host_ram_total_gb,
                    )
                    if not ok_vram:
                        vram_warn = reason
                except Exception:
                    pass
                if vram_warn:
                    self.panel.lbl_sub.set_text(f"⚠ {tr['notif_vram_block_title']} ({self._ctx_short()})")
                    self.notify(
                        tr["notif_vram_block_title"],
                        tr["notif_saved_vram_warn"].format(ctx=self._ctx_short(), reason=vram_warn),
                    )
                else:
                    self.notify(tr["notif_saved_title"], tr["notif_saved_body"].format(ctx=self._ctx_short()))
                return

            if self.busy:
                return
            self.busy = True
            self.apply_ui("starting", vu, vt, ru, ra, rt)

            def worker() -> None:
                self._stop_server_sync()
                ok = self._start_server_sync()
                self.busy = False
                vu2, vt2 = get_vram_usage_gb()
                ru2, ra2, rt2 = get_ram_usage_gb()
                if ok:
                    GLib.idle_add(self.apply_ui, "on", vu2, vt2, ru2, ra2, rt2)
                    GLib.idle_add(
                        self.notify,
                        tr["notif_reload_title"],
                        tr["notif_reload_body"].format(ctx=self._ctx_short(), port=self.port),
                    )
                else:
                    self._stop_server_sync()
                    GLib.idle_add(self.apply_ui, "off", vu2, vt2, ru2, ra2, rt2)
                    if self._last_block_reason:
                        reason = self._last_block_reason
                        GLib.idle_add(self.panel.lbl_sub.set_text, f"⚠ {tr['notif_vram_block_title']} ({self._ctx_short()})")
                        GLib.idle_add(self.notify, tr["notif_vram_block_title"], reason)
                    else:
                        GLib.idle_add(
                            self.notify,
                            tr["notif_reload_fail_title"],
                            tr["notif_fail_body"].format(log=LOG_PATH.name),
                        )

            threading.Thread(target=worker, daemon=True).start()

        def set_cyber_mode_async(self, desired: bool) -> None:
            if self.busy:
                return
            self.cyber_merged = CYBER_MERGED_PATH.exists()
            self.cyber_available = self.cyber_merged or CYBER_LORA_PATH.exists()
            if not self.cyber_available:
                self.cyber_mode = False
                vu, vt, gtemp = get_gpu_telemetry()
                ru, ra, rt = get_ram_usage_gb()
                self.apply_ui(self.state, vu, vt, ru, ra, rt)
                self.notify(tr["cyber_title"], tr["cyber_tooltip_missing"])
                return

            # Servidor desligado: arma para o proximo start (sem reiniciar nada)
            if self.state == "off":
                self.cyber_mode = desired
                vu, vt, gtemp = get_gpu_telemetry()
                ru, ra, rt = get_ram_usage_gb()
                self.apply_ui("off", vu, vt, ru, ra, rt)
                if desired:
                    self.notify(tr["notif_cyber_on_title"], tr["notif_cyber_on_armed"])
                else:
                    self.notify(tr["notif_cyber_off_title"], tr["notif_cyber_off_armed"])
                return

            if self.state not in ("on", "busy", "external", "external_busy"):
                return

            # Servidor ligado:
            # - Com GGUF merged: reinicia limpo (~2s) para velocidade cheia sem overhead de LoRA
            # - Com LoRA 71 MB: tenta hot-toggle instantaneo via POST /lora-adapters
            self.busy = True

            def worker() -> None:
                if not self.cyber_merged:
                    lora_id, _cur_active = probe_lora_state(self.port, timeout_s=1.2)
                    if lora_id is not None:
                        ok = apply_lora_scale(self.port, lora_id, 1.0 if desired else 0.0, timeout_s=3.0)
                        self.busy = False
                        vu2, vt2 = get_vram_usage_gb()
                        ru2, ra2, rt2 = get_ram_usage_gb()
                        if ok:
                            self.cyber_mode = desired
                            GLib.idle_add(self.apply_ui, self.state, vu2, vt2, ru2, ra2, rt2)
                            if desired:
                                GLib.idle_add(self.notify, tr["notif_cyber_on_title"], tr["notif_cyber_on_hot"])
                            else:
                                GLib.idle_add(self.notify, tr["notif_cyber_off_title"], tr["notif_cyber_off_hot"])
                        else:
                            GLib.idle_add(self.apply_ui, self.state, vu2, vt2, ru2, ra2, rt2)
                            GLib.idle_add(
                                self.notify,
                                tr["notif_cyber_fail_title"],
                                tr["notif_fail_body"].format(log=LOG_PATH.name),
                            )
                        return

                # GGUF merged ou servidor rodando sem LoRA armado: reinicia limpo se gerenciado pelo tray
                if self.state in ("on", "busy") and self.proc is not None:
                    self.cyber_mode = desired
                    GLib.idle_add(
                        self.apply_ui, "starting", *get_vram_usage_gb(), *get_ram_usage_gb()
                    )
                    self._stop_server_sync()
                    ok = self._start_server_sync()
                    self.busy = False
                    vu2, vt2 = get_vram_usage_gb()
                    ru2, ra2, rt2 = get_ram_usage_gb()
                    if ok:
                        GLib.idle_add(self.apply_ui, "on", vu2, vt2, ru2, ra2, rt2)
                        GLib.idle_add(
                            self.notify,
                            tr["notif_cyber_on_title"] if desired else tr["notif_cyber_off_title"],
                            tr["notif_cyber_on_hot"] if desired else tr["notif_cyber_off_hot"],
                        )
                    else:
                        self._stop_server_sync()
                        self.cyber_mode = False
                        GLib.idle_add(self.apply_ui, "off", vu2, vt2, ru2, ra2, rt2)
                        if self._last_block_reason:
                            reason = self._last_block_reason
                            GLib.idle_add(self.panel.lbl_sub.set_text, f"⚠ {tr['notif_vram_block_title']} ({self._ctx_short()})")
                            GLib.idle_add(self.notify, tr["notif_vram_block_title"], reason)
                        else:
                            GLib.idle_add(
                                self.notify,
                                tr["notif_cyber_fail_title"],
                                tr["notif_fail_body"].format(log=LOG_PATH.name),
                            )
                    return

                self.busy = False
                self.cyber_mode = False
                vu2, vt2 = get_vram_usage_gb()
                ru2, ra2, rt2 = get_ram_usage_gb()
                GLib.idle_add(self.apply_ui, self.state, vu2, vt2, ru2, ra2, rt2)
                GLib.idle_add(self.notify, tr["notif_cyber_ext_title"], tr["notif_cyber_ext_body"])

            threading.Thread(target=worker, daemon=True).start()

        def set_vision_mode_async(self, desired: bool) -> None:
            if self.busy:
                return
            self.vision_available = has_vision_mmproj()
            vtr = build_tray_vision_strings(
                detected_gpu_info,
                self.ctx,
                active_lang,
                available=self.vision_available,
                ram_total_gb=host_ram_total_gb,
            )
            if not self.vision_available:
                self.vision_mode = False
                vu, vt, gtemp = get_gpu_telemetry()
                ru, ra, rt = get_ram_usage_gb()
                self.apply_ui(self.state, vu, vt, ru, ra, rt, gtemp)
                self.notify(vtr["notif_on_title"], vtr["notif_on_hot"])
                return

            if self.state == "off":
                self.vision_mode = desired
                sync_opencode_context(self.ctx, self.port, vision_enabled=desired)
                vu, vt, gtemp = get_gpu_telemetry()
                ru, ra, rt = get_ram_usage_gb()
                self.apply_ui("off", vu, vt, ru, ra, rt, gtemp)
                if desired:
                    self.notify(vtr["notif_on_title"], vtr["notif_on_armed"])
                else:
                    self.notify(vtr["notif_off_title"], vtr["notif_off_armed"])
                return

            if self.state not in ("on", "busy", "external", "external_busy"):
                return

            self.busy = True

            def worker() -> None:
                if self.state in ("on", "busy") and self.proc is not None:
                    prev_vision = self.vision_mode
                    self.vision_mode = desired
                    GLib.idle_add(
                        self.apply_ui, "starting", *get_vram_usage_gb(), *get_ram_usage_gb()
                    )
                    self._stop_server_sync()
                    ok = self._start_server_sync()
                    self.busy = False
                    vu2, vt2, gtemp2 = get_gpu_telemetry()
                    ru2, ra2, rt2 = get_ram_usage_gb()
                    if ok:
                        GLib.idle_add(self.apply_ui, "on", vu2, vt2, ru2, ra2, rt2, gtemp2)
                        GLib.idle_add(
                            self.notify,
                            vtr["notif_on_title"] if desired else vtr["notif_off_title"],
                            vtr["notif_on_hot"] if desired else vtr["notif_off_hot"],
                        )
                    else:
                        self._stop_server_sync()
                        self.vision_mode = prev_vision
                        sync_opencode_context(self.ctx, self.port, vision_enabled=False)
                        GLib.idle_add(self.apply_ui, "off", vu2, vt2, ru2, ra2, rt2, gtemp2)
                        if self._last_block_reason:
                            reason = self._last_block_reason
                            GLib.idle_add(
                                self.panel.lbl_sub.set_text,
                                f"⚠ {tr['notif_vram_block_title']} ({self._ctx_short()})",
                            )
                            GLib.idle_add(self.notify, tr["notif_vram_block_title"], reason)
                        else:
                            GLib.idle_add(
                                self.notify,
                                vtr["notif_fail_title"],
                                tr["notif_fail_body"].format(log=LOG_PATH.name),
                            )
                    return

                self.busy = False
                self.vision_mode = False
                vu2, vt2, gtemp2 = get_gpu_telemetry()
                ru2, ra2, rt2 = get_ram_usage_gb()
                GLib.idle_add(self.apply_ui, self.state, vu2, vt2, ru2, ra2, rt2, gtemp2)
                GLib.idle_add(self.notify, vtr["notif_ext_title"], vtr["notif_ext_body"])

            threading.Thread(target=worker, daemon=True).start()

        def open_web(self) -> None:
            subprocess.Popen(
                ["xdg-open", f"http://127.0.0.1:{self.port}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        def copy_api(self) -> None:
            url = f"http://127.0.0.1:{self.port}/v1"
            clip = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
            clip.set_text(url, -1)
            clip.store()
            self.notify(tr["notif_copy_title"], url)

        def open_log(self) -> None:
            if not LOG_PATH.exists():
                LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                LOG_PATH.write_text(tr["log_empty"], encoding="utf-8")
            subprocess.Popen(
                ["xdg-open", str(LOG_PATH)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        def on_quit(self, _widget: Any) -> None:
            self._stop_pulse()
            if self.proc is not None:
                self._stop_server_sync()
            try:
                PID_PATH.unlink(missing_ok=True)
            except Exception:
                pass
            Gtk.main_quit()

    if screenshot_path:
        class _ShotCtrl:
            def __init__(self) -> None:
                self.port = 19240
                self.ctx = screenshot_ctx
                self.state = "on"
                self.vision_available = True
                self.cyber_available = True

            def start_async(self) -> None:
                pass

            def stop_async(self) -> None:
                pass

            def select_mode(self, _c: int) -> None:
                pass

            def set_cyber_mode_async(self, _d: bool) -> None:
                pass

            def set_vision_mode_async(self, _d: bool) -> None:
                pass

            def open_web(self) -> None:
                pass

            def copy_api(self) -> None:
                pass

            def open_log(self) -> None:
                pass

        shot_ctrl = _ShotCtrl()
        panel = GlassControlPanel(shot_ctrl)
        panel.get_style_context().add_class("shot-backdrop")
        vram_t = round(float(getattr(detected_gpu_info, "vram_gb", 12.0) or 12.0), 1)
        vram_u = round(min(vram_t - 1.15, 10.50 if vram_t >= 10.0 else 4.75), 2)
        panel.update_view(
            "on",
            screenshot_ctx,
            19240,
            vram_u,
            vram_t,
            6.2,
            25.0,
            31.2,
            gpu_temp_c=54,
            cyber_on=False,
            cyber_available=True,
            vision_on=False,
            vision_available=True,
        )
        panel.show_all()
        panel.position_top_right()
        shot_rc = [1]

        def _capture_and_quit() -> bool:
            try:
                gdk_win = panel.get_window()
                alloc = panel.get_allocation()
                if gdk_win is not None and alloc.width > 0 and alloc.height > 0:
                    pb = Gdk.pixbuf_get_from_window(gdk_win, 0, 0, alloc.width, alloc.height)
                    if pb is not None:
                        out_p = Path(screenshot_path)
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        pb.savev(str(out_p), "png", [], [])
                        print(f"[OK] Saved Glass Panel screenshot: {out_p} ({alloc.width}x{alloc.height})")
                        shot_rc[0] = 0
            except Exception as exc:
                print(f"[ERROR] Screenshot capture failed: {exc}", file=sys.stderr)
            Gtk.main_quit()
            return False

        GLib.timeout_add(350, _capture_and_quit)
        Gtk.main()
        return shot_rc[0]

    app = QwenTrayApp()
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGUSR1, lambda: (app.panel.toggle_visibility(), True)[1])
    signal.signal(signal.SIGINT, lambda *_: app.on_quit(None))
    signal.signal(signal.SIGTERM, lambda *_: app.on_quit(None))
    Gtk.main()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Glass Control Center & System Tray for Qwen4 Local AI")
    parser.add_argument("--show", action="store_true", help="Open the floating Glass panel immediately")
    parser.add_argument("--lang", choices=["", "en", "pt"], default="", help="UI language override (default: system locale)")
    parser.add_argument("--screenshot", default="", help="Render the Glass Panel and save a PNG screenshot to PATH, then exit")
    parser.add_argument("--screenshot-ctx", type=int, default=131072, help="Context preset highlighted in --screenshot mode (default: 131072)")
    parser.add_argument("--install-autostart", action="store_true", help="Install login autostart and app launcher")
    parser.add_argument("--uninstall-autostart", action="store_true", help="Remove login autostart and app launcher")
    args = parser.parse_args()

    if args.install_autostart:
        return install_autostart(lang=args.lang)
    if args.uninstall_autostart:
        return uninstall_autostart()
    return run_tray(
        show_on_start=args.show,
        lang_override=args.lang,
        screenshot_path=args.screenshot,
        screenshot_ctx=args.screenshot_ctx,
    )


if __name__ == "__main__":
    sys.exit(main())
