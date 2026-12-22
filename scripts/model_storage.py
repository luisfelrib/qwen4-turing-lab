#!/usr/bin/env python3
"""
Shared model storage helper (pure Python 3 stdlib).

Allows sibling local LLM labs (e.g. qwen4-turing-lab, strata-lab, local-llm-dock)
to share downloaded GGUF weights, Engram tables, mmproj projectors, and LoRAs in a
single XDG directory (~/.local/share/llm-models by default) without duplicating
10-30 GB files across repositories.

Repo-local compatibility is preserved by symlinking model subdirectories inside
`./models/<subdir>` (leaving tracked `models/.gitkeep` untouched).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

STORAGE_CONFIG_PATH = Path.home() / ".config" / "local-llm-lab" / "storage.json"
DEFAULT_SHARED_MODELS_DIR = Path.home() / ".local" / "share" / "llm-models"

SKIP_ENTRIES = {".gitkeep", ".DS_Store", ".cache"}


def get_default_shared_dir() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return Path(xdg_data).expanduser().resolve() / "llm-models"
    return DEFAULT_SHARED_MODELS_DIR


def load_storage_config(config_path: Path = STORAGE_CONFIG_PATH) -> Dict[str, str]:
    env_dir = os.environ.get("LLM_MODELS_DIR", "").strip()
    if env_dir:
        return {"mode": "shared", "models_dir": str(Path(env_dir).expanduser().resolve())}
    if config_path.is_file():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items() if v is not None}
        except Exception:
            pass
    return {}


def resolve_shared_models_dir(config_path: Path = STORAGE_CONFIG_PATH) -> Optional[Path]:
    """Return configured shared models dir, or None if unset or set to local mode."""
    cfg = load_storage_config(config_path)
    if cfg.get("mode") == "local":
        return None
    raw = cfg.get("models_dir", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return None


def save_storage_config(
    models_dir: Optional[Path],
    config_path: Path = STORAGE_CONFIG_PATH,
) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if models_dir is None:
        payload = {"mode": "local", "models_dir": ""}
    else:
        payload = {"mode": "shared", "models_dir": str(models_dir.expanduser().resolve())}
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def hardlink_identical_engram(models_root: Path) -> List[str]:
    """Deduplicate Qwen4 shard-2 Engram GGUFs (10.73 GiB) across quants via hardlinks."""
    actions: List[str] = []
    if not models_root.is_dir():
        return actions
    engrams = sorted(models_root.glob("*/Qwen4-35B-A3B-*-00002-of-00002.gguf"))
    if len(engrams) < 2:
        return actions
    canonical = engrams[0]
    try:
        c_stat = canonical.stat()
    except OSError:
        return actions
    for other in engrams[1:]:
        try:
            o_stat = other.stat()
        except OSError:
            continue
        if o_stat.st_dev != c_stat.st_dev:
            continue
        if o_stat.st_ino == c_stat.st_ino:
            continue
        if o_stat.st_size == c_stat.st_size and o_stat.st_size > 10_000_000_000:
            # Verify first & last 1 MiB match before replacing with hardlink
            with canonical.open("rb") as f1, other.open("rb") as f2:
                head_ok = f1.read(1024 * 1024) == f2.read(1024 * 1024)
                f1.seek(max(0, c_stat.st_size - 1024 * 1024))
                f2.seek(max(0, o_stat.st_size - 1024 * 1024))
                tail_ok = f1.read(1024 * 1024) == f2.read(1024 * 1024)
            if head_ok and tail_ok:
                tmp_link = other.with_suffix(".gguf.hlinktmp")
                tmp_link.unlink(missing_ok=True)
                os.link(canonical, tmp_link)
                os.replace(tmp_link, other)
                actions.append(f"hardlinked {other.name} -> {canonical.parent.name}")
    return actions


def _merge_dir_into(src_dir: Path, dst_dir: Path) -> bool:
    """Move non-conflicting files from src_dir into dst_dir; return True if src_dir is now empty."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in list(src_dir.iterdir()):
        if item.name in SKIP_ENTRIES:
            continue
        target = dst_dir / item.name
        if not target.exists():
            shutil.move(str(item), str(target))
        elif item.is_dir() and target.is_dir():
            if _merge_dir_into(item, target):
                try:
                    item.rmdir()
                except OSError:
                    pass
        elif item.is_file() and target.is_file():
            # Same inode or identical byte size -> safe to drop duplicate local entry
            try:
                s1, s2 = item.stat(), target.stat()
                if s1.st_ino == s2.st_ino or (s1.st_size == s2.st_size and s1.st_size > 0):
                    item.unlink()
            except OSError:
                pass
    # Clean leftover empty .cache dirs inside migrated folder
    cache_dir = src_dir / ".cache"
    if cache_dir.is_dir():
        shutil.rmtree(cache_dir, ignore_errors=True)
    remaining = [p for p in src_dir.iterdir() if p.name not in (".DS_Store",)]
    return len(remaining) == 0


def sync_repo_model_links(repo_models_dir: Path, shared_dir: Path) -> Tuple[List[str], List[str]]:
    """
    Migrate real subdirectories from `repo_models_dir` into `shared_dir` (never losing data)
    and expose every subdirectory in `shared_dir` via symlinks inside `repo_models_dir`.
    Leaves tracked `models/.gitkeep` untouched.
    """
    migrated: List[str] = []
    linked: List[str] = []

    repo_models_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)

    # 1. Migrate any real local model folders/files into shared_dir
    for entry in sorted(repo_models_dir.iterdir()):
        if entry.name in SKIP_ENTRIES or entry.is_symlink():
            continue
        target = shared_dir / entry.name
        if entry.is_dir():
            if not target.exists():
                shutil.move(str(entry), str(target))
                entry.symlink_to(target)
                migrated.append(entry.name)
            else:
                if _merge_dir_into(entry, target):
                    entry.rmdir()
                    entry.symlink_to(target)
                    migrated.append(entry.name)
        elif entry.is_file() and entry.suffix == ".gguf":
            if not target.exists():
                shutil.move(str(entry), str(target))
                entry.symlink_to(target)
                migrated.append(entry.name)

    # 2. Link every shared model folder/file back into repo_models_dir
    for item in sorted(shared_dir.iterdir()):
        if item.name in SKIP_ENTRIES or item.name.startswith("."):
            continue
        link_path = repo_models_dir / item.name
        if link_path.is_symlink():
            try:
                if link_path.resolve() == item.resolve():
                    continue
            except OSError:
                pass
            link_path.unlink()
            link_path.symlink_to(item)
            linked.append(item.name)
        elif not link_path.exists():
            link_path.symlink_to(item)
            linked.append(item.name)

    hardlink_identical_engram(shared_dir)
    return migrated, linked
