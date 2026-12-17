#!/usr/bin/env python3
"""Deterministic privacy, path, commit-message, and size guard for Git hooks & CI.

Prevents accidental commits or pushes of:
  1. Private local directories (models/, results/, third_party/, .venv/, build/)
     even if staged with `git add -f` or if `.gitignore` is modified.
  2. Binary model weights, logs, and secrets (*.gguf, *.safetensors, *.onnx, .env, *.pem, *.key, *.log).
  3. Oversized files (> 2 MB by default, configurable via GUARD_MAX_FILE_BYTES).
  4. Universal leak patterns (personal paths /home/<user>/, /Users/<user>/, API keys, private keys, raw CPFs).
  5. Commit messages and author metadata (via --commit-msg and --commits).
  6. Optional local git-ignored `.private-denylist` (repo root) and/or global
     `~/.config/git-guard/private-denylist` (one rule per line):
       - `literal:myterm` auto-expands to match substrings & spaced/dotted obfuscations
         (e.g. `myterm`, `myterm_data`, `m y t e r m`, `m.y.t.e.r.m`).
       - Any other non-comment line is compiled as a case-insensitive regex.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = int(os.environ.get("GUARD_MAX_FILE_BYTES", str(2 * 1024 * 1024)))

ALLOWED_EXACT_PATHS = {
    ".env.example",
    "models/.gitkeep",
    "results/.gitkeep",
}

FORBIDDEN_PATH_PREFIXES = (
    "models/",
    "results/",
    "third_party/",
    "build/",
    ".specs/",
    ".venv/",
    "venv/",
    "node_modules/",
)

FORBIDDEN_EXACT_NAMES = {
    ".env",
    ".private-denylist",
}

FORBIDDEN_EXTENSIONS = (
    ".gguf",
    ".ggml",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
    ".onnx.data",
    ".pkl",
    ".pickle",
    ".pem",
    ".key",
    ".p12",
    ".secret",
    ".log",
)

# Universal secret / personal-path / raw PII detectors (100% domain-agnostic)
UNIVERSAL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("personal_home_path", re.compile(r"/(?:home|Users)/(?!\.\.\.)[A-Za-z0-9._-]+/")),
    ("openai_or_stripe_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_header", re.compile(r"BEGIN (?:RSA|OPENSSH|EC|DSA|PGP) PRIVATE KEY")),
    ("formatted_cpf", re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")),
]

# Files allowed to contain universal regex definitions
# (local/global private-denylist rules are STILL enforced on these files!)
SKIP_UNIVERSAL_PATHS = {
    "scripts/git_guard.py",
}


def _git_bytes(*args: str) -> bytes:
    res = subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    return res.stdout


def _git_text(*args: str) -> str:
    return _git_bytes(*args).decode("utf-8", errors="replace")


def _split_nul_paths(raw: bytes) -> List[str]:
    return [chunk.decode("utf-8", errors="surrogateescape") for chunk in raw.split(b"\0") if chunk]


def _compile_literal_rule(term: str) -> re.Pattern[str]:
    """Build a case-insensitive regex matching direct substrings & separator-obfuscated variants."""
    chars = [re.escape(ch) for ch in re.sub(r"[\s._-]+", "", term)]
    if not chars:
        return re.compile(r"(?!)")
    sep = r"[\s._-]*"
    return re.compile(sep.join(chars), re.IGNORECASE)


def _load_denylist_file(path: Path, source_tag: str) -> List[Tuple[str, re.Pattern[str]]]:
    if not path.is_file():
        return []
    patterns: List[Tuple[str, re.Pattern[str]]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        if entry.lower().startswith("literal:"):
            term = entry[len("literal:") :].strip()
            if term:
                patterns.append((f"{source_tag}:L{line_no}", _compile_literal_rule(term)))
        else:
            patterns.append((f"{source_tag}:L{line_no}", re.compile(entry, re.IGNORECASE)))
    return patterns


def _load_local_denylist() -> List[Tuple[str, re.Pattern[str]]]:
    patterns: List[Tuple[str, re.Pattern[str]]] = []
    patterns.extend(_load_denylist_file(REPO_ROOT / ".private-denylist", "private-denylist"))
    global_path = Path(
        os.environ.get("GIT_GUARD_GLOBAL_DENYLIST")
        or (Path.home() / ".config" / "git-guard" / "private-denylist")
    )
    patterns.extend(_load_denylist_file(global_path, "global-denylist"))
    return patterns


def check_path(
    rel_path: str, local_patterns: Optional[List[Tuple[str, re.Pattern[str]]]] = None
) -> List[str]:
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if norm in ALLOWED_EXACT_PATHS:
        return []

    errors: List[str] = []
    for prefix in FORBIDDEN_PATH_PREFIXES:
        if norm.startswith(prefix) or f"/{prefix}" in norm:
            errors.append(f"[FORBIDDEN PATH] '{norm}' matches private/ignored prefix '{prefix}'")
    base = Path(norm).name
    if base in FORBIDDEN_EXACT_NAMES or base.startswith(".env."):
        errors.append(f"[FORBIDDEN FILE] '{norm}' is a local-only secret/config file")
    for ext in FORBIDDEN_EXTENSIONS:
        if norm.lower().endswith(ext):
            errors.append(f"[FORBIDDEN BINARY/KEY] '{norm}' has blocked extension '{ext}'")
    for label, pat in local_patterns or []:
        if pat.search(norm):
            errors.append(f"[PATH BLOCK:{label}] '{norm}' matched private denylist")
    return errors


def check_text_lines(
    source_label: str,
    text: str,
    local_patterns: List[Tuple[str, re.Pattern[str]]],
    check_universal: bool = True,
) -> List[str]:
    errors: List[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if check_universal:
            for label, pat in UNIVERSAL_PATTERNS:
                if pat.search(line):
                    errors.append(f"[CONTENT BLOCK:{label}] {source_label}:{line_no}")
        for label, pat in local_patterns:
            if pat.search(line):
                errors.append(f"[CONTENT BLOCK:{label}] {source_label}:{line_no} (matched private denylist)")
    return errors


def check_content(
    rel_path: str,
    raw_bytes: bytes,
    local_patterns: List[Tuple[str, re.Pattern[str]]],
) -> List[str]:
    if len(raw_bytes) > MAX_FILE_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        return [f"[OVERSIZED FILE] '{rel_path}' is {mb:.2f} MB (limit {MAX_FILE_BYTES / (1024 * 1024):.1f} MB)"]

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return []

    return check_text_lines(
        rel_path,
        text,
        local_patterns,
        check_universal=(rel_path not in SKIP_UNIVERSAL_PATHS),
    )


def _git_blob_bytes(spec: str) -> bytes:
    return _git_bytes("cat-file", "-p", spec)


def scan_staged(local_patterns: List[Tuple[str, re.Pattern[str]]]) -> List[str]:
    raw = _git_bytes("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
    files = _split_nul_paths(raw)
    errors: List[str] = []
    for rel_path in files:
        errors.extend(check_path(rel_path, local_patterns))
        blob = _git_blob_bytes(f":{rel_path}")
        errors.extend(check_content(rel_path, blob, local_patterns))
    return errors


def scan_commit_msg_file(msg_file: Path, local_patterns: List[Tuple[str, re.Pattern[str]]]) -> List[str]:
    raw = msg_file.read_text(encoding="utf-8", errors="replace")
    cleaned = "\n".join(line for line in raw.splitlines() if not line.startswith("#"))
    return check_text_lines("commit-msg", cleaned, local_patterns)


def scan_commits(rev_range: str, local_patterns: List[Tuple[str, re.Pattern[str]]]) -> List[str]:
    commits = [c.strip() for c in _git_text("rev-list", rev_range).splitlines() if c.strip()]
    errors: List[str] = []
    for sha in commits:
        meta_text = _git_text("show", "-s", "--format=%B%nauthor:%an <%ae>", sha)
        for err in check_text_lines(f"commit {sha[:8]} metadata", meta_text, local_patterns):
            errors.append(err)

        raw = _git_bytes("diff-tree", "--no-commit-id", "--name-only", "-r", "-z", "--diff-filter=ACMR", sha)
        files = _split_nul_paths(raw)
        for rel_path in files:
            for err in check_path(rel_path, local_patterns):
                errors.append(f"commit {sha[:8]}: {err}")
            blob = _git_blob_bytes(f"{sha}:{rel_path}")
            for err in check_content(rel_path, blob, local_patterns):
                errors.append(f"commit {sha[:8]}: {err}")
    return errors


def scan_head(local_patterns: List[Tuple[str, re.Pattern[str]]]) -> List[str]:
    raw = _git_bytes("ls-tree", "-r", "--name-only", "-z", "HEAD")
    files = _split_nul_paths(raw)
    errors: List[str] = []
    for rel_path in files:
        errors.extend(check_path(rel_path, local_patterns))
        blob = _git_blob_bytes(f"HEAD:{rel_path}")
        errors.extend(check_content(rel_path, blob, local_patterns))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic privacy, commit-msg, and path guard for Git hooks & CI"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--staged", action="store_true", help="Check staged index (pre-commit)")
    group.add_argument("--commit-msg", type=Path, metavar="MSG_FILE", help="Check commit message file (commit-msg)")
    group.add_argument("--commits", metavar="REV_RANGE", help="Check commit range files + metadata (pre-push / CI)")
    group.add_argument("--head", action="store_true", help="Audit all tracked files in HEAD")
    args = parser.parse_args()

    local_patterns = _load_local_denylist()
    if args.staged:
        errors = scan_staged(local_patterns)
        scope = "staged index"
    elif args.commit_msg:
        errors = scan_commit_msg_file(args.commit_msg, local_patterns)
        scope = "commit-msg"
    elif args.commits:
        errors = scan_commits(args.commits, local_patterns)
        scope = f"commits {args.commits}"
    else:
        errors = scan_head(local_patterns)
        scope = "HEAD"

    if errors:
        print("\n[git-guard] BLOCKED! Privacy/hygiene violations detected:\n", file=sys.stderr)
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more violation(s).", file=sys.stderr)
        print(
            "\nFix the issues above before committing/pushing. Never bypass with --no-verify.",
            file=sys.stderr,
        )
        sys.exit(1)

    extra = f" (+{len(local_patterns)} private denylist rules)" if local_patterns else ""
    print(f"[git-guard] OK ({scope}{extra}).")


if __name__ == "__main__":
    main()
