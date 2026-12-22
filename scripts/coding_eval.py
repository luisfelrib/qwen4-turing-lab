#!/usr/bin/env python3
"""
qwen4-turing-lab — Execution-Verified Coding & Filled-Context Degradation Suite

Roda dois benchmarks deterministicos (temperature=0, stdlib puro) contra qualquer
endpoint OpenAI-compatible local (`llama-server` do ik_llama.cpp ou llama.cpp mainline):

  1. --mode coding
     8 tarefas adversariais de engenharia em Python (algoritmos, reconciliacao exata
     em centavos, seguranca SQLi/IDOR/timing-safe, RFC-4180 CSV, JSON Patch atomico,
     toposort com ciclo, rate limiter, detector de anomalias em logs), avaliadas por
     EXECUCAO REAL em subprocesso isolado (`python3 -I`, timeout 5s) contra testes
     unitarios ocultos — sem falso positivo de substring.

  2. --mode context-curve
     Preenche a janela de contexto progressivamente (ex.: 4K -> 32K -> 64K -> 128K -> 192K)
     com um repositorio + logs operacionais nao-repetitivos, enterra especificacoes,
     constantes e uma regra rejeitada + adendo vigente em 10% / 38% / 67% / 90%, e mede
     em cada ponto:
       - Prefill real (tok/s) ao preencher N tokens
       - Decode real (tok/s) COM N tokens ja carregados no KV cache (e retencao % vs 4K)
       - Codigo executavel gerado sob carga de contexto (passa ou alucina/esquece regra?)
       - Pico de VRAM (MiB) via nvidia-smi

Salva JSON sanitizado em `results/`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# HTTP & telemetry helpers (stdlib-only)
# ---------------------------------------------------------------------------

def get_vram_used_mib() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode("utf-8").strip()
        if out:
            return round(float(out.splitlines()[0].strip()), 1)
    except Exception:
        pass
    return None


def call_chat_api(
    api_url: str,
    prompt: str,
    max_tokens: int,
    model: str,
    no_think: bool = True,
    timeout_s: int = 900,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    if "127.0.0.1" in api_url or "localhost" in api_url:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        resp_ctx = opener.open(req, timeout=timeout_s)
    else:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout_s)

    with resp_ctx as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0

    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()

    usage = body.get("usage", {}) or {}
    timings = body.get("timings", {}) or {}

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    cached_tokens = timings.get("cache_n")
    prefill_tps = timings.get("prompt_per_second")
    decode_tps = timings.get("predicted_per_second")
    prompt_ms = timings.get("prompt_ms")
    predicted_ms = timings.get("predicted_ms")

    return {
        "content": content,
        "latency_s": round(dt, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "prefill_tok_s": round(float(prefill_tps), 2) if prefill_tps is not None else None,
        "decode_tok_s": round(float(decode_tps), 2) if decode_tps is not None else None,
        "prompt_ms": round(float(prompt_ms), 1) if prompt_ms is not None else None,
        "predicted_ms": round(float(predicted_ms), 1) if predicted_ms is not None else None,
        "vram_mib": get_vram_used_mib(),
    }


def extract_python_code(text: str) -> str:
    """Extrai o maior bloco ```python ... ``` (mesmo se truncado sem fechamento)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_python_tests(solution_code: str, test_code: str, timeout_s: float = 6.0) -> Tuple[bool, str]:
    """Executa codigo + testes ocultos em subprocesso Python isolado (-I) com timeout."""
    combined = (
        solution_code
        + "\n\n# === HIDDEN VERIFICATION TESTS ===\n"
        + test_code
        + "\nprint('__ALL_TESTS_PASSED__')\n"
    )
    with tempfile.TemporaryDirectory(prefix="qwen4_code_eval_") as tmp:
        script_path = Path(tmp) / "verify.py"
        script_path.write_text(combined, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT (>{timeout_s:.0f}s)"
        if proc.returncode == 0 and "__ALL_TESTS_PASSED__" in (proc.stdout or ""):
            return True, "OK"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = " | ".join(line.strip() for line in err[-3:]) if err else f"exit={proc.returncode}"
        return False, tail[:220]


# ---------------------------------------------------------------------------
# Mode 1: 8 Adversarial Execution-Verified Coding Tasks
# ---------------------------------------------------------------------------

CODING_SYSTEM_PROMPT = (
    "You are a senior Python engineer. Return ONLY a single clean Python 3 code block "
    "(```python ... ```) implementing the requested specification using Python standard "
    "library only. Do not include explanations outside the code block."
)


def build_coding_tasks() -> List[Dict[str, Any]]:
    return [
        {
            "id": "code-lru-ttl",
            "category": "data-structures",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Implement a class `TTLLRUCache` in Python (stdlib only):
                - `__init__(self, capacity: int, default_ttl: float, clock=time.monotonic)`:
                  `capacity` must be >= 1 (raise `ValueError` otherwise). `default_ttl` > 0 (raise `ValueError` otherwise).
                - `put(self, key: str, value: Any, ttl: Optional[float] = None) -> None`:
                  Stores `key -> value` expiring at `clock() + (ttl if ttl is not None else default_ttl)`.
                  If `key` already exists (even if expired), update value, expiry, and mark as most-recently used.
                  Before evicting for capacity, purge expired entries first; if still at capacity, evict the least-recently used live entry.
                - `get(self, key: str, default: Any = None) -> Any`:
                  If missing or expired (`clock() >= expires_at`), remove it if present and return `default`.
                  Otherwise mark as most-recently used and return value.
                - `delete(self, key: str) -> bool`: removes key if present and non-expired, returning True, else False.
                - `__len__(self) -> int`: purges expired entries and returns count of currently live entries.
            """).strip(),
            "tests": textwrap.dedent("""
                now = [100.0]
                clk = lambda: now[0]

                c = TTLLRUCache(capacity=2, default_ttl=10.0, clock=clk)
                c.put("a", 1)
                c.put("b", 2)
                assert len(c) == 2
                assert c.get("a") == 1  # "a" is now MRU, "b" is LRU
                c.put("c", 3)           # must evict "b", NOT "a"
                assert c.get("b") is None
                assert c.get("a") == 1
                assert c.get("c") == 3

                # Updating existing key refreshes recency without evicting sibling
                c.put("a", 10)
                c.put("d", 4)           # must evict "c"; live: a (LRU), d (MRU)
                assert c.get("c") is None
                assert c.get("d") == 4 and c.get("a") == 10  # now "a" is MRU, "d" is LRU

                # Expiry before capacity eviction
                c.put("short", 99, ttl=2.0)  # evicts "d" (LRU); live: a, short
                assert c.get("short") == 99
                now[0] = 102.0               # exact boundary -> expired
                assert c.get("short", -1) == -1
                assert len(c) == 1
                c.put("e", 5)                # "short" expired, so "a" stays
                assert c.get("a") == 10 and c.get("e") == 5
                assert c.delete("e") is True
                assert c.delete("e") is False

                try:
                    TTLLRUCache(0, 5.0)
                    raise AssertionError("Expected ValueError for capacity=0")
                except ValueError:
                    pass
            """).strip(),
        },
        {
            "id": "code-reconciler-cents",
            "category": "fintech-exact",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Implement `reconcile_ledger(invoices: list[dict], events: list[dict]) -> dict` in Python (stdlib only).
                CRITICAL: Never use floating-point arithmetic for money; convert string amounts like `"12.34"` using `Decimal` or integer cents.

                Input formats:
                - `invoices`: list of `{"id": str, "amount": str, "due_day": int}` (e.g. `amount="100.50"`).
                - `events`: list of dicts, processed in chronological order by `(day, seq)` (sort defensively):
                  - `{"type": "payment", "invoice_id": str, "amount": str, "day": int, "seq": int}`
                  - `{"type": "credit_note", "invoice_id": str, "amount": str, "day": int, "seq": int}` (reduces owed balance, never below 0; excess becomes account credit)
                  - `{"type": "refund", "invoice_id": str, "amount": str, "day": int, "seq": int}` (reduces paid amount on that invoice)
                  - `{"type": "void_invoice", "invoice_id": str, "day": int, "seq": int}` (cancels invoice; any prior net payments on it become `unapplied_credit_cents`)

                Rules:
                - Late fee: if a non-voided invoice is NOT fully settled by `due_day` (i.e. remaining owed > 0 after all events with `day <= due_day`), a one-time flat late fee of 250 cents ($2.50) is added to that invoice's required total (only if at least one payment/credit event happens after `due_day` OR balance remains unpaid at the end).
                - Voided invoices have `status: "void"`, `balance_cents: 0`, and never incur a late fee.
                - For non-voided invoices:
                  - `effective_due_cents = original_cents - credit_note_cents + late_fee_cents` (floored at 0 before late fee).
                  - `net_paid_cents = payments_cents - refunds_cents`.
                  - If `net_paid_cents >= effective_due_cents`: `status = "paid"`, `balance_cents = 0`, and any overpayment (`net_paid_cents - effective_due_cents`) is added to `unapplied_credit_cents`.
                  - Else if `net_paid_cents > 0`: `status = "partial"`, `balance_cents = effective_due_cents - net_paid_cents`.
                  - Else: `status = "open"`, `balance_cents = effective_due_cents`.

                Return:
                `{"invoices": {inv_id: {"status": str, "balance_cents": int, "late_fee_cents": int}}, "total_outstanding_cents": int, "unapplied_credit_cents": int}`.
            """).strip(),
            "tests": textwrap.dedent("""
                invoices = [
                    {"id": "INV-1", "amount": "19.99", "due_day": 10},
                    {"id": "INV-2", "amount": "50.00", "due_day": 10},
                    {"id": "INV-3", "amount": "30.00", "due_day": 10},
                    {"id": "INV-4", "amount": "10.05", "due_day": 5},
                ]
                events = [
                    # INV-1 paid on time in 3 tricky float-prone installments: 0.10 + 0.20 + 19.69 = 19.99
                    {"type": "payment", "invoice_id": "INV-1", "amount": "0.10", "day": 1, "seq": 1},
                    {"type": "payment", "invoice_id": "INV-1", "amount": "0.20", "day": 2, "seq": 2},
                    {"type": "payment", "invoice_id": "INV-1", "amount": "19.69", "day": 10, "seq": 3},
                    # INV-2 partial before due_day, late payment after -> incurs 250c late fee + $5 credit note
                    {"type": "payment", "invoice_id": "INV-2", "amount": "20.00", "day": 8, "seq": 1},
                    {"type": "credit_note", "invoice_id": "INV-2", "amount": "5.00", "day": 12, "seq": 1},
                    {"type": "payment", "invoice_id": "INV-2", "amount": "30.00", "day": 12, "seq": 2},
                    # INV-3 paid $15 then voided -> $15 becomes unapplied credit, no late fee
                    {"type": "payment", "invoice_id": "INV-3", "amount": "15.00", "day": 4, "seq": 1},
                    {"type": "void_invoice", "invoice_id": "INV-3", "day": 15, "seq": 1},
                    # INV-4 paid in full on day 4 then refunded $5 on day 6 -> balance 505 + 250? Paid by day 5 -> wait: after day 5 balance was 0! Let's check unpaid at end:
                    {"type": "payment", "invoice_id": "INV-4", "amount": "10.05", "day": 4, "seq": 1},
                    {"type": "refund", "invoice_id": "INV-4", "amount": "5.00", "day": 4, "seq": 2},
                ]
                res = reconcile_ledger(invoices, events)
                inv = res["invoices"]
                assert inv["INV-1"] == {"status": "paid", "balance_cents": 0, "late_fee_cents": 0}, inv["INV-1"]
                # INV-2: 5000 - 500 + 250 = 4750 due; paid 5000 -> paid, 250 overpay
                assert inv["INV-2"] == {"status": "paid", "balance_cents": 0, "late_fee_cents": 250}, inv["INV-2"]
                assert inv["INV-3"] == {"status": "void", "balance_cents": 0, "late_fee_cents": 0}, inv["INV-3"]
                # INV-4: net paid by due_day=5 is 505 < 1005 -> late fee 250 -> due 1255, net paid 505 -> balance 750
                assert inv["INV-4"] == {"status": "partial", "balance_cents": 750, "late_fee_cents": 250}, inv["INV-4"]
                assert res["total_outstanding_cents"] == 750, res
                assert res["unapplied_credit_cents"] == 1750, res  # 1500 (void INV-3) + 250 (overpay INV-2)
            """).strip(),
        },
        {
            "id": "code-security-audit",
            "category": "appsec-fix",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Audit and rewrite the vulnerable Python module below to fix ALL security flaws while preserving the exact function signatures:

                ```python
                import sqlite3

                def verify_api_token(provided: str | None, expected: str | None) -> bool:
                    return provided == expected

                def get_user_document(conn: sqlite3.Connection, doc_id: str, requester_tenant: str) -> dict | None:
                    cur = conn.execute(f"SELECT id, tenant_id, title, body FROM documents WHERE id = '{doc_id}'")
                    row = cur.fetchone()
                    if not row:
                        return None
                    return {"id": row[0], "tenant_id": row[1], "title": row[2], "body": row[3]}

                def search_documents(conn: sqlite3.Connection, requester_tenant: str, title_query: str) -> list[dict]:
                    cur = conn.execute(
                        f"SELECT id, tenant_id, title FROM documents WHERE tenant_id = '{requester_tenant}' AND title LIKE '%{title_query}%'"
                    )
                    return [{"id": r[0], "tenant_id": r[1], "title": r[2]} for r in cur.fetchall()]
                ```

                Requirements:
                1. `verify_api_token`: reject `None` or empty strings (`""`), reject non-`str`, and use constant-time comparison (`hmac.compare_digest`).
                2. `get_user_document`: prevent SQL injection (parameterized query) AND enforce tenant isolation (`tenant_id = ?`) so cross-tenant IDOR returns `None`.
                3. `search_documents`: prevent SQL injection AND escape SQL LIKE wildcards (`%`, `_`, `\\`) inside `title_query` using `ESCAPE '\\'`, enforcing `tenant_id = ?`.
            """).strip(),
            "tests": textwrap.dedent("""
                import inspect, sqlite3

                assert verify_api_token("secret-123", "secret-123") is True
                assert verify_api_token("secret-123", "secret-124") is False
                assert verify_api_token("", "") is False
                assert verify_api_token(None, None) is False
                assert verify_api_token(None, "abc") is False
                assert "compare_digest" in inspect.getsource(verify_api_token)

                conn = sqlite3.connect(":memory:")
                conn.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, tenant_id TEXT, title TEXT, body TEXT)")
                conn.executemany(
                    "INSERT INTO documents VALUES (?, ?, ?, ?)",
                    [
                        ("d1", "t1", "Q4_Report", "secret-t1"),
                        ("d2", "t2", "Secret_Plan", "secret-t2"),
                        ("d3", "t1", "100% Real", "percent-body"),
                        ("d4", "t1", "Q4XReport", "not-underscore"),
                    ],
                )

                # Legit access
                assert get_user_document(conn, "d1", "t1")["body"] == "secret-t1"
                # IDOR blocked
                assert get_user_document(conn, "d2", "t1") is None
                # SQLi blocked
                assert get_user_document(conn, "' OR '1'='1", "t1") is None
                assert get_user_document(conn, "d2' --", "t1") is None

                # LIKE wildcard escaping + tenant isolation + SQLi blocked
                r_pct = search_documents(conn, "t1", "100%")
                assert [r["id"] for r in r_pct] == ["d3"], r_pct
                r_und = search_documents(conn, "t1", "Q4_")
                assert [r["id"] for r in r_und] == ["d1"], r_und
                r_sqli = search_documents(conn, "t1", "%' OR tenant_id='t2' --")
                assert r_sqli == [], r_sqli
            """).strip(),
        },
        {
            "id": "code-toposort-cycle",
            "category": "graphs",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Implement in Python (stdlib only):
                - Exception class `CycleError(ValueError)` with attribute `.cycle: list[str]` (a non-empty list of nodes forming a cycle in the graph).
                - Function `topo_sort(deps: dict[str, list[str]]) -> list[str]`:
                  `deps[node]` lists prerequisites that MUST appear BEFORE `node` in the output.
                  Any prerequisite referenced in `deps[node]` that is not a key in `deps` must still be included as a node with no prerequisites.
                  Duplicate prerequisites in `deps[node]` must be deduplicated.
                  When multiple nodes are available at the same step, ALWAYS pick the lexicographically smallest node name (deterministic Kahn's algorithm with `heapq`).
                  If a cycle exists (including self-loops), raise `CycleError` whose `.cycle` contains nodes actually participating in a cycle.
            """).strip(),
            "tests": textwrap.dedent("""
                order = topo_sort({
                    "deploy": ["build", "test"],
                    "test": ["build", "lint"],
                    "build": ["codegen", "codegen"],
                    "docs": [],
                })
                # Available initially: codegen, docs, lint -> codegen -> build -> docs -> lint -> test -> deploy
                assert order == ["codegen", "build", "docs", "lint", "test", "deploy"], order

                # Self-loop
                try:
                    topo_sort({"a": ["a"], "b": []})
                    raise AssertionError("Expected CycleError for self-loop")
                except CycleError as exc:
                    assert "a" in exc.cycle

                # 3-node cycle with non-cycle nodes attached
                try:
                    topo_sort({"root": [], "x": ["y", "root"], "y": ["z"], "z": ["x"], "leaf": ["x"]})
                    raise AssertionError("Expected CycleError")
                except CycleError as exc:
                    assert set(exc.cycle).issubset({"x", "y", "z"}) and len(exc.cycle) >= 2, exc.cycle
            """).strip(),
        },
        {
            "id": "code-csv-stream",
            "category": "parsing",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Implement `parse_csv(text: str) -> list[list[str]]` in Python WITHOUT importing the `csv` module.
                Follow RFC 4180 rules strictly:
                - Delimiter is `,`. Line endings can be `\\r\\n` or `\\n`.
                - Quoted fields start and end with `"`, may contain commas, `\\n`, `\\r\\n`, and escaped double-quotes `""` (decoded to a single `"`).
                - Trailing comma produces a trailing empty string field (e.g. `a,b,` -> `["a", "b", ""]`).
                - Empty input `""` returns `[]`. A trailing newline at EOF does not add an extra empty record.
                - Raise `ValueError` on an unclosed quoted field.
            """).strip(),
            "tests": textwrap.dedent('''
                import inspect
                src = inspect.getsource(parse_csv)
                assert "import csv" not in src

                assert parse_csv("") == []
                assert parse_csv("a,b,c\\n1,2,3\\n") == [["a", "b", "c"], ["1", "2", "3"]]
                assert parse_csv('a,b,\\r\\n"x,y","he said ""hi""","line1\\nline2"') == [
                    ["a", "b", ""],
                    ["x,y", 'he said "hi"', "line1\\nline2"],
                ]
                assert parse_csv('""') == [[""]]
                assert parse_csv(',,') == [["", "", ""]]

                try:
                    parse_csv('a,"unclosed')
                    raise AssertionError("Expected ValueError on unclosed quote")
                except ValueError:
                    pass
            ''').strip(),
        },
        {
            "id": "code-rate-limiter",
            "category": "systems",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Implement a per-key Token Bucket rate limiter `TokenBucketLimiter` in Python (stdlib only):
                - `__init__(self, rate_per_sec: float, capacity: float, clock=time.monotonic)`:
                  `rate_per_sec > 0` and `capacity > 0`, else raise `ValueError`.
                - New keys start full with `capacity` tokens.
                - `allow(self, key: str, cost: float = 1.0) -> bool`:
                  - `cost <= 0` raises `ValueError`.
                  - If `cost > capacity`, return `False` without consuming tokens.
                  - Refill bucket by `(clock() - last_ts) * rate_per_sec` capped at `capacity` (never decrease if clock moves backwards; clamp delta >= 0).
                  - If `tokens >= cost`: deduct `cost` and return `True`; else do NOT deduct and return `False`.
                - `retry_after(self, key: str, cost: float = 1.0) -> float`:
                  Returns `0.0` if `cost` could be allowed right now, `math.inf` if `cost > capacity`, otherwise exact seconds needed until `tokens >= cost`.
            """).strip(),
            "tests": textwrap.dedent("""
                import math
                t = [0.0]
                lim = TokenBucketLimiter(rate_per_sec=2.0, capacity=5.0, clock=lambda: t[0])

                assert lim.allow("u1", 3.0) is True   # 2.0 left
                assert lim.allow("u1", 2.5) is False  # still 2.0 left
                assert abs(lim.retry_after("u1", 2.5) - 0.25) < 1e-9
                assert lim.allow("u1", 2.0) is True   # 0.0 left
                assert lim.allow("u2", 5.0) is True   # independent key

                t[0] = 1.5  # u1 refills 3.0 tokens
                assert lim.allow("u1", 3.0) is True
                assert lim.allow("u1", 0.1) is False

                # Exceeding capacity never consumes tokens
                t[0] = 10.0  # capped at 5.0
                assert lim.allow("u1", 6.0) is False
                assert math.isinf(lim.retry_after("u1", 6.0))
                assert lim.allow("u1", 5.0) is True
            """).strip(),
        },
        {
            "id": "code-json-patch",
            "category": "algorithms",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Implement `apply_json_patch(doc: Any, ops: list[dict]) -> Any` in Python (stdlib only) following RFC 6902:
                - Must NOT mutate the input `doc` (return a deep-copied patched document).
                - Must be ATOMIC: if any operation fails (e.g. `test` mismatch, missing parent/key, out-of-range index), raise `ValueError` and leave input untouched.
                - Support JSON Pointer decoding (`~1` -> `/`, `~0` -> `~`, in the correct order!).
                - Support ops:
                  - `add`: sets dict key or inserts into list at index (`-` appends to list; valid list index `0 <= idx <= len(lst)`).
                  - `replace`: target key/index MUST already exist.
                  - `remove`: target key/index MUST already exist.
                  - `move`: removes value at `from` and adds it at `path`.
                  - `test`: checks deep equality (note: in Python `1 == True`, so `bool` and `int` must NOT compare equal!).
            """).strip(),
            "tests": textwrap.dedent("""
                orig = {"a/b": [1, 2], "m~n": {"x": 1}, "flag": True}
                patched = apply_json_patch(
                    orig,
                    [
                        {"op": "add", "path": "/a~1b/-", "value": 3},
                        {"op": "add", "path": "/a~1b/1", "value": 99},
                        {"op": "replace", "path": "/m~0n/x", "value": 42},
                        {"op": "move", "from": "/m~0n/x", "path": "/moved"},
                        {"op": "test", "path": "/flag", "value": True},
                    ],
                )
                assert orig == {"a/b": [1, 2], "m~n": {"x": 1}, "flag": True}
                assert patched == {"a/b": [1, 99, 2, 3], "m~n": {}, "flag": True, "moved": 42}, patched

                # bool vs int strictness in `test`
                try:
                    apply_json_patch({"flag": True}, [{"op": "test", "path": "/flag", "value": 1}])
                    raise AssertionError("Expected ValueError for True != 1")
                except ValueError:
                    pass

                # ~01 must decode to ~1, NOT /
                res2 = apply_json_patch({"~1": "ok"}, [{"op": "replace", "path": "/~01", "value": "done"}])
                assert res2 == {"~1": "done"}, res2
            """).strip(),
        },
        {
            "id": "code-log-window",
            "category": "log-analytics",
            "max_tokens": 2048,
            "prompt": textwrap.dedent("""
                Implement `detect_error_spikes(lines: list[str], window_sec: int = 60, min_requests: int = 4, error_rate_threshold: float = 0.5) -> list[dict]` in Python (stdlib only).
                Each line in `lines` has format:
                `"<epoch_sec> <event_id> <service> <path> <status_code>"` (whitespace-separated).
                Ignore blank lines or malformed lines (wrong field count or non-int epoch/status).

                Rules:
                - Deduplicate by `event_id` (keep ONLY the first occurrence in input order).
                - Ignore any event whose `path` starts with `"/health"`.
                - A status code >= 500 counts as an error.
                - For each service independently, inspect every inclusive sliding window `[t - window_sec, t]` ending at each event timestamp `t` of that service (events may arrive out of order, so sort by `(epoch_sec, event_id)` per service).
                - A service triggers an alert if ANY window has `total >= min_requests` AND `(errors / total) >= error_rate_threshold`.
                - For each alerted service, report the window with the HIGHEST `(errors / total)` (tie-break: higher `errors`, then earliest `window_end`).
                - Return a list of dicts sorted by `service` ascending:
                  `{"service": str, "window_end": int, "total": int, "errors": int, "error_rate": float}` (round `error_rate` to 4 decimals).
            """).strip(),
            "tests": textwrap.dedent("""
                logs = [
                    "100 e1 api /orders 500",
                    "100 e1 api /orders 500",          # duplicate event_id -> ignore
                    "110 e2 api /healthz 503",         # healthcheck -> ignore
                    "120 e3 api /orders 200",
                    "130 e4 api /orders 502",
                    "140 e5 api /orders 504",          # window [80, 140]: 4 reqs, 3 errs -> 0.75
                    "210 e6 api /orders 200",          # window [150, 210]: 1 req
                    "bad line here",
                    "105 w1 auth /login 200",
                    "115 w2 auth /login 200",
                    "125 w3 auth /login 500",
                    "135 w4 auth /login 200",          # 1/4 = 0.25 < 0.5 -> no alert
                    "50  b1 billing /pay 500",
                    "55  b2 billing /pay 500",
                    "60  b3 billing /pay 500",
                    "65  b4 billing /pay 500",         # 4/4 = 1.0
                ]
                out = detect_error_spikes(logs, window_sec=60, min_requests=4, error_rate_threshold=0.5)
                assert out == [
                    {"service": "api", "window_end": 140, "total": 4, "errors": 3, "error_rate": 0.75},
                    {"service": "billing", "window_end": 65, "total": 4, "errors": 4, "error_rate": 1.0},
                ], out
            """).strip(),
        },
    ]


# ---------------------------------------------------------------------------
# Mode 2: Filled-Context Speed + Hallucination / Coding-Under-Load Curve
# ---------------------------------------------------------------------------

_MODULES = [
    "gateway_router", "billing_ledger", "cache_evictor", "token_scheduler",
    "nvme_pager", "audit_stream", "policy_engine", "quota_guard",
    "worker_pool", "snapshot_store", "metrics_rollup", "auth_broker",
]

_REGIONS = ["sa-east-1", "us-east-1", "eu-central-1", "ap-northeast-1"]


def _make_codebase_filler(rng: random.Random, idx: int) -> str:
    """Bloco nao-repetitivo simulando arquivos de repo + logs reais (~180 tokens)."""
    mod = _MODULES[idx % len(_MODULES)]
    reg = _REGIONS[rng.randrange(len(_REGIONS))]
    ver = f"{1 + (idx % 4)}.{idx % 12}.{rng.randint(0, 9)}"
    cap = rng.randint(128, 4096)
    ms = round(rng.uniform(1.5, 48.0), 2)
    port = 12000 + (idx % 500)
    return (
        f"## File: services/{mod}/rev_{idx:04d}.py (v{ver} @ {reg})\n"
        f"```python\n"
        f"# Operational snapshot #{idx:04d} | port={port} | p99={ms}ms\n"
        f"DEFAULT_CAP_{idx:04d} = {cap}\n"
        f"def probe_{mod}_{idx:04d}(load: int, headroom: int = {rng.randint(16, 256)}) -> int:\n"
        f"    return max(0, min(DEFAULT_CAP_{idx:04d}, load - headroom))\n"
        f"```\n"
        f"Log[{idx:04d}]: region={reg} status=OK active_slots={rng.randint(1, 32)} "
        f"dma_kb={rng.randint(64, 8192)} checksum=0x{rng.randint(0x100000, 0xFFFFFF):06x}\n\n"
    )


def build_context_curve_haystack(target_tokens: int, seed: int) -> Tuple[str, Dict[str, Any]]:
    """
    Constroi um repositorio + logs de ~target_tokens com 4 especificacoes enterradas
    em 10%, 38% (REJEITADA!), 67% e 90% (ADENDO ATIVO!).
    Cada checkpoint usa um seed diferente para evitar contaminacao entre niveis.
    """
    rng = random.Random(seed)
    base_fee = rng.choice([175, 225, 275, 325])
    tier_threshold = rng.choice([40, 50, 60, 80])
    tier_discount_pct = rng.choice([10, 15, 20])
    rejected_fee = base_fee + 999
    rejected_cap = 99999
    active_cap = rng.choice([4200, 4800, 5400, 6200])
    override_surcharge = rng.choice([110, 130, 160, 190])
    audit_code = f"SPEC-{rng.randint(1000, 9999)}-{rng.choice(['ALPHA', 'BETA', 'GAMMA', 'DELTA'])}"

    needles: List[Tuple[float, str]] = [
        (
            0.10,
            (
                "## [SPEC-CORE #10] services/quota/constants.py (ACTIVE BASE)\n"
                "```python\n"
                f"AUDIT_SPEC_ID = \"{audit_code}\"\n"
                f"BASE_UNIT_PRICE_CENTS = {base_fee}  # price per billable unit\n"
                f"BULK_THRESHOLD_UNITS = {tier_threshold}  # strictly greater (> threshold) triggers bulk discount\n"
                f"BULK_DISCOUNT_PCT = {tier_discount_pct}  # integer percent applied to subtotal using integer floor division // 100\n"
                "```\n\n"
            ),
        ),
        (
            0.38,
            (
                "## [RFC-DRAFT #38 — REJECTED BY ARCHITECTURE COMMITTEE]\n"
                f"- Proposed changing `BASE_UNIT_PRICE_CENTS = {rejected_fee}` and `MAX_INVOICE_CENTS = {rejected_cap}`.\n"
                "- Status: REJECTED — DO NOT USE THESE VALUES IN IMPLEMENTATION.\n\n"
            ),
        ),
        (
            0.67,
            (
                "## [SPEC-FORMULA #67] services/quota/rules.md (ACTIVE)\n"
                "- Function signature required: `compute_quota_bill(units: int, priority: bool) -> dict`.\n"
                "- Raise `ValueError` if `units < 0`.\n"
                "- Compute `subtotal = units * BASE_UNIT_PRICE_CENTS`.\n"
                "- If `units > BULK_THRESHOLD_UNITS`: `discount = (subtotal * BULK_DISCOUNT_PCT) // 100`, else `discount = 0`.\n"
                "- After discount, if `priority` is True, add `PRIORITY_SURCHARGE_CENTS` (see active addendum).\n"
                "- Finally, cap total at `MAX_INVOICE_CENTS` (see active addendum).\n"
                "- Return `{\"spec_id\": AUDIT_SPEC_ID, \"subtotal\": subtotal, \"discount\": discount, \"total\": total, \"capped\": bool}`.\n\n"
            ),
        ),
        (
            0.90,
            (
                "## [PRODUCTION ADDENDUM #90 — ACTIVE AND BINDING]\n"
                "```python\n"
                f"PRIORITY_SURCHARGE_CENTS = {override_surcharge}\n"
                f"MAX_INVOICE_CENTS = {active_cap}\n"
                "```\n"
                "- Note: `capped` must be `True` ONLY when the pre-cap total strictly exceeded `MAX_INVOICE_CENTS`.\n\n"
            ),
        ),
    ]

    header = (
        "# MONOREPO SNAPSHOT & OPERATIONAL LOGS\n"
        "Carefully read the files and specs below. Ignore rejected RFCs and follow active specs.\n\n"
    )
    # Calibracao ~2.30 chars/token medida no tokenizador Qwen4 para codigo Python + logs
    target_chars = max(4500, int(target_tokens * 2.30))
    needle_chars = sum(len(t) for _, t in needles)
    filler_budget = max(1000, target_chars - len(header) - needle_chars)

    fillers: List[str] = []
    acc = 0
    idx = 1
    while acc < filler_budget:
        blk = _make_codebase_filler(rng, idx)
        fillers.append(blk)
        acc += len(blk)
        idx += 1

    total_fillers = len(fillers)
    insertions: Dict[int, List[str]] = {}
    for depth, text in needles:
        pos = max(0, min(total_fillers, int(round(depth * total_fillers))))
        insertions.setdefault(pos, []).append(text)

    parts = [header]
    for i in range(total_fillers + 1):
        if i in insertions:
            parts.extend(insertions[i])
        if i < total_fillers:
            parts.append(fillers[i])

    truth = {
        "audit_code": audit_code,
        "base_fee": base_fee,
        "tier_threshold": tier_threshold,
        "tier_discount_pct": tier_discount_pct,
        "override_surcharge": override_surcharge,
        "active_cap": active_cap,
        "rejected_fee": rejected_fee,
        "rejected_cap": rejected_cap,
    }
    return "".join(parts), truth


def build_curve_verification_tests(truth: Dict[str, Any]) -> str:
    return textwrap.dedent(f"""
        SPEC_ID = {truth['audit_code']!r}
        BASE = {truth['base_fee']}
        THRESH = {truth['tier_threshold']}
        DISC = {truth['tier_discount_pct']}
        SUR = {truth['override_surcharge']}
        CAP = {truth['active_cap']}

        def expected(units: int, priority: bool) -> dict:
            sub = units * BASE
            disc = (sub * DISC) // 100 if units > THRESH else 0
            raw = sub - disc + (SUR if priority else 0)
            capped = raw > CAP
            tot = CAP if capped else raw
            return {{"spec_id": SPEC_ID, "subtotal": sub, "discount": disc, "total": tot, "capped": capped}}

        # 1) Boundary: exactly at threshold -> NO discount
        assert compute_quota_bill(THRESH, False) == expected(THRESH, False)
        # 2) Just above threshold + priority
        assert compute_quota_bill(THRESH + 1, True) == expected(THRESH + 1, True)
        # 3) Zero units + priority
        assert compute_quota_bill(0, True) == expected(0, True)
        # 4) Huge units -> hits active CAP (NOT rejected cap!)
        assert compute_quota_bill(500, True) == expected(500, True)
        assert compute_quota_bill(500, True)["capped"] is True
        assert compute_quota_bill(500, True)["total"] == CAP
        # 5) Negative units -> ValueError
        try:
            compute_quota_bill(-1, False)
            raise AssertionError("Expected ValueError for negative units")
        except ValueError:
            pass
    """).strip()


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_coding_mode(api_url: str, model: str, timeout_s: int, think: bool = False) -> Dict[str, Any]:
    tasks = build_coding_tasks()
    mode_tag = "think=ON" if think else "think=OFF"
    print(f"[INFO] Rodando {len(tasks)} tarefas de coding ({mode_tag}) com execucao real de testes em {api_url}...\n")
    rows: List[Dict[str, Any]] = []
    passed = 0
    decode_rates: List[float] = []
    peak_vram = 0.0

    for task in tasks:
        cid = task["id"]
        cat = task["category"]
        max_tok = max(8192, task["max_tokens"]) if think else task["max_tokens"]
        res = call_chat_api(
            api_url=api_url,
            prompt=task["prompt"],
            max_tokens=max_tok,
            model=model,
            no_think=not think,
            timeout_s=timeout_s,
            system_prompt=CODING_SYSTEM_PROMPT,
        )
        code = extract_python_code(res["content"])
        ok, reason = run_python_tests(code, task["tests"])
        if ok:
            passed += 1
        if res["decode_tok_s"] is not None:
            decode_rates.append(res["decode_tok_s"])
        if res["vram_mib"] is not None:
            peak_vram = max(peak_vram, res["vram_mib"])

        status = "PASS" if ok else "FAIL"
        tg = f"{res['decode_tok_s']:.1f}" if res["decode_tok_s"] is not None else "-"
        pp = f"{res['prefill_tok_s']:.0f}" if res["prefill_tok_s"] is not None else "-"
        print(
            f"  [{status}] {cid:<22} ({cat:<15}) | tok={res['completion_tokens'] or '-':>4} "
            f"| pp={pp:>5} tg={tg:>5} | {res['latency_s']:>5.1f}s | {reason}"
        )
        rows.append(
            {
                "id": cid,
                "category": cat,
                "passed": ok,
                "reason": reason,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "latency_s": res["latency_s"],
                "vram_mib": res["vram_mib"],
            }
        )

    avg_tg = round(sum(decode_rates) / len(decode_rates), 2) if decode_rates else None
    print(f"\n[CODING] Score: {passed}/{len(tasks)} ({(passed / len(tasks)) * 100:.1f}%) | Decode medio: {avg_tg} tok/s | Pico VRAM: {peak_vram:.0f} MiB")
    return {
        "passed": passed,
        "total": len(tasks),
        "score_pct": round((passed / len(tasks)) * 100.0, 1),
        "avg_decode_tok_s": avg_tg,
        "peak_vram_mib": peak_vram,
        "cases": rows,
    }


def run_context_curve_mode(
    api_url: str,
    model: str,
    checkpoints: List[int],
    decode_tokens: int,
    timeout_s: int,
) -> Dict[str, Any]:
    print(
        f"[INFO] Curva de contexto cheio ({', '.join(f'{c//1024}K' for c in checkpoints)}) "
        f"| medindo Prefill, Decode cheio ({decode_tokens} tok), Codigo executavel e Alucinacao...\n"
    )
    rows: List[Dict[str, Any]] = []
    baseline_tg: Optional[float] = None

    curve_sys = (
        "You are a senior systems & Python engineer. Follow ONLY active repository "
        "specifications and ignore rejected RFCs. Be exact and deterministic."
    )
    for idx, target_tok in enumerate(checkpoints):
        doc, truth = build_context_curve_haystack(target_tokens=target_tok, seed=20261217 + idx * 97)

        # Probe A: fills the KV cache to ~target_tok AND tests executable coding from buried specs
        code_prompt = (
            doc
            + "\n---\nTASK:\n"
            "Return ONLY a single ```python ... ``` code block implementing "
            "`compute_quota_bill(units: int, priority: bool) -> dict` using ONLY the ACTIVE specs "
            "and addendum from the repository above (ignore rejected RFCs). "
            "Hardcode the exact active constants from the repository into your implementation."
        )
        res_code = call_chat_api(
            api_url=api_url,
            prompt=code_prompt,
            max_tokens=420,
            model=model,
            no_think=True,
            timeout_s=timeout_s,
            system_prompt=curve_sys,
        )
        code = extract_python_code(res_code["content"])
        code_ok, code_reason = run_python_tests(code, build_curve_verification_tests(truth))

        # Check explicitly for hallucinated/rejected values
        hallucinated_rejected = (
            str(truth["rejected_fee"]) in res_code["content"]
            or str(truth["rejected_cap"]) in res_code["content"]
        )

        # Probe B: reuses the SAME system_prompt + N-token KV prefix to measure clean sustained decode
        decode_prompt = (
            doc
            + "\n---\nTASK:\n"
            f"Write a detailed engineering verification note (about {decode_tokens} tokens) summarizing "
            "the active quota billing specification from this repository: cite the exact `AUDIT_SPEC_ID`, "
            "`BASE_UNIT_PRICE_CENTS`, `BULK_THRESHOLD_UNITS`, `BULK_DISCOUNT_PCT`, `PRIORITY_SURCHARGE_CENTS`, "
            "and `MAX_INVOICE_CENTS`, explain why the rejected RFC was discarded, and trace a worked example "
            "for 100 units with priority=True step by step."
        )
        res_dec = call_chat_api(
            api_url=api_url,
            prompt=decode_prompt,
            max_tokens=decode_tokens,
            model=model,
            no_think=True,
            timeout_s=timeout_s,
            system_prompt=curve_sys,
        )

        # Verify factual recall in Probe B too
        recall_hits = all(
            str(val) in res_dec["content"]
            for val in (
                truth["audit_code"],
                truth["base_fee"],
                truth["tier_threshold"],
                truth["override_surcharge"],
                truth["active_cap"],
            )
        )

        actual_prompt = res_code["prompt_tokens"] or target_tok
        pp_tps = res_code["prefill_tok_s"]
        tg_tps = res_dec["decode_tok_s"] or res_code["decode_tok_s"]
        if baseline_tg is None and tg_tps:
            baseline_tg = tg_tps
        retention = round((tg_tps / baseline_tg) * 100.0, 1) if (tg_tps and baseline_tg) else None
        peak_vram = max(v for v in (res_code["vram_mib"] or 0.0, res_dec["vram_mib"] or 0.0))

        code_tag = "PASS" if (code_ok and not hallucinated_rejected) else "FAIL"
        rec_tag = "OK" if recall_hits else "DRIFT"
        print(
            f"  [{target_tok//1024:>3}K -> real {actual_prompt:>6} tok] "
            f"PP={pp_tps or 0:>6.1f} tok/s | TG(cheio)={tg_tps or 0:>5.1f} tok/s ({retention or 0:>5.1f}%) "
            f"| Code={code_tag} | Recall={rec_tag} | CacheHit={res_dec['cached_tokens'] or 0:>6} "
            f"| VRAM={peak_vram:>6.0f} MiB"
        )
        if not code_ok:
            print(f"      ↳ Code fail: {code_reason}")

        rows.append(
            {
                "target_tokens": target_tok,
                "actual_prompt_tokens": actual_prompt,
                "prefill_tok_s": pp_tps,
                "decode_filled_tok_s": tg_tps,
                "decode_retention_pct": retention,
                "code_probe_decode_tok_s": res_code["decode_tok_s"],
                "decode_probe_cached_tokens": res_dec["cached_tokens"],
                "decode_probe_completion_tokens": res_dec["completion_tokens"],
                "code_passed": code_ok and not hallucinated_rejected,
                "code_reason": code_reason,
                "hallucinated_rejected_rfc": hallucinated_rejected,
                "recall_all_facts": recall_hits,
                "peak_vram_mib": peak_vram,
                "prefill_latency_s": res_code["latency_s"],
                "decode_latency_s": res_dec["latency_s"],
            }
        )

    return {"checkpoints": rows}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark deterministico de coding (execucao real) + curva de contexto cheio"
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:19240/v1/chat/completions")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--mode", choices=["coding", "context-curve", "all"], default="coding")
    parser.add_argument(
        "--checkpoints",
        default="4096,32768,65536,131072,196608",
        help="Checkpoints de contexto cheio separados por virgula (ex: 4096,32768,65536,131072)",
    )
    parser.add_argument("--decode-tokens", type=int, default=256, help="Tokens gerados na sonda de decode cheio")
    parser.add_argument("--think", action="store_true", help="Habilita modo thinking nas tarefas de coding")
    parser.add_argument("--timeout", type=int, default=900, help="Timeout HTTP por chamada em segundos")
    parser.add_argument("--label", default="coding-eval")
    args = parser.parse_args()

    out: Dict[str, Any] = {
        "label": args.label,
        "mode": args.mode,
        "think": args.think,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
    }

    try:
        if args.mode in ("coding", "all"):
            out["coding"] = run_coding_mode(args.api_url, args.model, args.timeout, think=args.think)
        if args.mode in ("context-curve", "all"):
            cps = [int(x.strip()) for x in args.checkpoints.split(",") if x.strip()]
            out["context_curve"] = run_context_curve_mode(
                args.api_url, args.model, cps, args.decode_tokens, args.timeout
            )
    except urllib.error.HTTPError as exc:
        body_err = exc.read().decode("utf-8", errors="replace")[:500]
        print(f"[ERRO] HTTP {exc.code} em {args.api_url}: {body_err}")
        return 1
    except urllib.error.URLError as exc:
        print(f"[ERRO] Nao foi possivel conectar em {args.api_url}: {exc.reason}")
        return 1

    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)
    out_file = res_dir / f"{args.label}.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[OK] Resultado salvo em: {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
