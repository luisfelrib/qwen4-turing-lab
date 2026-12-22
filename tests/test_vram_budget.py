#!/usr/bin/env python3
"""Pure-stdlib unit tests for multi-GPU VRAM budgeting, PCIe cpu-share, and profile merge."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_baseline  # noqa: E402
import compare_runs  # noqa: E402
import doctor  # noqa: E402
import run_safe  # noqa: E402
import setup_wizard  # noqa: E402
import tray_app  # noqa: E402


def _make_gpu(
    *,
    name: str = "NVIDIA GeForce RTX 3060",
    vram_gb: float = 12.0,
    vram_free_gb: float = 11.2,
    compute_cap: str = "8.6",
    has_tensor_cores: bool = True,
    est_bandwidth_gbs: float = 360.0,
    backend: str = "cuda",
    unified_memory: bool = False,
    pcie_gen: int = 4,
    pcie_width: int = 16,
) -> doctor.GPUInfo:
    return doctor.GPUInfo(
        detected=True,
        name=name,
        vram_gb=vram_gb,
        vram_used_gb=round(max(0.0, vram_gb - vram_free_gb), 2),
        vram_free_gb=vram_free_gb,
        compute_cap=compute_cap,
        driver_version="580.196.07",
        has_tensor_cores=has_tensor_cores,
        est_bandwidth_gbs=est_bandwidth_gbs,
        supports_dp4a=(backend == "cuda"),
        backend=backend,
        unified_memory=unified_memory,
        pcie_gen=pcie_gen,
        pcie_width=pcie_width,
    )


def _make_cpu() -> doctor.CPUInfo:
    return doctor.CPUInfo(
        model="AMD Ryzen 5 5600X 6-Core Processor",
        physical_cores=6,
        logical_threads=12,
        avx2=True,
        avx512=False,
        fma=True,
        f16c=True,
    )


def _make_mem(total: float = 31.2, avail: float = 28.0) -> doctor.MemoryInfo:
    return doctor.MemoryInfo(ram_total_gb=total, ram_available_gb=avail, est_ram_bandwidth_gbs=36.0)


def _make_storage() -> doctor.StorageInfo:
    return doctor.StorageInfo(free_gb=200.0, total_gb=450.0, has_nvme=True, has_ssd=True, storage_class="NVMe")


class TestVramBudgetSlice1(unittest.TestCase):
    def test_6gb_turing_128k(self) -> None:
        gpu = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            est_bandwidth_gbs=336.0,
            pcie_gen=3,
        )
        ctk, ctv, ictk, _ = run_safe.resolve_kv_types(131072, gpu.vram_gb, kv_profile="auto")
        self.assertEqual((ctk, ctv, ictk), ("iq4_nl", "iq4_nl", "q8_0"))
        self.assertEqual(run_safe.estimate_kv_cache_gb(131072, gpu.vram_gb, kv_profile="auto"), 0.97)
        self.assertEqual(run_safe.compute_auto_moe_cache_mib(gpu, 131072, 40, False, kv_profile="auto"), 640)
        self.assertEqual(run_safe.resolve_moe_cache_cpu_share(gpu), "0.92")

    def test_6gb_turing_256k(self) -> None:
        gpu = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            est_bandwidth_gbs=336.0,
            pcie_gen=3,
        )
        self.assertEqual(run_safe.estimate_kv_cache_gb(262144, gpu.vram_gb, kv_profile="auto"), 1.89)
        self.assertEqual(run_safe.compute_auto_moe_cache_mib(gpu, 262144, 40, False, kv_profile="auto"), 0)

    def test_12gb_ampere_32k_f16(self) -> None:
        gpu = _make_gpu(vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        budget = run_safe.compute_safe_budget(gpu, _make_mem(), safe_vram=False, prefer_classlru=True)
        self.assertEqual(budget["n_cpu_moe"], 40)
        ctk, ctv, ictk, _ = run_safe.resolve_kv_types(32768, gpu.vram_gb, kv_profile="auto")
        self.assertEqual((ctk, ctv, ictk), (None, None, None))
        self.assertEqual(run_safe.estimate_kv_cache_gb(32768, gpu.vram_gb, kv_profile="auto"), 0.83)
        self.assertEqual(run_safe.compute_auto_moe_cache_mib(gpu, 32768, 40, False, kv_profile="auto"), 6912)
        self.assertEqual(run_safe.resolve_moe_cache_cpu_share(gpu), "0.92")

    def test_12gb_ampere_128k_q8(self) -> None:
        gpu = _make_gpu(vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        budget = run_safe.compute_safe_budget(gpu, _make_mem(), safe_vram=False, prefer_classlru=True)
        self.assertEqual(budget["n_cpu_moe"], 40)
        ctk, ctv, ictk, _ = run_safe.resolve_kv_types(131072, gpu.vram_gb, kv_profile="auto")
        self.assertEqual((ctk, ctv, ictk), ("q8_0", "q8_0", "q8_0"))
        self.assertEqual(run_safe.estimate_kv_cache_gb(131072, gpu.vram_gb, kv_profile="auto"), 1.60)
        self.assertEqual(run_safe.compute_auto_moe_cache_mib(gpu, 131072, 40, False, kv_profile="auto"), 6016)

    def test_12gb_static_override_no_oom(self) -> None:
        gpu = _make_gpu(vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        static_gb = run_safe.estimate_static_moe_gb(26, backbone_gb=21.5)
        self.assertEqual(static_gb, 6.53)
        cache_mib = run_safe.compute_auto_moe_cache_mib(
            gpu, 131072, 26, False, kv_profile="auto", backbone_gb=21.5
        )
        self.assertEqual(cache_mib, 0)

    def test_12gb_ampere_256k_q8(self) -> None:
        gpu = _make_gpu(vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        ctk, ctv, ictk, _ = run_safe.resolve_kv_types(262144, gpu.vram_gb, kv_profile="auto")
        self.assertEqual((ctk, ctv, ictk), ("q8_0", "q8_0", "q8_0"))
        self.assertEqual(run_safe.estimate_kv_cache_gb(262144, gpu.vram_gb, kv_profile="auto"), 3.14)
        self.assertEqual(run_safe.compute_auto_moe_cache_mib(gpu, 262144, 40, False, kv_profile="auto"), 4352)

    def test_24gb_full_vram(self) -> None:
        gpu = _make_gpu(name="NVIDIA GeForce RTX 4090", vram_gb=24.0, vram_free_gb=23.0, compute_cap="8.9")
        budget = run_safe.compute_safe_budget(gpu, _make_mem(), safe_vram=False, prefer_classlru=True)
        self.assertEqual(budget["n_cpu_moe"], 0)
        self.assertEqual(run_safe.compute_auto_moe_cache_mib(gpu, 32768, 0, False, kv_profile="auto"), 0)

    def test_generic_gguf_isolated(self) -> None:
        gpu = _make_gpu(vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        model = Path("models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf")
        self.assertFalse(run_safe.is_qwen4_model(model))
        budget = run_safe.compute_safe_budget(gpu, _make_mem(), safe_vram=False, backbone_gb=5.5, ctx_hint=0, qwen4=False)
        self.assertEqual(budget["ngl"], 99)
        self.assertEqual(budget["n_cpu_moe"], 0)
        cmd, _ = run_safe.build_command(
            binary_display="third_party/ik_llama.cpp/build/bin/llama-server",
            supported_flags=set(),
            engine_kind="ik_llama.cpp",
            model_path=model,
            mode="server",
            host="127.0.0.1",
            port=19240,
            gpu=gpu,
            cpu=_make_cpu(),
            ngl=int(budget["ngl"]),
            n_cpu_moe=int(budget["n_cpu_moe"]),
            ctx_size=int(budget["ctx_size"]),
            threads=6,
            moe_cache_mib=0,
            kv_profile="auto",
            extra_args=[],
            qwen4=False,
        )
        for forbidden in ("-dple", "-dexp", "-ictk", "--n-cpu-moe", "--moe-cache-mib"):
            self.assertNotIn(forbidden, cmd)

    def test_metal_unchanged(self) -> None:
        gpu = _make_gpu(
            name="Apple M3 Max GPU (Metal, memoria unificada)",
            vram_gb=21.4,
            vram_free_gb=21.4,
            compute_cap="metal",
            has_tensor_cores=False,
            est_bandwidth_gbs=400.0,
            backend="metal",
            unified_memory=True,
            pcie_gen=0,
            pcie_width=0,
        )
        model = Path("models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        budget = run_safe.compute_safe_budget(gpu, _make_mem(total=32.0, avail=26.0), safe_vram=False, qwen4=True, ctx_hint=32768)
        self.assertEqual(run_safe.compute_auto_moe_cache_mib(gpu, 32768, int(budget["n_cpu_moe"]), False), 0)
        cmd, _ = run_safe.build_command(
            binary_display="third_party/llama.cpp/build/bin/llama-server",
            supported_flags=set(),
            engine_kind="llama.cpp",
            model_path=model,
            mode="server",
            host="127.0.0.1",
            port=19240,
            gpu=gpu,
            cpu=_make_cpu(),
            ngl=int(budget["ngl"]),
            n_cpu_moe=int(budget["n_cpu_moe"]),
            ctx_size=32768,
            threads=8,
            moe_cache_mib=0,
            kv_profile="auto",
            extra_args=[],
            qwen4=True,
        )
        self.assertNotIn("-ictk", cmd)
        self.assertIn("--load-mode", cmd)
        self.assertIn("mmap", cmd)

    def test_profile_merge_preserves_user_prefs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".hardware_profile.json"
            old_profile = {
                "schema_version": 1,
                "gpu_name": "NVIDIA GeForce GTX 1660 SUPER",
                "vram_gb": 6.0,
                "recommended_cuda_arch": "75",
                "recommended_quant": "UD-IQ4_XS",
                "recommended_ctx": 262144,
                "ram_headroom_gb": 6.0,
                "configured_by_user": True,
                "preferred_port": 1708,
                "moe_cache_mode": "auto",
                "kv_profile": "auto",
            }
            path.write_text(json.dumps(old_profile), encoding="utf-8")

            new_hw = {
                "schema_version": 2,
                "gpu_name": "NVIDIA GeForce RTX 3060",
                "vram_gb": 12.0,
                "recommended_cuda_arch": "86",
                "pcie_gen": 4,
                "pcie_width": 16,
                "has_tensor_cores": True,
                "recommended_quant": "UD-IQ4_XS",
                "recommended_ctx": 131072,
            }
            doctor.save_hardware_profile(new_hw, path)
            merged = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(merged["preferred_port"], 1708)
            self.assertTrue(merged["configured_by_user"])
            self.assertEqual(merged["recommended_ctx"], 262144)
            self.assertEqual(merged["gpu_name"], "NVIDIA GeForce RTX 3060")
            self.assertEqual(merged["vram_gb"], 12.0)
            self.assertEqual(merged["recommended_cuda_arch"], "86")
            self.assertEqual(merged["pcie_gen"], 4)

    def test_edge_cases_pcie_and_guardrails(self) -> None:
        gpu_unknown_pcie = _make_gpu(pcie_gen=0, pcie_width=0)
        self.assertEqual(run_safe.resolve_moe_cache_cpu_share(gpu_unknown_pcie), "0.92")
        self.assertEqual(run_safe.resolve_moe_cache_cpu_share(gpu_unknown_pcie, "0.5"), "0.50")
        with self.assertRaises(ValueError):
            run_safe.resolve_moe_cache_cpu_share(gpu_unknown_pcie, "1.5")
        with self.assertRaises(ValueError):
            run_safe.resolve_moe_cache_cpu_share(gpu_unknown_pcie, "abc")

        # 1M context on 12 GB exceeds free VRAM -> hard block unless --allow-unsafe
        gpu_12gb = _make_gpu(vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        warnings, errors = run_safe.check_guardrails(
            gpu_12gb,
            _make_mem(),
            _make_storage(),
            Path("models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
            ctx_size=1048576,
            kv_profile="auto",
            extra_args=[],
            allow_unsafe=False,
            qwen4=True,
            n_cpu_moe=40,
            backbone_gb=21.5,
        )
        self.assertTrue(any("VRAM livre insuficiente" in e for e in errors), f"Expected VRAM block error, got: {errors}")

        # With --allow-unsafe, block downgrades to warning
        warnings_u, errors_u = run_safe.check_guardrails(
            gpu_12gb,
            _make_mem(),
            _make_storage(),
            Path("models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
            ctx_size=1048576,
            kv_profile="auto",
            extra_args=[],
            allow_unsafe=True,
            qwen4=True,
            n_cpu_moe=40,
            backbone_gb=21.5,
        )
        self.assertEqual(errors_u, [])
        self.assertTrue(any("VRAM livre insuficiente" in w for w in warnings_u))

    def test_vram_preflight_blocks_parallel_app_usage(self) -> None:
        # RTX 3060 12 GB with another app/game consuming 6.5 GB -> only 5.5 GB free
        gpu_busy = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=5.5, pcie_gen=4)
        # 256K Q8_0 requires 2.70 + 3.14 = 5.84 GB -> BLOCK
        st, req, spare, _msg = run_safe.check_vram_fit(gpu_busy, 262144, kv_profile="auto")
        self.assertEqual(st, "block")
        self.assertEqual(req, 5.84)
        self.assertLess(spare, 0.35)

        # 128K Q8_0 requires 2.70 + 1.60 = 4.30 GB -> 1.20 GB spare -> OK
        st_128, _, _, _ = run_safe.check_vram_fit(gpu_busy, 131072, kv_profile="auto")
        self.assertEqual(st_128, "ok")

        # Tray preflight: without kv_offload (16 GB RAM host), 256K blocks at 5.5 GB free and suggests 128K
        ok_tray, reason_pt = tray_app.check_tray_vram_preflight(gpu_busy, 262144, lang="pt", ram_total_gb=16.0)
        self.assertFalse(ok_tray)
        self.assertIn("256K", reason_pt)
        self.assertIn("128K", reason_pt)

        # With >=24 GB RAM (--kv-offload-dir active), 256K requires only 2.70+1.28=3.98 GB -> fits even at 5.5 GB free!
        ok_tray_off, _ = tray_app.check_tray_vram_preflight(gpu_busy, 262144, lang="pt", ram_total_gb=32.0)
        self.assertTrue(ok_tray_off)

        # Even with kv_offload, 500K needs 2.70+2.96=5.66 GB -> blocks at 5.5 GB free and suggests 384K/256K
        ok_tray_500, reason_500 = tray_app.check_tray_vram_preflight(gpu_busy, 512000, lang="pt", ram_total_gb=32.0)
        self.assertFalse(ok_tray_500)
        self.assertIn("500K", reason_500)

        ok_tray_128, _ = tray_app.check_tray_vram_preflight(gpu_busy, 131072, lang="pt")
        self.assertTrue(ok_tray_128)

        # Tight margin (0.50 GB spare) -> warn, not block
        gpu_tight = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=6.34, pcie_gen=4)
        st_tight, _, _, _ = run_safe.check_vram_fit(gpu_tight, 262144, kv_profile="auto")
        self.assertEqual(st_tight, "warn")


class TestSlice2ArchAndUi(unittest.TestCase):
    def test_detect_arch_from_cmakecache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp) / "ik_llama.cpp"
            bdir = eng / "build"
            bdir.mkdir(parents=True)
            (bdir / "CMakeCache.txt").write_text(
                "GGML_CUDA:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=75\n",
                encoding="utf-8",
            )
            self.assertEqual(run_safe.detect_built_cuda_arch(eng), "75")

    def test_detect_arch_stamp_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp) / "ik_llama.cpp"
            bdir = eng / "build"
            bdir.mkdir(parents=True)
            (bdir / "CMakeCache.txt").write_text(
                "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75\n",
                encoding="utf-8",
            )
            (bdir / ".built_cuda_arch").write_text("86\n", encoding="utf-8")
            self.assertEqual(run_safe.detect_built_cuda_arch(eng), "86")

    def test_detect_arch_missing_dir(self) -> None:
        self.assertIsNone(run_safe.detect_built_cuda_arch(Path("/nonexistent/path/ik_llama.cpp")))

    def test_cuda_arch_mismatch_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp) / "ik_llama.cpp"
            bdir = eng / "build"
            bdir.mkdir(parents=True)
            (bdir / ".built_cuda_arch").write_text("75\n", encoding="utf-8")
            gpu = _make_gpu(name="NVIDIA GeForce RTX 3060", compute_cap="8.6")
            warn = run_safe.check_cuda_arch_mismatch(gpu, eng)
            self.assertIsNotNone(warn)
            assert warn is not None
            self.assertIn("sm_75", warn)
            self.assertIn("sm_86", warn)
            self.assertIn("make rebuild", warn)

            (bdir / ".built_cuda_arch").write_text("86\n", encoding="utf-8")
            self.assertIsNone(run_safe.check_cuda_arch_mismatch(gpu, eng))

    def test_ctx_options_12gb_labels(self) -> None:
        opts, _ = setup_wizard.build_ctx_options(
            vram_free_gb=11.2, has_gpu=True, backend="cuda", vram_total_gb=12.0
        )
        by_ctx = dict(opts)
        self.assertIn("F16", by_ctx["65536"])
        self.assertNotIn("Q8", by_ctx["65536"])
        self.assertIn("Q8", by_ctx["131072"])
        self.assertNotIn("IQ4", by_ctx["131072"])
        self.assertIn("ClassLRU", by_ctx["131072"])

    def test_ctx_options_6gb_labels(self) -> None:
        opts, _ = setup_wizard.build_ctx_options(
            vram_free_gb=5.4, has_gpu=True, backend="cuda", vram_total_gb=6.0
        )
        by_ctx = dict(opts)
        self.assertIn("IQ4", by_ctx["131072"])
        self.assertIn("IQ4", by_ctx["262144"])

    def test_tray_presets_12gb(self) -> None:
        gpu = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        for lang in ("en", "pt"):
            presets = tray_app.build_tray_ctx_presets(gpu, lang=lang, ram_total_gb=32.0)
            self.assertEqual([p[0] for p in presets], [32768, 131072, 262144, 512000])
            by_ctx = {ctx: (title, sub, badge) for ctx, title, sub, badge in presets}
            self.assertEqual(by_ctx[32768][2], "~62-85 t/s")
            self.assertEqual(by_ctx[131072][2], "~68-93 t/s")
            self.assertEqual(by_ctx[262144][2], "~69-96 t/s")
            self.assertEqual(by_ctx[512000][2], "~62-84 t/s")
            self.assertIn("Q8 RAM", by_ctx[262144][1])
            self.assertIn("Q8 RAM", by_ctx[512000][1])
            for ctx, _title, sub, badge in presets:
                self.assertIn("MTP", sub)
                self.assertNotIn("~31.5 tok/s", badge)
                self.assertNotIn("~31.5 tok/s", sub)
                if ctx in (131072, 262144, 512000):
                    self.assertNotIn("IQ4", sub)
                    self.assertNotIn("IQ4", badge)
                    self.assertIn("Q8", sub)

        # On 16 GB RAM host (<24 GB), Ampere+ falls back cleanly to 32K/64K/128K/256K without 500K kv-offload
        presets_16g = tray_app.build_tray_ctx_presets(gpu, lang="en", ram_total_gb=16.0)
        self.assertEqual([p[0] for p in presets_16g], [32768, 65536, 131072, 262144])
        self.assertNotIn("RAM", presets_16g[3][2])

    def test_tray_presets_6gb_and_unbenchmarked_gpu(self) -> None:
        gpu_1660 = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            pcie_gen=3,
        )
        p1660 = {ctx: (sub, badge) for ctx, _t, sub, badge in tray_app.build_tray_ctx_presets(gpu_1660, lang="en")}
        self.assertEqual(p1660[32768][1], "~40 tok/s")
        self.assertEqual(p1660[262144][1], "~31.5 tok/s")

        # Unbenchmarked GPU (e.g. RTX 3060 8 GB or RTX 4090) must not show fabricated tok/s
        gpu_4090 = _make_gpu(name="NVIDIA GeForce RTX 4090", vram_gb=24.0, vram_free_gb=23.0, compute_cap="8.9")
        for _ctx, _t, _sub, badge in tray_app.build_tray_ctx_presets(gpu_4090, lang="en"):
            self.assertNotIn("tok/s", badge)

        gpu_3060_8gb = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=8.0, vram_free_gb=7.4, compute_cap="8.6")
        self.assertIsNone(tray_app.lookup_benchmarked_speeds(gpu_3060_8gb))

    def test_tray_gpu_temp_classification(self) -> None:
        self.assertEqual(tray_app.classify_gpu_temp(None), "unknown")
        self.assertEqual(tray_app.classify_gpu_temp(32), "cool")
        self.assertEqual(tray_app.classify_gpu_temp(64), "cool")
        self.assertEqual(tray_app.classify_gpu_temp(65), "warm")
        self.assertEqual(tray_app.classify_gpu_temp(77), "warm")
        self.assertEqual(tray_app.classify_gpu_temp(78), "hot")

    def test_tray_cyber_strings_per_gpu(self) -> None:
        gpu_3060 = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=11.2, pcie_gen=4)
        s3060 = tray_app.build_tray_cyber_strings(gpu_3060, lang="pt")
        self.assertEqual(s3060["cyber_warn_pill"], "⚠ ~23 tok/s")
        self.assertIn("~23 tok/s", s3060["cyber_sub_on"])
        self.assertIn("~53", s3060["cyber_tooltip"])

        gpu_1660 = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            pcie_gen=3,
        )
        s1660 = tray_app.build_tray_cyber_strings(gpu_1660, lang="en")
        self.assertEqual(s1660["cyber_warn_pill"], "⚠ ~19 tok/s")

        gpu_4090 = _make_gpu(name="NVIDIA GeForce RTX 4090", vram_gb=24.0, vram_free_gb=23.0, compute_cap="8.9")
        s4090 = tray_app.build_tray_cyber_strings(gpu_4090, lang="en")
        self.assertNotIn("tok/s", s4090["cyber_warn_pill"])
        self.assertNotIn("tok/s", s4090["cyber_sub_on"])

        # Merged Cyber GGUF mode: full-speed pill (no amber warning)
        m3060 = tray_app.build_tray_cyber_strings(gpu_3060, lang="pt", merged_available=True)
        self.assertEqual(m3060["cyber_warn_pill"], "⚡ ~50 tok/s")
        self.assertIn("Velocidade total", m3060["cyber_sub_on"])
        m4090 = tray_app.build_tray_cyber_strings(gpu_4090, lang="en", merged_available=True)
        self.assertEqual(m4090["cyber_warn_pill"], "⚡ Full speed")

    def test_resolve_cyber_model_and_mode_merged_vs_lora(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stock = Path(tmp) / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            merged = Path(tmp) / "Qwen4-35B-A3B-Cyber-IQ4_XS.gguf"

            # Without merged file: keeps stock model + lora mode "on"
            p, mode, used_merged = run_safe.resolve_cyber_model_and_mode("", "on", stock, merged)
            self.assertEqual((p, mode, used_merged), (stock, "on", False))

            # With merged file present: switches cleanly to merged GGUF + disables --lora
            merged.write_bytes(b"GGUF")
            p2, mode2, used_merged2 = run_safe.resolve_cyber_model_and_mode("", "on", stock, merged)
            self.assertEqual((p2, mode2, used_merged2), (merged, "off", True))

            # OFF mode still uses stock Qwen4
            p3, mode3, used_merged3 = run_safe.resolve_cyber_model_and_mode("", "off", stock, merged)
            self.assertEqual((p3, mode3, used_merged3), (stock, "off", False))

            # Explicit --model override is never replaced
            custom = Path(tmp) / "custom.gguf"
            p4, mode4, used_merged4 = run_safe.resolve_cyber_model_and_mode(str(custom), "on", stock, merged)
            self.assertEqual((p4, mode4, used_merged4), (custom, "on", False))

    def test_compare_runs_backwards_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_json = Path(tmp) / "old.json"
            new_json = Path(tmp) / "new.json"
            old_json.write_text(
                json.dumps(
                    {
                        "label": "legacy-1660",
                        "engine": "ik_llama.cpp",
                        "gpu": "NVIDIA GeForce GTX 1660 SUPER",
                        "model_file": "Qwen4-35B-A3B-UD-IQ4_XS.gguf",
                        "config": {"ncmoe": 40, "ctx": 4096},
                        "metrics": {"prefill_tok_s": 50.0, "decode_tok_s": 22.0, "peak_vram_mib": 3200.0},
                    }
                ),
                encoding="utf-8",
            )
            new_json.write_text(
                json.dumps(
                    {
                        "label": "rtx3060-128k",
                        "engine": "ik_llama.cpp",
                        "gpu": "NVIDIA GeForce RTX 3060",
                        "model_file": "Qwen4-35B-A3B-UD-IQ4_XS.gguf",
                        "config": {
                            "ncmoe": 40,
                            "ctx": 131072,
                            "moe_cache_mib": 6016,
                            "moe_cache_cpu_share": "0.75",
                            "kv_profile": "q8_0 + ictk q8_0",
                            "pcie_gen": 4,
                        },
                        "metrics": {"prefill_tok_s": 120.0, "decode_tok_s": 44.0, "peak_vram_mib": 10200.0},
                    }
                ),
                encoding="utf-8",
            )
            runs = compare_runs.load_runs([old_json, new_json])
            self.assertEqual(len(runs), 2)
            self.assertEqual(compare_runs.fmt_cache_kv(runs[0]["config"]), "-")
            self.assertIn("LRU 6016M", compare_runs.fmt_cache_kv(runs[1]["config"]))

    def test_mainline_engine_selection_and_ampere_budget(self) -> None:
        gpu_ampere = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=11.2, compute_cap="8.6", pcie_gen=4)
        gpu_ada = _make_gpu(name="NVIDIA GeForce RTX 4090", vram_gb=24.0, vram_free_gb=23.0, compute_cap="8.9", pcie_gen=4)
        gpu_turing = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            est_bandwidth_gbs=336.0,
            pcie_gen=3,
        )
        gpu_metal = _make_gpu(name="Apple M3 Max", vram_gb=21.4, vram_free_gb=21.4, compute_cap="metal", backend="metal", unified_memory=True, pcie_gen=0)

        self.assertEqual(run_safe.preferred_engine_for_gpu(gpu_ampere), "llama.cpp")
        self.assertEqual(run_safe.preferred_engine_for_gpu(gpu_ada), "llama.cpp")
        self.assertEqual(run_safe.preferred_engine_for_gpu(gpu_turing), "ik_llama.cpp")
        self.assertEqual(run_safe.preferred_engine_for_gpu(gpu_metal), "llama.cpp")

        self.assertEqual(setup_wizard.engine_name("86"), "llama.cpp")
        self.assertEqual(setup_wizard.engine_name("89"), "llama.cpp")
        self.assertEqual(setup_wizard.engine_name("75"), "ik_llama.cpp")
        self.assertEqual(setup_wizard.engine_name("cpu"), "ik_llama.cpp")

        # -ub 2048 only on mainline CUDA Qwen4 with >8.5 GB total & >=8 GB free
        self.assertEqual(run_safe.resolve_ubatch_size(gpu_ampere, "llama.cpp", qwen4=True), 2048)
        self.assertEqual(run_safe.resolve_ubatch_size(gpu_ampere, "llama.cpp", qwen4=False), 0)
        self.assertEqual(run_safe.resolve_ubatch_size(gpu_ampere, "ik_llama.cpp", qwen4=True), 0)
        self.assertEqual(run_safe.resolve_ubatch_size(gpu_turing, "llama.cpp", qwen4=True), 0)
        gpu_busy = _make_gpu(vram_gb=12.0, vram_free_gb=5.5, compute_cap="8.6", pcie_gen=4)
        self.assertEqual(run_safe.resolve_ubatch_size(gpu_busy, "llama.cpp", qwen4=True), 0)

        # Mainline 128K & 256K Q8_0 ClassLRU budgets account for F16 indexer + -ub 2048 compute buffer
        self.assertEqual(run_safe.estimate_kv_cache_gb(131072, 12.0, kv_profile="auto", has_ictk=False), 1.78)
        self.assertEqual(run_safe.estimate_kv_cache_gb(262144, 12.0, kv_profile="auto", has_ictk=False), 3.50)
        lru_128 = run_safe.compute_auto_moe_cache_mib(
            gpu_ampere, 131072, 40, False, kv_profile="auto", engine_kind="llama.cpp", ubatch_size=2048
        )
        lru_256 = run_safe.compute_auto_moe_cache_mib(
            gpu_ampere, 262144, 40, False, kv_profile="auto", engine_kind="llama.cpp", ubatch_size=2048
        )
        self.assertEqual(lru_128, 5120)
        self.assertEqual(lru_256, 3328)

        # Mainline command emits lazy mmap + -ub 2048 + ClassLRU + --lora-init-without-apply (never ik_llama-only flags)
        model = Path("models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        lora = Path("models/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf")
        cmd, _ = run_safe.build_command(
            binary_display="third_party/llama.cpp/build/bin/llama-server",
            supported_flags=set(),
            engine_kind="llama.cpp",
            model_path=model,
            mode="server",
            host="127.0.0.1",
            port=19240,
            gpu=gpu_ampere,
            cpu=_make_cpu(),
            ngl=99,
            n_cpu_moe=40,
            ctx_size=262144,
            threads=6,
            moe_cache_mib=lru_256,
            kv_profile="auto",
            extra_args=[],
            qwen4=True,
            cyber_mode="standby",
            cyber_lora_path=lora,
            moe_cache_cpu_share="auto",
            ubatch_size=2048,
        )
        for req in ("--load-mode", "mmap", "--lazy-mode", "on", "-ub", "2048", "-b", "--moe-cache-mib", "--moe-cache-cpu-share", "--lora-scaled", f"{lora}:0.0"):
            self.assertIn(req, cmd)
        for forbidden in ("-dple", "-dexp", "-ictk", "--moe-cache-policy"):
            self.assertNotIn(forbidden, cmd)

    def test_bench_baseline_parses_both_engines(self) -> None:
        ik_err = (
            "llama_perf_context_print: prompt eval time = 1234.50 ms / 180 tokens ( 6.86 ms per token, 145.81 tokens per second)\n"
            "llama_perf_context_print:        eval time = 9000.00 ms / 512 runs   (17.58 ms per token,  56.89 tokens per second)\n"
        )
        self.assertEqual(bench_baseline.parse_timings(ik_err), (145.81, 56.89, 180, 512))

        ml_out = "Some generated answer...\n[ Prompt: 422.3 t/s | Generation: 58.7 t/s ]\n"
        self.assertEqual(bench_baseline.parse_timings("", ml_out), (422.3, 58.7, None, None))

    def test_vision_mmproj_auto_gpu_vs_cpu_and_generic_isolation(self) -> None:
        gpu_12gb = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=11.4, compute_cap="8.6", pcie_gen=4)
        gpu_6gb = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            est_bandwidth_gbs=336.0,
            pcie_gen=3,
        )
        gpu_busy = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=6.8, compute_cap="8.6", pcie_gen=4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qwen_dir = root / "UD-IQ4_XS"
            qwen_dir.mkdir()
            qwen_model = qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            qwen_model.write_bytes(b"GGUF")
            mm_dir = root / "mmproj"
            mm_dir.mkdir()
            mm_file = mm_dir / "mmproj-BF16.gguf"
            mm_file.write_bytes(b"GGUF")
            gen_dir = root / "Qwen3.5-9B-GGUF"
            gen_dir.mkdir()
            gen_model = gen_dir / "Qwen3.5-9B-Q4_K_M.gguf"
            gen_model.write_bytes(b"GGUF")

            # Qwen4 auto-detects shared models/mmproj/mmproj-BF16.gguf; generic GGUF does NOT
            self.assertEqual(run_safe.find_mmproj_path(qwen_model, qwen4=True, default_dir=mm_dir), mm_file)
            self.assertIsNone(run_safe.find_mmproj_path(gen_model, qwen4=False, default_dir=mm_dir))

            # 12 GB with headroom -> auto chooses GPU offload (deducts 1.20 GiB)
            p1, off1, vram1, mode1 = run_safe.resolve_vision_config(
                gpu_12gb, 262144, "auto", 40, 21.5, "llama.cpp", 2048, mm_file, vision_mode="auto", qwen4=True
            )
            self.assertEqual((p1, off1, vram1, mode1), (mm_file, True, run_safe.MMPROJ_VRAM_GB, "gpu"))
            lru_with_gpu_mmproj = run_safe.compute_auto_moe_cache_mib(
                gpu_12gb, 262144, 40, False, kv_profile="auto", engine_kind="llama.cpp", ubatch_size=2048, extra_core_gb=vram1
            )
            lru_without = run_safe.compute_auto_moe_cache_mib(
                gpu_12gb, 262144, 40, False, kv_profile="auto", engine_kind="llama.cpp", ubatch_size=2048, extra_core_gb=0.0
            )
            self.assertLess(lru_with_gpu_mmproj, lru_without)
            self.assertGreater(lru_with_gpu_mmproj, 2000)

            # 6 GB Turing -> auto chooses CPU (--no-mmproj-offload, 0 VRAM cost)
            p2, off2, vram2, mode2 = run_safe.resolve_vision_config(
                gpu_6gb, 131072, "auto", 40, 21.5, "ik_llama.cpp", 0, mm_file, vision_mode="auto", qwen4=True
            )
            self.assertEqual((p2, off2, vram2, mode2), (mm_file, False, 0.0, "cpu"))

            # 12 GB with another app using VRAM -> auto falls back cleanly to CPU (0 VRAM cost)
            p3, off3, vram3, mode3 = run_safe.resolve_vision_config(
                gpu_busy, 262144, "auto", 40, 21.5, "llama.cpp", 0, mm_file, vision_mode="auto", qwen4=True
            )
            self.assertEqual((p3, off3, vram3, mode3), (mm_file, False, 0.0, "cpu"))

            # Explicit off disables mmproj even when file exists
            p4, off4, vram4, mode4 = run_safe.resolve_vision_config(
                gpu_12gb, 262144, "auto", 40, 21.5, "llama.cpp", 2048, mm_file, vision_mode="off", qwen4=True
            )
            self.assertEqual((p4, off4, vram4, mode4), (None, False, 0.0, "off"))

            # build_command emits --mmproj (GPU) vs --mmproj + --no-mmproj-offload (CPU)
            cmd_gpu, _ = run_safe.build_command(
                binary_display="third_party/llama.cpp/build/bin/llama-server",
                supported_flags=set(),
                engine_kind="llama.cpp",
                model_path=qwen_model,
                mode="server",
                host="127.0.0.1",
                port=19240,
                gpu=gpu_12gb,
                cpu=_make_cpu(),
                ngl=99,
                n_cpu_moe=40,
                ctx_size=262144,
                threads=6,
                moe_cache_mib=lru_with_gpu_mmproj,
                kv_profile="auto",
                extra_args=[],
                qwen4=True,
                ubatch_size=2048,
                mmproj_path=mm_file,
                mmproj_offload=True,
            )
            self.assertIn("--mmproj", cmd_gpu)
            self.assertIn(str(mm_file), cmd_gpu)
            self.assertNotIn("--no-mmproj-offload", cmd_gpu)

            cmd_cpu, _ = run_safe.build_command(
                binary_display="third_party/llama.cpp/build/bin/llama-server",
                supported_flags=set(),
                engine_kind="llama.cpp",
                model_path=qwen_model,
                mode="server",
                host="127.0.0.1",
                port=19240,
                gpu=gpu_6gb,
                cpu=_make_cpu(),
                ngl=99,
                n_cpu_moe=40,
                ctx_size=131072,
                threads=6,
                moe_cache_mib=640,
                kv_profile="auto",
                extra_args=[],
                qwen4=True,
                mmproj_path=mm_file,
                mmproj_offload=False,
            )
            self.assertIn("--mmproj", cmd_cpu)
            self.assertIn("--no-mmproj-offload", cmd_cpu)

    def test_sync_opencode_context_v2_and_v1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # OpenCode v2 schema ("providers" + "settings")
            cfg_v2 = Path(tmp) / "opencode_v2.json"
            cfg_v2.write_text(
                json.dumps(
                    {
                        "providers": {
                            "qwen4-local": {
                                "settings": {"baseURL": "http://127.0.0.1:1708/v1"},
                                "models": {"qwen4-35b-a3b": {"limit": {"context": 131072, "output": 32768}}},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            tray_app.sync_opencode_context(262144, 1708, config_path=cfg_v2)
            out_v2 = json.loads(cfg_v2.read_text(encoding="utf-8"))
            self.assertEqual(out_v2["providers"]["qwen4-local"]["models"]["qwen4-35b-a3b"]["limit"]["context"], 262144)
            self.assertEqual(out_v2["providers"]["qwen4-local"]["models"]["qwen4-35b-a3b"]["limit"]["output"], 32768)

            # OpenCode v1 legacy schema ("provider" + "options")
            cfg_v1 = Path(tmp) / "opencode_v1.json"
            cfg_v1.write_text(
                json.dumps(
                    {
                        "provider": {
                            "qwen4-local": {
                                "options": {"baseURL": "http://127.0.0.1:19240/v1"},
                                "models": {"qwen4-35b-a3b": {"limit": {"context": 65536, "output": 8192}}},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            tray_app.sync_opencode_context(131072, 19240, config_path=cfg_v1)
            out_v1 = json.loads(cfg_v1.read_text(encoding="utf-8"))
            self.assertEqual(out_v1["provider"]["qwen4-local"]["models"]["qwen4-35b-a3b"]["limit"]["context"], 131072)

    def test_adaptive_mtp_auto_detection_and_vram_budget(self) -> None:
        gpu_12gb = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=11.4, compute_cap="8.6", pcie_gen=4)
        gpu_6gb = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            est_bandwidth_gbs=336.0,
            pcie_gen=3,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock = root / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            stock.write_bytes(b"GGUF\x00\x00blk.40.nextn.eh_proj.weight\x00")
            cyber = root / "Qwen4-35B-A3B-Cyber-IQ4_XS.gguf"
            cyber.write_bytes(b"GGUF\x00\x00blk.39.ffn_down_exps.weight\x00")
            missing = root / "missing.gguf"

            self.assertTrue(run_safe.detect_gguf_mtp_head(stock))
            self.assertFalse(run_safe.detect_gguf_mtp_head(cyber))
            self.assertFalse(run_safe.detect_gguf_mtp_head(missing))

            # 12 GB Ampere mainline @ 128K (with Vision GPU 1.20 GiB + draft_ubatch=32) -> MTP auto-ON!
            en1, vram1, mode1, err1 = run_safe.resolve_mtp_config(
                gpu_12gb, 131072, "auto", 40, 21.5, "llama.cpp", 2048,
                has_mtp_head=True, mtp_mode="auto", qwen4=True, base_extra_core_gb=run_safe.MMPROJ_VRAM_GB,
            )
            self.assertTrue(en1)
            self.assertEqual(vram1, 1.00)
            self.assertEqual(mode1, "auto-on")
            self.assertIsNone(err1)

            # 12 GB Ampere mainline @ 256K WITHOUT Vision (VRAM KV, draft_ubatch=32) -> MTP auto-ON!
            en2, vram2, mode2, _ = run_safe.resolve_mtp_config(
                gpu_12gb, 262144, "auto", 40, 21.5, "llama.cpp", 2048,
                has_mtp_head=True, mtp_mode="auto", qwen4=True, base_extra_core_gb=0.0,
            )
            self.assertTrue(en2)
            self.assertEqual(vram2, 1.30)
            self.assertEqual(mode2, "auto-on")

            # 12 GB Ampere mainline @ 256K WITH Vision GPU & NO kv_offload -> auto-OFF cleanly
            en3, vram3, mode3, _ = run_safe.resolve_mtp_config(
                gpu_12gb, 262144, "auto", 40, 21.5, "llama.cpp", 2048,
                has_mtp_head=True, mtp_mode="auto", qwen4=True, base_extra_core_gb=run_safe.MMPROJ_VRAM_GB,
                kv_offload=False,
            )
            self.assertFalse(en3)
            self.assertEqual(vram3, 0.0)
            self.assertEqual(mode3, "off")

            # 12 GB Ampere mainline @ 256K WITH Vision GPU & kv_offload=True -> BOTH Vision GPU + MTP stay auto-ON!
            en3_off, vram3_off, mode3_off, _ = run_safe.resolve_mtp_config(
                gpu_12gb, 262144, "auto", 40, 21.5, "llama.cpp", 2048,
                has_mtp_head=True, mtp_mode="auto", qwen4=True, base_extra_core_gb=run_safe.MMPROJ_VRAM_GB,
                kv_offload=True,
            )
            self.assertTrue(en3_off)
            self.assertEqual(vram3_off, 0.96)
            self.assertEqual(mode3_off, "auto-on")

            # Legacy binary without --spec-draft-n-ubatch (draft_ubatch=0) preserves conservative 1.40 / 1.95 GiB estimates
            self.assertEqual(run_safe.estimate_mtp_vram_gb(131072, draft_ubatch=0), 1.40)
            self.assertEqual(run_safe.estimate_mtp_vram_gb(262144, draft_ubatch=0), 1.95)

            # Cyber merged (no nextn head) -> auto-OFF cleanly; explicit --mtp on returns clear error
            en4, _, _, err4 = run_safe.resolve_mtp_config(
                gpu_12gb, 131072, "auto", 40, 21.5, "llama.cpp", 2048,
                has_mtp_head=False, mtp_mode="auto", qwen4=True,
            )
            self.assertFalse(en4)
            self.assertIsNone(err4)
            en5, _, _, err5 = run_safe.resolve_mtp_config(
                gpu_12gb, 131072, "auto", 40, 21.5, "llama.cpp", 2048,
                has_mtp_head=False, mtp_mode="on", qwen4=True,
            )
            self.assertFalse(en5)
            self.assertIsNotNone(err5)

            # 6 GB Turing & ik_llama.cpp & generic GGUF -> auto-OFF
            en6, _, _, _ = run_safe.resolve_mtp_config(
                gpu_6gb, 131072, "auto", 40, 21.5, "ik_llama.cpp", 0,
                has_mtp_head=True, mtp_mode="auto", qwen4=True,
            )
            self.assertFalse(en6)
            en7, _, _, _ = run_safe.resolve_mtp_config(
                gpu_12gb, 16384, "auto", 0, 5.5, "llama.cpp", 0,
                has_mtp_head=True, mtp_mode="auto", qwen4=False,
            )
            self.assertFalse(en7)

            # build_command emits exact validated Adaptive MTP flags only when enabled on mainline Qwen4
            cmd_mtp, _ = run_safe.build_command(
                binary_display="third_party/llama.cpp/build/bin/llama-server",
                supported_flags=set(),
                engine_kind="llama.cpp",
                model_path=stock,
                mode="server",
                host="127.0.0.1",
                port=19240,
                gpu=gpu_12gb,
                cpu=_make_cpu(),
                ngl=99,
                n_cpu_moe=40,
                ctx_size=131072,
                threads=6,
                moe_cache_mib=3968,
                kv_profile="auto",
                extra_args=[],
                qwen4=True,
                ubatch_size=2048,
                mtp_enabled=True,
            )
            for req in (
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-p-min",
                "0.00",
                "--spec-draft-sampling",
                "probabilistic",
                "--spec-draft-n-ubatch",
                "32",
                "--spec-draft-type-k",
                "q8_0",
                "--spec-draft-type-v",
            ):
                self.assertIn(req, cmd_mtp)

            cmd_off, _ = run_safe.build_command(
                binary_display="third_party/llama.cpp/build/bin/llama-server",
                supported_flags=set(),
                engine_kind="llama.cpp",
                model_path=stock,
                mode="server",
                host="127.0.0.1",
                port=19240,
                gpu=gpu_12gb,
                cpu=_make_cpu(),
                ngl=99,
                n_cpu_moe=40,
                ctx_size=131072,
                threads=6,
                moe_cache_mib=5120,
                kv_profile="auto",
                extra_args=[],
                qwen4=True,
                ubatch_size=2048,
                mtp_enabled=False,
            )
            self.assertNotIn("--spec-type", cmd_off)

    def test_tray_vision_toggle_strings_and_opencode_sync(self) -> None:
        gpu_12gb = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=11.4, compute_cap="8.6", pcie_gen=4)
        gpu_6gb = _make_gpu(
            name="NVIDIA GeForce GTX 1660 SUPER",
            vram_gb=6.0,
            vram_free_gb=5.4,
            compute_cap="7.5",
            has_tensor_cores=False,
            est_bandwidth_gbs=336.0,
            pcie_gen=3,
        )

        # 12 GB @ 128K & 256K (32 GB RAM -> kv-offload-dir active) -> cyan ~1.2 GB pill (MTP stays ON!)
        v128 = tray_app.build_tray_vision_strings(gpu_12gb, ctx_size=131072, lang="pt", available=True, ram_total_gb=32.0)
        self.assertFalse(v128["pill_warn"])
        self.assertIn("1.2 GB", v128["pill"])

        v256_32g = tray_app.build_tray_vision_strings(gpu_12gb, ctx_size=262144, lang="en", available=True, ram_total_gb=32.0)
        self.assertFalse(v256_32g["pill_warn"])
        self.assertIn("1.2 GB", v256_32g["pill"])

        # 12 GB @ 500K (or @ 256K on <24 GB RAM without kv-offload) -> amber warning pill
        v500_pt = tray_app.build_tray_vision_strings(gpu_12gb, ctx_size=512000, lang="pt", available=True, ram_total_gb=32.0)
        self.assertTrue(v500_pt["pill_warn"])
        self.assertIn("500K", v500_pt["pill"])

        v256_16g_en = tray_app.build_tray_vision_strings(gpu_12gb, ctx_size=262144, lang="en", available=True, ram_total_gb=16.0)
        self.assertTrue(v256_16g_en["pill_warn"])
        self.assertIn("256K", v256_16g_en["pill"])

        # 6 GB Turing -> CPU 0 GB pill (no amber warning)
        v6 = tray_app.build_tray_vision_strings(gpu_6gb, ctx_size=131072, lang="en", available=True)
        self.assertFalse(v6["pill_warn"])
        self.assertIn("CPU 0 GB", v6["pill"])

        # Missing mmproj -> download hint
        v_miss = tray_app.build_tray_vision_strings(gpu_12gb, ctx_size=131072, lang="en", available=False)
        self.assertIn("download-mmproj", v_miss["sub_off"])

        with tempfile.TemporaryDirectory() as tmp:
            mm_dir = Path(tmp) / "mmproj"
            self.assertFalse(tray_app.has_vision_mmproj(mm_dir))
            mm_dir.mkdir()
            (mm_dir / "mmproj-BF16.gguf").write_bytes(b"GGUF")
            self.assertTrue(tray_app.has_vision_mmproj(mm_dir))

            # OpenCode v2 sync toggles capabilities.input cleanly between ["text"] and ["text", "image"]
            cfg_v2 = Path(tmp) / "opencode_v2.json"
            cfg_v2.write_text(
                json.dumps(
                    {
                        "providers": {
                            "qwen4-local": {
                                "settings": {"baseURL": "http://127.0.0.1:1708/v1"},
                                "models": {
                                    "qwen4-35b-a3b": {
                                        "limit": {"context": 131072, "output": 32768},
                                        "capabilities": {"tools": True, "input": ["text", "image"]},
                                    }
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            tray_app.sync_opencode_context(262144, 1708, config_path=cfg_v2, vision_enabled=False)
            d1 = json.loads(cfg_v2.read_text(encoding="utf-8"))
            self.assertEqual(d1["providers"]["qwen4-local"]["models"]["qwen4-35b-a3b"]["limit"]["context"], 262144)
            self.assertEqual(d1["providers"]["qwen4-local"]["models"]["qwen4-35b-a3b"]["capabilities"]["input"], ["text"])

            tray_app.sync_opencode_context(131072, 1708, config_path=cfg_v2, vision_enabled=True)
            d2 = json.loads(cfg_v2.read_text(encoding="utf-8"))
            self.assertEqual(d2["providers"]["qwen4-local"]["models"]["qwen4-35b-a3b"]["capabilities"]["input"], ["text", "image"])

            # vision_enabled=None preserves existing capabilities.input untouched
            tray_app.sync_opencode_context(65536, 1708, config_path=cfg_v2, vision_enabled=None)
            d3 = json.loads(cfg_v2.read_text(encoding="utf-8"))
            self.assertEqual(d3["providers"]["qwen4-local"]["models"]["qwen4-35b-a3b"]["capabilities"]["input"], ["text", "image"])

    def test_kv_offload_dir_policy_budget_and_flags(self) -> None:
        gpu_12gb = _make_gpu(name="NVIDIA GeForce RTX 3060", vram_gb=12.0, vram_free_gb=11.4, compute_cap="8.6", pcie_gen=4)
        gpu_metal = _make_gpu(name="Apple M3 Max", vram_gb=21.4, vram_free_gb=21.4, compute_cap="metal", backend="metal", unified_memory=True, pcie_gen=0)
        mem_32 = _make_mem(total=31.2, avail=26.0)
        mem_16 = _make_mem(total=15.6, avail=12.0)

        # Auto OFF at 128K (pure VRAM KV gives fastest prefill + 4.4G ClassLRU)
        en128, dir128, m128, w128, e128 = run_safe.resolve_kv_offload_config(
            gpu_12gb, mem_32, 131072, "llama.cpp", {"--kv-offload-dir"}, "auto", qwen4=True
        )
        self.assertFalse(en128)
        self.assertIsNone(dir128)
        self.assertEqual((m128, w128, e128), ("off", None, None))

        # Auto ON at 256K & 500K on mainline CUDA + >=24 GB RAM
        for ctx in (262144, 393216, 512000):
            en, d, m, w, e = run_safe.resolve_kv_offload_config(
                gpu_12gb, mem_32, ctx, "llama.cpp", {"--kv-offload-dir"}, "auto", qwen4=True
            )
            self.assertTrue(en)
            self.assertEqual(d, run_safe.KV_OFFLOAD_DEFAULT_DIR)
            self.assertEqual((m, w, e), ("auto-on", None, None))

        # Auto OFF on <24 GB RAM, Metal, ik_llama.cpp, or generic GGUF
        for args in [
            (gpu_12gb, mem_16, 262144, "llama.cpp", {"--kv-offload-dir"}, "auto", True),
            (gpu_metal, mem_32, 262144, "llama.cpp", {"--kv-offload-dir"}, "auto", True),
            (gpu_12gb, mem_32, 262144, "ik_llama.cpp", set(), "auto", True),
            (gpu_12gb, mem_32, 262144, "llama.cpp", {"--kv-offload-dir"}, "auto", False),
        ]:
            en, _d, _m, _w, err = run_safe.resolve_kv_offload_config(*args[:6], qwen4=args[6])
            self.assertFalse(en)
            self.assertIsNone(err)

        # Older llama.cpp binary without --kv-offload-dir falls back gracefully with rebuild tip
        en_old, _d_old, _m_old, w_old, e_old = run_safe.resolve_kv_offload_config(
            gpu_12gb, mem_32, 262144, "llama.cpp", {"-c", "-fa"}, "auto", qwen4=True
        )
        self.assertFalse(en_old)
        self.assertIsNotNone(w_old)
        self.assertIn("make rebuild", w_old or "")
        self.assertIsNone(e_old)

        # Explicit --kv-offload on on ik_llama.cpp returns blocking error
        en_bad, _, _, _, e_bad = run_safe.resolve_kv_offload_config(
            gpu_12gb, mem_32, 262144, "ik_llama.cpp", set(), "on", qwen4=True
        )
        self.assertFalse(en_bad)
        self.assertIsNotNone(e_bad)

        # Calibrated VRAM estimates for kv_offload=True match empirical RTX 3060 measurements
        self.assertEqual(run_safe.estimate_kv_cache_gb(262144, 12.0, has_ictk=False, kv_offload=True), 1.28)
        self.assertEqual(run_safe.estimate_kv_cache_gb(393216, 12.0, has_ictk=False, kv_offload=True), 2.16)
        self.assertEqual(run_safe.estimate_kv_cache_gb(512000, 12.0, has_ictk=False, kv_offload=True), 2.96)

        # 500K + kv_offload + MTP fits cleanly with ~2.9 GiB ClassLRU on RTX 3060 12 GB!
        lru_500 = run_safe.compute_auto_moe_cache_mib(
            gpu_12gb, 512000, 40, False, kv_profile="auto", engine_kind="llama.cpp",
            ubatch_size=2048, extra_core_gb=1.21, kv_offload=True,
        )
        self.assertGreaterEqual(lru_500, 2816)

        # build_command emits --kv-offload-dir + --spec-draft-n-ubatch 32 on mainline Qwen4, never on generic GGUF
        qwen = Path("models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        cmd_500, _ = run_safe.build_command(
            binary_display="third_party/llama.cpp/build/bin/llama-server",
            supported_flags=set(),
            engine_kind="llama.cpp",
            model_path=qwen,
            mode="server",
            host="127.0.0.1",
            port=19240,
            gpu=gpu_12gb,
            cpu=_make_cpu(),
            ngl=99,
            n_cpu_moe=40,
            ctx_size=512000,
            threads=6,
            moe_cache_mib=lru_500,
            kv_profile="auto",
            extra_args=[],
            qwen4=True,
            ubatch_size=2048,
            mtp_enabled=True,
            kv_offload_dir=run_safe.KV_OFFLOAD_DEFAULT_DIR,
        )
        self.assertIn("--kv-offload-dir", cmd_500)
        self.assertIn(str(run_safe.KV_OFFLOAD_DEFAULT_DIR), cmd_500)
        self.assertIn("--spec-draft-n-ubatch", cmd_500)
        self.assertIn("32", cmd_500)

        # setup_wizard includes 384k & 500k on 12 GB + 32 GB RAM, but NOT on 6 GB
        opts_12, _ = setup_wizard.build_ctx_options(11.2, True, backend="cuda", ram_total_gb=31.2, vram_total_gb=12.0)
        keys_12 = [k for k, _ in opts_12]
        self.assertIn("393216", keys_12)
        self.assertIn("512000", keys_12)
        opts_6, _ = setup_wizard.build_ctx_options(5.4, True, backend="cuda", ram_total_gb=31.2, vram_total_gb=6.0)
        keys_6 = [k for k, _ in opts_6]
        self.assertNotIn("512000", keys_6)


if __name__ == "__main__":
    unittest.main()
