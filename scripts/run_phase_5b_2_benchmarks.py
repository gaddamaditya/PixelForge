"""
PixelForge Phase 5B.2: Three-Way Heterogeneous Memory Benchmark Runner
Executes controlled performance measurements comparing:
  1. 'conventional': Ephemeral OpenCL buffer allocations.
  2. 'persistent': Phase 5B.1 capacity-based pooled OpenCL buffers.
  3. 'host_backed': Phase 5B.2 CL_MEM_USE_HOST_PTR aligned host memory.
Across Synthetic (256x256), Kodak (768x512), and DIV2K (2040x1356).
Generates docs/phase_5b_2_results.json with full raw per-repetition timings.
Preserves pixelforge.db strictly untouched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

try:
    import pyopencl as cl
except ImportError:
    cl = None

from app.services.opencl_engine import get_opencl_engine

WARMUPS = 5
REPETITIONS = 30


def compute_statistics(arr: List[float]) -> Dict[str, float]:
    """Compute comprehensive statistical metrics including MAD."""
    a = np.array(arr, dtype=np.float64)
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    return {
        "median_ms": round(med, 4),
        "mean_ms": round(float(np.mean(a)), 4),
        "stddev_ms": round(float(np.std(a)), 4),
        "min_ms": round(float(np.min(a)), 4),
        "max_ms": round(float(np.max(a)), 4),
        "mad_ms": round(mad, 4),
    }


def benchmark_strategy(
    engine: Any,
    strategy: str,
    func: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute warmups and measured repetitions for a single memory strategy."""
    # Reset pool before starting test series for clean state
    engine.cleanup_buffers()

    # 1. Warmup iterations
    for _ in range(WARMUPS):
        func(*args, buffer_strategy=strategy, **kwargs)

    raw_e2e: List[float] = []
    raw_h2d: List[float] = []
    raw_kernel: List[float] = []
    raw_d2h: List[float] = []
    raw_buf_alloc: List[float] = []
    raw_reuse_lookup: List[float] = []
    raw_host_alloc: List[float] = []
    raw_map: List[float] = []
    raw_unmap: List[float] = []
    raw_sync: List[float] = []

    # 2. Measured repetitions
    for _ in range(REPETITIONS):
        res = func(*args, buffer_strategy=strategy, **kwargs)
        prof = res[1] if isinstance(res, tuple) and len(res) == 2 else res[2]

        raw_e2e.append(prof.end_to_end_ms)
        raw_h2d.append(prof.h2d_time_ms)
        raw_kernel.append(prof.kernel_time_ms)
        raw_d2h.append(prof.d2h_time_ms)
        raw_buf_alloc.append(prof.buf_alloc_time_ms)
        raw_reuse_lookup.append(prof.reuse_lookup_time_ms)
        raw_host_alloc.append(prof.host_alloc_time_ms)
        raw_map.append(prof.map_time_ms)
        raw_unmap.append(prof.unmap_time_ms)
        raw_sync.append(prof.sync_time_ms)

    # Calculate residual latency for every repetition
    raw_resid = [
        round(e - (h + k + d), 4)
        for e, h, k, d in zip(raw_e2e, raw_h2d, raw_kernel, raw_d2h)
    ]

    mem_usage = engine.get_buffer_memory_usage()

    return {
        "strategy": strategy,
        "repetitions": REPETITIONS,
        "warmups": WARMUPS,
        "end_to_end": compute_statistics(raw_e2e),
        "h2d_time": compute_statistics(raw_h2d),
        "kernel_time": compute_statistics(raw_kernel),
        "d2h_time": compute_statistics(raw_d2h),
        "residual_time": compute_statistics(raw_resid),
        "buf_alloc_time": compute_statistics(raw_buf_alloc),
        "reuse_lookup_time": compute_statistics(raw_reuse_lookup),
        "host_alloc_time": compute_statistics(raw_host_alloc),
        "map_time": compute_statistics(raw_map),
        "unmap_time": compute_statistics(raw_unmap),
        "sync_time": compute_statistics(raw_sync),
        "memory_usage": mem_usage,
        "raw_timings": {
            "end_to_end_ms": raw_e2e,
            "h2d_ms": raw_h2d,
            "kernel_ms": raw_kernel,
            "d2h_ms": raw_d2h,
            "residual_ms": raw_resid,
            "buf_alloc_ms": raw_buf_alloc,
            "reuse_lookup_ms": raw_reuse_lookup,
            "host_alloc_ms": raw_host_alloc,
            "map_ms": raw_map,
            "unmap_ms": raw_unmap,
        },
    }


def run_workload_three_way(
    engine: Any,
    workload_name: str,
    target_label: str,
    func: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute conventional, persistent, and host_backed across identical workload inputs."""
    print(f"\n--- Benchmarking {workload_name} on {target_label} ---", flush=True)

    # 1. Conventional (Control)
    print("  Evaluating conventional...", flush=True)
    res_conv = benchmark_strategy(engine, "conventional", func, args, kwargs)

    # 2. Persistent (Phase 5B.1 Buffer Reuse)
    print("  Evaluating persistent...", flush=True)
    res_pers = benchmark_strategy(engine, "persistent", func, args, kwargs)

    # 3. Host-Backed (Phase 5B.2 CL_MEM_USE_HOST_PTR)
    print("  Evaluating host_backed...", flush=True)
    res_host = benchmark_strategy(engine, "host_backed", func, args, kwargs)

    # Compute comparative speedups
    c_med = res_conv["end_to_end"]["median_ms"]
    p_med = res_pers["end_to_end"]["median_ms"]
    h_med = res_host["end_to_end"]["median_ms"]

    speedup_host_vs_conv = round(c_med / h_med, 3) if h_med > 0 else 1.0
    speedup_host_vs_pers = round(p_med / h_med, 3) if h_med > 0 else 1.0
    speedup_pers_vs_conv = round(c_med / p_med, 3) if p_med > 0 else 1.0

    print(f"  ==> Results: Conv: {c_med:.3f} ms | Pers: {p_med:.3f} ms | Host: {h_med:.3f} ms", flush=True)
    print(f"  ==> Speedups: Host vs Conv = {speedup_host_vs_conv}x | Host vs Pers = {speedup_host_vs_pers}x | Pers vs Conv = {speedup_pers_vs_conv}x", flush=True)

    return {
        "workload": f"{workload_name} ({target_label})",
        "kernel_name": workload_name,
        "target_resolution": target_label,
        "speedup_host_vs_conventional": speedup_host_vs_conv,
        "speedup_host_vs_persistent": speedup_host_vs_pers,
        "speedup_persistent_vs_conventional": speedup_pers_vs_conv,
        "conventional": res_conv,
        "persistent": res_pers,
        "host_backed": res_host,
    }


def main():
    print("=================================================================", flush=True)
    print("PixelForge Phase 5B.2: Three-Way Heterogeneous Memory Benchmark", flush=True)
    print("Comparing Conventional vs Persistent vs Host-Backed (CL_MEM_USE_HOST_PTR)", flush=True)
    print("=================================================================", flush=True)

    engine = get_opencl_engine()
    engine.ensure_available()

    dev = engine.context.devices[0]

    device_metadata = {
        "device_name": str(dev.name).strip(),
        "platform_name": str(dev.platform.name).strip(),
        "platform_vendor": str(dev.platform.vendor).strip(),
        "driver_version": str(dev.driver_version).strip(),
        "opencl_version": str(dev.version).strip(),
        "opencl_c_version": str(dev.opencl_c_version).strip(),
        "host_unified_memory": bool(getattr(dev, "host_unified_memory", 1)),
        "mem_base_addr_align_bits": int(dev.mem_base_addr_align),
        "mem_base_addr_align_bytes": int(dev.mem_base_addr_align // 8),
        "max_mem_alloc_size_mb": round(dev.max_mem_alloc_size / (1024 * 1024), 2),
        "global_mem_size_mb": round(dev.global_mem_size / (1024 * 1024), 2),
        "pyopencl_version": getattr(cl, "VERSION_TEXT", getattr(cl, "__version__", "unknown")),
    }

    print("\nTarget Device Metadata:")
    for k, v in device_metadata.items():
        print(f"  {k:30}: {v}")

    # Generate synthetic images for controlled benchmarking
    np.random.seed(1337)
    img_256 = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    img_kodak = np.random.randint(0, 256, (512, 768, 3), dtype=np.uint8)
    img_div2k = np.random.randint(0, 256, (1356, 2040, 3), dtype=np.uint8)

    workloads = [
        # Small: Synthetic 256x256
        ("color_conversion", "Synthetic 256x256", engine.rgb_to_gray, (img_256,), {}),
        ("gamma_correction", "Synthetic 256x256", engine.gamma_correction, (img_256,), {"gamma": 2.2}),
        ("gaussian_blur", "Synthetic 256x256", engine.gaussian_blur, (img_256,), {"kernel_size": 5, "sigma": 1.0}),
        ("bilateral_filter", "Synthetic 256x256", engine.bilateral_filter, (img_256,), {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}),

        # Medium: Kodak 768x512
        ("color_conversion", "Kodak 768x512", engine.rgb_to_gray, (img_kodak,), {}),
        ("gamma_correction", "Kodak 768x512", engine.gamma_correction, (img_kodak,), {"gamma": 2.2}),
        ("gaussian_blur", "Kodak 768x512", engine.gaussian_blur, (img_kodak,), {"kernel_size": 5, "sigma": 1.0}),
        ("bilateral_filter", "Kodak 768x512", engine.bilateral_filter, (img_kodak,), {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}),

        # Large: DIV2K 2040x1356
        ("color_conversion", "DIV2K 2040x1356", engine.rgb_to_gray, (img_div2k,), {}),
        ("gamma_correction", "DIV2K 2040x1356", engine.gamma_correction, (img_div2k,), {"gamma": 2.2}),
        ("gaussian_blur", "DIV2K 2040x1356", engine.gaussian_blur, (img_div2k,), {"kernel_size": 5, "sigma": 1.0}),
        ("bilateral_filter", "DIV2K 2040x1356", engine.bilateral_filter, (img_div2k,), {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}),
    ]

    all_results = []
    total_start = time.time()
    for w_name, target_lbl, fn, args, kwargs in workloads:
        res = run_workload_three_way(engine, w_name, target_lbl, fn, args, kwargs)
        all_results.append(res)

    total_duration = round(time.time() - total_start, 2)
    print(f"\nAll 12 workloads completed in {total_duration}s", flush=True)

    output = {
        "phase": "Phase 5B.2",
        "description": "Host-Backed OpenCL Memory (CL_MEM_USE_HOST_PTR) Three-Way Experimental Evaluation",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": device_metadata,
        "benchmark_configuration": {
            "warmup_iterations": WARMUPS,
            "measured_repetitions": REPETITIONS,
            "strategies_evaluated": ["conventional", "persistent", "host_backed"],
            "timing_metrics_isolated": [
                "end_to_end_ms",
                "h2d_time_ms",
                "kernel_time_ms",
                "d2h_time_ms",
                "residual_time_ms",
                "buf_alloc_time_ms",
                "reuse_lookup_time_ms",
                "host_alloc_time_ms",
                "map_time_ms",
                "unmap_time_ms",
                "sync_time_ms"
            ]
        },
        "results": all_results,
    }

    out_file = Path(__file__).resolve().parent.parent / "docs" / "phase_5b_2_results.json"
    out_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nPersisted Phase 5B.2 experimental results to: {out_file}", flush=True)


if __name__ == "__main__":
    main()
