"""
PixelForge Phase 5B.1: Controlled Buffer Reuse Benchmark Runner
Executes controlled performance measurements comparing 'conventional' vs 'persistent'
buffer modes across Synthetic (256x256), Kodak (768x512), and DIV2K (2040x1356).
Generates docs/phase_5b_1_results.json without touching pixelforge.db.
"""

import json
import time
from pathlib import Path
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.services.opencl_engine import get_opencl_engine

WARMUPS = 5
REPETITIONS = 30


def run_benchmark_series(engine, kernel_name, func, args, kwargs):
    """Run warmups + 30 repetitions for conventional and persistent modes."""
    # Warmup conventional
    for _ in range(WARMUPS):
        func(*args, buffer_strategy="conventional", **kwargs)

    conv_e2e, conv_alloc, conv_h2d, conv_k, conv_d2h = [], [], [], [], []
    for _ in range(REPETITIONS):
        res = func(*args, buffer_strategy="conventional", **kwargs)
        prof = res[1] if isinstance(res, tuple) and len(res) == 2 else res[2]
        conv_e2e.append(prof.end_to_end_ms)
        conv_alloc.append(prof.buf_alloc_time_ms)
        conv_h2d.append(prof.h2d_time_ms)
        conv_k.append(prof.kernel_time_ms)
        conv_d2h.append(prof.d2h_time_ms)

    # Clear engine buffers before persistent test
    engine.cleanup_buffers()

    # Warmup persistent
    for _ in range(WARMUPS):
        func(*args, buffer_strategy="persistent", **kwargs)

    pers_e2e, pers_lookup, pers_h2d, pers_k, pers_d2h = [], [], [], [], []
    for _ in range(REPETITIONS):
        res = func(*args, buffer_strategy="persistent", **kwargs)
        prof = res[1] if isinstance(res, tuple) and len(res) == 2 else res[2]
        pers_e2e.append(prof.end_to_end_ms)
        pers_lookup.append(prof.reuse_lookup_time_ms)
        pers_h2d.append(prof.h2d_time_ms)
        pers_k.append(prof.kernel_time_ms)
        pers_d2h.append(prof.d2h_time_ms)

    # Compute statistics
    def stats(arr):
        return {
            "median_ms": round(float(np.median(arr)), 4),
            "mean_ms": round(float(np.mean(arr)), 4),
            "stddev_ms": round(float(np.std(arr)), 4),
            "min_ms": round(float(np.min(arr)), 4),
            "max_ms": round(float(np.max(arr)), 4),
        }

    conv_e2e_stat = stats(conv_e2e)
    pers_e2e_stat = stats(pers_e2e)
    speedup = round(conv_e2e_stat["median_ms"] / pers_e2e_stat["median_ms"], 3) if pers_e2e_stat["median_ms"] > 0 else 1.0

    conv_res = [e - (h + k + d) for e, h, k, d in zip(conv_e2e, conv_h2d, conv_k, conv_d2h)]
    pers_res = [e - (h + k + d) for e, h, k, d in zip(pers_e2e, pers_h2d, pers_k, pers_d2h)]

    return {
        "kernel": kernel_name,
        "repetitions": REPETITIONS,
        "warmups": WARMUPS,
        "speedup_e2e_median": speedup,
        "conventional": {
            "end_to_end": conv_e2e_stat,
            "buffer_alloc_time": stats(conv_alloc),
            "residual_time": stats(conv_res),
            "h2d_time": stats(conv_h2d),
            "kernel_time": stats(conv_k),
            "d2h_time": stats(conv_d2h),
        },
        "persistent": {
            "end_to_end": pers_e2e_stat,
            "reuse_lookup_time": stats(pers_lookup),
            "residual_time": stats(pers_res),
            "h2d_time": stats(pers_h2d),
            "kernel_time": stats(pers_k),
            "d2h_time": stats(pers_d2h),
        },
        "residual_reduction_ms": round(stats(conv_res)["median_ms"] - stats(pers_res)["median_ms"], 4),
        "allocation_overhead_saved_ms": stats(conv_alloc)["median_ms"],
    }


def main():
    print("=== Starting Phase 5B.1 Controlled Measurements ===", flush=True)
    engine = get_opencl_engine()
    engine.ensure_available()

    # Create test images across resolutions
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

    results = []
    for kernel, target_label, func, args, kwargs in workloads:
        print(f"Benchmarking {kernel} on {target_label}...", flush=True)
        t_start = time.time()
        res = run_benchmark_series(engine, f"{kernel} ({target_label})", func, args, kwargs)
        res["target"] = target_label
        res["kernel_name"] = kernel
        results.append(res)
        print(f"  -> Speedup: {res['speedup_e2e_median']}x (Conv E2E: {res['conventional']['end_to_end']['median_ms']} ms vs Pers E2E: {res['persistent']['end_to_end']['median_ms']} ms, Saved Alloc: {res['allocation_overhead_saved_ms']} ms) in {round(time.time() - t_start, 2)}s", flush=True)

    output = {
        "phase": "Phase 5B.1",
        "description": "Persistent Buffer Reuse Performance Evaluation",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "device": engine.device_info.device_name,
            "platform": engine.device_info.platform_name,
            "driver_version": engine.device_info.driver_version,
            "is_integrated": engine.device_info.is_integrated,
        },
        "benchmark_parameters": {
            "warmup_iterations": WARMUPS,
            "measured_repetitions": REPETITIONS,
            "timing_components_isolated": [
                "end_to_end_ms",
                "buf_alloc_time_ms",
                "reuse_lookup_time_ms",
                "residual_ms",
                "h2d_ms",
                "kernel_ms",
                "d2h_ms"
            ]
        },
        "results": results,
    }

    out_path = Path(__file__).resolve().parent.parent / "docs" / "phase_5b_1_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Successfully generated: {out_path}", flush=True)


if __name__ == "__main__":
    main()
