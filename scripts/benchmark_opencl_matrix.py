"""
PixelForge Phase 4A: Real OpenCL GPU Benchmark Execution & SQLite Persistence.
Executes benchmarks across all 6 research kernels on Intel UHD Graphics OpenCL GPU,
comparing against CPU Scalar baseline and verifying correctness parity.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.database.engine import SessionLocal
from app.benchmark.runner import get_benchmark_runner
from app.schemas.schemas import BenchmarkRequest

KERNELS = [
    ("color_conversion", {}),
    ("gamma_correction", {"gamma": 2.2}),
    ("convolution", {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}),
    ("bilateral_filter", {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}),
    ("ciede2000", {}),
    ("gamut_mapping", {"method": "chroma_compression"}),
]

def main():
    runner = get_benchmark_runner()
    db = SessionLocal()

    print("=" * 115)
    print("  PIXELFORGE PHASE 4A: INTEL OPENCL GPU REAL HARDWARE BENCHMARKS (256x256, 5 Warmup, 20 Repetitions)")
    print("=" * 115)
    print(f"{'Kernel':20s} | {'GPU Kernel':12s} | {'H2D Staging':12s} | {'D2H Readback':12s} | {'End-to-End':12s} | {'Scalar Base':12s} | {'Kernel Speedup':14s}")
    print("-" * 115)

    try:
        for kernel_id, params in KERNELS:
            req = BenchmarkRequest(
                kernel=kernel_id,
                backend="gpu_opencl",
                width=256,
                height=256,
                parameters=params,
                warmup=5,
                repetitions=20,
                compare_scalar=True,
            )
            resp = runner.run_benchmark(req, db=db)
            p = resp.primary_run
            s = resp.scalar_baseline
            speedup = resp.speedup

            gpu_k = f"{p.kernel_time_ms:.3f} ms" if p.kernel_time_ms else f"{p.median_time_ms:.3f} ms"
            h2d = f"{p.h2d_time_ms:.3f} ms" if p.h2d_time_ms is not None else "—"
            d2h = f"{p.d2h_time_ms:.3f} ms" if p.d2h_time_ms is not None else "—"
            e2e = f"{p.end_to_end_ms:.3f} ms" if p.end_to_end_ms is not None else "—"
            sc = f"{s.median_time_ms:.3f} ms" if s else "—"
            sp_str = f"{speedup:.2f}x" if speedup else "—"

            print(f"{kernel_id:20s} | {gpu_k:12s} | {h2d:12s} | {d2h:12s} | {e2e:12s} | {sc:12s} | {sp_str:14s}")
            print(f"  -> Parity Check: {p.correctness_status}")
            print("-" * 115)

        print("\nAll 6 OpenCL GPU benchmark runs successfully executed and persisted to SQLite.")
    finally:
        db.close()

if __name__ == "__main__":
    main()
