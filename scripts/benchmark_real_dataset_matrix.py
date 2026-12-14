"""
PixelForge Phase 4B: Real Dataset CPU-GPU Benchmarking & Crossover Workload Matrix.

Executes matched workloads across:
  - Three compute targets: CPU Scalar, CPU AVX2, and Intel OpenCL GPU.
  - Three resolution tiers:
      1. Small Synthetic: 256x256 (0.065 MP)
      2. Medium Kodak: 768x512 (0.393 MP, kodak_test_kodim01_a56e27cb)
      3. Large DIV2K: 2040x1356 (2.766 MP, div2k_valid_0806_36720ddd)
  - Parameter scaling:
      - Bilateral filter: 5x5 and 7x7
      - Gamut mapping: chroma_compression and clip
      - Convolution: Gaussian blur (5x5, sigma=1.0) and Sharpen (3x3)
      - Gamma correction: 2.2 and 1.5
      - Color conversion: standard BT.601
      - CIEDE2000: Delta E 2000 map

Captures independent timings: T_sc, T_avx2, T_kernel, T_h2d, T_d2h, T_e2e, raw repetitions,
and numerical error metrics with strict parity validation.
"""

import sys
import os
import json
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.database.engine import SessionLocal
from app.benchmark.runner import get_benchmark_runner
from app.models.models import DatasetImage, BenchmarkRun
from app.schemas.schemas import BenchmarkRequest

WORKLOADS = [
    # ── Tier 1: Small Synthetic (256x256) ──────────────────────────────────
    {"tier": "small", "kernel": "color_conversion", "w": 256, "h": 256, "image_id": None, "params": {}, "reps": 20, "warmup": 5},
    {"tier": "small", "kernel": "gamma_correction", "w": 256, "h": 256, "image_id": None, "params": {"gamma": 2.2}, "reps": 20, "warmup": 5},
    {"tier": "small", "kernel": "convolution", "w": 256, "h": 256, "image_id": None, "params": {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}, "reps": 20, "warmup": 5},
    {"tier": "small", "kernel": "convolution", "w": 256, "h": 256, "image_id": None, "params": {"filter_type": "sharpen", "kernel_size": 3, "sigma": 1.0}, "reps": 20, "warmup": 5},
    {"tier": "small", "kernel": "bilateral_filter", "w": 256, "h": 256, "image_id": None, "params": {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}, "reps": 15, "warmup": 3},
    {"tier": "small", "kernel": "bilateral_filter", "w": 256, "h": 256, "image_id": None, "params": {"kernel_size": 7, "sigma_spatial": 3.0, "sigma_range": 0.1}, "reps": 10, "warmup": 2},
    {"tier": "small", "kernel": "ciede2000", "w": 256, "h": 256, "image_id": None, "params": {}, "reps": 15, "warmup": 3},
    {"tier": "small", "kernel": "gamut_mapping", "w": 256, "h": 256, "image_id": None, "params": {"method": "chroma_compression"}, "reps": 15, "warmup": 3},
    {"tier": "small", "kernel": "gamut_mapping", "w": 256, "h": 256, "image_id": None, "params": {"method": "clip"}, "reps": 20, "warmup": 5},

    # ── Tier 2: Medium Real Dataset — Kodak (768x512, 0.393 MP) ───────────
    {"tier": "medium", "kernel": "color_conversion", "image_id": "kodak_test_kodim01_a56e27cb", "params": {}, "reps": 15, "warmup": 3},
    {"tier": "medium", "kernel": "gamma_correction", "image_id": "kodak_test_kodim01_a56e27cb", "params": {"gamma": 2.2}, "reps": 15, "warmup": 3},
    {"tier": "medium", "kernel": "convolution", "image_id": "kodak_test_kodim01_a56e27cb", "params": {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}, "reps": 15, "warmup": 3},
    {"tier": "medium", "kernel": "bilateral_filter", "image_id": "kodak_test_kodim01_a56e27cb", "params": {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}, "reps": 10, "warmup": 2},
    {"tier": "medium", "kernel": "ciede2000", "image_id": "kodak_test_kodim01_a56e27cb", "params": {}, "reps": 10, "warmup": 2},
    {"tier": "medium", "kernel": "gamut_mapping", "image_id": "kodak_test_kodim01_a56e27cb", "params": {"method": "chroma_compression"}, "reps": 10, "warmup": 2},

    # ── Tier 3: Large Real Dataset — DIV2K (2040x1356, 2.766 MP) ───────────
    {"tier": "large", "kernel": "color_conversion", "image_id": "div2k_valid_0806_36720ddd", "params": {}, "reps": 10, "warmup": 2},
    {"tier": "large", "kernel": "gamma_correction", "image_id": "div2k_valid_0806_36720ddd", "params": {"gamma": 2.2}, "reps": 10, "warmup": 2},
    {"tier": "large", "kernel": "convolution", "image_id": "div2k_valid_0806_36720ddd", "params": {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}, "reps": 10, "warmup": 2},
    {"tier": "large", "kernel": "bilateral_filter", "image_id": "div2k_valid_0806_36720ddd", "params": {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}, "reps": 5, "warmup": 1},
    {"tier": "large", "kernel": "ciede2000", "image_id": "div2k_valid_0806_36720ddd", "params": {}, "reps": 5, "warmup": 1},
    {"tier": "large", "kernel": "gamut_mapping", "image_id": "div2k_valid_0806_36720ddd", "params": {"method": "chroma_compression"}, "reps": 5, "warmup": 1},
]

def main():
    runner = get_benchmark_runner()
    db = SessionLocal()

    print("=" * 130)
    print("  PIXELFORGE PHASE 4B: REAL DATASET CPU-GPU BENCHMARK WORKLOAD MATRIX")
    print("=" * 130)
    print(f"{'Tier':6s} | {'Kernel':18s} | {'Resolution':11s} | {'Dataset':9s} | {'Scalar (ms)':11s} | {'AVX2 (ms)':11s} | {'GPU K (ms)':11s} | {'GPU E2E (ms)':12s} | {'K vs AVX2':10s} | {'E2E vs AVX2':11s}")
    print("-" * 130)

    try:
        for idx, item in enumerate(WORKLOADS, 1):
            kernel = item["kernel"]
            params = item["params"]
            reps = item["reps"]
            warmup = item["warmup"]
            image_id = item.get("image_id")
            tier = item["tier"]

            # 1. Run CPU AVX2 (with compare_scalar=True to get both AVX2 and Scalar baseline)
            req_avx2 = BenchmarkRequest(
                kernel=kernel,
                backend="cpu_avx2",
                width=item.get("w", 1920),
                height=item.get("h", 1080),
                image_id=image_id,
                parameters=params,
                warmup=warmup,
                repetitions=reps,
                compare_scalar=True,
            )
            resp_avx2 = runner.run_benchmark(req_avx2, db=db)
            avx2_run = resp_avx2.primary_run
            scalar_run = resp_avx2.scalar_baseline

            # 2. Run OpenCL GPU (with compare_scalar=False since scalar baseline is already captured)
            req_gpu = BenchmarkRequest(
                kernel=kernel,
                backend="gpu_opencl",
                width=item.get("w", 1920),
                height=item.get("h", 1080),
                image_id=image_id,
                parameters=params,
                warmup=warmup,
                repetitions=reps,
                compare_scalar=False,
            )
            resp_gpu = runner.run_benchmark(req_gpu, db=db)
            gpu_run = resp_gpu.primary_run

            w = gpu_run.width
            h = gpu_run.height
            ds = gpu_run.dataset_name or "synthetic"

            sc_time = scalar_run.median_time_ms if scalar_run else 0.0
            avx_time = avx2_run.median_time_ms if avx2_run else 0.0
            gpu_k = gpu_run.kernel_time_ms or gpu_run.median_time_ms
            gpu_e2e = gpu_run.end_to_end_ms or gpu_run.median_time_ms

            sp_k_avx = f"{avx_time / gpu_k:.2f}x" if avx_time and gpu_k > 0 else "—"
            sp_e2e_avx = f"{avx_time / gpu_e2e:.2f}x" if avx_time and gpu_e2e > 0 else "—"

            dim_str = f"{w}x{h}"
            print(f"{tier:6s} | {kernel:18s} | {dim_str:11s} | {ds:9s} | {sc_time:10.3f}  | {avx_time:10.3f}  | {gpu_k:10.3f}  | {gpu_e2e:11.3f}  | {sp_k_avx:10s} | {sp_e2e_avx:11s}")
            print(f"       -> Parity: {gpu_run.correctness_status}")

        print("-" * 130)
        print("Workload matrix execution complete! All runs persisted to SQLite.")
    finally:
        db.close()

if __name__ == "__main__":
    main()
