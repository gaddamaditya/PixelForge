"""
PixelForge Phase 3A: End-to-End Benchmark Execution & Persistence Verification.

Runs real 256x256 benchmarks for all six research kernels comparing CPU Scalar vs AVX2,
verifying output correctness, measuring exact medians and throughput, and verifying
database persistence in SQLite.
"""

import json
import sqlite3
import urllib.request
from datetime import datetime
from pathlib import Path

API_URL = "http://127.0.0.1:8000/api/benchmark/run"
DB_PATH = str(Path(__file__).resolve().parents[1] / "backend" / "pixelforge.db")

KERNELS = [
    ("color_conversion", {}),
    ("gamma_correction", {"gamma": 2.2}),
    ("convolution", {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}),
    ("bilateral_filter", {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}),
    ("ciede2000", {}),
    ("gamut_mapping", {"method": "chroma_compression"}),
]

print("=" * 100)
print("  PIXELFORGE PHASE 3A: REAL CPU BENCHMARK EXECUTION MATRIX (256x256, 5 Warmup, 30 Repetitions)")
print("=" * 100)
print(f"{'Kernel':20s} | {'AVX2 Median':11s} | {'Scalar Median':13s} | {'Speedup':8s} | {'Throughput':11s} | {'Correctness':22s}")
print("-" * 100)

results = []

for kernel_id, params in KERNELS:
    payload = {
        "kernel": kernel_id,
        "backend": "cpu_avx2",
        "width": 256,
        "height": 256,
        "parameters": params,
        "warmup": 5,
        "repetitions": 30,
        "compare_scalar": True,
    }

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    p = data["primary_run"]
    s = data["scalar_baseline"]
    speedup = data["speedup"]

    avx2_med = f"{p['median_time_ms']:.3f} ms"
    sc_med = f"{s['median_time_ms']:.3f} ms"
    speedup_str = f"{speedup:.2f}x" if speedup else "N/A"
    tput = f"{p['throughput_mpps']:.1f} MP/s"
    corr = p["correctness_status"]

    print(f"{kernel_id:20s} | {avx2_med:11s} | {sc_med:13s} | {speedup_str:8s} | {tput:11s} | {corr:22s}")

    results.append({
        "kernel": kernel_id,
        "avx2_median_ms": p["median_time_ms"],
        "scalar_median_ms": s["median_time_ms"],
        "speedup": speedup,
        "throughput_mpps": p["throughput_mpps"],
        "correctness": corr,
        "job_id": p["job_id"],
    })

print("=" * 100)
print("\n--- DATABASE PERSISTENCE VERIFICATION ---")
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute("SELECT count(*) FROM benchmark_runs")
total_runs = cursor.fetchone()[0]
print(f"Total records in 'benchmark_runs' SQLite table: {total_runs}")

cursor.execute("SELECT job_id, kernel, backend, width, height, repetitions, kernel_time_ms, throughput_mpps, correctness_status FROM benchmark_runs ORDER BY id DESC LIMIT 12")
rows = cursor.fetchall()
print("\nMost recent 12 persisted runs:")
for r in rows:
    print(f"  [{r[0]}] {r[1]:18s} | {r[2]:10s} | {r[3]}x{r[4]} | Reps: {r[5]:2d} | Median: {r[6]:.3f} ms | {r[7]:6.1f} MP/s | {r[8]}")

conn.close()
print("=" * 100)
