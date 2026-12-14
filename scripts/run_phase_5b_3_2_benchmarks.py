"""
PixelForge Phase 5B.3.2: Controlled Three-Way SVM Benchmark Orchestrator
Orchestrates process-isolated benchmark execution comparing Persistent Buffer,
Host-Backed Memory, and Coarse-Grain SVM across the exact historical 12-workload set.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Set project root
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

try:
    import pyopencl as cl
except ImportError:
    cl = None

from app.services.opencl_engine import get_opencl_engine
from app.services.phase_5b_3_svm_prototype import CoarseGrainSVMManager

OUTPUT_DIR = BASE_DIR / "backend" / "benchmarks" / "phase_5b_3_2"
DB_PATH = BASE_DIR / "backend" / "pixelforge.db"
DOCS_DIR = BASE_DIR / "docs"

EXPECTED_DB_SHA256 = "57cfe99f028a06a01a1b7ce552c1c88e9e1bffb9b75d2063fc3887f3cc0a5ef4"
EXPECTED_DB_SIZE = 311296

WARMUPS = 5
REPETITIONS = 30
WORKER_TIMEOUT_SEC = 240  # 4 minutes per workload


def get_file_sha256(path: Path) -> str:
    """Compute hex-digest SHA-256 of file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_statistics(arr: List[float]) -> Dict[str, float]:
    """Compute standard statistical summaries."""
    if not arr:
        return {}
    a = np.array(arr, dtype=np.float64)
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    mean = float(np.mean(a))
    std = float(np.std(a))
    min_v = float(np.min(a))
    max_v = float(np.max(a))
    p95 = float(np.percentile(a, 95))
    return {
        "count": len(arr),
        "median_ms": round(med, 4),
        "mean_ms": round(mean, 4),
        "stddev_ms": round(std, 4),
        "min_ms": round(min_v, 4),
        "max_ms": round(max_v, 4),
        "p95_ms": round(p95, 4),
        "mad_ms": round(mad, 4),
    }


def main():
    print("=" * 80)
    print("PIXELFORGE PHASE 5B.3.2: CONTROLLED THREE-WAY SVM BENCHMARK EXECUTION")
    print("Comparing: Persistent Buffer vs Host-Backed Memory vs Coarse-Grain SVM")
    print("=" * 80)

    # 1. Database Immutability Check (Pre-Execution)
    assert DB_PATH.exists(), f"Database missing at {DB_PATH}"
    db_bytes_pre = DB_PATH.read_bytes()
    db_hash_pre = hashlib.sha256(db_bytes_pre).hexdigest()
    assert len(db_bytes_pre) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(db_bytes_pre)}"
    assert db_hash_pre == EXPECTED_DB_SHA256, f"DB hash mismatch: expected {EXPECTED_DB_SHA256}, got {db_hash_pre}"
    print(f"[OK] Database integrity verified: {len(db_bytes_pre)} bytes, SHA-256: {db_hash_pre}")

    # 2. Hardware and Environment Discovery
    engine = get_opencl_engine()
    engine.ensure_available()
    dev = engine.context.devices[0]

    svm_mgr = CoarseGrainSVMManager(engine.context)
    if not svm_mgr.is_svm_supported:
        raise RuntimeError("SAFETY GATE FAILED: Coarse-Grain SVM (bit 0x01) unsupported on device.")

    env_data = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": sys.platform,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pyopencl_version": getattr(cl, "__version__", "unknown"),
        "opencl_device": str(dev.name).strip(),
        "opencl_platform": str(dev.platform.name).strip(),
        "opencl_driver_version": str(dev.driver_version).strip(),
        "opencl_version": str(dev.version).strip(),
        "opencl_c_version": str(dev.opencl_c_version).strip(),
        "svm_capabilities_mask": int(dev.get_info(cl.device_info.SVM_CAPABILITIES)),
        "coarse_grain_svm_supported": True,
        "warmup_iterations": WARMUPS,
        "measured_repetitions": REPETITIONS,
    }
    print(f"[OK] Environment: {dev.name} (Driver {dev.driver_version}), OpenCL 3.0 NEO, PyOpenCL {cl.__version__}")

    # 3. Workload Definitions (Exact Historical 12 Workloads)
    workloads = [
        # Small: Synthetic 256x256
        {
            "idx": 0,
            "name": "color_conversion",
            "target_label": "Synthetic 256x256",
            "shape": (256, 256, 3),
            "params": {},
            "kernel_file": "color_conversion.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 1,
            "name": "gamma_correction",
            "target_label": "Synthetic 256x256",
            "shape": (256, 256, 3),
            "params": {"gamma": 2.2},
            "kernel_file": "gamma_correction.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 2,
            "name": "gaussian_blur",
            "target_label": "Synthetic 256x256",
            "shape": (256, 256, 3),
            "params": {"kernel_size": 5, "sigma": 1.0},
            "kernel_file": "convolution.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 3,
            "name": "bilateral_filter",
            "target_label": "Synthetic 256x256",
            "shape": (256, 256, 3),
            "params": {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1},
            "kernel_file": "bilateral_filter.cl",
            "rand_seed": 1337,
        },

        # Medium: Kodak 768x512
        {
            "idx": 4,
            "name": "color_conversion",
            "target_label": "Kodak 768x512",
            "shape": (512, 768, 3),
            "params": {},
            "kernel_file": "color_conversion.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 5,
            "name": "gamma_correction",
            "target_label": "Kodak 768x512",
            "shape": (512, 768, 3),
            "params": {"gamma": 2.2},
            "kernel_file": "gamma_correction.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 6,
            "name": "gaussian_blur",
            "target_label": "Kodak 768x512",
            "shape": (512, 768, 3),
            "params": {"kernel_size": 5, "sigma": 1.0},
            "kernel_file": "convolution.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 7,
            "name": "bilateral_filter",
            "target_label": "Kodak 768x512",
            "shape": (512, 768, 3),
            "params": {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1},
            "kernel_file": "bilateral_filter.cl",
            "rand_seed": 1337,
        },

        # Large: DIV2K 2040x1356
        {
            "idx": 8,
            "name": "color_conversion",
            "target_label": "DIV2K 2040x1356",
            "shape": (1356, 2040, 3),
            "params": {},
            "kernel_file": "color_conversion.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 9,
            "name": "gamma_correction",
            "target_label": "DIV2K 2040x1356",
            "shape": (1356, 2040, 3),
            "params": {"gamma": 2.2},
            "kernel_file": "gamma_correction.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 10,
            "name": "gaussian_blur",
            "target_label": "DIV2K 2040x1356",
            "shape": (1356, 2040, 3),
            "params": {"kernel_size": 5, "sigma": 1.0},
            "kernel_file": "convolution.cl",
            "rand_seed": 1337,
        },
        {
            "idx": 11,
            "name": "bilateral_filter",
            "target_label": "DIV2K 2040x1356",
            "shape": (1356, 2040, 3),
            "params": {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1},
            "kernel_file": "bilateral_filter.cl",
            "rand_seed": 1337,
        },
    ]

    # Pre-generate manifest and validate input array hashes
    manifest: List[Dict[str, Any]] = []
    print("\nPre-validating Workload Manifest & Artifact Hashes:")
    for w in workloads:
        np.random.seed(w["rand_seed"])
        arr = np.random.randint(0, 256, w["shape"], dtype=np.uint8)
        arr_hash = hashlib.sha256(arr.tobytes()).hexdigest()
        knl_path = BASE_DIR / "compute" / "opencl" / "kernels" / w["kernel_file"]
        knl_hash = get_file_sha256(knl_path)

        entry = {
            "workload_idx": w["idx"],
            "name": w["name"],
            "target_label": w["target_label"],
            "shape": list(w["shape"]),
            "dtype": "uint8",
            "byte_count": arr.nbytes,
            "strides": list(arr.strides),
            "input_array_sha256": arr_hash,
            "kernel_file": w["kernel_file"],
            "kernel_sha256": knl_hash,
            "params": w["params"],
        }
        manifest.append(entry)
        print(f"  [{w['idx']:02d}] {w['name']:18} {w['target_label']:18} | InHash: {arr_hash[:12]}... | KnlHash: {knl_hash[:12]}...")

    # 4. Process-Level Isolated Benchmark Execution
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    worker_script = BASE_DIR / "scripts" / "phase_5b_3_2_worker.py"
    temp_worker_out = OUTPUT_DIR / "temp_worker_res.json"

    all_raw_records: List[Dict[str, Any]] = []
    all_correctness_records: List[Dict[str, Any]] = []
    all_execution_sequences: Dict[str, List[str]] = {}
    failure_log: List[Dict[str, Any]] = []

    total_start = time.time()

    for w in workloads:
        w_idx = w["idx"]
        w_name = w["name"]
        w_lbl = w["target_label"]
        print(f"\n[{w_idx + 1}/12] Executing Workload: {w_name} ({w_lbl})...", flush=True)

        shape_str = ",".join(map(str, w["shape"]))
        params_str = json.dumps(w["params"])
        order_seed = 4242 + w_idx

        cmd = [
            sys.executable,
            str(worker_script),
            "--workload_idx", str(w_idx),
            "--workload_name", w_name,
            "--target_label", w_lbl,
            "--shape", shape_str,
            "--params", params_str,
            "--rand_seed", str(w["rand_seed"]),
            "--order_seed", str(order_seed),
            "--output_file", str(temp_worker_out),
        ]

        try:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=WORKER_TIMEOUT_SEC)
            if p.returncode != 0:
                print(f"  [ERROR] Worker exited with code {p.returncode}: {p.stderr}", flush=True)
                failure_log.append({
                    "workload_idx": w_idx,
                    "workload_name": w_name,
                    "target_label": w_lbl,
                    "error": p.stderr,
                    "exit_code": p.returncode,
                })
                raise RuntimeError(f"Worker failed on workload {w_idx}: {p.stderr}")

            with open(temp_worker_out, "r", encoding="utf-8") as f:
                w_res = json.load(f)

            all_raw_records.extend(w_res["raw_records"])
            all_correctness_records.extend(w_res["correctness_records"])
            all_execution_sequences[f"{w_name}_{w_lbl}"] = w_res["execution_sequence"]

            # Quick progress summary
            svm_e2e = [r["t_e2e_ms"] for r in w_res["raw_records"] if r["strategy"] == "coarse_grain_svm"]
            pers_e2e = [r["t_e2e_ms"] for r in w_res["raw_records"] if r["strategy"] == "persistent"]
            host_e2e = [r["t_e2e_ms"] for r in w_res["raw_records"] if r["strategy"] == "host_backed"]

            print(f"  -> Pers: {np.median(pers_e2e):.3f} ms | Host: {np.median(host_e2e):.3f} ms | SVM: {np.median(svm_e2e):.3f} ms", flush=True)
            print(f"  -> Speedup SVM vs Pers: {np.median(pers_e2e)/np.median(svm_e2e):.3f}x | Host vs SVM: {np.median(svm_e2e)/np.median(host_e2e):.3f}x", flush=True)

        except subprocess.TimeoutExpired:
            print(f"  [TIMEOUT] Worker timed out after {WORKER_TIMEOUT_SEC}s on workload {w_idx}", flush=True)
            failure_log.append({
                "workload_idx": w_idx,
                "workload_name": w_name,
                "target_label": w_lbl,
                "error": f"Timeout expired ({WORKER_TIMEOUT_SEC}s)",
            })
            raise RuntimeError(f"Timeout on workload {w_idx}")
        finally:
            if temp_worker_out.exists():
                temp_worker_out.unlink()

    total_duration = round(time.time() - total_start, 2)
    print(f"\n[DONE] All 12 workloads executed in {total_duration}s. Total measurements: {len(all_raw_records)}", flush=True)

    # 5. Output Artifact: raw_repetitions.csv
    csv_path = OUTPUT_DIR / "raw_repetitions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "workload_idx", "workload_name", "target_resolution", "repetition", "strategy",
            "t_in_prep_ms", "t_in_map_ms", "t_in_copy_ms", "t_in_unmap_ms",
            "t_knl_wait_ms", "t_out_map_ms", "t_out_copy_ms", "t_out_unmap_ms",
            "t_knl_device_ms", "t_e2e_ms", "residual_ms"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_raw_records:
            writer.writerow(r)

    # 6. Statistical Summaries Computation
    summary_data: Dict[str, Any] = {
        "phase": "Phase 5B.3.2",
        "description": "Controlled Three-Way Memory Benchmark (Persistent vs Host-Backed vs Coarse-Grain SVM)",
        "timestamp_utc": env_data["timestamp_utc"],
        "hardware": env_data,
        "workload_summaries": [],
    }

    for w in workloads:
        w_idx = w["idx"]
        w_name = w["name"]
        w_lbl = w["target_label"]

        w_records = [r for r in all_raw_records if r["workload_idx"] == w_idx]

        pers_records = [r for r in w_records if r["strategy"] == "persistent"]
        host_records = [r for r in w_records if r["strategy"] == "host_backed"]
        svm_records = [r for r in w_records if r["strategy"] == "coarse_grain_svm"]

        pers_e2e = [r["t_e2e_ms"] for r in pers_records]
        host_e2e = [r["t_e2e_ms"] for r in host_records]
        svm_e2e = [r["t_e2e_ms"] for r in svm_records]

        pers_stats = {
            "end_to_end": compute_statistics(pers_e2e),
            "kernel_execution": compute_statistics([r["t_knl_device_ms"] for r in pers_records]),
            "host_kernel_wait": compute_statistics([r["t_knl_wait_ms"] for r in pers_records]),
            "input_transfer_h2d": compute_statistics([r["t_in_copy_ms"] for r in pers_records]),
            "output_transfer_d2h": compute_statistics([r["t_out_copy_ms"] for r in pers_records]),
            "residual_latency": compute_statistics([r["residual_ms"] for r in pers_records]),
        }

        host_stats = {
            "end_to_end": compute_statistics(host_e2e),
            "kernel_execution": compute_statistics([r["t_knl_device_ms"] for r in host_records]),
            "host_kernel_wait": compute_statistics([r["t_knl_wait_ms"] for r in host_records]),
            "host_input_staging": compute_statistics([r["t_in_map_ms"] for r in host_records]),
            "buffer_map": compute_statistics([r["t_out_map_ms"] for r in host_records]),
            "host_output_copy": compute_statistics([r["t_out_copy_ms"] for r in host_records]),
            "buffer_unmap": compute_statistics([r["t_out_unmap_ms"] for r in host_records]),
            "residual_latency": compute_statistics([r["residual_ms"] for r in host_records]),
        }

        svm_stats = {
            "end_to_end": compute_statistics(svm_e2e),
            "kernel_execution": compute_statistics([r["t_knl_device_ms"] for r in svm_records]),
            "host_kernel_wait": compute_statistics([r["t_knl_wait_ms"] for r in svm_records]),
            "input_prep": compute_statistics([r["t_in_prep_ms"] for r in svm_records]),
            "input_map": compute_statistics([r["t_in_map_ms"] for r in svm_records]),
            "host_input_copy": compute_statistics([r["t_in_copy_ms"] for r in svm_records]),
            "input_unmap": compute_statistics([r["t_in_unmap_ms"] for r in svm_records]),
            "output_map": compute_statistics([r["t_out_map_ms"] for r in svm_records]),
            "host_output_copy": compute_statistics([r["t_out_copy_ms"] for r in svm_records]),
            "output_unmap": compute_statistics([r["t_out_unmap_ms"] for r in svm_records]),
            "residual_latency": compute_statistics([r["residual_ms"] for r in svm_records]),
        }

        # Pairwise speedups
        p_med = pers_stats["end_to_end"]["median_ms"]
        h_med = host_stats["end_to_end"]["median_ms"]
        s_med = svm_stats["end_to_end"]["median_ms"]

        ratio_med_svm_vs_pers = round(p_med / s_med, 4) if s_med > 0 else 1.0
        ratio_med_host_vs_svm = round(s_med / h_med, 4) if h_med > 0 else 1.0
        ratio_med_host_vs_pers = round(p_med / h_med, 4) if h_med > 0 else 1.0

        # Median of per-repetition ratios
        pairwise_ratios_svm_vs_pers = [p / s for p, s in zip(pers_e2e, svm_e2e) if s > 0]
        med_pairwise_svm_vs_pers = round(float(np.median(pairwise_ratios_svm_vs_pers)), 4)

        pairwise_ratios_host_vs_svm = [s / h for s, h in zip(svm_e2e, host_e2e) if h > 0]
        med_pairwise_host_vs_svm = round(float(np.median(pairwise_ratios_host_vs_svm)), 4)

        w_summary = {
            "workload_idx": w_idx,
            "workload_name": w_name,
            "target_resolution": w_lbl,
            "speedup_ratio_of_medians": {
                "svm_vs_persistent": ratio_med_svm_vs_pers,
                "host_backed_vs_svm": ratio_med_host_vs_svm,
                "host_backed_vs_persistent": ratio_med_host_vs_pers,
            },
            "speedup_median_of_pairwise_ratios": {
                "svm_vs_persistent": med_pairwise_svm_vs_pers,
                "host_backed_vs_svm": med_pairwise_host_vs_svm,
            },
            "persistent": pers_stats,
            "host_backed": host_stats,
            "coarse_grain_svm": svm_stats,
        }
        summary_data["workload_summaries"].append(w_summary)

    # 7. Write Remaining JSON Output Artifacts
    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    with open(OUTPUT_DIR / "workload_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    with open(OUTPUT_DIR / "execution_order.json", "w", encoding="utf-8") as f:
        json.dump(all_execution_sequences, f, indent=2)

    with open(OUTPUT_DIR / "correctness_report.json", "w", encoding="utf-8") as f:
        json.dump(all_correctness_records, f, indent=2)

    with open(OUTPUT_DIR / "failure_log.json", "w", encoding="utf-8") as f:
        json.dump(failure_log, f, indent=2)

    with open(OUTPUT_DIR / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env_data, f, indent=2)

    # 8. Post-Execution Database Immutability Check
    db_bytes_post = DB_PATH.read_bytes()
    db_hash_post = hashlib.sha256(db_bytes_post).hexdigest()
    assert len(db_bytes_post) == EXPECTED_DB_SIZE, f"DB size altered: {len(db_bytes_post)}"
    assert db_hash_post == EXPECTED_DB_SHA256, f"DB hash altered: {db_hash_post}"
    print(f"\n[OK] Final Database Immutability Audit: {len(db_bytes_post)} bytes, SHA-256: {db_hash_post} (Bit-for-Bit Identical)")

    # 9. Compute Hashes for all Generated Artifacts
    artifact_files = [
        "raw_repetitions.csv",
        "summary.json",
        "workload_manifest.json",
        "execution_order.json",
        "correctness_report.json",
        "failure_log.json",
        "environment.json",
    ]
    artifact_hashes: Dict[str, str] = {}
    print("\nGenerated Phase 5B.3.2 Artifact Hashes:")
    for af in artifact_files:
        p = OUTPUT_DIR / af
        h = get_file_sha256(p)
        artifact_hashes[af] = h
        print(f"  {af:25}: {h}")

    with open(OUTPUT_DIR / "artifact_hashes.json", "w", encoding="utf-8") as f:
        json.dump(artifact_hashes, f, indent=2)

    print("\nPhase 5B.3.2 Benchmark Execution successfully completed!")


if __name__ == "__main__":
    main()
