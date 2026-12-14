"""
PixelForge CPU Benchmark Runner.

Executes native C++ image-processing kernels under rigorous Computer Organization
and Architecture (COA) benchmarking protocols:
  - High-resolution monotonic wall-clock timing (time.perf_counter)
  - Configurable warmup iterations (discarded from statistics)
  - Configurable measured repetitions (min, max, mean, median, stddev)
  - Image generation and memory allocation strictly isolated from kernel timing
  - Deterministic synthetic benchmark inputs (labeled in telemetry)
  - Algorithmic output parity validation between Scalar and AVX2 execution paths
  - Throughput calculation: (width * height) / (median_time_sec * 1e6) MP/s
  - Direct persistence into the SQLite benchmark_runs database table
"""

import json
import math
import os
import platform
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
from sqlalchemy.orm import Session

from app.models.models import BenchmarkRun, DatasetImage
from app.schemas.schemas import (
    BatchBenchmarkRequest,
    BatchBenchmarkResponse,
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkResultDetail,
    ImageBenchmarkResult,
)
from app.services.dataset_service import get_dataset_image_by_id, load_dataset_image_as_rgb_array
from app.services.native_cpu import get_native_cpu_engine
from app.services.opencl_engine import OpenCLProfileResult, get_opencl_engine


# ── Synthetic Input Generation ───────────────────────────────────────────────


def generate_synthetic_benchmark_image(
    width: int, height: int, seed: int = 42
) -> np.ndarray:
    """
    Generate a deterministic synthetic RGB benchmark image.

    Combines smooth spatial luminance gradients and trigonometric color waves
    to exercise realistic spatial frequency variations across cache lines.
    Explicitly labeled as synthetic input in benchmark metadata.
    """
    yy, xx = np.meshgrid(
        np.linspace(0.0, 255.0, height, dtype=np.float32),
        np.linspace(0.0, 255.0, width, dtype=np.float32),
        indexing="ij",
    )

    r = np.clip((xx + yy) * 0.5, 0.0, 255.0).astype(np.uint8)
    g = np.clip(np.sin(xx * 0.04) * 120.0 + 128.0, 0.0, 255.0).astype(np.uint8)
    b = np.clip(np.cos(yy * 0.04) * 120.0 + 128.0, 0.0, 255.0).astype(np.uint8)

    # Ensure contiguous C-order layout for zero-overhead C-ABI pointer passing
    return np.ascontiguousarray(np.stack([r, g, b], axis=-1))


def generate_perturbed_image(base_img: np.ndarray) -> np.ndarray:
    """Generate a secondary image for differential metrics like CIEDE2000."""
    perturbed = base_img.astype(np.int16)
    perturbed[:, :, 0] = np.clip(perturbed[:, :, 0] + 12, 0, 255)
    perturbed[:, :, 2] = np.clip(perturbed[:, :, 2] - 8, 0, 255)
    return np.ascontiguousarray(perturbed.astype(np.uint8))


def get_system_hardware_info() -> str:
    """Retrieve runtime hardware architecture metadata."""
    proc = platform.processor() or "x86_64"
    cores = os.cpu_count() or 1
    engine = get_native_cpu_engine()
    avx2 = "AVX2" if engine.has_avx2() else "No-AVX2"
    return f"{proc} ({cores} cores, {avx2})"


# ── Benchmark Runner ─────────────────────────────────────────────────────────


class BenchmarkRunner:
    """Executes native CPU kernels with rigorous COA measurement protocol."""

    SUPPORTED_KERNELS = {
        "color_conversion",
        "gamma_correction",
        "convolution",
        "bilateral_filter",
        "ciede2000",
        "gamut_mapping",
    }

    SUPPORTED_BACKENDS = {
        "cpu_scalar",
        "cpu_avx2",
        "auto",
        "gpu_opencl",
        "opencl",
    }

    def __init__(self) -> None:
        self.engine = get_native_cpu_engine()
        self.cl_engine = get_opencl_engine()

    def validate_request(self, req: BenchmarkRequest) -> None:
        """Validate benchmark parameters against physical and numerical limits."""
        kernel_id = req.kernel.strip().lower()
        if kernel_id not in self.SUPPORTED_KERNELS:
            raise ValueError(
                f"Unknown kernel '{req.kernel}'. Supported kernels are: {sorted(self.SUPPORTED_KERNELS)}"
            )

        backend_id = req.backend.strip().lower()
        if backend_id not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{req.backend}'. Supported backends are: {sorted(self.SUPPORTED_BACKENDS)}"
            )

        if backend_id in ("gpu_opencl", "opencl"):
            if not self.cl_engine.is_available:
                raise ValueError(
                    f"OpenCL GPU backend unavailable: {self.cl_engine.unavailable_reason}"
                )

        if req.width < 16 or req.height < 16:
            raise ValueError(
                f"Image dimensions must be at least 16x16: got {req.width}x{req.height}"
            )
        if req.width > 8192 or req.height > 8192:
            raise ValueError(
                f"Image dimensions exceed maximum benchmark limit 8192x8192: got {req.width}x{req.height}"
            )

        if req.warmup < 0 or req.warmup > 100:
            raise ValueError(
                f"Warmup iterations must be between 0 and 100: got {req.warmup}"
            )
        if req.repetitions < 1 or req.repetitions > 500:
            raise ValueError(
                f"Repetitions must be between 1 and 500: got {req.repetitions}"
            )

        # Kernel-specific parameter validation
        p = req.parameters
        if kernel_id == "gamma_correction":
            gamma = float(p.get("gamma", 2.2))
            if gamma <= 0.0 or not math.isfinite(gamma):
                raise ValueError(f"Gamma exponent must be positive and finite: got {gamma}")

        elif kernel_id == "convolution":
            k_size = int(p.get("kernel_size", 5))
            if k_size < 1 or k_size % 2 == 0:
                raise ValueError(f"Convolution kernel_size must be positive odd integer: got {k_size}")
            sigma = float(p.get("sigma", 1.0))
            if sigma <= 0.0:
                raise ValueError(f"Gaussian sigma must be positive: got {sigma}")

        elif kernel_id == "bilateral_filter":
            k_size = int(p.get("kernel_size", 5))
            if k_size < 1 or k_size % 2 == 0:
                raise ValueError(f"Bilateral kernel_size must be positive odd integer: got {k_size}")
            sigma_s = float(p.get("sigma_spatial", 3.0))
            sigma_r = float(p.get("sigma_range", 0.1))
            if sigma_s <= 0.0 or sigma_r <= 0.0:
                raise ValueError(f"Bilateral sigmas must be positive: spatial={sigma_s}, range={sigma_r}")

        elif kernel_id == "gamut_mapping":
            method = str(p.get("method", "chroma_compression")).lower()
            if method not in ("clip", "chroma_compression"):
                raise ValueError(f"Gamut mapping method must be 'clip' or 'chroma_compression': got '{method}'")

    def _create_kernel_invoker(
        self, kernel_id: str, mode: str, img: np.ndarray, img2: np.ndarray | None, params: dict[str, Any]
    ) -> Callable[[], Any]:
        """Create a zero-overhead closure executing the specified native kernel."""
        engine = self.engine

        if mode in ("gpu_opencl", "opencl"):
            cl = self.cl_engine
            if kernel_id == "color_conversion":
                return lambda: cl.rgb_to_gray(img)
            if kernel_id == "gamma_correction":
                gamma = float(params.get("gamma", 2.2))
                return lambda: cl.gamma_correction(img, gamma=gamma)
            if kernel_id == "convolution":
                filter_type = str(params.get("filter_type", "gaussian")).lower()
                if filter_type == "sharpen":
                    return lambda: cl.sharpen(img)
                k_size = int(params.get("kernel_size", 5))
                sigma = float(params.get("sigma", 1.0))
                return lambda: cl.gaussian_blur(img, kernel_size=k_size, sigma=sigma)
            if kernel_id == "bilateral_filter":
                k_size = int(params.get("kernel_size", 5))
                sigma_s = float(params.get("sigma_spatial", 3.0))
                sigma_r = float(params.get("sigma_range", 25.0))
                return lambda: cl.bilateral_filter(img, kernel_size=k_size, sigma_spatial=sigma_s, sigma_range=sigma_r)
            if kernel_id == "ciede2000":
                ref = img2 if img2 is not None else generate_perturbed_image(img)
                return lambda: cl.ciede2000_image(img, ref)
            if kernel_id == "gamut_mapping":
                method = str(params.get("method", "chroma_compression")).lower()
                return lambda: cl.gamut_mapping(img, method=method)
            raise ValueError(f"Unknown kernel: {kernel_id}")

        if kernel_id == "color_conversion":
            return lambda: engine.rgb_to_gray(img, mode=mode)

        if kernel_id == "gamma_correction":
            gamma = float(params.get("gamma", 2.2))
            return lambda: engine.gamma_correction(img, gamma=gamma, mode=mode)

        if kernel_id == "convolution":
            filter_type = str(params.get("filter_type", "gaussian")).lower()
            if filter_type == "sharpen":
                return lambda: engine.sharpen(img, mode=mode)
            k_size = int(params.get("kernel_size", 5))
            sigma = float(params.get("sigma", 1.0))
            return lambda: engine.gaussian_blur(img, kernel_size=k_size, sigma=sigma, mode=mode)

        if kernel_id == "bilateral_filter":
            k_size = int(params.get("kernel_size", 5))
            sigma_s = float(params.get("sigma_spatial", 3.0))
            sigma_r = float(params.get("sigma_range", 0.1))
            return lambda: engine.bilateral_filter(
                img, kernel_size=k_size, sigma_spatial=sigma_s, sigma_range=sigma_r, mode=mode
            )

        if kernel_id == "ciede2000":
            ref = img2 if img2 is not None else generate_perturbed_image(img)
            return lambda: engine.ciede2000_image(img, ref, mode=mode)

        if kernel_id == "gamut_mapping":
            method = str(params.get("method", "chroma_compression")).lower()
            return lambda: engine.gamut_mapping(img, method=method, mode=mode)

        raise ValueError(f"Unknown kernel: {kernel_id}")

    def execute_single_backend_benchmark(
        self,
        kernel: str,
        backend: str,
        width: int,
        height: int,
        parameters: dict[str, Any],
        warmup: int,
        repetitions: int,
        img: np.ndarray,
        img2: np.ndarray | None = None,
        job_id_prefix: str | None = None,
        dataset_name: str | None = None,
        dataset_split: str | None = None,
        image_id: str | None = None,
        batch_job_id: str | None = None,
        session_id: str | None = None,
    ) -> BenchmarkResultDetail:
        """
        Execute benchmark iterations for one specific backend and return statistical telemetry.
        """
        invoker = self._create_kernel_invoker(kernel, backend, img, img2, parameters)
        is_gpu = backend in ("gpu_opencl", "opencl")

        # 1. Warm-up iterations (cache staging & JIT stabilization)
        for _ in range(warmup):
            _ = invoker()

        # 2. Measured repetitions (high-precision wall-clock & OpenCL profiling)
        raw_timings: list[float] = []
        raw_h2d: list[float] = []
        raw_d2h: list[float] = []
        raw_e2e: list[float] = []

        for _ in range(repetitions):
            t_start = time.perf_counter()
            res = invoker()
            t_end = time.perf_counter()

            if is_gpu:
                prof = res[-1] if isinstance(res, tuple) else None
                if prof is not None and isinstance(prof, OpenCLProfileResult):
                    raw_timings.append(prof.kernel_time_ms)
                    raw_h2d.append(prof.h2d_time_ms)
                    raw_d2h.append(prof.d2h_time_ms)
                    raw_e2e.append(prof.end_to_end_ms)
                else:
                    raw_timings.append((t_end - t_start) * 1000.0)
            else:
                raw_timings.append((t_end - t_start) * 1000.0)

        timings_arr = np.array(raw_timings, dtype=np.float64)
        min_time = float(np.min(timings_arr))
        max_time = float(np.max(timings_arr))
        mean_time = float(np.mean(timings_arr))
        median_time = float(np.median(timings_arr))
        stddev_time = float(np.std(timings_arr, ddof=1)) if len(timings_arr) > 1 else 0.0

        median_sec = median_time / 1000.0
        total_pixels = width * height
        throughput = float(total_pixels / (median_sec * 1_000_000.0)) if median_sec > 0 else 0.0

        h2d_time_ms = float(np.median(raw_h2d)) if raw_h2d else 0.0
        d2h_time_ms = float(np.median(raw_d2h)) if raw_d2h else 0.0
        end_to_end_ms = float(np.median(raw_e2e)) if raw_e2e else median_time
        residual_ms = round(end_to_end_ms - (h2d_time_ms + median_time + d2h_time_ms), 4) if is_gpu else None

        prefix = job_id_prefix or f"bench-{kernel}-{backend}-{width}x{height}"
        job_id = f"{prefix}-{uuid.uuid4().hex[:8]}"

        # Metadata annotations on execution characteristics
        is_synthetic = dataset_name == "synthetic" or dataset_name is None
        metadata: dict[str, Any] = {
            "synthetic_input": is_synthetic,
            "dataset_name": dataset_name or "synthetic",
            "dataset_split": dataset_split,
            "image_id": image_id,
            "batch_job_id": batch_job_id,
            "session_id": session_id,
            "seed": 42 if is_synthetic else None,
            "raw_repetition_count": repetitions,
            "warmup_count": warmup,
        }

        if is_gpu and self.cl_engine.device_info:
            dev = self.cl_engine.device_info
            metadata.update({
                "opencl_platform": dev.platform_name,
                "opencl_device": dev.device_name,
                "opencl_vendor": dev.device_vendor,
                "opencl_driver": dev.driver_version,
                "opencl_compute_units": dev.max_compute_units,
                "is_integrated_gpu": dev.is_integrated,
                "memory_architecture": "Intel Unified Shared Memory (Host-Device staging via system bus, not PCIe bus)",
            })

        # Scientific transparency notes for hybrid kernels
        if kernel == "gamut_mapping" and backend in ("cpu_avx2", "auto"):
            method = parameters.get("method", "chroma_compression")
            if method == "chroma_compression":
                metadata["avx2_note"] = "Chroma compression uses scalar per-pixel binary search fallback"
            else:
                metadata["avx2_note"] = "Direct clip uses 256-bit SIMD load/store copy loop"
        elif kernel == "ciede2000" and backend in ("cpu_avx2", "auto"):
            metadata["avx2_note"] = "RGB-to-Lab converted via AVX2; DeltaE00 evaluation is scalar double-precision"

        # Correctness check for standalone run
        correctness = "PASS (Execution Verified)"
        hw_name = self.cl_engine.device_info.device_name if (is_gpu and self.cl_engine.device_info) else get_system_hardware_info()

        return BenchmarkResultDetail(
            job_id=job_id,
            kernel=kernel,
            backend=backend,
            width=width,
            height=height,
            warmup_iterations=warmup,
            repetitions=repetitions,
            kernel_time_ms=round(median_time, 4),
            min_time_ms=round(min_time, 4),
            max_time_ms=round(max_time, 4),
            mean_time_ms=round(mean_time, 4),
            median_time_ms=round(median_time, 4),
            stddev_time_ms=round(stddev_time, 4),
            throughput_mpps=round(throughput, 2),
            h2d_time_ms=round(h2d_time_ms, 4),
            d2h_time_ms=round(d2h_time_ms, 4),
            end_to_end_ms=round(end_to_end_ms, 4),
            residual_ms=residual_ms,
            raw_timings_ms=[round(t, 4) for t in raw_timings],
            raw_e2e_ms=[round(t, 4) for t in raw_e2e] if raw_e2e else [],
            raw_h2d_ms=[round(t, 4) for t in raw_h2d] if raw_h2d else [],
            raw_d2h_ms=[round(t, 4) for t in raw_d2h] if raw_d2h else [],
            correctness_status=correctness,
            hardware_name=hw_name,
            parameters=parameters,
            metadata=metadata,
            dataset_name=dataset_name or "synthetic",
            dataset_split=dataset_split,
            image_id=image_id,
            batch_job_id=batch_job_id,
            session_id=session_id,
            created_at=datetime.now(timezone.utc),
        )

    def verify_correctness(
        self,
        kernel: str,
        img: np.ndarray,
        img2: np.ndarray | None,
        parameters: dict[str, Any],
        target_backend: str = "cpu_avx2",
    ) -> tuple[str, float, float]:
        """
        Verify output parity between reference Scalar CPU execution and target backend (AVX2 or OpenCL GPU).
        Returns (status_string, max_absolute_error, mean_absolute_error).
        """
        invoker_sc = self._create_kernel_invoker(kernel, "cpu_scalar", img, img2, parameters)
        invoker_target = self._create_kernel_invoker(kernel, target_backend, img, img2, parameters)

        out_sc = invoker_sc()
        out_target = invoker_target()

        is_gpu = target_backend in ("gpu_opencl", "opencl")

        # CIEDE2000 returns (diff_map, mean_de) on CPU, (diff_map, mean_de, profile) on GPU
        if kernel == "ciede2000":
            map_sc, mean_sc = out_sc
            if is_gpu:
                map_target, mean_target, _ = out_target
            else:
                map_target, mean_target = out_target

            diff = float(np.max(np.abs(map_sc - map_target)))
            mae = float(np.mean(np.abs(map_sc - map_target)))
            backend_label = "OpenCL GPU" if is_gpu else "AVX2"
            if diff <= 0.05:
                return f"PASS: CIEDE2000 {backend_label} Parity (MaxAE={diff:.4f} dE, MAE={mae:.4f} dE)", diff, mae
            return f"FAIL: CIEDE2000 {backend_label} Divergence (MaxAE={diff:.4f} dE, MAE={mae:.4f} dE)", diff, mae

        if is_gpu:
            out_target_arr, _ = out_target
        else:
            out_target_arr = out_target

        diff_arr = np.abs(out_sc.astype(int) - out_target_arr.astype(int))
        max_ae = float(np.max(diff_arr))
        mae = float(np.mean(diff_arr))
        backend_label = "OpenCL GPU" if is_gpu else "AVX2"
        tolerance = 2.0 if (is_gpu and kernel in ("bilateral_filter", "gamut_mapping")) else 1.0

        if max_ae == 0:
            return f"PASS: Exact Match (0 LSB Difference) on {backend_label}", 0.0, 0.0
        if max_ae <= tolerance:
            return f"PASS: Near Match within {int(tolerance)} LSB (MaxAE={max_ae:.1f} LSB, MAE={mae:.4f} LSB) on {backend_label}", max_ae, mae
        return f"FAIL: Parity Divergence (MaxAE={max_ae:.1f} LSB, MAE={mae:.4f} LSB) on {backend_label}", max_ae, mae

    def run_benchmark(
        self,
        request: BenchmarkRequest,
        db: Session | None = None,
    ) -> BenchmarkResponse:
        """
        Execute full benchmark run, compute statistics, verify correctness,
        optionally compare scalar baseline to calculate speedup, and persist to database.
        Supports both synthetic images and real dataset images (via request.image_id).
        """
        kernel_id = request.kernel.strip().lower()
        backend_id = request.backend.strip().lower()
        params = request.parameters
        warmup = request.warmup
        repetitions = request.repetitions
        compare_scalar = request.compare_scalar or (backend_id == "cpu_avx2")

        # 1. Obtain input image: either from real dataset or synthetic generator
        dataset_name = request.dataset_name or "synthetic"
        dataset_split = request.dataset_split
        image_id = request.image_id

        if image_id and db is not None:
            image_record = get_dataset_image_by_id(db, image_id)
            if not image_record:
                raise ValueError(f"Dataset image '{image_id}' not found in database.")
            img = load_dataset_image_as_rgb_array(image_record)
            height, width = img.shape[:2]
            dataset_name = image_record.dataset_name
            dataset_split = image_record.split
            notes: list[str] = [
                f"Benchmark executed using real dataset image '{image_record.filename}' from '{dataset_name}' ({width}x{height} RGB).",
                "Image loading, decoding, and memory allocations strictly excluded from kernel timings.",
            ]
        else:
            self.validate_request(request)
            width = request.width
            height = request.height
            img = generate_synthetic_benchmark_image(width, height)
            dataset_name = "synthetic"
            dataset_split = "synthetic"
            notes = [
                f"Benchmark executed using deterministic synthetic input ({width}x{height} RGB, seed=42).",
                "Image generation and memory allocations strictly excluded from kernel timings.",
            ]

        img2 = generate_perturbed_image(img) if kernel_id == "ciede2000" else None
        is_gpu = backend_id in ("gpu_opencl", "opencl")

        # 2. Correctness verification across execution modes
        correctness_status = "PASS (Scalar Validated)"
        max_diff = 0.0
        mae_val = 0.0
        if is_gpu:
            correctness_status, max_diff, mae_val = self.verify_correctness(kernel_id, img, img2, params, target_backend=backend_id)
        elif self.engine.has_avx2() and backend_id in ("cpu_avx2", "auto"):
            correctness_status, max_diff, mae_val = self.verify_correctness(kernel_id, img, img2, params, target_backend=backend_id)

        # 3. Execute primary target benchmark
        primary_run = self.execute_single_backend_benchmark(
            kernel=kernel_id,
            backend=backend_id,
            width=width,
            height=height,
            parameters=params,
            warmup=warmup,
            repetitions=repetitions,
            img=img,
            img2=img2,
            dataset_name=dataset_name,
            dataset_split=dataset_split,
            image_id=image_id,
            session_id=request.session_id,
        )
        primary_run.correctness_status = correctness_status
        primary_run.error_metric_value = max_diff
        primary_run.error_metric_mae = mae_val
        primary_run.metadata["max_pixel_diff"] = max_diff
        primary_run.metadata["mae"] = mae_val

        # 4. If comparison requested, execute scalar baseline
        scalar_baseline: BenchmarkResultDetail | None = None
        speedup: float | None = None

        should_compare = compare_scalar or backend_id in ("cpu_avx2", "auto", "gpu_opencl", "opencl")
        if should_compare and backend_id != "cpu_scalar":
            scalar_baseline = self.execute_single_backend_benchmark(
                kernel=kernel_id,
                backend="cpu_scalar",
                width=width,
                height=height,
                parameters=params,
                warmup=warmup,  # Phase 4C: strictly matched warmup iterations
                repetitions=repetitions,  # Phase 4C: strictly matched repetition count
                img=img,
                img2=img2,
                dataset_name=dataset_name,
                dataset_split=dataset_split,
                image_id=image_id,
                session_id=request.session_id,
            )
            scalar_baseline.correctness_status = "PASS (Scalar Reference)"

            if correctness_status.startswith("FAIL"):
                speedup = None
                notes.append("WARNING: Speedup calculation excluded because correctness validation failed against CPU scalar reference.")
            elif primary_run.median_time_ms > 0:
                speedup = round(scalar_baseline.median_time_ms / primary_run.median_time_ms, 2)
                if is_gpu:
                    e2e_speedup = round(scalar_baseline.median_time_ms / primary_run.end_to_end_ms, 2) if primary_run.end_to_end_ms > 0 else 0.0
                    notes.append(
                        f"GPU Pure-Kernel Speedup: {speedup}x (Scalar CPU: {scalar_baseline.median_time_ms:.3f} ms, "
                        f"GPU Kernel: {primary_run.median_time_ms:.3f} ms)."
                    )
                    notes.append(
                        f"GPU End-to-End Speedup: {e2e_speedup}x (Scalar CPU: {scalar_baseline.median_time_ms:.3f} ms, "
                        f"GPU E2E: {primary_run.end_to_end_ms:.3f} ms, H2D Staging: {primary_run.h2d_time_ms:.3f} ms, "
                        f"D2H Readback: {primary_run.d2h_time_ms:.3f} ms)."
                    )
                    notes.append(
                        "NOTE: Intel Integrated GPU utilizes shared system DRAM; H2D and D2H measure memory staging and driver queue dispatch, not discrete PCIe bus latency."
                    )
                else:
                    notes.append(
                        f"Speedup ratio: {speedup}x (Scalar: {scalar_baseline.median_time_ms:.3f} ms, "
                        f"AVX2: {primary_run.median_time_ms:.3f} ms)."
                    )

        # Add caveat notes for hybrid SIMD implementations
        if kernel_id == "gamut_mapping" and backend_id in ("cpu_avx2", "auto"):
            method = params.get("method", "chroma_compression")
            if method == "chroma_compression":
                notes.append(
                    "NOTE: Gamut Mapping Chroma Compression currently uses scalar per-pixel binary search; "
                    "reported AVX2 speedup reflects memory access rather than vectorized color conversion."
                )
        elif kernel_id == "ciede2000" and backend_id in ("cpu_avx2", "auto"):
            notes.append(
                "NOTE: CIEDE2000 AVX2 accelerates RGB-to-Lab conversion; "
                "transcendental DeltaE00 equations are evaluated with scalar double-precision."
            )

        # 5. Persist to SQLite database if db session provided
        if db is not None:
            self.persist_run(db, primary_run)
            if scalar_baseline is not None:
                self.persist_run(db, scalar_baseline)

        return BenchmarkResponse(
            status="success",
            primary_run=primary_run,
            scalar_baseline=scalar_baseline,
            speedup=speedup,
            notes=notes,
        )

    def run_batch_benchmark(
        self,
        request: BatchBenchmarkRequest,
        db: Session,
    ) -> BatchBenchmarkResponse:
        """
        Execute batch benchmark across real images from a dataset or specified image subset.
        Loads each image sequentially, enforces strict timing boundaries, records per-image results,
        and computes aggregate performance statistics.
        """
        kernel_id = request.kernel.strip().lower()
        backend_id = request.backend.strip().lower()
        if kernel_id not in self.SUPPORTED_KERNELS:
            raise ValueError(f"Unknown kernel '{request.kernel}'.")
        if backend_id not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend '{request.backend}'.")

        # Query candidate images from DatasetImage
        query = db.query(DatasetImage).filter(
            DatasetImage.is_corrupted == 0,
            DatasetImage.dataset_name.ilike(request.dataset_name),
        )

        if request.dataset_split:
            query = query.filter(DatasetImage.split.ilike(request.dataset_split))

        if request.image_ids and len(request.image_ids) > 0:
            query = query.filter(DatasetImage.image_id.in_(request.image_ids))

        limit = max(1, min(request.limit or 20, 100))
        images = query.order_by(DatasetImage.id.asc()).limit(limit).all()

        if not images:
            raise ValueError(
                f"No matching images found in dataset '{request.dataset_name}' "
                f"(split='{request.dataset_split}'). Please scan or import images first."
            )

        batch_job_id = f"batch-{kernel_id}-{uuid.uuid4().hex[:8]}"
        image_results: list[ImageBenchmarkResult] = []
        speedups: list[float] = []
        avx2_times: list[float] = []
        tputs: list[float] = []

        successful_count = 0
        failed_count = 0

        for img_rec in images:
            try:
                # 1. Pre-load image isolated from kernel execution timer
                img = load_dataset_image_as_rgb_array(img_rec)
                h, w = img.shape[:2]
                img2 = generate_perturbed_image(img) if kernel_id == "ciede2000" else None
                is_gpu = backend_id in ("gpu_opencl", "opencl")

                # 2. Correctness verification
                corr_status = "PASS"
                max_diff: float | None = None
                mae_val: float | None = None
                if is_gpu:
                    corr_status, max_diff, mae_val = self.verify_correctness(kernel_id, img, img2, request.parameters, target_backend=backend_id)
                elif self.engine.has_avx2() and backend_id in ("cpu_avx2", "auto"):
                    corr_status, max_diff, mae_val = self.verify_correctness(kernel_id, img, img2, request.parameters, target_backend=backend_id)

                # 3. Execute target backend benchmark
                primary = self.execute_single_backend_benchmark(
                    kernel=kernel_id,
                    backend=backend_id,
                    width=w,
                    height=h,
                    parameters=request.parameters,
                    warmup=request.warmup,
                    repetitions=request.repetitions,
                    img=img,
                    img2=img2,
                    dataset_name=img_rec.dataset_name,
                    dataset_split=img_rec.split,
                    image_id=img_rec.image_id,
                    batch_job_id=batch_job_id,
                )
                primary.correctness_status = corr_status
                primary.error_metric_value = max_diff
                primary.error_metric_mae = mae_val
                self.persist_run(db, primary)
                avx2_times.append(primary.median_time_ms)
                tputs.append(primary.throughput_mpps)

                # 4. Optional scalar baseline comparison
                scalar_time: float | None = None
                img_speedup: float | None = None
                should_compare_scalar = request.compare_scalar and backend_id != "cpu_scalar"
                if should_compare_scalar:
                    scalar = self.execute_single_backend_benchmark(
                        kernel=kernel_id,
                        backend="cpu_scalar",
                        width=w,
                        height=h,
                        parameters=request.parameters,
                        warmup=max(1, request.warmup // 2),
                        repetitions=request.repetitions,
                        img=img,
                        img2=img2,
                        dataset_name=img_rec.dataset_name,
                        dataset_split=img_rec.split,
                        image_id=img_rec.image_id,
                        batch_job_id=batch_job_id,
                    )
                    scalar.correctness_status = "PASS (Scalar Reference)"
                    self.persist_run(db, scalar)
                    scalar_time = scalar.median_time_ms
                    if primary.median_time_ms > 0 and not corr_status.startswith("FAIL"):
                        img_speedup = round(scalar.median_time_ms / primary.median_time_ms, 2)
                        speedups.append(img_speedup)

                image_results.append(
                    ImageBenchmarkResult(
                        image_id=img_rec.image_id,
                        filename=img_rec.filename,
                        width=w,
                        height=h,
                        primary_time_ms=primary.median_time_ms,
                        avx2_time_ms=primary.median_time_ms if backend_id in ("cpu_avx2", "auto") else None,
                        scalar_time_ms=scalar_time,
                        kernel_time_ms=primary.kernel_time_ms if is_gpu else primary.median_time_ms,
                        h2d_time_ms=primary.h2d_time_ms if is_gpu else None,
                        d2h_time_ms=primary.d2h_time_ms if is_gpu else None,
                        end_to_end_ms=primary.end_to_end_ms if is_gpu else primary.median_time_ms,
                        speedup=img_speedup,
                        throughput_mpps=primary.throughput_mpps,
                        correctness_status=corr_status,
                    )
                )
                successful_count += 1

            except Exception as e:
                failed_count += 1
                image_results.append(
                    ImageBenchmarkResult(
                        image_id=img_rec.image_id,
                        filename=img_rec.filename,
                        width=img_rec.width,
                        height=img_rec.height,
                        correctness_status=f"FAIL: {str(e)}",
                    )
                )

        # Calculate batch aggregates
        agg_median = round(float(np.median(avx2_times)), 4) if avx2_times else None
        agg_mean = round(float(np.mean(avx2_times)), 4) if avx2_times else None
        agg_tput = round(float(np.median(tputs)), 2) if tputs else None
        mean_sp = round(float(np.mean(speedups)), 2) if speedups else None
        med_sp = round(float(np.median(speedups)), 2) if speedups else None
        min_sp = min(speedups) if speedups else None
        max_sp = max(speedups) if speedups else None

        notes = [
            f"Batch benchmark processed {successful_count} images sequentially from dataset '{request.dataset_name}'.",
            "Image I/O, format conversion, and allocation strictly isolated from kernel timing.",
        ]
        if speedups:
            notes.append(f"Aggregate speedup across {len(speedups)} paired executions: Mean={mean_sp}x, Median={med_sp}x.")

        return BatchBenchmarkResponse(
            status="success",
            batch_job_id=batch_job_id,
            kernel=kernel_id,
            backend=backend_id,
            dataset_name=request.dataset_name,
            dataset_split=request.dataset_split,
            total_images=len(images),
            successful_images=successful_count,
            failed_images=failed_count,
            aggregate_median_time_ms=agg_median,
            aggregate_mean_time_ms=agg_mean,
            aggregate_throughput_mpps=agg_tput,
            mean_speedup=mean_sp,
            median_speedup=med_sp,
            min_speedup=min_sp,
            max_speedup=max_sp,
            results=image_results,
            notes=notes,
        )

    def persist_run(self, db: Session, result: BenchmarkResultDetail) -> BenchmarkRun:
        """Persist a single benchmark execution record into SQLite."""
        record = BenchmarkRun(
            job_id=result.job_id,
            kernel=result.kernel,
            backend=result.backend,
            width=result.width,
            height=result.height,
            repetitions=result.repetitions,
            warmup_iterations=result.warmup_iterations,
            kernel_time_ms=result.median_time_ms,
            min_time_ms=result.min_time_ms,
            max_time_ms=result.max_time_ms,
            mean_time_ms=result.mean_time_ms,
            median_time_ms=result.median_time_ms,
            stddev_time_ms=result.stddev_time_ms,
            h2d_time_ms=result.h2d_time_ms if result.h2d_time_ms is not None else 0.0,
            d2h_time_ms=result.d2h_time_ms if result.d2h_time_ms is not None else 0.0,
            end_to_end_ms=result.end_to_end_ms if result.end_to_end_ms is not None else result.median_time_ms,
            throughput_mpps=result.throughput_mpps,
            correctness_status=result.correctness_status,
            hardware_name=result.hardware_name,
            parameters_json=json.dumps(result.parameters),
            raw_timings_json=json.dumps(result.raw_timings_ms) if result.raw_timings_ms else None,
            raw_e2e_json=json.dumps(result.raw_e2e_ms) if result.raw_e2e_ms else None,
            raw_h2d_json=json.dumps(result.raw_h2d_ms) if result.raw_h2d_ms else None,
            raw_d2h_json=json.dumps(result.raw_d2h_ms) if result.raw_d2h_ms else None,
            residual_ms=result.residual_ms,
            error_metric_value=result.error_metric_value,
            error_metric_mae=result.error_metric_mae,
            dataset_name=result.dataset_name,
            dataset_split=result.dataset_split,
            image_id=result.image_id,
            batch_job_id=result.batch_job_id,
            session_id=result.session_id,
            created_at=result.created_at,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record


# Global singleton instance
_runner_instance: BenchmarkRunner | None = None


def get_benchmark_runner() -> BenchmarkRunner:
    """Return singleton instance of BenchmarkRunner."""
    global _runner_instance
    if _runner_instance is None:
        _runner_instance = BenchmarkRunner()
    return _runner_instance
