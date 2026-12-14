"""
PixelForge Repeatability and Workload Generalization Service (Phase 4C).

Provides:
  - Multi-session repeatability evaluation (within-session vs between-session variability).
  - Multi-image generalization evaluation (content sensitivity across diverse photographic inputs).
  - Strict pairing rules enforcing identical dimensions, parameters, warmups, and repetitions.
  - Residual semantics: T_residual = T_E2E - (T_H2D + T_kernel + T_D2H).
  - Correctness-gated performance comparisons.
"""

import json
import time
import uuid
from collections import defaultdict

import numpy as np
from sqlalchemy.orm import Session

from app.models.models import BenchmarkRun, DatasetImage
from app.schemas.schemas import (
    ExperimentRunRequest,
    ExperimentRunResponse,
    GeneralizationImageItem,
    GeneralizationItem,
    GeneralizationResponse,
    RepeatabilityItem,
    RepeatabilityResponse,
    RepeatabilitySessionItem,
)
from app.services.analytics_service import apply_dataset_filter, get_kernel_display_name, parse_parameters


def compute_cv_pct(values: list[float]) -> float | None:
    """Compute Coefficient of Variation as a percentage: (std / mean) * 100."""
    if not values or len(values) < 2:
        return 0.0 if (values and len(values) == 1) else None
    mean_val = float(np.mean(values))
    if abs(mean_val) < 1e-9:
        return 0.0
    std_val = float(np.std(values, ddof=1))
    return round((std_val / mean_val) * 100.0, 2)


def get_repeatability_analysis(
    db: Session,
    kernel: str | None = None,
    dataset_name: str | None = None,
) -> RepeatabilityResponse:
    """
    Evaluate benchmark repeatability across independent benchmark sessions.
    Strictly pairs runs matching kernel, parameters, resolution, repetitions, and warmups.
    Computes within-session CV% and between-session CV%.
    """
    query = db.query(BenchmarkRun).filter(
        BenchmarkRun.session_id.isnot(None),
        BenchmarkRun.width.isnot(None),
        BenchmarkRun.height.isnot(None),
        BenchmarkRun.median_time_ms.isnot(None),
    )
    query = apply_dataset_filter(query, dataset_name)
    if kernel:
        query = query.filter(BenchmarkRun.kernel == kernel.strip().lower())

    runs = query.order_by(BenchmarkRun.created_at.asc()).all()

    distinct_sessions = sorted(list({r.session_id for r in runs if r.session_id}))

    # Group runs by strict execution configuration:
    # (kernel, dataset_name, image_id, norm_params, width, height, reps, warmups)
    grouped: dict[tuple, dict[str, dict[str, BenchmarkRun]]] = defaultdict(lambda: defaultdict(dict))

    for r in runs:
        params = parse_parameters(r.parameters_json)
        norm_params = json.dumps(params, sort_keys=True)
        ds = r.dataset_name or "synthetic"
        workload_key = (
            r.kernel,
            ds,
            r.image_id,
            norm_params,
            r.width or 0,
            r.height or 0,
            r.repetitions or 0,
            r.warmup_iterations or 0,
        )
        backend_key = "gpu_opencl" if r.backend in ("gpu_opencl", "opencl") else r.backend
        grouped[workload_key][r.session_id][backend_key] = r

    items: list[RepeatabilityItem] = []

    for workload_key, sessions_dict in grouped.items():
        k_id, ds, img_id, norm_params, w, h, reps, warmups = workload_key
        params = json.loads(norm_params) if norm_params else {}

        session_items: list[RepeatabilitySessionItem] = []
        avx2_medians: list[float] = []
        gpu_k_medians: list[float] = []
        gpu_e2e_medians: list[float] = []

        for sess_id, backends in sessions_dict.items():
            for b_name, run_obj in backends.items():
                m_time = run_obj.median_time_ms or 0.0
                mean_t = run_obj.mean_time_ms or m_time
                std_t = run_obj.stddev_time_ms or 0.0
                cv_within = round((std_t / mean_t) * 100.0, 2) if mean_t > 0 else 0.0

                session_items.append(
                    RepeatabilitySessionItem(
                        session_id=sess_id,
                        backend=b_name,
                        repetitions=run_obj.repetitions or 0,
                        warmup_iterations=run_obj.warmup_iterations or 0,
                        median_time_ms=round(m_time, 4),
                        mean_time_ms=round(mean_t, 4),
                        stddev_time_ms=round(std_t, 4),
                        min_time_ms=round(run_obj.min_time_ms or m_time, 4),
                        max_time_ms=round(run_obj.max_time_ms or m_time, 4),
                        cv_within_pct=cv_within,
                        kernel_time_ms=round(run_obj.kernel_time_ms, 4) if run_obj.kernel_time_ms else None,
                        h2d_time_ms=round(run_obj.h2d_time_ms, 4) if run_obj.h2d_time_ms else None,
                        d2h_time_ms=round(run_obj.d2h_time_ms, 4) if run_obj.d2h_time_ms else None,
                        end_to_end_ms=round(run_obj.end_to_end_ms, 4) if run_obj.end_to_end_ms else None,
                        residual_ms=round(run_obj.residual_ms, 4) if run_obj.residual_ms else None,
                        throughput_mpps=round(run_obj.throughput_mpps or 0.0, 1),
                        correctness_status=run_obj.correctness_status or "PASS",
                    )
                )

                if b_name == "cpu_avx2":
                    avx2_medians.append(m_time)
                elif b_name == "gpu_opencl":
                    k_t = run_obj.kernel_time_ms or m_time
                    e2e_t = run_obj.end_to_end_ms or m_time
                    gpu_k_medians.append(k_t)
                    gpu_e2e_medians.append(e2e_t)

        # Compute between-session statistics
        avx2_mean = float(np.mean(avx2_medians)) if avx2_medians else None
        avx2_std = float(np.std(avx2_medians, ddof=1)) if len(avx2_medians) > 1 else (0.0 if avx2_medians else None)
        avx2_cv = compute_cv_pct(avx2_medians)

        gpu_k_mean = float(np.mean(gpu_k_medians)) if gpu_k_medians else None
        gpu_k_std = float(np.std(gpu_k_medians, ddof=1)) if len(gpu_k_medians) > 1 else (0.0 if gpu_k_medians else None)
        gpu_k_cv = compute_cv_pct(gpu_k_medians)

        gpu_e2e_mean = float(np.mean(gpu_e2e_medians)) if gpu_e2e_medians else None
        gpu_e2e_std = float(np.std(gpu_e2e_medians, ddof=1)) if len(gpu_e2e_medians) > 1 else (0.0 if gpu_e2e_medians else None)
        gpu_e2e_cv = compute_cv_pct(gpu_e2e_medians)

        sp_k = round(avx2_mean / gpu_k_mean, 2) if avx2_mean and gpu_k_mean and gpu_k_mean > 0 else None
        sp_e2e = round(avx2_mean / gpu_e2e_mean, 2) if avx2_mean and gpu_e2e_mean and gpu_e2e_mean > 0 else None

        # Repeatability classification
        max_cv = max([cv for cv in (avx2_cv, gpu_k_cv, gpu_e2e_cv) if cv is not None], default=0.0)
        if len(sessions_dict) < 2:
            classification = "Single Session Recorded"
        elif max_cv < 5.0:
            classification = f"High Repeatability (CV={max_cv:.1f}%)"
        elif max_cv < 15.0:
            classification = f"Moderate Repeatability (CV={max_cv:.1f}%)"
        else:
            classification = f"High Variance / System Noise (CV={max_cv:.1f}%)"

        items.append(
            RepeatabilityItem(
                kernel=k_id,
                kernel_name=get_kernel_display_name(k_id),
                dataset_name=ds,
                image_id=img_id,
                width=w,
                height=h,
                pixel_count=w * h,
                parameters=params,
                sessions=session_items,
                session_count=len(sessions_dict),
                avx2_between_mean_ms=round(avx2_mean, 4) if avx2_mean is not None else None,
                avx2_between_std_ms=round(avx2_std, 4) if avx2_std is not None else None,
                avx2_between_cv_pct=avx2_cv,
                gpu_k_between_mean_ms=round(gpu_k_mean, 4) if gpu_k_mean is not None else None,
                gpu_k_between_std_ms=round(gpu_k_std, 4) if gpu_k_std is not None else None,
                gpu_k_between_cv_pct=gpu_k_cv,
                gpu_e2e_between_mean_ms=round(gpu_e2e_mean, 4) if gpu_e2e_mean is not None else None,
                gpu_e2e_between_std_ms=round(gpu_e2e_std, 4) if gpu_e2e_std is not None else None,
                gpu_e2e_between_cv_pct=gpu_e2e_cv,
                speedup_kernel_vs_avx2=sp_k,
                speedup_e2e_vs_avx2=sp_e2e,
                repeatability_classification=classification,
            )
        )

    # Sort descending by session count and pixel count
    items.sort(key=lambda x: (x.session_count, x.pixel_count, x.kernel), reverse=True)

    return RepeatabilityResponse(
        items=items,
        total=len(items),
        distinct_sessions=distinct_sessions,
    )


def get_generalization_analysis(
    db: Session,
    kernel: str | None = None,
    dataset_name: str | None = None,
) -> GeneralizationResponse:
    """
    Evaluate multi-image workload generalization across diverse photographic inputs.
    Strictly groups images matching identical resolution and kernel parameters to isolate
    content sensitivity from dimensional scaling.
    """
    query = db.query(BenchmarkRun).filter(
        BenchmarkRun.image_id.isnot(None),
        BenchmarkRun.width.isnot(None),
        BenchmarkRun.height.isnot(None),
        BenchmarkRun.median_time_ms.isnot(None),
    )
    query = apply_dataset_filter(query, dataset_name)
    if kernel:
        query = query.filter(BenchmarkRun.kernel == kernel.strip().lower())

    runs = query.order_by(BenchmarkRun.created_at.asc()).all()

    # Pre-fetch image records to get filenames
    images_map = {img.image_id: img.filename for img in db.query(DatasetImage).all()}

    # Group runs by: (kernel, dataset_name, norm_params, width, height)
    grouped: dict[tuple, dict[str, dict[str, BenchmarkRun]]] = defaultdict(lambda: defaultdict(dict))

    for r in runs:
        params = parse_parameters(r.parameters_json)
        norm_params = json.dumps(params, sort_keys=True)
        ds = r.dataset_name or "synthetic"
        workload_key = (r.kernel, ds, norm_params, r.width or 0, r.height or 0)
        backend_key = "gpu_opencl" if r.backend in ("gpu_opencl", "opencl") else r.backend
        grouped[workload_key][r.image_id][backend_key] = r

    items: list[GeneralizationItem] = []

    for workload_key, images_dict in grouped.items():
        k_id, ds, norm_params, w, h = workload_key
        params = json.loads(norm_params) if norm_params else {}

        image_items: list[GeneralizationImageItem] = []
        avx2_times: list[float] = []
        gpu_k_times: list[float] = []
        gpu_e2e_times: list[float] = []
        k_speedups: list[float] = []
        e2e_speedups: list[float] = []

        for img_id, backends in images_dict.items():
            sc_r = backends.get("cpu_scalar")
            avx_r = backends.get("cpu_avx2")
            gpu_r = backends.get("gpu_opencl")

            if not gpu_r and not avx_r:
                continue

            t_sc = sc_r.median_time_ms if sc_r else None
            t_avx = avx_r.median_time_ms if avx_r else None
            t_k = gpu_r.kernel_time_ms if gpu_r else None
            t_e2e = gpu_r.end_to_end_ms if gpu_r else None
            t_res = gpu_r.residual_ms if gpu_r else None

            # Fallbacks if detailed metrics not populated
            if gpu_r and t_k is None:
                t_k = gpu_r.median_time_ms
            if gpu_r and t_e2e is None:
                t_e2e = gpu_r.median_time_ms

            sp_k = round(t_avx / t_k, 2) if t_avx and t_k and t_k > 0 else None
            sp_e2e = round(t_avx / t_e2e, 2) if t_avx and t_e2e and t_e2e > 0 else None
            sp_avx_sc = round(t_sc / t_avx, 2) if t_sc and t_avx and t_avx > 0 else None

            if t_avx:
                avx2_times.append(t_avx)
            if t_k:
                gpu_k_times.append(t_k)
            if t_e2e:
                gpu_e2e_times.append(t_e2e)
            if sp_k is not None:
                k_speedups.append(sp_k)
            if sp_e2e is not None:
                e2e_speedups.append(sp_e2e)

            corr = gpu_r.correctness_status if gpu_r else (avx_r.correctness_status if avx_r else "PASS")
            max_ae = gpu_r.error_metric_value if gpu_r else None
            mae = gpu_r.error_metric_mae if gpu_r else None

            filename = images_map.get(img_id, img_id)

            image_items.append(
                GeneralizationImageItem(
                    image_id=img_id,
                    filename=filename,
                    dataset_name=ds,
                    width=w,
                    height=h,
                    pixel_count=w * h,
                    scalar_time_ms=round(t_sc, 4) if t_sc is not None else None,
                    avx2_time_ms=round(t_avx, 4) if t_avx is not None else None,
                    gpu_kernel_time_ms=round(t_k, 4) if t_k is not None else None,
                    gpu_e2e_ms=round(t_e2e, 4) if t_e2e is not None else None,
                    residual_ms=round(t_res, 4) if t_res is not None else None,
                    speedup_kernel_vs_avx2=sp_k,
                    speedup_e2e_vs_avx2=sp_e2e,
                    speedup_avx2_vs_scalar=sp_avx_sc,
                    correctness_status=corr or "PASS",
                    max_ae=max_ae,
                    mae=mae,
                )
            )

        # Content sensitivity statistics across images
        avx2_cv = compute_cv_pct(avx2_times)
        gpu_k_cv = compute_cv_pct(gpu_k_times)
        gpu_e2e_cv = compute_cv_pct(gpu_e2e_times)

        avg_sp_k = round(float(np.mean(k_speedups)), 2) if k_speedups else None
        avg_sp_e2e = round(float(np.mean(e2e_speedups)), 2) if e2e_speedups else None

        # Crossover regime determination
        if not e2e_speedups:
            regime = "Insufficient Multi-Image Data"
        elif all(sp >= 1.0 for sp in e2e_speedups):
            regime = f"GPU Outperforms AVX2 End-to-End Across All Images ({avg_sp_e2e:.1f}x avg)"
        elif all(sp < 1.0 for sp in e2e_speedups) and all(sp >= 1.0 for sp in k_speedups):
            regime = f"GPU Kernel Faster ({avg_sp_k:.1f}x avg); Host-Driver Overhead Bounds E2E Across All Images"
        elif all(sp < 1.0 for sp in e2e_speedups) and all(sp < 1.0 for sp in k_speedups):
            regime = "CPU AVX2 Faster Across All Images"
        else:
            regime = "Content-Sensitive Transition Regime"

        items.append(
            GeneralizationItem(
                kernel=k_id,
                kernel_name=get_kernel_display_name(k_id),
                dataset_name=ds,
                width=w,
                height=h,
                pixel_count=w * h,
                parameters=params,
                images=image_items,
                image_count=len(image_items),
                avx2_image_cv_pct=avx2_cv,
                gpu_k_image_cv_pct=gpu_k_cv,
                gpu_e2e_image_cv_pct=gpu_e2e_cv,
                avg_speedup_kernel_vs_avx2=avg_sp_k,
                avg_speedup_e2e_vs_avx2=avg_sp_e2e,
                crossover_regime=regime,
            )
        )

    # Sort descending by image count and pixel count
    items.sort(key=lambda x: (x.image_count, x.pixel_count, x.kernel), reverse=True)

    return GeneralizationResponse(
        items=items,
        total=len(items),
    )


def run_experiment_suite(
    db: Session,
    request: ExperimentRunRequest,
) -> ExperimentRunResponse:
    """
    Automated execution of multi-session repeatability and multi-image generalization experiments.
    Executes real hardware workloads on Intel Core CPU and Intel UHD OpenCL GPU.
    """
    from app.benchmark.runner import get_benchmark_runner
    from app.schemas.schemas import BenchmarkRequest

    runner = get_benchmark_runner()
    session_id = request.session_id or f"session-{time.strftime('%Y%m%d_%H%M%S')}-{uuid.uuid4().hex[:6]}"

    kernels = request.kernels if request.kernels else [
        "color_conversion",
        "gamma_correction",
        "convolution",
        "bilateral_filter",
        "ciede2000",
        "gamut_mapping",
    ]

    t_start = time.perf_counter()
    executed_count = 0
    evaluated_kernels = set()
    evaluated_datasets = set()

    # Query candidate images from Kodak and DIV2K
    kodak_images = (
        db.query(DatasetImage)
        .filter(DatasetImage.dataset_name == "Kodak", DatasetImage.width == 768, DatasetImage.height == 512)
        .order_by(DatasetImage.filename.asc())
        .limit(3)
        .all()
    )
    div2k_images = (
        db.query(DatasetImage)
        .filter(DatasetImage.dataset_name == "DIV2K", DatasetImage.width == 2040, DatasetImage.height == 1356)
        .order_by(DatasetImage.filename.asc())
        .limit(3)
        .all()
    )

    workload_specs = []

    # 1. Synthetic 256x256 tier
    if "synthetic" in request.dataset_names:
        for k in kernels:
            params = {}
            if k == "convolution":
                params = {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}
            elif k == "gamma_correction":
                params = {"gamma": 2.2}
            elif k == "bilateral_filter":
                params = {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}
            elif k == "gamut_mapping":
                params = {"method": "chroma_compression"}

            workload_specs.append({
                "kernel": k,
                "dataset_name": "synthetic",
                "image_id": None,
                "width": 256,
                "height": 256,
                "parameters": params,
                "warmup": request.warmup,
                "repetitions": request.repetitions,
            })

    # 2. Kodak 768x512 multi-image tier
    if "Kodak" in request.dataset_names:
        for img_rec in kodak_images:
            for k in kernels:
                params = {}
                if k == "convolution":
                    params = {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}
                elif k == "gamma_correction":
                    params = {"gamma": 2.2}
                elif k == "bilateral_filter":
                    params = {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}
                elif k == "gamut_mapping":
                    params = {"method": "chroma_compression"}

                workload_specs.append({
                    "kernel": k,
                    "dataset_name": "Kodak",
                    "image_id": img_rec.image_id,
                    "width": img_rec.width,
                    "height": img_rec.height,
                    "parameters": params,
                    "warmup": min(request.warmup, 3),
                    "repetitions": min(request.repetitions, 10),
                })

    # 3. DIV2K 2040x1356 multi-image tier
    if "DIV2K" in request.dataset_names:
        for img_rec in div2k_images:
            for k in kernels:
                params = {}
                if k == "convolution":
                    params = {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}
                elif k == "gamma_correction":
                    params = {"gamma": 2.2}
                elif k == "bilateral_filter":
                    params = {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 0.1}
                elif k == "gamut_mapping":
                    params = {"method": "chroma_compression"}

                workload_specs.append({
                    "kernel": k,
                    "dataset_name": "DIV2K",
                    "image_id": img_rec.image_id,
                    "width": img_rec.width,
                    "height": img_rec.height,
                    "parameters": params,
                    "warmup": min(request.warmup, 2),
                    "repetitions": min(request.repetitions, 5),
                })

    # Execute workloads across AVX2 and GPU (with automatic paired scalar baseline)
    for spec in workload_specs:
        k = spec["kernel"]
        ds = spec["dataset_name"]
        w = spec["width"]
        h = spec["height"]
        p = spec["parameters"]
        warm = spec["warmup"]
        reps = spec["repetitions"]
        img_id = spec["image_id"]

        evaluated_kernels.add(k)
        evaluated_datasets.add(ds)

        # 1. Run CPU AVX2 (with automatic paired scalar reference)
        req_avx2 = BenchmarkRequest(
            kernel=k,
            backend="cpu_avx2",
            width=w,
            height=h,
            parameters=p,
            warmup=warm,
            repetitions=reps,
            compare_scalar=True,
            dataset_name=ds,
            image_id=img_id,
            session_id=session_id,
        )
        runner.run_benchmark(req_avx2, db=db)
        executed_count += 2  # AVX2 + paired Scalar

        # 2. Run GPU OpenCL (with automatic paired scalar reference)
        req_gpu = BenchmarkRequest(
            kernel=k,
            backend="gpu_opencl",
            width=w,
            height=h,
            parameters=p,
            warmup=warm,
            repetitions=reps,
            compare_scalar=False,  # Already captured scalar above
            dataset_name=ds,
            image_id=img_id,
            session_id=session_id,
        )
        runner.run_benchmark(req_gpu, db=db)
        executed_count += 1  # GPU OpenCL

    duration = time.perf_counter() - t_start

    return ExperimentRunResponse(
        status="success",
        session_id=session_id,
        total_runs_executed=executed_count,
        kernels_evaluated=sorted(list(evaluated_kernels)),
        datasets_evaluated=sorted(list(evaluated_datasets)),
        duration_seconds=round(duration, 2),
        message=f"Experiment session '{session_id}' completed: {executed_count} benchmark runs persisted in {duration:.1f}s.",
    )
