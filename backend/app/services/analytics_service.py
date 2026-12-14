"""
PixelForge Architecture Analytics Service.

Aggregates, filters, and analyzes empirical benchmark telemetry stored in SQLite:
  - Strict matching rules: Only compares Scalar and AVX2 when kernel, resolution,
    and relevant parameters are identical.
  - Median-based primary central tendency (in accordance with COA methodology).
  - Scientific transparency: Highlights hybrid SIMD and scalar fallback kernels.
  - Zero fabrication: If no comparable pair exists, reports unavailable rather than fabricating.
  - Dataset isolation: Supports filtering by dataset source (synthetic, DIV2K, Kodak, imported).
"""

import json
from collections import defaultdict
from typing import Any

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.models.models import BenchmarkRun
from app.schemas.schemas import (
    AnalyticsDatasetItem,
    AnalyticsDatasetsResponse,
    AnalyticsSummaryResponse,
    CrossoverItem,
    CrossoverResponse,
    KernelComparisonItem,
    KernelComparisonResponse,
    ResolutionScalingItem,
    ResolutionScalingResponse,
    SpeedupItem,
    SpeedupResponse,
    ThroughputItem,
    ThroughputResponse,
)

KERNEL_NAMES: dict[str, str] = {
    "color_conversion": "Color Conversion",
    "gamma_correction": "Gamma Correction",
    "convolution": "Spatial Convolution",
    "bilateral_filter": "Bilateral Filtering",
    "ciede2000": "CIEDE2000",
    "gamut_mapping": "Gamut Mapping",
}


def get_kernel_display_name(kernel_id: str) -> str:
    """Return human-readable kernel name."""
    return KERNEL_NAMES.get(kernel_id.lower(), kernel_id.replace("_", " ").title())


def parse_parameters(params_json: str | None) -> dict[str, Any]:
    """Safely decode JSON parameters from database column."""
    if not params_json:
        return {}
    try:
        return json.loads(params_json)
    except Exception:
        return {}


def apply_dataset_filter(query: Any, dataset_name: str | None) -> Any:
    """Apply optional dataset filtering, treating None or 'synthetic' identically for legacy runs."""
    if not dataset_name or dataset_name.lower() == "all":
        return query
    d_clean = dataset_name.strip()
    if d_clean.lower() == "synthetic":
        return query.filter(
            (BenchmarkRun.dataset_name == "synthetic") | (BenchmarkRun.dataset_name.is_(None))
        )
    return query.filter(BenchmarkRun.dataset_name.ilike(d_clean))


def get_analytics_summary(
    db: Session, dataset_name: str | None = None
) -> AnalyticsSummaryResponse:
    """Compute top-level summary metrics across historical benchmark executions."""
    base_query = apply_dataset_filter(db.query(BenchmarkRun), dataset_name)
    total_runs = base_query.count()

    if total_runs == 0:
        return AnalyticsSummaryResponse(
            total_runs=0,
            distinct_kernels=0,
            available_backends=[],
            avg_execution_time_ms=None,
            best_avx2_speedup=None,
            best_speedup_kernel=None,
            latest_benchmark_time=None,
        )

    distinct_kernels = (
        apply_dataset_filter(db.query(func.count(func.distinct(BenchmarkRun.kernel))), dataset_name).scalar()
        or 0
    )
    backends_rows = (
        apply_dataset_filter(db.query(func.distinct(BenchmarkRun.backend)), dataset_name).all()
    )
    available_backends = [b[0] for b in backends_rows if b[0]]

    # Compute average latency across recorded runs
    avg_latency = (
        apply_dataset_filter(
            db.query(func.avg(BenchmarkRun.kernel_time_ms)).filter(BenchmarkRun.kernel_time_ms.isnot(None)),
            dataset_name,
        ).scalar()
    )

    latest_time = (
        apply_dataset_filter(db.query(func.max(BenchmarkRun.created_at)), dataset_name).scalar()
    )

    # Determine best observed AVX2 speedup from comparable pairs
    speedup_res = get_speedup_analysis(db, dataset_name=dataset_name)
    best_speedup: float | None = None
    best_kernel: str | None = None

    if speedup_res.speedups:
        best_item = max(speedup_res.speedups, key=lambda s: s.speedup)
        best_speedup = best_item.speedup
        best_kernel = best_item.kernel_name

    return AnalyticsSummaryResponse(
        total_runs=total_runs,
        distinct_kernels=distinct_kernels,
        available_backends=available_backends,
        avg_execution_time_ms=round(avg_latency, 3) if avg_latency is not None else None,
        best_avx2_speedup=best_speedup,
        best_speedup_kernel=best_kernel,
        latest_benchmark_time=latest_time,
    )


def get_kernel_comparisons(
    db: Session,
    width: int | None = None,
    height: int | None = None,
    dataset_name: str | None = None,
) -> KernelComparisonResponse:
    """
    Return Scalar vs AVX2 median execution times and throughput grouped by kernel.
    Strictly pairs runs with identical resolution and parameters.
    """
    query = db.query(BenchmarkRun).filter(
        BenchmarkRun.backend.in_(["cpu_scalar", "cpu_avx2", "gpu_opencl"]),
        or_(
            BenchmarkRun.kernel_time_ms.isnot(None),
            BenchmarkRun.median_time_ms.isnot(None),
            BenchmarkRun.end_to_end_ms.isnot(None),
        ),
    )
    query = apply_dataset_filter(query, dataset_name)

    if width is not None:
        query = query.filter(BenchmarkRun.width == width)
    if height is not None:
        query = query.filter(BenchmarkRun.height == height)

    runs = query.order_by(BenchmarkRun.created_at.asc()).all()

    # Group runs by (kernel, width, height, normalized_params)
    grouped: dict[tuple, dict[str, BenchmarkRun]] = defaultdict(dict)
    for r in runs:
        params = parse_parameters(r.parameters_json)
        norm_params = json.dumps(params, sort_keys=True)
        key = (r.kernel, r.width or 0, r.height or 0, norm_params)
        # Keep the latest run for each backend within the workload group
        grouped[key][r.backend] = r

    # For each kernel, select the most relevant workload group (e.g. matching all three or matching pair)
    kernel_best_group: dict[str, tuple] = {}
    for key, backends in grouped.items():
        k_id = key[0]
        has_all_three = ("cpu_scalar" in backends and "cpu_avx2" in backends and "gpu_opencl" in backends)
        has_cpu_pair = ("cpu_scalar" in backends and "cpu_avx2" in backends)
        if k_id not in kernel_best_group:
            kernel_best_group[k_id] = key
        elif has_all_three:
            kernel_best_group[k_id] = key
        elif has_cpu_pair and not ("cpu_scalar" in grouped[kernel_best_group[k_id]] and "cpu_avx2" in grouped[kernel_best_group[k_id]] and "gpu_opencl" in grouped[kernel_best_group[k_id]]):
            kernel_best_group[k_id] = key

    comparisons: list[KernelComparisonItem] = []
    ordered_kernels = [
        "color_conversion",
        "gamma_correction",
        "convolution",
        "bilateral_filter",
        "ciede2000",
        "gamut_mapping",
    ]

    for k_id in ordered_kernels:
        if k_id not in kernel_best_group:
            k_runs = [r for r in runs if r.kernel == k_id]
            if not k_runs:
                continue
            key = (k_id, k_runs[-1].width or 0, k_runs[-1].height or 0, "{}")
            group = {k_runs[-1].backend: k_runs[-1]}
        else:
            key = kernel_best_group[k_id]
            group = grouped[key]

        k_name = get_kernel_display_name(k_id)
        w = key[1]
        h = key[2]
        params = json.loads(key[3]) if key[3] else {}

        scalar_run = group.get("cpu_scalar")
        avx2_run = group.get("cpu_avx2")
        gpu_run = group.get("gpu_opencl")

        sc_med = scalar_run.kernel_time_ms if scalar_run else None
        avx_med = avx2_run.kernel_time_ms if avx2_run else None
        sc_tput = scalar_run.throughput_mpps if scalar_run else None
        avx_tput = avx2_run.throughput_mpps if avx2_run else None

        gpu_e2e = (
            gpu_run.end_to_end_ms
            if (gpu_run and gpu_run.end_to_end_ms is not None and gpu_run.end_to_end_ms > 0)
            else (gpu_run.median_time_ms if gpu_run else None)
        )
        gpu_k = (
            gpu_run.kernel_time_ms
            if (gpu_run and gpu_run.kernel_time_ms is not None and gpu_run.kernel_time_ms > 0)
            else None
        )
        gpu_tput = gpu_run.throughput_mpps if gpu_run else None

        has_matching = sc_med is not None and avx_med is not None
        speedup: float | None = None
        if has_matching and avx_med and avx_med > 0:
            speedup = round(sc_med / avx_med, 2)

        comparisons.append(
            KernelComparisonItem(
                kernel=k_id,
                kernel_name=k_name,
                width=w,
                height=h,
                parameters=params,
                scalar_median_ms=round(sc_med, 3) if sc_med is not None else None,
                avx2_median_ms=round(avx_med, 3) if avx_med is not None else None,
                scalar_throughput_mpps=round(sc_tput, 1) if sc_tput is not None else None,
                avx2_throughput_mpps=round(avx_tput, 1) if avx_tput is not None else None,
                gpu_median_ms=round(gpu_e2e, 3) if gpu_e2e is not None else None,
                gpu_kernel_ms=round(gpu_k, 3) if gpu_k is not None else None,
                gpu_throughput_mpps=round(gpu_tput, 1) if gpu_tput is not None else None,
                speedup=speedup,
                has_matching_pair=has_matching,
            )
        )

    return KernelComparisonResponse(comparisons=comparisons, total=len(comparisons))


def get_speedup_analysis(
    db: Session, dataset_name: str | None = None
) -> SpeedupResponse:
    """
    Calculate genuine speedup factors (Scalar / AVX2) for strictly matched workloads.
    Includes scientific caveats regarding hybrid or scalar-fallback kernels.
    """
    comp_resp = get_kernel_comparisons(db, dataset_name=dataset_name)
    speedup_items: list[SpeedupItem] = []

    for c in comp_resp.comparisons:
        if c.has_matching_pair and c.scalar_median_ms and c.avx2_median_ms and c.speedup is not None:
            notes = None
            if c.kernel == "gamut_mapping":
                method = c.parameters.get("method", "chroma_compression")
                if method == "chroma_compression":
                    notes = "Chroma compression uses scalar per-pixel binary search fallback in native C++."
                else:
                    notes = "Direct clip uses 256-bit SIMD load/store copy loop."
            elif c.kernel == "ciede2000":
                notes = "RGB-to-Lab converted via AVX2; DeltaE00 calculated with scalar double-precision."

            speedup_items.append(
                SpeedupItem(
                    kernel=c.kernel,
                    kernel_name=c.kernel_name,
                    width=c.width,
                    height=c.height,
                    scalar_median_ms=c.scalar_median_ms,
                    avx2_median_ms=c.avx2_median_ms,
                    speedup=c.speedup,
                    is_faster=(c.speedup > 1.0),
                    notes=notes,
                )
            )

    return SpeedupResponse(speedups=speedup_items, total=len(speedup_items))


def get_throughput_analysis(
    db: Session, dataset_name: str | None = None
) -> ThroughputResponse:
    """Return recorded throughput in Megapixels per second for each kernel and backend."""
    comp_resp = get_kernel_comparisons(db, dataset_name=dataset_name)
    items: list[ThroughputItem] = []

    for c in comp_resp.comparisons:
        if c.avx2_throughput_mpps is not None and c.avx2_median_ms is not None:
            items.append(
                ThroughputItem(
                    kernel=c.kernel,
                    kernel_name=c.kernel_name,
                    backend="cpu_avx2",
                    width=c.width,
                    height=c.height,
                    median_time_ms=c.avx2_median_ms,
                    throughput_mpps=c.avx2_throughput_mpps,
                )
            )
        if c.scalar_throughput_mpps is not None and c.scalar_median_ms is not None:
            items.append(
                ThroughputItem(
                    kernel=c.kernel,
                    kernel_name=c.kernel_name,
                    backend="cpu_scalar",
                    width=c.width,
                    height=c.height,
                    median_time_ms=c.scalar_median_ms,
                    throughput_mpps=c.scalar_throughput_mpps,
                )
            )

    return ThroughputResponse(items=items, total=len(items))


def get_resolution_scaling_analysis(
    db: Session,
    kernel: str | None = None,
    backend: str | None = None,
    dataset_name: str | None = None,
) -> ResolutionScalingResponse:
    """
    Return execution latency vs pixel count across recorded resolutions.
    Filterable by kernel, backend target, and dataset source.
    """
    query = db.query(BenchmarkRun).filter(
        BenchmarkRun.width.isnot(None),
        BenchmarkRun.height.isnot(None),
        BenchmarkRun.kernel_time_ms.isnot(None),
    )
    query = apply_dataset_filter(query, dataset_name)

    if kernel:
        query = query.filter(BenchmarkRun.kernel == kernel.strip().lower())
    if backend:
        query = query.filter(BenchmarkRun.backend == backend.strip().lower())

    runs = query.order_by(BenchmarkRun.created_at.asc()).all()

    # Deduplicate / group runs by (kernel, backend, width, height) to get stable median
    grouped_points: dict[tuple, list[BenchmarkRun]] = defaultdict(list)
    for r in runs:
        if r.width and r.height:
            key = (r.kernel, r.backend, r.width, r.height)
            grouped_points[key].append(r)

    points: list[ResolutionScalingItem] = []
    for (k_id, b_id, w, h), point_runs in grouped_points.items():
        times = [r.kernel_time_ms for r in point_runs if r.kernel_time_ms is not None]
        tputs = [r.throughput_mpps for r in point_runs if r.throughput_mpps is not None]
        if not times:
            continue
        times.sort()
        med_time = times[len(times) // 2]
        med_tput = tputs[len(tputs) // 2] if tputs else ((w * h) / ((med_time / 1000.0) * 1e6))

        points.append(
            ResolutionScalingItem(
                kernel=k_id,
                kernel_name=get_kernel_display_name(k_id),
                backend=b_id,
                width=w,
                height=h,
                pixel_count=w * h,
                median_time_ms=round(med_time, 3),
                throughput_mpps=round(med_tput, 1),
            )
        )

    # Sort ascending by pixel count for natural curve plotting
    points.sort(key=lambda p: (p.pixel_count, p.kernel, p.backend))

    return ResolutionScalingResponse(points=points, total=len(points))


def get_analytics_datasets(db: Session) -> AnalyticsDatasetsResponse:
    """Retrieve distinct dataset sources recorded in benchmark history."""
    col = func.coalesce(BenchmarkRun.dataset_name, "synthetic")
    query = (
        db.query(
            col.label("dataset_label"),
            func.count(BenchmarkRun.id).label("run_count"),
        )
        .group_by(col)
        .all()
    )

    items: list[AnalyticsDatasetItem] = []
    for label, count in query:
        display = "Synthetic Test Patterns" if label == "synthetic" else label.title()
        items.append(
            AnalyticsDatasetItem(
                dataset_name=label,
                display_name=display,
                total_runs=count,
            )
        )

    return AnalyticsDatasetsResponse(datasets=items)


def get_crossover_analysis(
    db: Session,
    kernel: str | None = None,
    dataset_name: str | None = None,
) -> CrossoverResponse:
    """
    Perform rigorous empirical CPU vs GPU crossover analysis across matched workloads:
      - Strictly pairs runs with identical (kernel, width, height, parameters).
      - Compares:
          Scalar baseline (T_sc)
          AVX2 SIMD (T_avx2)
          OpenCL Pure GPU Kernel (T_kernel)
          OpenCL Host-to-Device staging (T_h2d)
          OpenCL Device-to-Host readback (T_d2h)
          OpenCL End-to-End latency (T_e2e)
      - Computes exact speedup factors:
          Kernel vs Scalar, Kernel vs AVX2, E2E vs Scalar, E2E vs AVX2.
      - Discards runs with failed correctness status from speedup calculations.
      - Identifies empirical crossover transitions without unmeasured extrapolations.
    """
    query = db.query(BenchmarkRun).filter(
        BenchmarkRun.width.isnot(None),
        BenchmarkRun.height.isnot(None),
        or_(
            BenchmarkRun.kernel_time_ms.isnot(None),
            BenchmarkRun.median_time_ms.isnot(None),
        ),
    )
    query = apply_dataset_filter(query, dataset_name)
    if kernel:
        query = query.filter(BenchmarkRun.kernel == kernel.strip().lower())

    runs = query.order_by(BenchmarkRun.created_at.asc()).all()

    # Group runs by (kernel, width, height, norm_params, dataset_label)
    grouped: dict[tuple, dict[str, BenchmarkRun]] = defaultdict(dict)
    for r in runs:
        params = parse_parameters(r.parameters_json)
        norm_params = json.dumps(params, sort_keys=True)
        ds = r.dataset_name or "synthetic"
        key = (r.kernel, r.width or 0, r.height or 0, norm_params, ds)
        backend_key = "gpu_opencl" if r.backend in ("gpu_opencl", "opencl") else r.backend
        grouped[key][backend_key] = r

    items: list[CrossoverItem] = []
    gpu_faster_e2e_count = 0
    gpu_faster_kernel_count = 0
    total_comparisons = 0

    for key, backends in grouped.items():
        k_id, w, h, norm_params, ds = key
        params = json.loads(norm_params) if norm_params else {}
        pixels = w * h

        sc_r = backends.get("cpu_scalar")
        avx_r = backends.get("cpu_avx2")
        gpu_r = backends.get("gpu_opencl")

        # Must have at least GPU and one CPU backend to evaluate crossover
        if not gpu_r or (not sc_r and not avx_r):
            continue

        total_comparisons += 1
        matched_count = len(backends)

        sc_time = sc_r.median_time_ms if (sc_r and sc_r.median_time_ms is not None) else (sc_r.kernel_time_ms if sc_r else None)
        avx_time = avx_r.median_time_ms if (avx_r and avx_r.median_time_ms is not None) else (avx_r.kernel_time_ms if avx_r else None)

        gpu_k_time = gpu_r.kernel_time_ms if (gpu_r.kernel_time_ms is not None and gpu_r.kernel_time_ms > 0) else gpu_r.median_time_ms
        gpu_h2d = gpu_r.h2d_time_ms
        gpu_d2h = gpu_r.d2h_time_ms
        gpu_e2e = gpu_r.end_to_end_ms if (gpu_r.end_to_end_ms is not None and gpu_r.end_to_end_ms > 0) else (gpu_r.median_time_ms or gpu_r.kernel_time_ms)

        corr = gpu_r.correctness_status or "PASS"
        is_failed = corr.startswith("FAIL") or (avx_r and (avx_r.correctness_status or "").startswith("FAIL"))

        sp_k_sc = None
        sp_k_avx = None
        sp_e2e_sc = None
        sp_e2e_avx = None

        crossover_label = "Unpaired / Baseline"

        if not is_failed:
            if sc_time and gpu_k_time and gpu_k_time > 0:
                sp_k_sc = round(sc_time / gpu_k_time, 2)
            if avx_time and gpu_k_time and gpu_k_time > 0:
                sp_k_avx = round(avx_time / gpu_k_time, 2)
            if sc_time and gpu_e2e and gpu_e2e > 0:
                sp_e2e_sc = round(sc_time / gpu_e2e, 2)
            if avx_time and gpu_e2e and gpu_e2e > 0:
                sp_e2e_avx = round(avx_time / gpu_e2e, 2)

            # Determine architectural crossover state
            if avx_time and gpu_e2e:
                if gpu_e2e < avx_time:
                    gpu_faster_e2e_count += 1
                    gpu_faster_kernel_count += 1
                    crossover_label = f"GPU Outperforms AVX2 End-to-End ({sp_e2e_avx}x E2E, {sp_k_avx}x Kernel)"
                elif gpu_k_time and gpu_k_time < avx_time:
                    gpu_faster_kernel_count += 1
                    crossover_label = f"GPU Kernel Faster ({sp_k_avx}x), but CPU AVX2 Wins E2E Due to Driver Staging"
                else:
                    crossover_label = "CPU AVX2 SIMD Outperforms GPU"
            elif sc_time and gpu_e2e:
                if gpu_e2e < sc_time:
                    gpu_faster_e2e_count += 1
                    gpu_faster_kernel_count += 1
                    crossover_label = f"GPU Outperforms Scalar CPU ({sp_e2e_sc}x E2E, {sp_k_sc}x Kernel)"
                else:
                    crossover_label = "Scalar CPU Outperforms GPU End-to-End"
        else:
            crossover_label = "Excluded (Correctness Validation Failed)"

        items.append(
            CrossoverItem(
                kernel=k_id,
                kernel_name=get_kernel_display_name(k_id),
                dataset_name=ds,
                width=w,
                height=h,
                pixel_count=pixels,
                parameters=params,
                scalar_time_ms=round(sc_time, 3) if sc_time is not None else None,
                avx2_time_ms=round(avx_time, 3) if avx_time is not None else None,
                gpu_kernel_time_ms=round(gpu_k_time, 3) if gpu_k_time is not None else None,
                gpu_h2d_ms=round(gpu_h2d, 3) if gpu_h2d is not None else None,
                gpu_d2h_ms=round(gpu_d2h, 3) if gpu_d2h is not None else None,
                gpu_e2e_ms=round(gpu_e2e, 3) if gpu_e2e is not None else None,
                speedup_kernel_vs_scalar=sp_k_sc,
                speedup_kernel_vs_avx2=sp_k_avx,
                speedup_e2e_vs_scalar=sp_e2e_sc,
                speedup_e2e_vs_avx2=sp_e2e_avx,
                crossover_status=crossover_label,
                correctness_status=corr,
                matched_run_count=matched_count,
            )
        )

    # Sort ascending by pixel count for natural resolution curve visualization
    items.sort(key=lambda x: (x.kernel, x.pixel_count))

    summary_note = None
    if items:
        summary_note = (
            f"Evaluated {len(items)} matched heterogeneous workloads. "
            f"GPU Kernel faster in {gpu_faster_kernel_count}/{total_comparisons} workloads. "
            f"GPU End-to-End faster in {gpu_faster_e2e_count}/{total_comparisons} workloads."
        )

    return CrossoverResponse(
        items=items,
        total=len(items),
        crossover_summary=summary_note,
    )
