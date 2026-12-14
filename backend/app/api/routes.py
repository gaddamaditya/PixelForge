"""
API routes for the PixelForge backend.
"""

import base64
import io
import json
import time

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response, FileResponse
from PIL import Image
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.benchmark.runner import get_benchmark_runner
from app.core.config import settings
from app.database.engine import SessionLocal, get_db
from app.models.models import BenchmarkRun
from app.schemas.schemas import (
    AnalyticsDatasetsResponse,
    AnalyticsSummaryResponse,
    BackendsResponse,
    BatchBenchmarkRequest,
    BatchBenchmarkResponse,
    BatchDeleteRunsRequest,
    BatchDeleteRunsResponse,
    BenchmarkHistoryResponse,
    ClearDemoHistoryResponse,
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkRunSchema,
    CrossoverResponse,
    DatasetImageListResponse,
    DatasetImageSchema,
    DatasetImportResponse,
    DatasetListResponse,
    DatasetScanResponse,
    ExperimentRunRequest,
    ExperimentRunResponse,
    GeneralizationResponse,
    HealthResponse,
    KernelComparisonResponse,
    KernelsResponse,
    PdfReportRequest,
    ProcessResponse,
    ProjectResponse,
    RepeatabilityResponse,
    ReportPreviewResponse,
    ResolutionScalingResponse,
    SpeedupResponse,
    ThroughputResponse,
    MLPredictionRequest,
    MLPredictionResponse,
    MLEvaluationResponse,
)
from app.ml.service import ml_service
from app.services.analytics_service import (
    get_analytics_datasets,
    get_analytics_summary,
    get_crossover_analysis,
    get_kernel_comparisons,
    get_resolution_scaling_analysis,
    get_speedup_analysis,
    get_throughput_analysis,
)
from app.services.repeatability_service import (
    get_generalization_analysis,
    get_repeatability_analysis,
    run_experiment_suite,
)
from app.services.dataset_service import (
    get_dataset_image_by_id,
    get_dataset_images,
    get_supported_datasets,
    import_dataset_archive_or_file,
    import_multiple_dataset_files,
    delete_user_imported_image,
    get_datasets_root,
    scan_dataset_directories,
)
from app.services.history_service import (
    list_benchmark_runs_with_protection,
    delete_single_benchmark_run,
    delete_batch_benchmark_runs,
    clear_demonstration_history,
)
from app.services.kernel_service import get_backends, get_kernels
from app.services.native_cpu import get_native_cpu_engine
from app.services.opencl_engine import get_opencl_engine
from app.services.report_service import (
    filter_benchmark_runs,
    generate_benchmarks_csv,
    generate_benchmarks_pdf,
    get_reports_preview,
)

router = APIRouter(prefix="/api")


# ── Health ───────────────────────────────────────────────────────────────────


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health including database connectivity."""
    db_status = "error"
    try:
        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception:
        db_status = "error"
    finally:
        db.close()

    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        database=db_status,
    )


# ── Project info ─────────────────────────────────────────────────────────────


@router.get("/project", response_model=ProjectResponse)
def project_info() -> ProjectResponse:
    """Return high-level project metadata."""
    return ProjectResponse(
        name=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=(
            "PixelForge is a research platform for analyzing image processing "
            "kernel performance across CPU/GPU architectures, comparing "
            "computational efficiency and color-science accuracy."
        ),
        phase="Phase 1 - Foundation",
        architecture_backends=[
            "CPU (C++/OpenMP/AVX2)",
            "Intel GPU (OpenCL)",
            "NVIDIA GPU (CUDA)",
        ],
    )


# ── Kernels ──────────────────────────────────────────────────────────────────


@router.get("/kernels", response_model=KernelsResponse)
def list_kernels() -> KernelsResponse:
    """Return the catalogue of image-processing kernels."""
    return get_kernels()


# ── Backends ─────────────────────────────────────────────────────────────────


@router.get("/backends", response_model=BackendsResponse)
def list_backends() -> BackendsResponse:
    """Return the registered compute backends."""
    return get_backends()


# ── Image Processing Endpoint ────────────────────────────────────────────────


@router.post("/process", response_model=ProcessResponse)
async def process_image(
    file: UploadFile = File(..., description="Input image to process"),
    kernel: str = Form(..., description="Kernel identifier"),
    backend: str = Form("cpu_scalar", description="Backend execution target (cpu_scalar, cpu_avx2, auto)"),
    parameters: str | None = Form(None, description="Optional JSON-encoded parameter dictionary"),
    gamma: float = Form(2.2, description="Gamma correction exponent (> 0)"),
    filter_type: str = Form("gaussian", description="Convolution type: 'gaussian' or 'sharpen'"),
    kernel_size: int = Form(5, description="Filter kernel size (odd integer >= 1)"),
    sigma: float = Form(1.0, description="Gaussian blur spatial sigma (> 0)"),
    sigma_spatial: float = Form(3.0, description="Bilateral filter spatial sigma (> 0)"),
    sigma_range: float = Form(0.1, description="Bilateral filter range/color sigma (> 0)"),
    method: str = Form("chroma_compression", description="Gamut mapping method: 'clip' or 'chroma_compression'"),
    reference_file: UploadFile | None = File(None, description="Optional secondary reference image for CIEDE2000"),
) -> ProcessResponse:
    """
    Process an uploaded image using the native C++ CPU engine.

    Dispatches to one of the six verified research kernels:
      - color_conversion: RGB to BT.601 Grayscale
      - gamma_correction: Power-law luminance correction
      - convolution: Separable Gaussian blur or 3x3 sharpening
      - bilateral_filter: Edge-preserving smoothing
      - ciede2000: Perceptual difference map & mean Delta E
      - gamut_mapping: Target sRGB gamut mapping
    """
    # 1. Parse optional JSON parameters if provided
    if parameters:
        try:
            param_dict = json.loads(parameters)
            if "gamma" in param_dict:
                gamma = float(param_dict["gamma"])
            if "filter_type" in param_dict:
                filter_type = str(param_dict["filter_type"])
            elif "type" in param_dict:
                filter_type = str(param_dict["type"])
            if "kernel_size" in param_dict:
                kernel_size = int(param_dict["kernel_size"])
            if "sigma" in param_dict:
                sigma = float(param_dict["sigma"])
            if "sigma_spatial" in param_dict:
                sigma_spatial = float(param_dict["sigma_spatial"])
            if "sigma_range" in param_dict:
                sigma_range = float(param_dict["sigma_range"])
            if "method" in param_dict:
                method = str(param_dict["method"])
            elif "gamut_method" in param_dict:
                method = str(param_dict["gamut_method"])
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON parameters format: {e}",
            )

    # Normalize filter_type and method aliases
    if filter_type.strip().lower() in ("blur", "gaussian_blur"):
        filter_type = "gaussian"
    if method.strip().lower() in ("chroma", "compression", "chroma_compression", "1"):
        method = "chroma_compression"
    elif method.strip().lower() in ("clip", "clipping", "0"):
        method = "clip"

    # 2. Read and decode primary image
    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty image file uploaded.",
            )
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        img_np = np.array(pil_img, dtype=np.uint8)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode input image: {e}",
        )

    in_height, in_width, in_channels = img_np.shape
    kernel_id = kernel.strip().lower()
    metrics: dict[str, float | str] = {}

    # Resolve ai_auto / auto backend using empirical ML latency prediction
    original_backend = backend
    backend_norm = backend.strip().lower()
    if backend_norm in ("ai_auto", "auto"):
        try:
            params_for_ml = {
                "gamma": gamma,
                "filter_type": filter_type,
                "type": filter_type,
                "kernel_size": kernel_size,
                "sigma": sigma,
                "sigma_spatial": sigma_spatial,
                "sigma_range": sigma_range,
                "method": method,
            }
            if parameters:
                try:
                    params_for_ml.update(json.loads(parameters))
                except Exception:
                    pass
            rec = ml_service.predict_recommendation(
                kernel=kernel_id,
                width=in_width,
                height=in_height,
                channels=in_channels,
                parameters=params_for_ml,
            )
            resolved_backend = rec["recommended_backend"]
            # If GPU recommended, verify OpenCL is available; fallback to AVX2 if not
            if resolved_backend in ("gpu_opencl", "opencl", "gpu"):
                cl_test = get_opencl_engine()
                if not cl_test.is_available:
                    resolved_backend = "cpu_avx2"
            backend = resolved_backend
            backend_norm = backend.strip().lower()
            metrics["auto_selected_backend"] = resolved_backend
            metrics["ml_recommendation_reason"] = rec.get("reason", "")
        except Exception:
            backend = "cpu_avx2"
            backend_norm = "cpu_avx2"

    is_gpu = backend_norm in ("gpu_opencl", "opencl", "gpu")

    # 3. Retrieve engine based on backend target
    if is_gpu:
        cl_engine = get_opencl_engine()
        if not cl_engine.is_available:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"OpenCL GPU backend unavailable: {cl_engine.unavailable_reason}",
            )
        engine = None
    else:
        try:
            engine = get_native_cpu_engine()
            engine.parse_mode(backend)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"CPU execution configuration error: {e}",
            )

    # 4. Dispatch kernel
    try:
        t_start = time.perf_counter()

        if kernel_id == "color_conversion":
            if is_gpu:
                out_np, prof = cl_engine.rgb_to_gray(img_np)
                metrics["h2d_time_ms"] = prof.h2d_time_ms
                metrics["kernel_time_ms"] = prof.kernel_time_ms
                metrics["d2h_time_ms"] = prof.d2h_time_ms
            else:
                out_np = engine.rgb_to_gray(img_np, mode=backend)
            out_pil = Image.fromarray(out_np, mode="L")
            out_channels = 1

        elif kernel_id == "gamma_correction":
            if is_gpu:
                out_np, prof = cl_engine.gamma_correction(img_np, gamma=gamma)
                metrics["h2d_time_ms"] = prof.h2d_time_ms
                metrics["kernel_time_ms"] = prof.kernel_time_ms
                metrics["d2h_time_ms"] = prof.d2h_time_ms
            else:
                out_np = engine.gamma_correction(img_np, gamma=gamma, mode=backend)
            out_pil = Image.fromarray(out_np, mode="RGB")
            out_channels = 3

        elif kernel_id == "convolution":
            f_type = filter_type.strip().lower()
            is_sharpen = f_type in ("sharpen", "unsharp")
            if is_gpu:
                if is_sharpen:
                    out_np, prof = cl_engine.sharpen(img_np)
                else:
                    out_np, prof = cl_engine.gaussian_blur(img_np, kernel_size=kernel_size, sigma=sigma)
                metrics["h2d_time_ms"] = prof.h2d_time_ms
                metrics["kernel_time_ms"] = prof.kernel_time_ms
                metrics["d2h_time_ms"] = prof.d2h_time_ms
            else:
                if is_sharpen:
                    out_np = engine.sharpen(img_np, mode=backend)
                else:
                    out_np = engine.gaussian_blur(img_np, kernel_size=kernel_size, sigma=sigma, mode=backend)
            metrics["filter_applied"] = "3x3_sharpen" if is_sharpen else f"gaussian_blur_{kernel_size}x{kernel_size}"
            out_pil = Image.fromarray(out_np, mode="RGB")
            out_channels = 3

        elif kernel_id == "bilateral_filter":
            if is_gpu:
                out_np, prof = cl_engine.bilateral_filter(
                    img_np,
                    kernel_size=kernel_size,
                    sigma_spatial=sigma_spatial,
                    sigma_range=sigma_range,
                )
                metrics["h2d_time_ms"] = prof.h2d_time_ms
                metrics["kernel_time_ms"] = prof.kernel_time_ms
                metrics["d2h_time_ms"] = prof.d2h_time_ms
            else:
                out_np = engine.bilateral_filter(
                    img_np,
                    kernel_size=kernel_size,
                    sigma_spatial=sigma_spatial,
                    sigma_range=sigma_range,
                    mode=backend,
                )
            metrics["kernel_size"] = kernel_size
            metrics["sigma_spatial"] = sigma_spatial
            metrics["sigma_range"] = sigma_range
            out_pil = Image.fromarray(out_np, mode="RGB")
            out_channels = 3

        elif kernel_id == "ciede2000":
            ref_np = None
            if reference_file is not None and getattr(reference_file, "filename", None):
                ref_bytes = await reference_file.read()
                if ref_bytes:
                    try:
                        ref_pil = Image.open(io.BytesIO(ref_bytes)).convert("RGB").resize((in_width, in_height))
                        ref_np = np.array(ref_pil, dtype=np.uint8)
                        metrics["reference_mode"] = "custom_uploaded_reference"
                    except Exception as e:
                        logger.warning(f"Failed to decode uploaded reference image: {e}")
                        ref_np = None

            if ref_np is None:
                # Documented fallback: gentle gamma shift (gamma=1.2) to visualize delta E map on a single image
                if is_gpu:
                    ref_np, _ = cl_engine.gamma_correction(img_np, gamma=1.2)
                else:
                    ref_np = engine.gamma_correction(img_np, gamma=1.2, mode=backend)
                metrics["reference_mode"] = "algorithmic_perturbation (gamma=1.2 fallback)"

            if is_gpu:
                de_map, mean_de, prof = cl_engine.ciede2000_image(img_np, ref_np)
                metrics["h2d_time_ms"] = prof.h2d_time_ms
                metrics["kernel_time_ms"] = prof.kernel_time_ms
                metrics["d2h_time_ms"] = prof.d2h_time_ms
            else:
                de_map, mean_de = engine.ciede2000_image(img_np, ref_np, mode=backend)

            metrics["mean_delta_e"] = round(mean_de, 4)

            # False-color visualization of delta E map: map 0-10+ DeltaE to jet/heat colormap
            de_norm = np.clip(de_map / 10.0, 0.0, 1.0)
            heat_r = np.clip(2.0 * de_norm, 0.0, 1.0) * 255.0
            heat_b = np.clip(2.0 * (1.0 - de_norm), 0.0, 1.0) * 255.0
            heat_g = np.clip(1.0 - np.abs(2.0 * de_norm - 1.0), 0.0, 1.0) * 255.0
            heat_rgb = np.stack([heat_r, heat_g, heat_b], axis=-1).astype(np.uint8)

            out_pil = Image.fromarray(heat_rgb, mode="RGB")
            out_channels = 3

        elif kernel_id == "gamut_mapping":
            method_clean = "chroma_compression" if method.strip().lower() in ("chroma_compression", "chroma", "1") else "clip"
            if is_gpu:
                out_np, prof = cl_engine.gamut_mapping(img_np, method=method_clean)
                metrics["h2d_time_ms"] = prof.h2d_time_ms
                metrics["kernel_time_ms"] = prof.kernel_time_ms
                metrics["d2h_time_ms"] = prof.d2h_time_ms
            else:
                out_np = engine.gamut_mapping(img_np, method=method_clean, mode=backend)
            metrics["mapping_strategy"] = method_clean
            out_pil = Image.fromarray(out_np, mode="RGB")
            out_channels = 3

        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Unknown kernel '{kernel}'. Valid options are: "
                    "'color_conversion', 'gamma_correction', 'convolution', "
                    "'bilateral_filter', 'ciede2000', 'gamut_mapping'."
                ),
            )

        t_end = time.perf_counter()
        elapsed_ms = (t_end - t_start) * 1000.0

        metrics["executed_backend"] = backend
        if original_backend.strip().lower() != backend.strip().lower():
            metrics["requested_backend"] = original_backend

        if is_gpu and cl_engine.device_info:
            metrics["hardware_name"] = cl_engine.device_info.device_name
            metrics["memory_architecture"] = "Intel Unified Shared Memory"

    except HTTPException:
        raise
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Native kernel execution failed: {e}",
        )

    # 5. Encode result to PNG base64 Data URL
    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    b64_encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    data_url = f"data:image/png;base64,{b64_encoded}"

    out_width, out_height = out_pil.size

    return ProcessResponse(
        status="success",
        kernel=kernel_id,
        backend=backend,
        input_width=in_width,
        input_height=in_height,
        input_channels=in_channels,
        output_width=out_width,
        output_height=out_height,
        output_channels=out_channels,
        processing_time_ms=round(elapsed_ms, 3),
        image_data=data_url,
        metrics=metrics if metrics else None,
    )


# ── Benchmark Orchestration Endpoints ────────────────────────────────────────


@router.post("/benchmark/run", response_model=BenchmarkResponse)
def execute_benchmark(
    request: BenchmarkRequest,
    db: Session = Depends(get_db),
) -> BenchmarkResponse:
    """
    Execute a standardized CPU image-processing benchmark across Scalar and AVX2 SIMD.

    Follows COA research protocol:
      - Excludes image generation and decoding from timing measurements
      - Executes configurable warm-up iterations
      - Measures execution duration using high-precision monotonic timing across repetitions
      - Computes min, max, mean, median, stddev, and throughput (MP/s)
      - Verifies output correctness against scalar reference
      - Persists run metadata and metrics into SQLite benchmark_runs table
    """
    runner = get_benchmark_runner()
    try:
        return runner.run_benchmark(request, db=db)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Benchmark execution failed: {e}",
        )


@router.post("/benchmark/batch", response_model=BatchBenchmarkResponse)
def run_batch_benchmark_route(
    request: BatchBenchmarkRequest,
    db: Session = Depends(get_db),
) -> BatchBenchmarkResponse:
    """
    Execute batch benchmarking across a dataset or image subset.
    Sequentially processes images, records image-level metrics, and computes aggregate statistics.
    """
    runner = get_benchmark_runner()
    try:
        return runner.run_batch_benchmark(request, db=db)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch benchmark failed: {e}",
        )


@router.post("/benchmark/experiment", response_model=ExperimentRunResponse)
def execute_experiment_suite(
    request: ExperimentRunRequest,
    db: Session = Depends(get_db),
) -> ExperimentRunResponse:
    """
    Execute an automated multi-session and multi-image repeatability & generalization experiment suite.
    Runs strictly matched scalar, AVX2, and OpenCL benchmarks across specified datasets and kernels.
    """
    try:
        return run_experiment_suite(db=db, request=request)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Experiment suite execution failed: {e}",
        )


@router.get("/benchmark/history", response_model=BenchmarkHistoryResponse)
def list_benchmark_history(
    limit: int = Query(50, ge=1, le=1000, description="Max historical records to return"),
    page: int = Query(1, ge=1, description="Page number"),
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    backend: str | None = Query(None, description="Filter by backend ID"),
    db: Session = Depends(get_db),
) -> BenchmarkHistoryResponse:
    """Return historical benchmark telemetry runs with real total count and protection metadata."""
    return list_benchmark_runs_with_protection(
        db=db,
        page=page,
        limit=limit,
        kernel=kernel,
        backend=backend,
    )


@router.delete("/benchmark/runs/{job_id}")
def delete_benchmark_run_endpoint(
    job_id: str,
    db: Session = Depends(get_db),
):
    """Delete an individual user demonstration benchmark run. Protected research runs are rejected."""
    return delete_single_benchmark_run(db=db, job_id=job_id)


@router.post("/benchmark/runs/delete-batch", response_model=BatchDeleteRunsResponse)
def delete_batch_benchmark_runs_endpoint(
    req: BatchDeleteRunsRequest,
    db: Session = Depends(get_db),
) -> BatchDeleteRunsResponse:
    """Bulk delete selected user demonstration runs while preserving all protected research runs."""
    return delete_batch_benchmark_runs(db=db, job_ids=req.job_ids)


@router.post("/benchmark/runs/clear-demo", response_model=ClearDemoHistoryResponse)
def clear_demo_history_endpoint(
    db: Session = Depends(get_db),
) -> ClearDemoHistoryResponse:
    """Clear all user demonstration runs while strictly preserving all 456 research baseline records."""
    return clear_demonstration_history(db=db)


@router.get("/benchmark/{job_id}", response_model=BenchmarkRunSchema)
def get_benchmark_by_job_id(
    job_id: str,
    db: Session = Depends(get_db),
) -> BenchmarkRunSchema:
    """Return details for a specific benchmark execution by job ID."""
    run = db.query(BenchmarkRun).filter(BenchmarkRun.job_id == job_id.strip()).first()
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark job '{job_id}' not found.",
        )
    return run


# ── Dataset Management Endpoints (Phase 3C) ──────────────────────────────────


@router.get("/datasets", response_model=DatasetListResponse)
def list_datasets(db: Session = Depends(get_db)) -> DatasetListResponse:
    """Return summary of all supported and discovered datasets with image counts and provenance."""
    datasets = get_supported_datasets(db)
    return DatasetListResponse(datasets=datasets, total_datasets=len(datasets))


@router.get("/datasets/images", response_model=DatasetImageListResponse)
def list_dataset_images(
    dataset: str | None = Query(None, description="Filter by dataset name (e.g. DIV2K, Kodak)"),
    split: str | None = Query(None, description="Filter by split (e.g. train, valid, test)"),
    min_width: int | None = Query(None, description="Minimum image width"),
    max_width: int | None = Query(None, description="Maximum image width"),
    min_height: int | None = Query(None, description="Minimum image height"),
    max_height: int | None = Query(None, description="Maximum image height"),
    format: str | None = Query(None, description="Filter by image format (e.g. PNG, JPEG)"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    db: Session = Depends(get_db),
) -> DatasetImageListResponse:
    """Return paginated list of discovered dataset image metadata."""
    items, total = get_dataset_images(
        db=db,
        dataset_name=dataset,
        split=split,
        min_width=min_width,
        max_width=max_width,
        min_height=min_height,
        max_height=max_height,
        file_format=format,
        page=page,
        page_size=page_size,
    )
    return DatasetImageListResponse(
        items=[DatasetImageSchema.model_validate(img) for img in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/datasets/images/{image_id}", response_model=DatasetImageSchema)
def get_dataset_image(
    image_id: str,
    db: Session = Depends(get_db),
) -> DatasetImageSchema:
    """Return detailed image metadata by stable image ID."""
    img = get_dataset_image_by_id(db, image_id)
    if not img:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset image '{image_id}' not found.",
        )
    return DatasetImageSchema.model_validate(img)


@router.post("/datasets/scan", response_model=DatasetScanResponse)
def scan_datasets(db: Session = Depends(get_db)) -> DatasetScanResponse:
    """Scan configured dataset directories and update database metadata."""
    try:
        return scan_dataset_directories(db)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Dataset scan failed: {e}",
        )


@router.post("/datasets/import", response_model=DatasetImportResponse)
async def import_dataset_file(
    files: list[UploadFile] | None = File(None),
    file: UploadFile | None = File(None),
    dataset_name: str = Form("imported"),
    split: str | None = Form(None),
    db: Session = Depends(get_db),
) -> DatasetImportResponse:
    """
    Safely import single or multiple images or ZIP archives.
    Enforces format validation (PNG, JPG, JPEG, BMP), decodability check,
    Zip-Slip prevention, duplicate detection, and filename sanitization.
    """
    all_uploads: list[UploadFile] = []
    if files:
        all_uploads.extend(files)
    if file and file not in all_uploads:
        all_uploads.append(file)

    if not all_uploads:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No image files provided for import.",
        )

    file_items: list[tuple[str, bytes]] = []
    total_size = 0

    for upload in all_uploads:
        contents = await upload.read()
        if len(contents) == 0:
            continue
        total_size += len(contents)
        if total_size > 200 * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Cumulative file size exceeds maximum upload limit of 200MB.",
            )
        file_items.append((upload.filename or "uploaded.png", contents))

    if not file_items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded files are empty.",
        )

    try:
        return import_multiple_dataset_files(
            db=db,
            file_items=file_items,
            target_dataset=dataset_name,
            target_split=split,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Import failed: {e}",
        )


@router.delete("/datasets/images/{image_id}")
def delete_dataset_image_endpoint(
    image_id: str,
    db: Session = Depends(get_db),
):
    """Safely delete a user-imported image. Protected research datasets are strictly rejected."""
    return delete_user_imported_image(db=db, image_id=image_id)


@router.get("/datasets/images/{image_id}/file")
def get_dataset_image_file_endpoint(
    image_id: str,
    db: Session = Depends(get_db),
):
    """Serve dataset image file for live browser preview and thumbnail rendering."""
    img = get_dataset_image_by_id(db, image_id)
    if not img:
        raise HTTPException(status_code=404, detail=f"Image '{image_id}' not found.")

    datasets_root = get_datasets_root()
    file_path = (datasets_root / img.relative_path).resolve()

    if not str(file_path).startswith(str(datasets_root.resolve())):
        raise HTTPException(status_code=400, detail="Path traversal forbidden.")

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk.")

    ext = file_path.suffix.lower()
    media_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
    }
    media_type = media_map.get(ext, "application/octet-stream")
    return FileResponse(file_path, media_type=media_type)


# ── Architecture Analytics Endpoints ─────────────────────────────────────────


@router.get("/analytics/summary", response_model=AnalyticsSummaryResponse)
def analytics_summary(
    dataset: str | None = Query(None, description="Optional dataset filter (e.g. DIV2K, Kodak, synthetic)"),
    db: Session = Depends(get_db),
) -> AnalyticsSummaryResponse:
    """Return top-level aggregate performance metrics and best observed SIMD speedup."""
    return get_analytics_summary(db, dataset_name=dataset)


@router.get("/analytics/kernel-comparison", response_model=KernelComparisonResponse)
def analytics_kernel_comparison(
    width: int | None = Query(None, description="Optional image width filter"),
    height: int | None = Query(None, description="Optional image height filter"),
    dataset: str | None = Query(None, description="Optional dataset filter"),
    db: Session = Depends(get_db),
) -> KernelComparisonResponse:
    """Return Scalar vs AVX2 median execution times and throughput grouped by kernel."""
    return get_kernel_comparisons(db, width=width, height=height, dataset_name=dataset)


@router.get("/analytics/speedup", response_model=SpeedupResponse)
def analytics_speedup(
    dataset: str | None = Query(None, description="Optional dataset filter"),
    db: Session = Depends(get_db),
) -> SpeedupResponse:
    """
    Calculate SIMD speedup factors (Scalar / AVX2) for matching workloads.
    Only returns speedup when comparable Scalar and AVX2 measurements exist.
    """
    return get_speedup_analysis(db, dataset_name=dataset)


@router.get("/analytics/throughput", response_model=ThroughputResponse)
def analytics_throughput(
    dataset: str | None = Query(None, description="Optional dataset filter"),
    db: Session = Depends(get_db),
) -> ThroughputResponse:
    """Return actual recorded throughput in Megapixels per second grouped by kernel and backend."""
    return get_throughput_analysis(db, dataset_name=dataset)


@router.get("/analytics/resolution-scaling", response_model=ResolutionScalingResponse)
def analytics_resolution_scaling(
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    backend: str | None = Query(None, description="Filter by backend ID"),
    dataset: str | None = Query(None, description="Optional dataset filter"),
    db: Session = Depends(get_db),
) -> ResolutionScalingResponse:
    """
    Return median execution time vs pixel count across recorded resolutions.
    Filterable by kernel, backend target, and dataset source.
    """
    return get_resolution_scaling_analysis(db, kernel=kernel, backend=backend, dataset_name=dataset)


@router.get("/analytics/crossover", response_model=CrossoverResponse)
def analytics_crossover(
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    dataset: str | None = Query(None, description="Optional dataset filter (DIV2K, Kodak, synthetic)"),
    db: Session = Depends(get_db),
) -> CrossoverResponse:
    """
    Return empirical CPU vs GPU crossover analysis across matched workloads.
    Compares Scalar, AVX2 SIMD, OpenCL Pure Kernel, and OpenCL End-to-End latency.
    """
    return get_crossover_analysis(db, kernel=kernel, dataset_name=dataset)


@router.get("/analytics/repeatability", response_model=RepeatabilityResponse)
def analytics_repeatability(
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    dataset: str | None = Query(None, description="Filter by dataset (DIV2K, Kodak, synthetic)"),
    db: Session = Depends(get_db),
) -> RepeatabilityResponse:
    """
    Return multi-session repeatability analysis for strictly matched workloads across independent runs.
    Reports within-session variability (CV_within) and between-session variability (CV_between).
    """
    return get_repeatability_analysis(db, kernel=kernel, dataset_name=dataset)


@router.get("/analytics/generalization", response_model=GeneralizationResponse)
def analytics_generalization(
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    dataset: str | None = Query(None, description="Filter by dataset (DIV2K, Kodak, synthetic)"),
    db: Session = Depends(get_db),
) -> GeneralizationResponse:
    """
    Return multi-image generalization analysis across controlled subsets of real photographic images.
    Isolates image-to-image content sensitivity (CV_image) from dimensional scaling.
    """
    return get_generalization_analysis(db, kernel=kernel, dataset_name=dataset)


@router.get("/analytics/datasets", response_model=AnalyticsDatasetsResponse)
def analytics_datasets(db: Session = Depends(get_db)) -> AnalyticsDatasetsResponse:
    """Return list of distinct datasets recorded in benchmark telemetry."""
    return get_analytics_datasets(db)


# ── Research Reports & Data Export Endpoints ─────────────────────────────────


@router.get("/reports/preview", response_model=ReportPreviewResponse)
def reports_preview(
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    backend: str | None = Query(None, description="Filter by compute backend"),
    dataset: str | None = Query(None, description="Filter by dataset (DIV2K, Kodak, synthetic, imported)"),
    dataset_split: str | None = Query(None, description="Filter by split"),
    width: int | None = Query(None, description="Filter by width"),
    height: int | None = Query(None, description="Filter by height"),
    start_date: str | None = Query(None, description="ISO start date"),
    end_date: str | None = Query(None, description="ISO end date"),
    job_id: str | None = Query(None, description="Filter by job ID substring"),
    limit: int = Query(25, ge=1, le=200, description="Max preview rows"),
    db: Session = Depends(get_db),
) -> ReportPreviewResponse:
    """Return filtered record count, distinct facets, and sample benchmark records."""
    return get_reports_preview(
        db,
        kernel=kernel,
        backend=backend,
        dataset=dataset,
        dataset_split=dataset_split,
        width=width,
        height=height,
        start_date=start_date,
        end_date=end_date,
        job_id=job_id,
        limit=limit,
    )


@router.get("/reports/benchmarks.csv")
def export_benchmarks_csv(
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    backend: str | None = Query(None, description="Filter by compute backend"),
    dataset: str | None = Query(None, description="Filter by dataset"),
    dataset_split: str | None = Query(None, description="Filter by split"),
    width: int | None = Query(None, description="Filter by width"),
    height: int | None = Query(None, description="Filter by height"),
    start_date: str | None = Query(None, description="ISO start date"),
    end_date: str | None = Query(None, description="ISO end date"),
    job_id: str | None = Query(None, description="Filter by job ID"),
    db: Session = Depends(get_db),
):
    """
    Export actual recorded benchmark telemetry as RFC-4180 compliant CSV.
    Supports granular filtering across kernels, backends, datasets, and timestamps.
    """
    runs = filter_benchmark_runs(
        db,
        kernel=kernel,
        backend=backend,
        dataset=dataset,
        dataset_split=dataset_split,
        width=width,
        height=height,
        start_date=start_date,
        end_date=end_date,
        job_id=job_id,
    )

    csv_data = generate_benchmarks_csv(runs)
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    filename = f"pixelforge_benchmarks_{timestamp_str}.csv"

    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Total-Records": str(len(runs)),
        },
    )


@router.post("/reports/benchmarks.pdf")
def export_benchmarks_pdf(
    body: PdfReportRequest,
    db: Session = Depends(get_db),
):
    """
    Generate an academic publication-quality PDF report with empirical benchmark
    comparisons, latency tables, SIMD speedup charts, and methodology details.
    """
    runs = filter_benchmark_runs(
        db,
        kernel=body.kernel,
        backend=body.backend,
        dataset=body.dataset,
        dataset_split=body.dataset_split,
        width=body.width,
        height=body.height,
        start_date=body.start_date,
        end_date=body.end_date,
        job_id=body.job_id,
    )

    filter_meta = {
        "Kernel": body.kernel or "All",
        "Backend": body.backend or "All",
        "Dataset": body.dataset or "All",
        "Split": body.dataset_split,
        "Resolution": f"{body.width}x{body.height}" if body.width and body.height else None,
        "Job ID": body.job_id,
    }

    pdf_bytes = generate_benchmarks_pdf(
        runs=runs,
        title=body.title,
        author=body.author,
        notes=body.notes,
        filter_metadata=filter_meta,
    )

    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    filename = f"pixelforge_research_report_{timestamp_str}.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Total-Records": str(len(runs)),
        },
    )


@router.get("/reports/benchmarks.pdf")
def export_benchmarks_pdf_get(
    kernel: str | None = Query(None, description="Filter by kernel ID"),
    backend: str | None = Query(None, description="Filter by compute backend"),
    dataset: str | None = Query(None, description="Filter by dataset"),
    dataset_split: str | None = Query(None, description="Filter by split"),
    width: int | None = Query(None, description="Filter by width"),
    height: int | None = Query(None, description="Filter by height"),
    start_date: str | None = Query(None, description="ISO start date"),
    end_date: str | None = Query(None, description="ISO end date"),
    job_id: str | None = Query(None, description="Filter by job ID"),
    title: str = Query("PixelForge Heterogeneous Computing Benchmark Report"),
    author: str = Query("PixelForge Research Team"),
    notes: str | None = Query(None),
    db: Session = Depends(get_db),
):
    """GET variant of PDF report export for direct URL downloads."""
    req = PdfReportRequest(
        title=title,
        author=author,
        notes=notes,
        kernel=kernel,
        backend=backend,
        dataset=dataset,
        dataset_split=dataset_split,
        width=width,
        height=height,
        start_date=start_date,
        end_date=end_date,
        job_id=job_id,
    )
    return export_benchmarks_pdf(req, db)


# ── ML Architecture Recommendation Endpoints ────────────────────────────────


@router.post("/ml/predict", response_model=MLPredictionResponse)
def predict_ml_architecture(req: MLPredictionRequest):
    """Predict execution latencies and recommend the optimal hardware backend."""
    try:
        return ml_service.predict_recommendation(
            kernel=req.kernel,
            width=req.width,
            height=req.height,
            channels=req.channels,
            parameters=req.parameters,
            available_backends=req.available_backends,
        )
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        )


@router.get("/ml/evaluation", response_model=MLEvaluationResponse)
def get_ml_model_evaluation():
    """Retrieve held-out grouped validation metrics across evaluated models."""
    return ml_service.get_evaluation()


@router.post("/advisor/predict", response_model=MLPredictionResponse)
def predict_advisor_architecture(req: MLPredictionRequest):
    """Alias for ML architecture prediction."""
    return predict_ml_architecture(req)


@router.get("/advisor/evaluation", response_model=MLEvaluationResponse)
def get_advisor_model_evaluation():
    """Alias for ML model evaluation."""
    return get_ml_model_evaluation()


@router.post("/advisor/recommend", response_model=MLPredictionResponse)
def recommend_advisor_architecture(req: MLPredictionRequest):
    """Legacy alias for ML architecture recommendation."""
    return predict_ml_architecture(req)


@router.get("/advisor/rules")
def get_advisor_rules():
    """Legacy alias returning rule and ML model metadata."""
    return {
        "status": "active",
        "engine": "Log-Ridge Regression",
        "description": "Hardware-specific latency prediction trained on 456 audited baseline records.",
        "evaluation": ml_service.get_evaluation(),
    }



