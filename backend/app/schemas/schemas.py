"""
Pydantic response models for the PixelForge API.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ── Health & Project ─────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str


class ProjectResponse(BaseModel):
    name: str
    version: str
    description: str
    phase: str
    architecture_backends: list[str]


# ── Kernels ──────────────────────────────────────────────────────────────────


class KernelInfo(BaseModel):
    id: str
    name: str
    category: str
    description: str
    status: str
    native_cpu_status: str
    api_integration_status: str
    ui_status: str
    opencl_status: str
    cuda_status: str
    parameters: list[str]


class KernelsResponse(BaseModel):
    kernels: list[KernelInfo]
    total: int


# ── Backends ─────────────────────────────────────────────────────────────────


class BackendInfo(BaseModel):
    id: str
    name: str
    type: str
    status: str
    description: str
    capabilities: list[str]


class BackendsResponse(BaseModel):
    backends: list[BackendInfo]


# ── Database record schemas ──────────────────────────────────────────────────


class ImageRecordSchema(BaseModel):
    id: int
    filename: str
    file_path: str
    width: int | None = None
    height: int | None = None
    channels: int | None = None
    source_dataset: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class BenchmarkRunSchema(BaseModel):
    id: int
    job_id: str
    kernel: str
    backend: str
    width: int | None = None
    height: int | None = None
    repetitions: int | None = None
    warmup_iterations: int | None = None
    kernel_time_ms: float | None = None
    min_time_ms: float | None = None
    max_time_ms: float | None = None
    mean_time_ms: float | None = None
    median_time_ms: float | None = None
    stddev_time_ms: float | None = None
    h2d_time_ms: float | None = None
    d2h_time_ms: float | None = None
    end_to_end_ms: float | None = None
    throughput_mpps: float | None = None
    correctness_status: str | None = None
    hardware_name: str | None = None
    parameters_json: str | None = None
    raw_timings_json: str | None = None
    raw_e2e_json: str | None = None
    raw_h2d_json: str | None = None
    raw_d2h_json: str | None = None
    residual_ms: float | None = None
    error_metric_value: float | None = None
    error_metric_mae: float | None = None
    session_id: str | None = None
    dataset_name: str | None = None
    dataset_split: str | None = None
    image_id: str | None = None
    batch_job_id: str | None = None
    created_at: datetime
    is_protected: bool = True
    record_type: str = "protected"

    model_config = {"from_attributes": True}


# ── Dataset Schemas (Phase 3C) ────────────────────────────────────────────────


class DatasetImageSchema(BaseModel):
    id: int
    image_id: str
    dataset_name: str
    split: str | None = None
    filename: str
    relative_path: str
    width: int
    height: int
    channels: int
    image_mode: str
    file_format: str
    file_size_bytes: int
    sha256: str
    is_corrupted: int = 0
    imported_at: datetime

    model_config = {"from_attributes": True}


class DatasetSplitInfo(BaseModel):
    split: str
    count: int


class DatasetInfo(BaseModel):
    id: str
    name: str
    description: str
    provenance: str
    source_url: str | None = None
    license: str
    total_images: int
    splits: list[DatasetSplitInfo] = Field(default_factory=list)
    total_size_bytes: int = 0
    formats: list[str] = Field(default_factory=list)
    status: str  # "Available", "Empty", "Partially Imported"


class DatasetListResponse(BaseModel):
    datasets: list[DatasetInfo]
    total_datasets: int


class DatasetImageListResponse(BaseModel):
    items: list[DatasetImageSchema]
    total: int
    page: int
    page_size: int


class DatasetScanResponse(BaseModel):
    status: str
    scanned_files: int
    new_images: int
    updated_images: int
    corrupted_files: int
    skipped_files: int
    duration_ms: float
    message: str


class DatasetImportResponse(BaseModel):
    status: str
    imported_count: int
    skipped_count: int
    corrupted_count: int
    duplicate_count: int = 0
    imported_images: list[DatasetImageSchema] = Field(default_factory=list)
    message: str


# ── Benchmark Request / Response Schemas ─────────────────────────────────────


class BenchmarkRequest(BaseModel):
    kernel: str
    backend: str = "cpu_avx2"
    width: int = 1920
    height: int = 1080
    parameters: dict[str, Any] = Field(default_factory=dict)
    warmup: int = 5
    repetitions: int = 30
    compare_scalar: bool = False
    # Phase 3C dataset integration
    dataset_name: str | None = None
    dataset_split: str | None = None
    image_id: str | None = None
    # Phase 4C reproducibility tracking
    session_id: str | None = None


class BenchmarkResultDetail(BaseModel):
    job_id: str
    kernel: str
    backend: str
    width: int
    height: int
    warmup_iterations: int
    repetitions: int
    kernel_time_ms: float | None = None
    min_time_ms: float
    max_time_ms: float
    mean_time_ms: float
    median_time_ms: float
    stddev_time_ms: float
    throughput_mpps: float
    h2d_time_ms: float | None = None
    d2h_time_ms: float | None = None
    end_to_end_ms: float | None = None
    residual_ms: float | None = None
    raw_timings_ms: list[float] = Field(default_factory=list)
    raw_e2e_ms: list[float] = Field(default_factory=list)
    raw_h2d_ms: list[float] = Field(default_factory=list)
    raw_d2h_ms: list[float] = Field(default_factory=list)
    error_metric_value: float | None = None
    error_metric_mae: float | None = None
    correctness_status: str
    hardware_name: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    dataset_name: str | None = None
    dataset_split: str | None = None
    image_id: str | None = None
    batch_job_id: str | None = None
    session_id: str | None = None
    created_at: datetime


class BenchmarkResponse(BaseModel):
    status: str
    primary_run: BenchmarkResultDetail
    scalar_baseline: BenchmarkResultDetail | None = None
    speedup: float | None = None
    notes: list[str] = Field(default_factory=list)


class BatchBenchmarkRequest(BaseModel):
    kernel: str
    backend: str = "cpu_avx2"
    dataset_name: str = "DIV2K"
    dataset_split: str | None = None
    image_ids: list[str] | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    warmup: int = 2
    repetitions: int = 5
    compare_scalar: bool = True
    limit: int = 20


class ImageBenchmarkResult(BaseModel):
    image_id: str
    filename: str
    width: int
    height: int
    primary_time_ms: float | None = None
    avx2_time_ms: float | None = None
    scalar_time_ms: float | None = None
    kernel_time_ms: float | None = None
    h2d_time_ms: float | None = None
    d2h_time_ms: float | None = None
    end_to_end_ms: float | None = None
    speedup: float | None = None
    throughput_mpps: float = 0.0
    correctness_status: str = "PASS"


class BatchBenchmarkResponse(BaseModel):
    status: str
    batch_job_id: str
    kernel: str
    backend: str
    dataset_name: str
    dataset_split: str | None = None
    total_images: int
    successful_images: int
    failed_images: int
    aggregate_median_time_ms: float | None = None
    aggregate_mean_time_ms: float | None = None
    aggregate_throughput_mpps: float | None = None
    mean_speedup: float | None = None
    median_speedup: float | None = None
    min_speedup: float | None = None
    max_speedup: float | None = None
    results: list[ImageBenchmarkResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class AnalyticsDatasetItem(BaseModel):
    dataset_name: str
    display_name: str
    total_runs: int


class AnalyticsDatasetsResponse(BaseModel):
    datasets: list[AnalyticsDatasetItem]


class BenchmarkHistoryResponse(BaseModel):
    runs: list[BenchmarkRunSchema]
    total: int


class BatchDeleteRunsRequest(BaseModel):
    job_ids: list[str]


class BatchDeleteRunsResponse(BaseModel):
    status: str
    deleted_count: int
    rejected_protected_count: int
    message: str
    rejected_protected_job_ids: list[str] = Field(default_factory=list)


class ClearDemoHistoryResponse(BaseModel):
    status: str
    deleted_count: int
    remaining_total: int
    message: str


# ── Analytics API Schemas ────────────────────────────────────────────────────


class AnalyticsSummaryResponse(BaseModel):
    total_runs: int
    distinct_kernels: int
    available_backends: list[str]
    avg_execution_time_ms: float | None = None
    best_avx2_speedup: float | None = None
    best_speedup_kernel: str | None = None
    latest_benchmark_time: datetime | None = None


class KernelComparisonItem(BaseModel):
    kernel: str
    kernel_name: str
    width: int
    height: int
    parameters: dict[str, Any] = Field(default_factory=dict)
    scalar_median_ms: float | None = None
    avx2_median_ms: float | None = None
    scalar_throughput_mpps: float | None = None
    avx2_throughput_mpps: float | None = None
    gpu_median_ms: float | None = None
    gpu_kernel_ms: float | None = None
    gpu_throughput_mpps: float | None = None
    speedup: float | None = None
    has_matching_pair: bool = False


class KernelComparisonResponse(BaseModel):
    comparisons: list[KernelComparisonItem]
    total: int


class SpeedupItem(BaseModel):
    kernel: str
    kernel_name: str
    width: int
    height: int
    scalar_median_ms: float
    avx2_median_ms: float
    speedup: float
    is_faster: bool
    notes: str | None = None


class SpeedupResponse(BaseModel):
    speedups: list[SpeedupItem]
    total: int


class ThroughputItem(BaseModel):
    kernel: str
    kernel_name: str
    backend: str
    width: int
    height: int
    median_time_ms: float
    throughput_mpps: float


class ThroughputResponse(BaseModel):
    items: list[ThroughputItem]
    total: int


class ResolutionScalingItem(BaseModel):
    kernel: str
    kernel_name: str
    backend: str
    width: int
    height: int
    pixel_count: int
    median_time_ms: float
    throughput_mpps: float


class ResolutionScalingResponse(BaseModel):
    points: list[ResolutionScalingItem]
    total: int


class CrossoverItem(BaseModel):
    kernel: str
    kernel_name: str
    dataset_name: str | None = None
    width: int
    height: int
    pixel_count: int
    parameters: dict[str, Any] = Field(default_factory=dict)
    scalar_time_ms: float | None = None
    avx2_time_ms: float | None = None
    gpu_kernel_time_ms: float | None = None
    gpu_h2d_ms: float | None = None
    gpu_d2h_ms: float | None = None
    gpu_e2e_ms: float | None = None
    speedup_kernel_vs_scalar: float | None = None
    speedup_kernel_vs_avx2: float | None = None
    speedup_e2e_vs_scalar: float | None = None
    speedup_e2e_vs_avx2: float | None = None
    crossover_status: str
    correctness_status: str
    matched_run_count: int


class CrossoverResponse(BaseModel):
    items: list[CrossoverItem]
    total: int
    crossover_summary: str | None = None


# ── Repeatability & Workload Generalization Schemas (Phase 4C) ────────────────


class RepeatabilitySessionItem(BaseModel):
    session_id: str
    backend: str
    repetitions: int
    warmup_iterations: int
    median_time_ms: float
    mean_time_ms: float
    stddev_time_ms: float
    min_time_ms: float
    max_time_ms: float
    cv_within_pct: float  # Within-session variability: (stddev / mean) * 100
    kernel_time_ms: float | None = None
    h2d_time_ms: float | None = None
    d2h_time_ms: float | None = None
    end_to_end_ms: float | None = None
    residual_ms: float | None = None
    throughput_mpps: float
    correctness_status: str


class RepeatabilityItem(BaseModel):
    kernel: str
    kernel_name: str
    dataset_name: str
    image_id: str | None = None
    width: int
    height: int
    pixel_count: int
    parameters: dict[str, Any] = Field(default_factory=dict)
    sessions: list[RepeatabilitySessionItem]
    session_count: int
    # Between-session variability statistics (across independent session medians)
    avx2_between_mean_ms: float | None = None
    avx2_between_std_ms: float | None = None
    avx2_between_cv_pct: float | None = None
    gpu_k_between_mean_ms: float | None = None
    gpu_k_between_std_ms: float | None = None
    gpu_k_between_cv_pct: float | None = None
    gpu_e2e_between_mean_ms: float | None = None
    gpu_e2e_between_std_ms: float | None = None
    gpu_e2e_between_cv_pct: float | None = None
    speedup_kernel_vs_avx2: float | None = None
    speedup_e2e_vs_avx2: float | None = None
    repeatability_classification: str


class RepeatabilityResponse(BaseModel):
    items: list[RepeatabilityItem]
    total: int
    distinct_sessions: list[str] = Field(default_factory=list)


class GeneralizationImageItem(BaseModel):
    image_id: str
    filename: str
    dataset_name: str
    width: int
    height: int
    pixel_count: int
    scalar_time_ms: float | None = None
    avx2_time_ms: float | None = None
    gpu_kernel_time_ms: float | None = None
    gpu_e2e_ms: float | None = None
    residual_ms: float | None = None
    speedup_kernel_vs_avx2: float | None = None
    speedup_e2e_vs_avx2: float | None = None
    speedup_avx2_vs_scalar: float | None = None
    correctness_status: str
    max_ae: float | None = None
    mae: float | None = None


class GeneralizationItem(BaseModel):
    kernel: str
    kernel_name: str
    dataset_name: str
    width: int
    height: int
    pixel_count: int
    parameters: dict[str, Any] = Field(default_factory=dict)
    images: list[GeneralizationImageItem]
    image_count: int
    # Content sensitivity / image-to-image variability statistics
    avx2_image_cv_pct: float | None = None
    gpu_k_image_cv_pct: float | None = None
    gpu_e2e_image_cv_pct: float | None = None
    avg_speedup_kernel_vs_avx2: float | None = None
    avg_speedup_e2e_vs_avx2: float | None = None
    crossover_regime: str


class GeneralizationResponse(BaseModel):
    items: list[GeneralizationItem]
    total: int


class ExperimentRunRequest(BaseModel):
    session_id: str | None = None
    dataset_names: list[str] = Field(default_factory=lambda: ["synthetic", "Kodak", "DIV2K"])
    kernels: list[str] = Field(default_factory=list)
    warmup: int = 3
    repetitions: int = 15
    image_ids: list[str] | None = None


class ExperimentRunResponse(BaseModel):
    status: str
    session_id: str
    total_runs_executed: int
    kernels_evaluated: list[str]
    datasets_evaluated: list[str]
    duration_seconds: float
    message: str


# ── Image Processing API Schemas ─────────────────────────────────────────────


class ProcessResponse(BaseModel):
    status: str
    kernel: str
    backend: str
    input_width: int
    input_height: int
    input_channels: int
    output_width: int
    output_height: int
    output_channels: int
    processing_time_ms: float
    image_data: str
    metrics: dict[str, float | str] | None = None


# ── Report Generation & Export Schemas ─────────────────────────────────────────


class ReportFilterParams(BaseModel):
    kernel: str | None = None
    backend: str | None = None
    dataset: str | None = None
    dataset_split: str | None = None
    width: int | None = None
    height: int | None = None
    start_date: str | None = None
    end_date: str | None = None
    job_id: str | None = None


class ReportPreviewResponse(BaseModel):
    total_matching_runs: int
    runs: list[BenchmarkRunSchema]
    distinct_kernels: list[str]
    distinct_backends: list[str]
    distinct_datasets: list[str]
    min_date: datetime | None = None
    max_date: datetime | None = None


class PdfReportRequest(BaseModel):
    title: str = "PixelForge Heterogeneous Computing Benchmark Report"
    author: str = "PixelForge Research Team"
    notes: str | None = None
    kernel: str | None = None
    backend: str | None = None
    dataset: str | None = None
    dataset_split: str | None = None
    width: int | None = None
    height: int | None = None
    start_date: str | None = None
    end_date: str | None = None
    job_id: str | None = None


# ── ML Architecture Recommendation ──────────────────────────────────────────


class MLPredictionRequest(BaseModel):
    kernel: str
    width: int
    height: int
    channels: int = 3
    parameters: dict[str, Any] = Field(default_factory=dict)
    available_backends: list[str] | None = None


class MLPredictionResponse(BaseModel):
    recommended_backend: str
    predicted_latencies_ms: dict[str, float]
    speedup_vs_scalar: float
    speedup_vs_avx2: float
    reason: str
    model_name: str
    model_accuracy_pct: float
    mean_regret_ms: float
    test_workload_count: int | None = None
    training_records_count: int | None = None
    workload_support_status: str = "supported"
    insufficient_evidence: bool = False
    physical_bounds: dict[str, Any] | None = None
    evidence_limitation: str
    workload: dict[str, Any]
    is_near_tie: bool = False
    runner_up_backend: str | None = None
    near_tie_note: str | None = None


class ModelComparisonMetrics(BaseModel):
    mae_ms: float
    rmse_ms: float
    mape_pct: float | None = None
    selection_accuracy: float
    selection_accuracy_pct: float
    mean_regret_ms: float
    correct_count: int
    test_count: int
    per_backend_mae: dict[str, float] = Field(default_factory=dict)


class PerKernelEvaluation(BaseModel):
    test_workloads: int
    accuracy_pct: float
    mae_ms: float


class MLEvaluationResponse(BaseModel):
    training_source: str
    total_usable_records: int
    distinct_workloads: int
    train_workload_count: int
    held_out_test_workload_count: int
    resolution_range: str = "128x128 to 7680x4320"
    selected_model: str
    models_compared: dict[str, ModelComparisonMetrics]
    per_kernel_evaluation: dict[str, PerKernelEvaluation] = Field(default_factory=dict)
    feature_names: list[str] = Field(default_factory=list)
    test_workloads: list[dict[str, Any]] = Field(default_factory=list)


