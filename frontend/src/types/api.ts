export interface HealthResponse {
  status: string;
  version: string;
  database: string;
}

export interface ProjectResponse {
  name: string;
  version: string;
  description: string;
  phase: string;
  architecture_backends: string[];
}

export interface KernelInfo {
  id: string;
  name: string;
  category: string;
  description: string;
  status: string;
  native_cpu_status: string;
  api_integration_status: string;
  ui_status: string;
  opencl_status: string;
  cuda_status: string;
  parameters: string[];
}

export interface KernelsResponse {
  kernels: KernelInfo[];
  total: number;
}

export interface BackendInfo {
  id: string;
  name: string;
  type: string;
  status: string;
  description: string;
  capabilities: string[];
}

export interface BackendsResponse {
  backends: BackendInfo[];
}

export interface ProcessResponse {
  status: string;
  kernel: string;
  backend: string;
  input_width: number;
  input_height: number;
  input_channels: number;
  output_width: number;
  output_height: number;
  output_channels: number;
  processing_time_ms: number;
  image_data: string;
  metrics?: Record<string, number | string>;
  output_image_url?: string;
  throughput_mpps?: number;
  speedup_vs_scalar?: number;
}

export interface BenchmarkRequest {
  kernel: string;
  backend: string;
  width: number;
  height: number;
  parameters?: Record<string, any>;
  warmup?: number;
  repetitions?: number;
  compare_scalar?: boolean;
  dataset_name?: string;
  dataset_split?: string;
  image_id?: string;
}

export interface BenchmarkResultDetail {
  job_id: string;
  kernel: string;
  backend: string;
  width: number;
  height: number;
  warmup_iterations: number;
  repetitions: number;
  min_time_ms: number;
  max_time_ms: number;
  mean_time_ms: number;
  median_time_ms: number;
  stddev_time_ms: number;
  throughput_mpps: number;
  h2d_time_ms?: number | null;
  d2h_time_ms?: number | null;
  end_to_end_ms?: number | null;
  kernel_time_ms?: number | null;
  raw_timings_ms: number[];
  correctness_status: string;
  hardware_name: string;
  parameters: Record<string, any>;
  metadata: Record<string, any>;
  dataset_name?: string | null;
  dataset_split?: string | null;
  image_id?: string | null;
  batch_job_id?: string | null;
  created_at: string;
  is_protected?: boolean;
  record_type?: 'protected' | 'demonstration';
}

export interface BenchmarkResponse {
  status: string;
  primary_run: BenchmarkResultDetail;
  scalar_baseline?: BenchmarkResultDetail | null;
  speedup?: number | null;
  notes: string[];
}

export interface BenchmarkRunRecord {
  id: number;
  job_id: string;
  kernel: string;
  backend: string;
  width?: number | null;
  height?: number | null;
  repetitions?: number | null;
  warmup_iterations?: number | null;
  kernel_time_ms?: number | null;
  h2d_time_ms?: number | null;
  d2h_time_ms?: number | null;
  end_to_end_ms?: number | null;
  min_time_ms?: number | null;
  max_time_ms?: number | null;
  mean_time_ms?: number | null;
  median_time_ms?: number | null;
  stddev_time_ms?: number | null;
  throughput_mpps?: number | null;
  correctness_status?: string | null;
  hardware_name?: string | null;
  parameters_json?: string | null;
  dataset_name?: string | null;
  dataset_split?: string | null;
  image_id?: string | null;
  batch_job_id?: string | null;
  created_at: string;
  is_protected?: boolean;
  record_type?: 'protected' | 'demonstration';
}

// ── Dataset Types (Phase 3C) ─────────────────────────────────────────────────

export interface DatasetImage {
  id: number;
  image_id: string;
  dataset_name: string;
  split?: string | null;
  filename: string;
  relative_path: string;
  width: number;
  height: number;
  channels: number;
  image_mode: string;
  file_format: string;
  file_size_bytes: number;
  sha256: string;
  is_corrupted: number;
  imported_at: string;
}

export interface DatasetSplitInfo {
  split: string;
  count: number;
}

export interface DatasetInfo {
  id: string;
  name: string;
  description: string;
  provenance: string;
  source_url?: string | null;
  license: string;
  total_images: number;
  splits: DatasetSplitInfo[];
  total_size_bytes: number;
  formats: string[];
  status: 'Available' | 'Empty' | 'Partially Imported';
}

export interface DatasetListResponse {
  datasets: DatasetInfo[];
  total_datasets: number;
}

export interface DatasetImageListResponse {
  items: DatasetImage[];
  total: number;
  page: number;
  page_size: number;
}

export interface DatasetScanResponse {
  status: string;
  scanned_files: number;
  new_images: number;
  updated_images: number;
  corrupted_files: number;
  skipped_files: number;
  duration_ms: number;
  message: string;
}

export interface DatasetImportResponse {
  status: string;
  imported_count: number;
  skipped_count: number;
  corrupted_count: number;
  duplicate_count?: number;
  imported_images: DatasetImage[];
  message: string;
}

export interface BatchDeleteRunsResponse {
  status: string;
  deleted_count: number;
  rejected_protected_count: number;
  message: string;
  rejected_protected_job_ids: string[];
}

export interface ClearDemoHistoryResponse {
  status: string;
  deleted_count: number;
  remaining_total: number;
  message: string;
}

// ── Batch Benchmark Types ────────────────────────────────────────────────────

export interface BatchBenchmarkRequest {
  kernel: string;
  backend: string;
  dataset_name: string;
  dataset_split?: string;
  image_ids?: string[];
  parameters?: Record<string, any>;
  warmup?: number;
  repetitions?: number;
  compare_scalar?: boolean;
  limit?: number;
}

export interface ImageBenchmarkResult {
  image_id: string;
  filename: string;
  width: number;
  height: number;
  avx2_time_ms?: number | null;
  scalar_time_ms?: number | null;
  speedup?: number | null;
  throughput_mpps: number;
  correctness_status: string;
}

export interface BatchBenchmarkResponse {
  status: string;
  batch_job_id: string;
  kernel: string;
  backend: string;
  dataset_name: string;
  dataset_split?: string | null;
  total_images: number;
  successful_images: number;
  failed_images: number;
  aggregate_median_time_ms?: number | null;
  aggregate_mean_time_ms?: number | null;
  aggregate_throughput_mpps?: number | null;
  mean_speedup?: number | null;
  median_speedup?: number | null;
  min_speedup?: number | null;
  max_speedup?: number | null;
  results: ImageBenchmarkResult[];
  notes: string[];
}

export interface AnalyticsDatasetItem {
  dataset_name: string;
  display_name: string;
  total_runs: number;
}

export interface AnalyticsDatasetsResponse {
  datasets: AnalyticsDatasetItem[];
}

export interface BenchmarkHistoryResponse {
  runs: BenchmarkRunRecord[];
  total: number;
}

export interface AnalyticsSummaryResponse {
  total_runs: number;
  distinct_kernels: number;
  available_backends: string[];
  avg_execution_time_ms?: number | null;
  best_avx2_speedup?: number | null;
  best_speedup_kernel?: string | null;
  latest_benchmark_time?: string | null;
}

export interface KernelComparisonItem {
  kernel: string;
  kernel_name: string;
  width: number;
  height: number;
  parameters: Record<string, any>;
  scalar_median_ms?: number | null;
  avx2_median_ms?: number | null;
  scalar_throughput_mpps?: number | null;
  avx2_throughput_mpps?: number | null;
  gpu_median_ms?: number | null;
  gpu_kernel_ms?: number | null;
  gpu_throughput_mpps?: number | null;
  speedup?: number | null;
  has_matching_pair: boolean;
}

export interface KernelComparisonResponse {
  comparisons: KernelComparisonItem[];
  total: number;
}

export interface SpeedupItem {
  kernel: string;
  kernel_name: string;
  width: number;
  height: number;
  scalar_median_ms: number;
  avx2_median_ms: number;
  speedup: number;
  is_faster: boolean;
  notes?: string | null;
}

export interface SpeedupResponse {
  speedups: SpeedupItem[];
  total: number;
}

export interface ThroughputItem {
  kernel: string;
  kernel_name: string;
  backend: string;
  width: number;
  height: number;
  median_time_ms: number;
  throughput_mpps: number;
}

export interface ThroughputResponse {
  items: ThroughputItem[];
  total: number;
}

export interface ResolutionScalingItem {
  kernel: string;
  kernel_name: string;
  backend: string;
  width: number;
  height: number;
  pixel_count: number;
  median_time_ms: number;
  throughput_mpps: number;
}

export interface ResolutionScalingResponse {
  points: ResolutionScalingItem[];
  total: number;
}

export interface CrossoverItem {
  kernel: string;
  kernel_name: string;
  dataset_name?: string | null;
  width: number;
  height: number;
  pixel_count: number;
  parameters: Record<string, any>;
  scalar_time_ms?: number | null;
  avx2_time_ms?: number | null;
  gpu_kernel_time_ms?: number | null;
  gpu_h2d_ms?: number | null;
  gpu_d2h_ms?: number | null;
  gpu_e2e_ms?: number | null;
  speedup_kernel_vs_scalar?: number | null;
  speedup_kernel_vs_avx2?: number | null;
  speedup_e2e_vs_scalar?: number | null;
  speedup_e2e_vs_avx2?: number | null;
  crossover_status: string;
  correctness_status: string;
  matched_run_count: number;
}

export interface CrossoverResponse {
  items: CrossoverItem[];
  total: number;
  crossover_summary?: string | null;
}

// ── Report Generation & Export Interfaces ─────────────────────────────────────

export interface ReportFilterParams {
  kernel?: string;
  backend?: string;
  dataset?: string;
  dataset_split?: string;
  width?: number;
  height?: number;
  start_date?: string;
  end_date?: string;
  job_id?: string;
  limit?: number;
}

export interface ReportPreviewResponse {
  total_matching_runs: number;
  runs: BenchmarkRunRecord[];
  distinct_kernels: string[];
  distinct_backends: string[];
  distinct_datasets: string[];
  min_date?: string | null;
  max_date?: string | null;
}

export interface PdfReportRequest {
  title: string;
  author: string;
  notes?: string;
  kernel?: string;
  backend?: string;
  dataset?: string;
  dataset_split?: string;
  width?: number;
  height?: number;
  start_date?: string;
  end_date?: string;
  job_id?: string;
}

// ── Repeatability & Generalization Interfaces (Phase 4C) ─────────────────────

export interface RepeatabilitySessionItem {
  session_id: string;
  backend: string;
  repetitions: number;
  warmup_iterations: number;
  median_time_ms: number;
  mean_time_ms: number;
  stddev_time_ms: number;
  min_time_ms: number;
  max_time_ms: number;
  cv_within_pct: number;
  kernel_time_ms?: number | null;
  h2d_time_ms?: number | null;
  d2h_time_ms?: number | null;
  end_to_end_ms?: number | null;
  residual_ms?: number | null;
  throughput_mpps: number;
  correctness_status: string;
}

export interface RepeatabilityItem {
  kernel: string;
  kernel_name: string;
  dataset_name: string;
  image_id?: string | null;
  width: number;
  height: number;
  pixel_count: number;
  parameters: Record<string, any>;
  sessions: RepeatabilitySessionItem[];
  session_count: number;
  avx2_between_mean_ms?: number | null;
  avx2_between_std_ms?: number | null;
  avx2_between_cv_pct?: number | null;
  gpu_k_between_mean_ms?: number | null;
  gpu_k_between_std_ms?: number | null;
  gpu_k_between_cv_pct?: number | null;
  gpu_e2e_between_mean_ms?: number | null;
  gpu_e2e_between_std_ms?: number | null;
  gpu_e2e_between_cv_pct?: number | null;
  speedup_kernel_vs_avx2?: number | null;
  speedup_e2e_vs_avx2?: number | null;
  repeatability_classification: string;
}

export interface RepeatabilityResponse {
  items: RepeatabilityItem[];
  total: number;
  distinct_sessions: string[];
}

export interface GeneralizationImageItem {
  image_id: string;
  filename: string;
  dataset_name: string;
  width: number;
  height: number;
  pixel_count: number;
  scalar_time_ms?: number | null;
  avx2_time_ms?: number | null;
  gpu_kernel_time_ms?: number | null;
  gpu_e2e_ms?: number | null;
  residual_ms?: number | null;
  speedup_kernel_vs_avx2?: number | null;
  speedup_e2e_vs_avx2?: number | null;
  speedup_avx2_vs_scalar?: number | null;
  correctness_status: string;
  max_ae?: number | null;
  mae?: number | null;
}

export interface GeneralizationItem {
  kernel: string;
  kernel_name: string;
  dataset_name: string;
  width: number;
  height: number;
  pixel_count: number;
  parameters: Record<string, any>;
  images: GeneralizationImageItem[];
  image_count: number;
  avx2_image_cv_pct?: number | null;
  gpu_k_image_cv_pct?: number | null;
  gpu_e2e_image_cv_pct?: number | null;
  avg_speedup_kernel_vs_avx2?: number | null;
  avg_speedup_e2e_vs_avx2?: number | null;
  crossover_regime: string;
}

export interface GeneralizationResponse {
  items: GeneralizationItem[];
  total: number;
}

export interface ExperimentRunRequest {
  session_id?: string | null;
  dataset_names?: string[];
  kernels?: string[];
  warmup?: number;
  repetitions?: number;
  image_ids?: string[] | null;
}

export interface ExperimentRunResponse {
  status: string;
  session_id: string;
  total_runs_executed: number;
  kernels_evaluated: string[];
  datasets_evaluated: string[];
  duration_seconds: number;
  message: string;
}

export interface MLPredictionRequest {
  kernel: string;
  width: number;
  height: number;
  channels?: number;
  parameters?: Record<string, any>;
}

export interface MLPredictionResponse {
  recommended_backend: string;
  predicted_latencies_ms: {
    cpu_scalar: number;
    cpu_avx2: number;
    gpu_opencl: number;
    [key: string]: number;
  };
  speedup_vs_scalar: number;
  speedup_vs_avx2: number;
  reason: string;
  model_name: string;
  model_accuracy_pct: number;
  mean_regret_ms: number;
  test_workload_count?: number;
  training_records_count?: number;
  workload_support_status?: 'supported' | 'extrapolated' | 'underflow_boundary' | 'unsupported';
  insufficient_evidence?: boolean;
  is_near_tie?: boolean;
  runner_up_backend?: string;
  near_tie_note?: string;
  physical_bounds?: Record<
    string,
    {
      min_phys_ms: number;
      max_phys_ms: number;
      bound_reason: string;
    }
  >;
  evidence_limitation: string;
  workload: {
    kernel: string;
    width: number;
    height: number;
    megapixels: number;
    channels?: number;
    parameters: Record<string, any>;
  };
}

export interface ModelComparisonMetrics {
  mae_ms: number;
  rmse_ms: number;
  mape_pct?: number;
  selection_accuracy: number;
  selection_accuracy_pct: number;
  mean_regret_ms: number;
  correct_count: number;
  test_count: number;
  per_backend_mae: Record<string, number>;
}

export interface PerKernelEvaluation {
  test_workloads: number;
  accuracy_pct: number;
  mae_ms: number;
}

export interface MLEvaluationResponse {
  training_source: string;
  total_usable_records: number;
  distinct_workloads: number;
  train_workload_count: number;
  held_out_test_workload_count: number;
  resolution_range?: string;
  selected_model: string;
  models_compared: Record<string, ModelComparisonMetrics>;
  per_kernel_evaluation?: Record<string, PerKernelEvaluation>;
  feature_names: string[];
  test_workloads: Array<{
    kernel: string;
    width: number;
    height: number;
    parameters?: Record<string, any>;
    actual_medians: Record<string, number | null>;
  }>;
}


