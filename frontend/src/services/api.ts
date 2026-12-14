import type {
  HealthResponse,
  ProjectResponse,
  KernelsResponse,
  BackendsResponse,
  ProcessResponse,
  BenchmarkRequest,
  BenchmarkResponse,
  BenchmarkHistoryResponse,
  BenchmarkRunRecord,
  BatchBenchmarkRequest,
  BatchBenchmarkResponse,
  BatchDeleteRunsResponse,
  ClearDemoHistoryResponse,
  DatasetListResponse,
  DatasetImageListResponse,
  DatasetImage,
  DatasetScanResponse,
  DatasetImportResponse,
  AnalyticsSummaryResponse,
  KernelComparisonResponse,
  SpeedupResponse,
  ThroughputResponse,
  ResolutionScalingResponse,
  CrossoverResponse,
  AnalyticsDatasetsResponse,
  ReportFilterParams,
  ReportPreviewResponse,
  PdfReportRequest,
  RepeatabilityResponse,
  GeneralizationResponse,
  ExperimentRunRequest,
  ExperimentRunResponse,
  MLPredictionRequest,
  MLPredictionResponse,
  MLEvaluationResponse,
} from '../types/api';

const API_BASE = '/api';

async function fetchJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${endpoint}`, options);
  if (!response.ok) {
    const errorBody = await response.json().catch(() => null);
    const message = errorBody?.detail || `API error: ${response.status} ${response.statusText}`;
    throw new Error(message);
  }
  return response.json();
}

export const api = {
  getHealth: () => fetchJson<HealthResponse>('/health'),
  getProject: () => fetchJson<ProjectResponse>('/project'),
  getKernels: () => fetchJson<KernelsResponse>('/kernels'),
  getBackends: () => fetchJson<BackendsResponse>('/backends'),
  processImage: (formData: FormData) =>
    fetchJson<ProcessResponse>('/process', {
      method: 'POST',
      body: formData,
    }),

  // Benchmark Endpoints
  runBenchmark: (req: BenchmarkRequest) =>
    fetchJson<BenchmarkResponse>('/benchmark/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }),
  runBatchBenchmark: (req: BatchBenchmarkRequest) =>
    fetchJson<BatchBenchmarkResponse>('/benchmark/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }),
  getBenchmarkHistory: (limit = 50, page = 1, kernel?: string, backend?: string) => {
    const params = new URLSearchParams({ limit: limit.toString(), page: page.toString() });
    if (kernel && kernel !== 'all') params.append('kernel', kernel);
    if (backend && backend !== 'all') params.append('backend', backend);
    return fetchJson<BenchmarkHistoryResponse>(`/benchmark/history?${params.toString()}`);
  },
  getBenchmarkJob: (jobId: string) =>
    fetchJson<BenchmarkRunRecord>(`/benchmark/${jobId}`),
  deleteBenchmarkRun: (jobId: string) =>
    fetchJson<{ status: string; message: string; deleted_job_id: string }>(`/benchmark/runs/${jobId}`, {
      method: 'DELETE',
    }),
  deleteBatchBenchmarkRuns: (jobIds: string[]) =>
    fetchJson<BatchDeleteRunsResponse>('/benchmark/runs/delete-batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_ids: jobIds }),
    }),
  clearDemoHistory: () =>
    fetchJson<ClearDemoHistoryResponse>('/benchmark/runs/clear-demo', {
      method: 'POST',
    }),

  // Dataset Endpoints (Phase 3C)
  getDatasets: () =>
    fetchJson<DatasetListResponse>('/datasets'),
  getDatasetImages: (options?: {
    dataset?: string;
    split?: string;
    min_width?: number;
    max_width?: number;
    min_height?: number;
    max_height?: number;
    format?: string;
    page?: number;
    page_size?: number;
  }) => {
    const params = new URLSearchParams();
    if (options?.dataset) params.append('dataset', options.dataset);
    if (options?.split) params.append('split', options.split);
    if (options?.min_width) params.append('min_width', options.min_width.toString());
    if (options?.max_width) params.append('max_width', options.max_width.toString());
    if (options?.min_height) params.append('min_height', options.min_height.toString());
    if (options?.max_height) params.append('max_height', options.max_height.toString());
    if (options?.format) params.append('format', options.format);
    if (options?.page) params.append('page', options.page.toString());
    if (options?.page_size) params.append('page_size', options.page_size.toString());
    const query = params.toString() ? `?${params.toString()}` : '';
    return fetchJson<DatasetImageListResponse>(`/datasets/images${query}`);
  },
  getDatasetImage: (imageId: string) =>
    fetchJson<DatasetImage>(`/datasets/images/${imageId}`),
  getDatasetImageUrl: (imageId: string) =>
    `${API_BASE}/datasets/images/${imageId}/file`,
  scanDatasets: () =>
    fetchJson<DatasetScanResponse>('/datasets/scan', {
      method: 'POST',
    }),
  importDataset: (formData: FormData) =>
    fetchJson<DatasetImportResponse>('/datasets/import', {
      method: 'POST',
      body: formData,
    }),
  deleteDatasetImage: (imageId: string) =>
    fetchJson<{ status: string; message: string; deleted_image_id: string }>(`/datasets/images/${imageId}`, {
      method: 'DELETE',
    }),

  // Analytics Endpoints with Dataset Filtering
  getAnalyticsSummary: (dataset?: string) => {
    const query = dataset && dataset !== 'all' ? `?dataset=${encodeURIComponent(dataset)}` : '';
    return fetchJson<AnalyticsSummaryResponse>(`/analytics/summary${query}`);
  },
  getKernelComparisons: (width?: number, height?: number, dataset?: string) => {
    const params = new URLSearchParams();
    if (width) params.append('width', width.toString());
    if (height) params.append('height', height.toString());
    if (dataset && dataset !== 'all') params.append('dataset', dataset);
    const query = params.toString() ? `?${params.toString()}` : '';
    return fetchJson<KernelComparisonResponse>(`/analytics/kernel-comparison${query}`);
  },
  getSpeedupAnalysis: (dataset?: string) => {
    const query = dataset && dataset !== 'all' ? `?dataset=${encodeURIComponent(dataset)}` : '';
    return fetchJson<SpeedupResponse>(`/analytics/speedup${query}`);
  },
  getThroughputAnalysis: (dataset?: string) => {
    const query = dataset && dataset !== 'all' ? `?dataset=${encodeURIComponent(dataset)}` : '';
    return fetchJson<ThroughputResponse>(`/analytics/throughput${query}`);
  },
  getResolutionScaling: (kernel?: string, backend?: string, dataset?: string) => {
    const params = new URLSearchParams();
    if (kernel) params.append('kernel', kernel);
    if (backend) params.append('backend', backend);
    if (dataset && dataset !== 'all') params.append('dataset', dataset);
    const query = params.toString() ? `?${params.toString()}` : '';
    return fetchJson<ResolutionScalingResponse>(`/analytics/resolution-scaling${query}`);
  },
  getCrossoverAnalysis: (kernel?: string, dataset?: string) => {
    const params = new URLSearchParams();
    if (kernel) params.append('kernel', kernel);
    if (dataset && dataset !== 'all') params.append('dataset', dataset);
    const query = params.toString() ? `?${params.toString()}` : '';
    return fetchJson<CrossoverResponse>(`/analytics/crossover${query}`);
  },
  getRepeatabilityAnalysis: (kernel?: string, dataset?: string) => {
    const params = new URLSearchParams();
    if (kernel) params.append('kernel', kernel);
    if (dataset && dataset !== 'all') params.append('dataset', dataset);
    const query = params.toString() ? `?${params.toString()}` : '';
    return fetchJson<RepeatabilityResponse>(`/analytics/repeatability${query}`);
  },
  getGeneralizationAnalysis: (kernel?: string, dataset?: string) => {
    const params = new URLSearchParams();
    if (kernel) params.append('kernel', kernel);
    if (dataset && dataset !== 'all') params.append('dataset', dataset);
    const query = params.toString() ? `?${params.toString()}` : '';
    return fetchJson<GeneralizationResponse>(`/analytics/generalization${query}`);
  },
  runExperimentSuite: (request: ExperimentRunRequest) =>
    fetchJson<ExperimentRunResponse>('/benchmark/experiment', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    }),
  getAnalyticsDatasets: () =>
    fetchJson<AnalyticsDatasetsResponse>('/analytics/datasets'),
  getReportsPreview: (params?: ReportFilterParams) => {
    const searchParams = new URLSearchParams();
    if (params?.kernel && params.kernel !== 'all') searchParams.append('kernel', params.kernel);
    if (params?.backend && params.backend !== 'all') searchParams.append('backend', params.backend);
    if (params?.dataset && params.dataset !== 'all') searchParams.append('dataset', params.dataset);
    if (params?.dataset_split && params.dataset_split !== 'all') searchParams.append('dataset_split', params.dataset_split);
    if (params?.width) searchParams.append('width', params.width.toString());
    if (params?.height) searchParams.append('height', params.height.toString());
    if (params?.start_date) searchParams.append('start_date', params.start_date);
    if (params?.end_date) searchParams.append('end_date', params.end_date);
    if (params?.job_id) searchParams.append('job_id', params.job_id);
    if (params?.limit) searchParams.append('limit', params.limit.toString());
    const query = searchParams.toString() ? `?${searchParams.toString()}` : '';
    return fetchJson<ReportPreviewResponse>(`/reports/preview${query}`);
  },
  downloadBenchmarksCsvUrl: (params?: ReportFilterParams) => {
    const searchParams = new URLSearchParams();
    if (params?.kernel && params.kernel !== 'all') searchParams.append('kernel', params.kernel);
    if (params?.backend && params.backend !== 'all') searchParams.append('backend', params.backend);
    if (params?.dataset && params.dataset !== 'all') searchParams.append('dataset', params.dataset);
    if (params?.dataset_split && params.dataset_split !== 'all') searchParams.append('dataset_split', params.dataset_split);
    if (params?.width) searchParams.append('width', params.width.toString());
    if (params?.height) searchParams.append('height', params.height.toString());
    if (params?.start_date) searchParams.append('start_date', params.start_date);
    if (params?.end_date) searchParams.append('end_date', params.end_date);
    if (params?.job_id) searchParams.append('job_id', params.job_id);
    const query = searchParams.toString() ? `?${searchParams.toString()}` : '';
    return `${API_BASE}/reports/benchmarks.csv${query}`;
  },
  downloadBenchmarksPdf: async (request: PdfReportRequest): Promise<Blob> => {
    const response = await fetch(`${API_BASE}/reports/benchmarks.pdf`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: 'Failed to generate PDF report' }));
      throw new Error(err.detail || 'Failed to generate PDF report');
    }
    return response.blob();
  },
  predictArchitecture: (data: MLPredictionRequest) =>
    fetchJson<MLPredictionResponse>('/ml/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  getMLEvaluation: () => fetchJson<MLEvaluationResponse>('/ml/evaluation'),
};
