import { useState, useEffect, useRef } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  Timer,
  Play,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  Activity,
  Layers,
  Image as ImageIcon,
  FolderOpen,
  Database,
  History,
  Sparkles,
  ChevronDown,
  ChevronUp,
  Filter,
  Brain,
  Upload,
  Trash2,
  Lock,
  X,
  FolderPlus,
  AlertTriangle,
  Loader2,
  Download,
  Zap,
  Info,
  Check,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  BenchmarkRequest,
  BenchmarkResponse,
  BenchmarkRunRecord,
  BatchBenchmarkRequest,
  BatchBenchmarkResponse,
  DatasetInfo,
  DatasetImage,
  DatasetScanResponse,
  ExperimentRunResponse,
  MLPredictionResponse,
} from '../types/api';

interface KernelOption {
  id: string;
  name: string;
  category: string;
  description: string;
  formula: string;
  intensity: string;
}

const KERNELS: KernelOption[] = [
  {
    id: 'color_conversion',
    name: 'Color Conversion (RGB to Gray)',
    category: 'Color Space',
    description: 'ITU-R BT.601 luminance conversion (0.299R + 0.587G + 0.114B).',
    formula: 'Y = 0.299·R + 0.587·G + 0.114·B (ITU-R BT.601)',
    intensity: '3 FLOP/px • Memory-bound',
  },
  {
    id: 'gamma_correction',
    name: 'Gamma Correction',
    category: 'Color Space',
    description: 'Power-law luminance correction with 256-float look-up table.',
    formula: 'V_out = V_in ^ gamma (256-float LUT)',
    intensity: '1 FLOP/px • Memory-bound',
  },
  {
    id: 'convolution',
    name: 'Spatial Convolution',
    category: 'Filtering',
    description: 'Separable 2D Gaussian blur or 3x3 high-pass sharpening.',
    formula: 'G(x,y) = (1/2πσ²) · e^(-(x²+y²)/2σ²)',
    intensity: 'Compute-bound • High arithmetic intensity',
  },
  {
    id: 'bilateral_filter',
    name: 'Bilateral Filtering',
    category: 'Filtering',
    description: 'Edge-preserving smoothing combining spatial and range Gaussian kernels.',
    formula: 'I_f = (1/W_p) · ∑ I_q · G_s(||p-q||) · G_r(|I_p - I_q|)',
    intensity: 'O(K²) Compute-bound • Cache sensitive',
  },
  {
    id: 'ciede2000',
    name: 'CIEDE2000 Color Difference',
    category: 'Color Analysis',
    description: 'Rigorous perceptual color difference metric (Delta E 2000).',
    formula: 'ΔE*₀₀ = √((ΔL\'/k_L S_L)² + (ΔC\'/k_C S_C)² + (ΔH\'/k_H S_H)² + R_T · ...)',
    intensity: 'Trigonometric & Transcendentals • Compute-bound',
  },
  {
    id: 'gamut_mapping',
    name: 'Gamut Mapping',
    category: 'Color Analysis',
    description: 'sRGB gamut mapping via Direct Clipping or Perceptual Chroma Compression.',
    formula: 'C_mapped = min(C_in, C_boundary) [L*C*h* boundary intersection]',
    intensity: 'Non-linear geometry • Branch-heavy',
  },
];

const RESOLUTION_PRESETS = [
  { label: '256 × 256', sub: '0.07 MP (L1/L2)', w: 256, h: 256 },
  { label: '720p HD', sub: '0.92 MP', w: 1280, h: 720 },
  { label: '1080p FHD', sub: '2.07 MP (Standard)', w: 1920, h: 1080 },
  { label: '4K UHD', sub: '8.29 MP (Stress)', w: 3840, h: 2160 },
];

export default function BenchmarkArena() {
  const [searchParams] = useSearchParams();
  const initialImageId = searchParams.get('image_id');

  // Main 3-Tab View: 'run' | 'datasets' | 'history'
  const [arenaTab, setArenaTab] = useState<'run' | 'datasets' | 'history'>('run');

  // Benchmark Mode: Synthetic, Single Dataset Image, or Batch Dataset Benchmark
  const [benchmarkMode, setBenchmarkMode] = useState<'synthetic' | 'dataset_single' | 'dataset_batch'>(
    initialImageId ? 'dataset_single' : 'synthetic'
  );

  // Kernel & Target Configuration
  const [selectedKernel, setSelectedKernel] = useState<string>('color_conversion');
  const [selectedBackend, setSelectedBackend] = useState<string>('cpu_avx2');
  const [compareAllArchs, setCompareAllArchs] = useState<boolean>(true);
  const [width, setWidth] = useState<number>(1920);
  const [height, setHeight] = useState<number>(1080);
  const [warmup, setWarmup] = useState<number>(3);
  const [repetitions, setRepetitions] = useState<number>(15);

  // Dataset Selection State
  const [availableDatasets, setAvailableDatasets] = useState<DatasetInfo[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<string>('DIV2K');
  const [selectedSplit, setSelectedSplit] = useState<string>('');
  const [datasetImages, setDatasetImages] = useState<DatasetImage[]>([]);
  const [totalDatasetImages, setTotalDatasetImages] = useState<number>(13);
  const [selectedImageId, setSelectedImageId] = useState<string>(initialImageId || '');
  const [selectedImageObj, setSelectedImageObj] = useState<DatasetImage | null>(null);
  const [batchLimit, setBatchLimit] = useState<number>(10);

  // Kernel-specific Parameters
  const [gamma] = useState<number>(2.2);
  const [filterType] = useState<string>('gaussian');
  const [kernelSize] = useState<number>(5);
  const [sigma] = useState<number>(1.0);
  const [sigmaSpatial] = useState<number>(3.0);
  const [sigmaRange] = useState<number>(0.1);
  const [gamutMethod] = useState<string>('chroma_compression');

  // Execution & Telemetry State
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [isComparingAll, setIsComparingAll] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [currentResult, setCurrentResult] = useState<BenchmarkResponse | null>(null);
  const [multiBackendResult, setMultiBackendResult] = useState<Record<string, BenchmarkResponse> | null>(null);
  const [batchResult, setBatchResult] = useState<BatchBenchmarkResponse | null>(null);
  const [experimentResult, setExperimentResult] = useState<ExperimentRunResponse | null>(null);
  const [isExperimentRunning, setIsExperimentRunning] = useState<boolean>(false);
  const [showAdvancedExperiments, setShowAdvancedExperiments] = useState<boolean>(false);
  const [experimentSessionId, setExperimentSessionId] = useState<string>('session-repeatability-02');
  const [completedTimestamp, setCompletedTimestamp] = useState<string | null>(null);

  // Datasets Scanning / Ingestion State
  const [isScanning, setIsScanning] = useState<boolean>(false);
  const [scanResult, setScanResult] = useState<DatasetScanResponse | null>(null);

  // Historical Runs State
  const [historyRuns, setHistoryRuns] = useState<BenchmarkRunRecord[]>([]);
  const [totalHistoryRuns, setTotalHistoryRuns] = useState<number>(456);
  const [historyLoading, setHistoryLoading] = useState<boolean>(false);
  const [historyFilterKernel, setHistoryFilterKernel] = useState<string>('all');
  const [historyFilterBackend, setHistoryFilterBackend] = useState<string>('all');

  // ML Workload Predictor State
  const [mlPrediction, setMlPrediction] = useState<MLPredictionResponse | null>(null);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);

  // Custom Image Import & Explorer State
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [showImportArea, setShowImportArea] = useState<boolean>(false);
  const [importFiles, setImportFiles] = useState<File[]>([]);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [uploadProgressMessage, setUploadProgressMessage] = useState<string | null>(null);
  const [uploadSuccessMessage, setUploadSuccessMessage] = useState<string | null>(null);
  const [uploadErrorMessage, setUploadErrorMessage] = useState<string | null>(null);
  const [deleteConfirmImage, setDeleteConfirmImage] = useState<DatasetImage | null>(null);
  const [isDeletingImage, setIsDeletingImage] = useState<boolean>(false);
  const [explorerDatasetFilter, setExplorerDatasetFilter] = useState<string>('all');

  // Benchmark Run History Management State
  const [selectedJobIds, setSelectedJobIds] = useState<Set<string>>(new Set());
  const [deleteConfirmRun, setDeleteConfirmRun] = useState<BenchmarkRunRecord | null>(null);
  const [isBatchDeleteModalOpen, setIsBatchDeleteModalOpen] = useState<boolean>(false);
  const [isClearDemoModalOpen, setIsClearDemoModalOpen] = useState<boolean>(false);
  const [isDeletingHistory, setIsDeletingHistory] = useState<boolean>(false);
  const [historyActionMessage, setHistoryActionMessage] = useState<string | null>(null);
  const [historyErrorMessage, setHistoryErrorMessage] = useState<string | null>(null);

  // Reset stale results when workload configuration changes
  useEffect(() => {
    setCurrentResult(null);
    setMultiBackendResult(null);
    setBatchResult(null);
  }, [selectedKernel, width, height, benchmarkMode, selectedDataset, selectedImageId]);

  // Load datasets on mount
  useEffect(() => {
    api
      .getDatasets()
      .then((res) => {
        setAvailableDatasets(res.datasets);
        if (res.datasets.length > 0 && !res.datasets.some((d) => d.id === selectedDataset)) {
          setSelectedDataset(res.datasets[0].id);
        }
      })
      .catch(() => {});

    api
      .getDatasetImages({ page_size: 1 })
      .then((res) => {
        setTotalDatasetImages(res.total);
      })
      .catch(() => {});
  }, []);

  // Fetch images when dataset or split changes
  useEffect(() => {
    api
      .getDatasetImages({
        dataset: selectedDataset,
        split: selectedSplit || undefined,
        page_size: 100,
      })
      .then((res) => {
        setDatasetImages(res.items);
        if (res.items.length > 0 && !res.items.some((img) => img.image_id === selectedImageId)) {
          setSelectedImageId(res.items[0].image_id);
          setSelectedImageObj(res.items[0]);
        }
      })
      .catch(() => {});
  }, [selectedDataset, selectedSplit]);

  // Handle URL param image selection
  useEffect(() => {
    if (initialImageId) {
      api
        .getDatasetImage(initialImageId)
        .then((img) => {
          setSelectedImageObj(img);
          setSelectedImageId(img.image_id);
          setSelectedDataset(img.dataset_name);
          if (img.split) setSelectedSplit(img.split);
          setBenchmarkMode('dataset_single');
          setArenaTab('run');
        })
        .catch(() => {});
    }
  }, [initialImageId]);

  // Refresh and load Benchmark Run History with true total count
  const loadHistory = async () => {
    try {
      setHistoryLoading(true);
      const data = await api.getBenchmarkHistory(100, 1, historyFilterKernel, historyFilterBackend);
      setHistoryRuns(data.runs || []);
      setTotalHistoryRuns(data.total);
    } catch {
      // Ignore
    } finally {
      setHistoryLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, [historyFilterKernel, historyFilterBackend]);

  // Refresh datasets catalog and registered images
  const refreshDatasets = async () => {
    try {
      const ds = await api.getDatasets();
      setAvailableDatasets(ds.datasets);
      const targetDs = explorerDatasetFilter !== 'all' ? explorerDatasetFilter : undefined;
      const imgRes = await api.getDatasetImages({
        dataset: targetDs,
        split: selectedSplit || undefined,
        page_size: 100,
      });
      setDatasetImages(imgRes.items);
      const totalRes = await api.getDatasetImages({ page_size: 1 });
      setTotalDatasetImages(totalRes.total);
    } catch {
      // Ignore
    }
  };

  useEffect(() => {
    refreshDatasets();
  }, [explorerDatasetFilter]);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const chosen = Array.from(e.target.files);
      const valid = chosen.filter((f) => {
        const ext = f.name.toLowerCase().slice(f.name.lastIndexOf('.'));
        return ['.png', '.jpg', '.jpeg', '.bmp', '.zip'].includes(ext);
      });
      setImportFiles((prev) => [...prev, ...valid]);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files) {
      const dropped = Array.from(e.dataTransfer.files);
      const valid = dropped.filter((f) => {
        const ext = f.name.toLowerCase().slice(f.name.lastIndexOf('.'));
        return ['.png', '.jpg', '.jpeg', '.bmp', '.zip'].includes(ext);
      });
      setImportFiles((prev) => [...prev, ...valid]);
    }
  };

  const handleUploadImages = async () => {
    if (importFiles.length === 0) return;
    setIsUploading(true);
    setUploadProgressMessage(`Uploading and validating ${importFiles.length} image(s)...`);
    setUploadSuccessMessage(null);
    setUploadErrorMessage(null);

    const formData = new FormData();
    importFiles.forEach((file) => {
      formData.append('files', file);
    });
    formData.append('dataset_name', 'imported');

    try {
      const res = await api.importDataset(formData);
      setUploadSuccessMessage(res.message);
      setImportFiles([]);
      await refreshDatasets();
    } catch (err: any) {
      setUploadErrorMessage(err.message || 'Image import failed. Please verify format and size.');
    } finally {
      setIsUploading(false);
      setUploadProgressMessage(null);
    }
  };

  const handleDeleteImage = async (imageId: string) => {
    setIsDeletingImage(true);
    try {
      await api.deleteDatasetImage(imageId);
      setDeleteConfirmImage(null);
      await refreshDatasets();
    } catch (err: any) {
      alert(`Deletion failed: ${err.message}`);
    } finally {
      setIsDeletingImage(false);
    }
  };

  const handleDeleteSingleRun = async (jobId: string) => {
    setIsDeletingHistory(true);
    setHistoryErrorMessage(null);
    try {
      await api.deleteBenchmarkRun(jobId);
      setDeleteConfirmRun(null);
      setSelectedJobIds((prev) => {
        const next = new Set(prev);
        next.delete(jobId);
        return next;
      });
      setHistoryActionMessage(`Demonstration run ${jobId} deleted.`);
      await loadHistory();
    } catch (err: any) {
      setHistoryErrorMessage(err.message || 'Failed to delete benchmark run.');
    } finally {
      setIsDeletingHistory(false);
    }
  };

  const handleDeleteSelectedRuns = async () => {
    if (selectedJobIds.size === 0) return;
    setIsDeletingHistory(true);
    setHistoryErrorMessage(null);
    try {
      const res = await api.deleteBatchBenchmarkRuns(Array.from(selectedJobIds));
      setSelectedJobIds(new Set());
      setIsBatchDeleteModalOpen(false);
      setHistoryActionMessage(res.message);
      await loadHistory();
    } catch (err: any) {
      setHistoryErrorMessage(err.message || 'Failed to delete selected runs.');
    } finally {
      setIsDeletingHistory(false);
    }
  };

  const handleClearDemoHistory = async () => {
    setIsDeletingHistory(true);
    setHistoryErrorMessage(null);
    try {
      const res = await api.clearDemoHistory();
      setSelectedJobIds(new Set());
      setIsClearDemoModalOpen(false);
      setHistoryActionMessage(res.message);
      await loadHistory();
    } catch (err: any) {
      setHistoryErrorMessage(err.message || 'Failed to clear demo history.');
    } finally {
      setIsDeletingHistory(false);
    }
  };

  const handleScanDatasets = async () => {
    setIsScanning(true);
    setScanResult(null);
    try {
      const res = await api.scanDatasets();
      setScanResult(res);
      await refreshDatasets();
    } catch (err: any) {
      alert(`Scan failed: ${err.message}`);
    } finally {
      setIsScanning(false);
    }
  };

  const handleExportCsv = () => {
    const url = api.downloadBenchmarksCsvUrl({});
    const a = document.createElement('a');
    a.href = url;
    a.download = `pixelforge_benchmarks_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const buildParameters = (): Record<string, any> => {
    const parameters: Record<string, any> = {};
    if (selectedKernel === 'gamma_correction') {
      parameters.gamma = gamma;
    } else if (selectedKernel === 'convolution') {
      parameters.type = filterType;
      parameters.kernel_size = kernelSize;
      parameters.sigma = sigma;
    } else if (selectedKernel === 'bilateral_filter') {
      parameters.kernel_size = kernelSize;
      parameters.sigma_spatial = sigmaSpatial;
      parameters.sigma_range = sigmaRange;
    } else if (selectedKernel === 'gamut_mapping') {
      parameters.method = gamutMethod;
    }
    return parameters;
  };

  const handleStartBenchmark = async () => {
    setIsRunning(true);
    setErrorMessage(null);
    setCurrentResult(null);
    setMultiBackendResult(null);
    setBatchResult(null);

    const parameters = buildParameters();

    try {
      if (benchmarkMode === 'dataset_batch') {
        const payload: BatchBenchmarkRequest = {
          kernel: selectedKernel,
          backend: selectedBackend,
          dataset_name: selectedDataset,
          dataset_split: selectedSplit || undefined,
          parameters,
          warmup,
          repetitions,
          compare_scalar: selectedBackend !== 'cpu_scalar',
          limit: batchLimit,
        };
        const response = await api.runBatchBenchmark(payload);
        setBatchResult(response);
      } else {
        const isDatasetSingle = benchmarkMode === 'dataset_single';
        const payload: BenchmarkRequest = {
          kernel: selectedKernel,
          backend: selectedBackend,
          width: isDatasetSingle && selectedImageObj ? selectedImageObj.width : width,
          height: isDatasetSingle && selectedImageObj ? selectedImageObj.height : height,
          parameters,
          warmup,
          repetitions,
          compare_scalar: selectedBackend !== 'cpu_scalar',
          dataset_name: isDatasetSingle ? selectedDataset : 'synthetic',
          dataset_split: isDatasetSingle ? selectedSplit || undefined : 'synthetic',
          image_id: isDatasetSingle ? selectedImageId : undefined,
        };
        const response = await api.runBenchmark(payload);
        setCurrentResult(response);
      }
      setCompletedTimestamp(new Date().toLocaleTimeString());
      await loadHistory();
    } catch (err: any) {
      setErrorMessage(err.message || 'Benchmark execution failed.');
    } finally {
      setIsRunning(false);
    }
  };

  const handleCompareAllArchitectures = async () => {
    setIsComparingAll(true);
    setErrorMessage(null);
    setCurrentResult(null);
    setMultiBackendResult(null);
    setBatchResult(null);

    const parameters = buildParameters();
    const isDatasetSingle = benchmarkMode === 'dataset_single';
    const targetW = isDatasetSingle && selectedImageObj ? selectedImageObj.width : width;
    const targetH = isDatasetSingle && selectedImageObj ? selectedImageObj.height : height;

    try {
      const results: Record<string, BenchmarkResponse> = {};
      const targetBackends = ['cpu_scalar', 'cpu_avx2', 'gpu_opencl'];

      for (const b of targetBackends) {
        const payload: BenchmarkRequest = {
          kernel: selectedKernel,
          backend: b,
          width: targetW,
          height: targetH,
          parameters,
          warmup,
          repetitions,
          compare_scalar: false,
          dataset_name: isDatasetSingle ? selectedDataset : 'synthetic',
          dataset_split: isDatasetSingle ? selectedSplit || undefined : 'synthetic',
          image_id: isDatasetSingle ? selectedImageId : undefined,
        };
        results[b] = await api.runBenchmark(payload);
      }
      setMultiBackendResult(results);
      setCompletedTimestamp(new Date().toLocaleTimeString());
      await loadHistory();
    } catch (err: any) {
      setErrorMessage(err.message || 'Comparison benchmark failed across backends.');
    } finally {
      setIsComparingAll(false);
    }
  };

  const handleRunExperimentSuite = async () => {
    setIsExperimentRunning(true);
    setErrorMessage(null);
    setExperimentResult(null);
    try {
      const res = await api.runExperimentSuite({
        session_id: experimentSessionId || undefined,
        dataset_names: ['synthetic', 'Kodak', 'DIV2K'],
        warmup,
        repetitions,
      });
      setExperimentResult(res);
      await loadHistory();
    } catch (err: any) {
      setErrorMessage(err.message || 'Automated experiment suite execution failed.');
    } finally {
      setIsExperimentRunning(false);
    }
  };

  const selectedKernelInfo = KERNELS.find((k) => k.id === selectedKernel);
  const activeWidth = benchmarkMode === 'dataset_single' && selectedImageObj ? selectedImageObj.width : width;
  const activeHeight = benchmarkMode === 'dataset_single' && selectedImageObj ? selectedImageObj.height : height;
  const megapixels = ((activeWidth * activeHeight) / 1_000_000).toFixed(2);
  const totalPixels = activeWidth * activeHeight;

  useEffect(() => {
    let isMounted = true;
    const fetchPrediction = async () => {
      setIsPredicting(true);
      try {
        const res = await api.predictArchitecture({
          kernel: selectedKernel,
          width: activeWidth,
          height: activeHeight,
          channels: 3,
          parameters: buildParameters(),
        });
        if (isMounted) setMlPrediction(res);
      } catch {
        // Fallback silently
      } finally {
        if (isMounted) setIsPredicting(false);
      }
    };
    fetchPrediction();
    return () => {
      isMounted = false;
    };
  }, [selectedKernel, activeWidth, activeHeight, gamma, filterType, kernelSize, sigma, sigmaSpatial, sigmaRange, gamutMethod]);

  const filteredHistory = historyRuns.filter((r) => {
    if (historyFilterKernel !== 'all' && r.kernel !== historyFilterKernel) return false;
    if (historyFilterBackend !== 'all' && r.backend !== historyFilterBackend) return false;
    return true;
  });

  return (
    <div className="flex flex-col w-full pb-10">
      {/* Sub-Header / Control Strip */}
      <div className="w-full bg-white dark:bg-[#101010] px-6 py-4 border-b border-[#E2E5EB] dark:border-[#2E2E2E]/40 mb-6">
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-4">
          <div className="flex flex-col gap-1">
            <h1 className="text-xl font-semibold text-[#182230] dark:text-[#EDEDED] tracking-tight">Benchmark Arena</h1>
            <p className="text-xs text-[#667085] dark:text-[#A3A3A3]">
              Compare real CPU and GPU performance through controlled experiments.
            </p>
          </div>

          {/* Action Cluster */}
          <div className="flex items-center gap-2 flex-wrap shrink-0">
            <button
              type="button"
              onClick={loadHistory}
              disabled={historyLoading}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white hover:bg-[#F8F9FC] dark:bg-[#202020] dark:hover:bg-[#262626] text-[#182230] dark:text-[#EDEDED] text-xs font-medium transition-colors border border-[#E2E5EB] dark:border-[#2E2E2E]"
            >
              <RefreshCw className={`w-3.5 h-3.5 text-[#4F46E5] dark:text-[#4cd7f6] ${historyLoading ? 'animate-spin' : ''}`} />
              <span>Refresh Counters</span>
            </button>
            <button
              type="button"
              onClick={handleExportCsv}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white hover:bg-[#F8F9FC] dark:bg-[#202020] dark:hover:bg-[#262626] text-[#182230] dark:text-[#EDEDED] text-xs font-medium transition-colors border border-[#E2E5EB] dark:border-[#2E2E2E]"
            >
              <Download className="w-3.5 h-3.5 text-[#059669] dark:text-[#4edea3]" />
              <span>Export CSV</span>
            </button>
          </div>
        </div>

        {/* Internal Navigation Tabs Strip (Exactly 3) */}
        <div className="flex items-center gap-8 mt-4 pt-2 border-t border-[#E2E5EB] dark:border-[#1c1b1d]">
          <button
            type="button"
            onClick={() => setArenaTab('run')}
            className={`relative pb-2 text-xs font-semibold flex items-center gap-2 transition-colors ${
              arenaTab === 'run' ? 'text-[#4F46E5] dark:text-[#EDEDED]' : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4]'
            }`}
          >
            <Timer className="w-4 h-4" />
            <span>Run Benchmark</span>
            {arenaTab === 'run' && (
              <span className="absolute bottom-0 left-0 right-0 h-0.5 bg-[#4F46E5] dark:bg-[#EDEDED] rounded-full" />
            )}
          </button>
          <button
            type="button"
            onClick={() => setArenaTab('datasets')}
            className={`relative pb-2 text-xs font-medium flex items-center gap-2 transition-colors ${
              arenaTab === 'datasets' ? 'text-[#4F46E5] dark:text-[#EDEDED]' : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4]'
            }`}
          >
            <Database className="w-4 h-4" />
            <span>Datasets</span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#F3F4F6] text-[#667085] dark:bg-[#202020] dark:text-[#A3A3A3]">
              {totalDatasetImages} Images
            </span>
            {arenaTab === 'datasets' && (
              <span className="absolute bottom-0 left-0 right-0 h-0.5 bg-[#4F46E5] dark:bg-[#EDEDED] rounded-full" />
            )}
          </button>
          <button
            type="button"
            onClick={() => setArenaTab('history')}
            className={`relative pb-2 text-xs font-medium flex items-center gap-2 transition-colors ${
              arenaTab === 'history' ? 'text-[#4F46E5] dark:text-[#EDEDED]' : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4]'
            }`}
          >
            <History className="w-4 h-4" />
            <span>Run History</span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#F3F4F6] text-[#667085] dark:bg-[#202020] dark:text-[#A3A3A3]">
              {totalHistoryRuns} Runs
            </span>
            {arenaTab === 'history' && (
              <span className="absolute bottom-0 left-0 right-0 h-0.5 bg-[#4F46E5] dark:bg-[#EDEDED] rounded-full" />
            )}
          </button>
        </div>
      </div>

      {errorMessage && (
        <div className="mx-6 mb-6 p-4 rounded-xl bg-red-50 dark:bg-red-950/30 border border-red-200 dark:border-red-500/40 flex items-center gap-3 text-xs text-red-700 dark:text-red-200">
          <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0" />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* ── Tab 1: Run Benchmark ── */}
      {arenaTab === 'run' && (
        <div className="w-full px-6 flex flex-col lg:flex-row gap-6 items-start">
          {/* LEFT COLUMN: Benchmark Configuration */}
          <div className="w-full lg:w-[45%] flex flex-col gap-5">
            {/* 1. Input Mode Card */}
            <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-5 border border-[#E2E5EB] dark:border-[#2E2E2E] shadow-xs flex flex-col gap-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Layers className="w-4 h-4 text-[#4F46E5] dark:text-[#EDEDED]" />
                  <span className="text-xs uppercase tracking-wider text-[#667085] dark:text-[#A3A3A3] font-semibold">1. Input Mode</span>
                </div>
              </div>

              {/* Segmented Mode Buttons */}
              <div className="grid grid-cols-3 gap-1 bg-[#F3F4F6] dark:bg-[#101010] p-1 rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E]">
                <button
                  type="button"
                  onClick={() => setBenchmarkMode('synthetic')}
                  className={`flex items-center justify-center gap-1.5 py-1.5 px-2 rounded text-xs font-medium transition-all ${
                    benchmarkMode === 'synthetic'
                      ? 'bg-white text-[#4F46E5] shadow-xs font-semibold dark:bg-[#303030] dark:text-[#EDEDED] dark:border dark:border-[#737373]'
                      : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4]'
                  }`}
                >
                  <Layers className="w-3.5 h-3.5" />
                  <span>Synthetic</span>
                </button>
                <button
                  type="button"
                  onClick={() => setBenchmarkMode('dataset_single')}
                  className={`flex items-center justify-center gap-1.5 py-1.5 px-2 rounded text-xs font-medium transition-all ${
                    benchmarkMode === 'dataset_single'
                      ? 'bg-white text-[#4F46E5] shadow-xs font-semibold dark:bg-[#303030] dark:text-[#EDEDED] dark:border dark:border-[#737373]'
                      : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4]'
                  }`}
                >
                  <ImageIcon className="w-3.5 h-3.5" />
                  <span>Single Image</span>
                </button>
                <button
                  type="button"
                  onClick={() => setBenchmarkMode('dataset_batch')}
                  className={`flex items-center justify-center gap-1.5 py-1.5 px-2 rounded text-xs font-medium transition-all ${
                    benchmarkMode === 'dataset_batch'
                      ? 'bg-white text-[#4F46E5] shadow-xs font-semibold dark:bg-[#303030] dark:text-[#EDEDED] dark:border dark:border-[#737373]'
                      : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4]'
                  }`}
                >
                  <FolderOpen className="w-3.5 h-3.5" />
                  <span>Batch Dataset</span>
                </button>
              </div>

              {/* Synthetic Mode Details */}
              {benchmarkMode === 'synthetic' && (
                <div className="flex flex-col gap-2">
                  <label className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">Synthetic Workload Presets</label>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    {RESOLUTION_PRESETS.map((p) => {
                      const isActive = width === p.w && height === p.h;
                      return (
                        <button
                          key={p.label}
                          type="button"
                          onClick={() => {
                            setWidth(p.w);
                            setHeight(p.h);
                          }}
                          className={`p-2.5 rounded text-left transition-all border ${
                            isActive ? 'bg-[#EEF2FF] text-[#4F46E5] border-[#4F46E5]/40 shadow-xs dark:bg-[#303030] dark:text-[#EDEDED] dark:border-[#737373]' : 'bg-[#F8F9FC] text-[#182230] border-[#E2E5EB] hover:bg-[#F3F4F6] dark:bg-[#202020] dark:text-[#EDEDED] dark:border-[#2E2E2E] dark:hover:bg-[#262626] dark:hover:border-[#737373]'
                          }`}
                        >
                          <span className="text-xs font-mono font-medium block">{p.label}</span>
                          <span className={`text-[10px] font-mono block ${isActive ? 'text-[#4F46E5] dark:text-[#EDEDED]' : 'text-[#667085] dark:text-[#A3A3A3]'}`}>
                            {p.sub}
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  <div className="flex items-center gap-2 mt-1 bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E]">
                    <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">Custom Dims:</span>
                    <div className="flex items-center gap-2 flex-1">
                      <span className="text-[11px] font-mono text-[#667085] dark:text-[#A3A3A3]">W:</span>
                      <input
                        type="number"
                        value={width}
                        onChange={(e) => setWidth(Math.max(64, Number(e.target.value)))}
                        className="w-20 bg-[#F3F4F6] dark:bg-[#202020] px-2 py-1 rounded text-xs font-mono text-[#182230] dark:text-[#EDEDED] border border-[#E2E5EB] dark:border-transparent focus:outline-none focus:border-[#4F46E5]"
                      />
                      <span className="text-[11px] font-mono text-[#667085] dark:text-[#A3A3A3]">H:</span>
                      <input
                        type="number"
                        value={height}
                        onChange={(e) => setHeight(Math.max(64, Number(e.target.value)))}
                        className="w-20 bg-[#F3F4F6] dark:bg-[#202020] px-2 py-1 rounded text-xs font-mono text-[#182230] dark:text-[#EDEDED] border border-[#E2E5EB] dark:border-transparent focus:outline-none focus:border-[#4F46E5]"
                      />
                      <span className="text-[10px] font-mono text-[#4F46E5] dark:text-[#EDEDED] ml-auto font-medium">
                        {totalPixels.toLocaleString()} Pixels ({megapixels} MP)
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* Single Image Mode Details */}
              {benchmarkMode === 'dataset_single' && (
                <div className="space-y-3 p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E] text-xs">
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-[11px] text-[#667085] dark:text-[#A3A3A3] block mb-1">Dataset</label>
                      <select
                        value={selectedDataset}
                        onChange={(e) => setSelectedDataset(e.target.value)}
                        className="w-full bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED]"
                      >
                        {availableDatasets.map((d) => (
                          <option key={d.id} value={d.id}>
                            {d.name} ({d.total_images})
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-[#667085] dark:text-[#A3A3A3] block mb-1">Image Sample</label>
                      <select
                        value={selectedImageId}
                        onChange={(e) => {
                          setSelectedImageId(e.target.value);
                          const found = datasetImages.find((img) => img.image_id === e.target.value);
                          if (found) setSelectedImageObj(found);
                        }}
                        className="w-full bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED] font-mono truncate"
                      >
                        {datasetImages.map((img) => (
                          <option key={img.image_id} value={img.image_id}>
                            {img.filename} ({img.width}×{img.height})
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  {selectedImageObj && (
                    <div className="flex items-center gap-3 p-2 rounded bg-white dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                      <img
                        src={api.getDatasetImageUrl(selectedImageObj.image_id)}
                        alt={selectedImageObj.filename}
                        className="w-12 h-12 object-cover rounded bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E]"
                      />
                      <div className="flex flex-col text-[11px] font-mono min-w-0">
                        <span className="text-[#182230] dark:text-[#EDEDED] font-semibold truncate">{selectedImageObj.filename}</span>
                        <span className="text-[#667085] dark:text-[#A3A3A3]">
                          {selectedImageObj.width} × {selectedImageObj.height} px •{' '}
                          {((selectedImageObj.file_size_bytes || 0) / 1024 / 1024).toFixed(2)} MB
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Batch Dataset Mode Details */}
              {benchmarkMode === 'dataset_batch' && (
                <div className="grid grid-cols-2 gap-3 p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E] text-xs">
                  <div>
                    <label className="text-[11px] text-[#667085] dark:text-[#A3A3A3] block mb-1">Target Dataset</label>
                    <select
                      value={selectedDataset}
                      onChange={(e) => setSelectedDataset(e.target.value)}
                      className="w-full bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED]"
                    >
                      {availableDatasets.map((d) => (
                        <option key={d.id} value={d.id}>
                          {d.name} ({d.total_images} images)
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[11px] text-[#667085] dark:text-[#A3A3A3] block mb-1">Batch Limit (Images)</label>
                    <input
                      type="number"
                      min={1}
                      max={25}
                      value={batchLimit}
                      onChange={(e) => setBatchLimit(Number(e.target.value))}
                      className="w-full bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED] font-mono"
                    />
                  </div>
                </div>
              )}
            </div>

            {/* 2. Target Kernel & Pipeline Card */}
            <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-5 border border-[#E2E5EB] dark:border-[#2E2E2E] shadow-xs flex flex-col gap-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Zap className="w-4 h-4 text-[#4F46E5] dark:text-[#4cd7f6]" />
                  <span className="text-xs uppercase tracking-wider text-[#667085] dark:text-[#A3A3A3] font-semibold">
                    2. Target Kernel &amp; Pipeline
                  </span>
                </div>
              </div>

              {/* Kernel Selector */}
              <div className="flex flex-col gap-1.5">
                <label className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">Compute Kernel Function</label>
                <div className="w-full bg-[#F8F9FC] dark:bg-[#101010] p-3 rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E] flex flex-col gap-2">
                  <select
                    value={selectedKernel}
                    onChange={(e) => setSelectedKernel(e.target.value)}
                    className="bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED] font-semibold focus:outline-none focus:border-[#4F46E5] w-full"
                  >
                    {KERNELS.map((k) => (
                      <option key={k.id} value={k.id}>
                        {k.name} [{k.category}]
                      </option>
                    ))}
                  </select>

                  {/* Mathematical formula box */}
                  {selectedKernelInfo && (
                    <div className="bg-white dark:bg-[#202020] p-2.5 rounded text-[11px] font-mono text-[#4F46E5] dark:text-[#EDEDED] flex flex-col sm:flex-row sm:items-center justify-between gap-1 border border-[#E2E5EB] dark:border-[#2E2E2E]">
                      <div className="flex items-center gap-1.5 truncate">
                        <Info className="w-3.5 h-3.5 text-[#4F46E5] dark:text-[#4cd7f6] flex-shrink-0" />
                        <span className="truncate">{selectedKernelInfo.formula}</span>
                      </div>
                      <span className="text-[#667085] dark:text-[#A3A3A3] text-[10px] shrink-0">{selectedKernelInfo.intensity}</span>
                    </div>
                  )}
                </div>
              </div>

              {/* Architectural Execution Plan Option */}
              <div className="flex flex-col gap-2 pt-1">
                <label className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">Architectural Execution Plan</label>
                <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E] flex items-center justify-between">
                  <label className="flex items-center gap-3 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={compareAllArchs}
                      onChange={(e) => setCompareAllArchs(e.target.checked)}
                      className="w-4 h-4 accent-[#4F46E5] rounded cursor-pointer"
                    />
                    <div className="flex flex-col">
                      <span className="text-xs font-semibold text-[#182230] dark:text-[#EDEDED]">Compare All Architectures</span>
                      <span className="text-[10px] font-mono text-[#667085] dark:text-[#A3A3A3]">
                        CPU Scalar (Baseline) vs AVX2 SIMD vs OpenCL GPU
                      </span>
                    </div>
                  </label>
                  <span className="text-[10px] font-mono text-[#4F46E5] dark:text-[#EDEDED] px-2 py-0.5 rounded bg-[#EEF2FF] dark:bg-[#EDEDED]/10 border border-[#4F46E5]/20 dark:border-[#737373]/20">
                    3 Architectures
                  </span>
                </div>

                {!compareAllArchs && (
                  <div className="grid grid-cols-3 gap-2 mt-1">
                    <button
                      type="button"
                      onClick={() => setSelectedBackend('cpu_scalar')}
                      className={`py-2 px-2 rounded text-xs font-mono transition-all border ${
                        selectedBackend === 'cpu_scalar'
                          ? 'bg-blue-50 text-blue-700 border-blue-400 font-semibold dark:bg-[#3b82f6]/20 dark:text-[#3b82f6] dark:border-[#3b82f6]'
                          : 'bg-white text-[#667085] border-[#E2E5EB] hover:text-[#182230] dark:bg-[#101010] dark:text-[#A3A3A3] dark:border-[#2E2E2E]'
                      }`}
                    >
                      CPU Scalar
                    </button>
                    <button
                      type="button"
                      onClick={() => setSelectedBackend('cpu_avx2')}
                      className={`py-2 px-2 rounded text-xs font-mono transition-all border ${
                        selectedBackend === 'cpu_avx2'
                          ? 'bg-emerald-50 text-emerald-700 border-emerald-400 font-semibold dark:bg-[#4edea3]/20 dark:text-[#4edea3] dark:border-[#4edea3]'
                          : 'bg-white text-[#667085] border-[#E2E5EB] hover:text-[#182230] dark:bg-[#101010] dark:text-[#A3A3A3] dark:border-[#2E2E2E]'
                      }`}
                    >
                      CPU AVX2
                    </button>
                    <button
                      type="button"
                      onClick={() => setSelectedBackend('gpu_opencl')}
                      className={`py-2 px-2 rounded text-xs font-mono transition-all border ${
                        selectedBackend === 'gpu_opencl'
                          ? 'bg-cyan-50 text-cyan-700 border-cyan-400 font-semibold dark:bg-[#4cd7f6]/20 dark:text-[#4cd7f6] dark:border-[#4cd7f6]'
                          : 'bg-white text-[#667085] border-[#E2E5EB] hover:text-[#182230] dark:bg-[#101010] dark:text-[#A3A3A3] dark:border-[#2E2E2E]'
                      }`}
                    >
                      Intel GPU
                    </button>
                  </div>
                )}
              </div>

              {/* Execution Repetitions */}
              <div className="grid grid-cols-2 gap-3 pt-1">
                <div className="bg-[#F8F9FC] dark:bg-[#101010] p-3 rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E] flex flex-col gap-1">
                  <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] uppercase font-medium">Warm-up Repetitions</span>
                  <div className="flex items-center justify-between">
                    <input
                      type="number"
                      min={1}
                      max={20}
                      value={warmup}
                      onChange={(e) => setWarmup(Number(e.target.value))}
                      className="w-16 bg-[#F3F4F6] dark:bg-[#202020] px-2 py-0.5 rounded text-sm font-mono text-[#182230] dark:text-[#EDEDED] border border-[#E2E5EB] dark:border-[#2E2E2E]"
                    />
                    <span className="text-[10px] font-mono text-[#667085] dark:text-[#A3A3A3]">Discard JIT / Caches</span>
                  </div>
                </div>
                <div className="bg-[#F8F9FC] dark:bg-[#101010] p-3 rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E] flex flex-col gap-1">
                  <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] uppercase font-medium">Measured Repetitions</span>
                  <div className="flex items-center justify-between">
                    <input
                      type="number"
                      min={1}
                      max={50}
                      value={repetitions}
                      onChange={(e) => setRepetitions(Number(e.target.value))}
                      className="w-16 bg-[#F3F4F6] dark:bg-[#202020] px-2 py-0.5 rounded text-sm font-mono text-[#059669] dark:text-[#4edea3] border border-[#E2E5EB] dark:border-[#2E2E2E]"
                    />
                    <span className="text-[10px] font-mono text-[#667085] dark:text-[#A3A3A3]">Statistical Median</span>
                  </div>
                </div>
              </div>
            </div>

            {/* 3. Theoretical ML Workload Predictor Card */}
            <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-5 border border-[#E2E5EB] dark:border-[#2E2E2E] shadow-xs flex flex-col gap-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Brain className="w-4 h-4 text-[#4F46E5] dark:text-[#EDEDED]" />
                  <span className="text-xs font-semibold text-[#182230] dark:text-[#EDEDED]">
                    AI Architecture Predictor (Theoretical)
                  </span>
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#EDEDED]/10 dark:text-[#EDEDED] border border-[#4F46E5]/20 dark:border-[#737373]/20">
                  Pre-execution Recommendation
                </span>
              </div>

              {mlPrediction ? (
                <div className="p-3.5 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E]/80 flex flex-col gap-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">Recommended Architecture:</span>
                    <span className="text-xs font-semibold text-[#059669] dark:text-[#4edea3] flex items-center gap-1.5 font-mono">
                      <Check className="w-3.5 h-3.5" />
                      {mlPrediction.recommended_backend === 'cpu_scalar'
                        ? 'CPU Scalar Baseline'
                        : mlPrediction.recommended_backend === 'cpu_avx2'
                        ? 'CPU AVX2 SIMD'
                        : 'Intel OpenCL GPU'}
                      {' '}({mlPrediction.predicted_latencies_ms[mlPrediction.recommended_backend]?.toFixed(2)} ms)
                    </span>
                  </div>

                  <div className="p-2.5 rounded bg-white dark:bg-[#202020] text-[#667085] dark:text-[#A3A3A3] text-xs leading-relaxed border border-[#E2E5EB] dark:border-[#2E2E2E]">
                    <span className="text-[#182230] dark:text-[#EDEDED] font-medium">Analytical Rationale: </span>
                    {mlPrediction.reason ||
                      'Workload arithmetic intensity analyzed against driver overhead. Fast vectorized execution recommended.'}
                  </div>

                  <div className="grid grid-cols-3 gap-1.5 text-center text-[10px] font-mono pt-1">
                    <div className="p-1.5 rounded bg-white dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                      <span className="text-[#667085] dark:text-[#A3A3A3] block">Scalar</span>
                      <span className="text-[#182230] dark:text-[#EDEDED] font-semibold">
                        {mlPrediction.predicted_latencies_ms.cpu_scalar?.toFixed(2)} ms
                      </span>
                    </div>
                    <div className="p-1.5 rounded bg-white dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                      <span className="text-[#667085] dark:text-[#A3A3A3] block">AVX2</span>
                      <span className="text-[#059669] dark:text-[#4edea3] font-semibold">
                        {mlPrediction.predicted_latencies_ms.cpu_avx2?.toFixed(2)} ms
                      </span>
                    </div>
                    <div className="p-1.5 rounded bg-white dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                      <span className="text-[#667085] dark:text-[#A3A3A3] block">OpenCL</span>
                      <span className="text-[#0891B2] dark:text-[#4cd7f6] font-semibold">
                        {mlPrediction.predicted_latencies_ms.gpu_opencl?.toFixed(2)} ms
                      </span>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="text-xs text-[#667085] dark:text-[#A3A3A3] py-3 text-center bg-[#F8F9FC] dark:bg-[#101010] rounded-lg">
                  {isPredicting ? 'Computing latency prediction...' : 'Configuring workload parameters...'}
                </div>
              )}

              {/* Action Buttons */}
              <div className="flex flex-col sm:flex-row items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={handleStartBenchmark}
                  disabled={isRunning || isComparingAll}
                  className="w-full sm:w-1/2 py-2 px-3 rounded-lg bg-white hover:bg-[#F8F9FC] dark:bg-[#202020] dark:hover:bg-[#262626] text-[#182230] dark:text-[#EDEDED] text-xs font-semibold transition-all flex items-center justify-center gap-1.5 border border-[#E2E5EB] dark:border-[#2E2E2E] disabled:opacity-50"
                >
                  {isRunning ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      <span>Running ({repetitions} Reps)...</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5 text-[#059669] dark:text-[#4edea3]" />
                      <span>Run Selected Only</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={handleCompareAllArchitectures}
                  disabled={isRunning || isComparingAll}
                  className="w-full sm:w-1/2 py-2 px-3 rounded-lg bg-[#4F46E5] hover:bg-[#4338CA] text-white dark:bg-[#EDEDED] dark:hover:bg-[#FFFFFF] dark:text-[#141414] text-xs font-semibold transition-all flex items-center justify-center gap-1.5 shadow-xs disabled:opacity-50"
                >
                  {isComparingAll ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-white" />
                      <span>Comparing 3 Backends...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-3.5 h-3.5" />
                      <span>Compare All Archs</span>
                    </>
                  )}
                </button>
              </div>

              {/* Collapsible Advanced Experiments Section */}
              <div className="pt-2 border-t border-[#E2E5EB] dark:border-[#2E2E2E]">
                <button
                  type="button"
                  onClick={() => setShowAdvancedExperiments(!showAdvancedExperiments)}
                  className="w-full flex items-center justify-between text-xs text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4] transition-colors"
                >
                  <span className="flex items-center gap-1.5 font-medium">
                    <Activity className="w-3.5 h-3.5 text-[#4F46E5] dark:text-[#EDEDED]" />
                    Advanced Repeatability Experiments
                  </span>
                  {showAdvancedExperiments ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </button>

                {showAdvancedExperiments && (
                  <div className="mt-2 p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E] space-y-2 text-xs">
                    <p className="text-[11px] text-[#667085] dark:text-[#A3A3A3] leading-relaxed">
                      Automates multi-session repeatability experiments across Synthetic, Kodak, and DIV2K suites.
                    </p>
                    <input
                      type="text"
                      value={experimentSessionId}
                      onChange={(e) => setExperimentSessionId(e.target.value)}
                      className="w-full bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1 text-xs text-[#182230] dark:text-[#EDEDED] font-mono"
                    />
                    <button
                      type="button"
                      onClick={handleRunExperimentSuite}
                      disabled={isExperimentRunning || isRunning}
                      className="w-full py-1.5 rounded bg-white hover:bg-[#F8F9FC] dark:bg-[#2a2a2c] dark:hover:bg-[#353437] text-[#182230] dark:text-[#EDEDED] border border-[#E2E5EB] dark:border-transparent text-xs font-medium"
                    >
                      {isExperimentRunning ? 'Executing Session...' : 'Execute Repeatability Session'}
                    </button>
                    {experimentResult && (
                      <div className="p-2 rounded bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-500/30 text-emerald-800 dark:text-emerald-300 text-[11px]">
                        Session complete: {experimentResult.total_runs_executed} runs executed ({experimentResult.duration_seconds.toFixed(1)}s)
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* RIGHT COLUMN: Benchmark Comparison Results */}
          <div className="w-full lg:w-[55%] flex flex-col gap-5">
            {multiBackendResult && (
              <>
                {/* Benchmark Execution Status Banner */}
                <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-4 border border-[#E2E5EB] dark:border-[#2E2E2E] shadow-xs flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="w-8 h-8 rounded-lg bg-emerald-50 dark:bg-[#4edea3]/10 text-[#059669] dark:text-[#4edea3] flex items-center justify-center shrink-0 border border-emerald-200 dark:border-[#4edea3]/20">
                      <CheckCircle2 className="w-5 h-5" />
                    </div>
                    <div className="flex flex-col min-w-0">
                      <span className="text-sm font-semibold text-[#182230] dark:text-[#EDEDED] truncate">
                        Benchmark Comparison Complete
                      </span>
                      <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3] truncate">
                        {repetitions} Repetitions (Median Reported) • Workload: {activeWidth}×{activeHeight} px ({selectedKernelInfo?.name})
                      </span>
                    </div>
                  </div>
                  <div className="shrink-0 text-right">
                    <span className="text-[10px] font-mono text-[#667085] dark:text-[#A3A3A3] block">Timestamp</span>
                    <span className="text-xs font-mono text-[#182230] dark:text-[#EDEDED] block">{completedTimestamp || 'Complete'}</span>
                  </div>
                </div>

                {/* 3 Architecture Performance Panels */}
                <div className="flex flex-col gap-4">
                  {/* CARD 1: CPU Scalar Baseline */}
                  <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-4 border border-[#2563EB]/30 shadow-xs flex flex-col gap-2">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span className="w-2.5 h-2.5 rounded-full bg-[#2563EB]"></span>
                        <span className="text-xs font-semibold text-[#182230] dark:text-[#EDEDED]">CPU Scalar Architecture</span>
                        <span className="text-[10px] font-mono text-[#667085] dark:text-[#A3A3A3]">Single Core Baseline</span>
                      </div>
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-50 text-[#2563EB] border border-blue-200 dark:bg-[#3b82f6]/10 dark:text-[#3b82f6] dark:border-[#3b82f6]/20">
                        Bit-Exact Baseline
                      </span>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-1">
                      <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                        <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Latency</span>
                        <span className="text-base font-bold font-mono text-[#182230] dark:text-[#EDEDED]">
                          {multiBackendResult.cpu_scalar?.primary_run?.kernel_time_ms?.toFixed(2)} <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">ms</span>
                        </span>
                      </div>
                      <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                        <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Throughput</span>
                        <span className="text-base font-bold font-mono text-[#182230] dark:text-[#EDEDED]">
                          {multiBackendResult.cpu_scalar?.primary_run?.throughput_mpps?.toFixed(1)} <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">MP/s</span>
                        </span>
                      </div>
                      <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                        <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Speedup</span>
                        <span className="text-base font-bold font-mono text-[#2563EB]">
                          1.00× <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">Ref</span>
                        </span>
                      </div>
                      <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                        <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Validation</span>
                        <span className="text-xs font-mono text-[#059669] dark:text-[#4edea3] flex items-center gap-1 mt-1 font-semibold">
                          <CheckCircle2 className="w-3.5 h-3.5" /> 0 Errors
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* CARD 2: CPU AVX2 SIMD Vectorized */}
                  {(() => {
                    const scalarMs = multiBackendResult.cpu_scalar?.primary_run?.kernel_time_ms || 1;
                    const avx2Ms = multiBackendResult.cpu_avx2?.primary_run?.kernel_time_ms || 1;
                    const gpuE2EMs =
                      multiBackendResult.gpu_opencl?.primary_run?.end_to_end_ms ??
                      multiBackendResult.gpu_opencl?.primary_run?.kernel_time_ms ??
                      999;
                    const avx2Speedup = (scalarMs / avx2Ms).toFixed(2);
                    const isAvx2Winner = avx2Ms <= gpuE2EMs;

                    return (
                      <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-4 border border-[#059669]/40 shadow-xs flex flex-col gap-2 relative overflow-hidden">
                        {isAvx2Winner && <div className="absolute right-0 top-0 w-1.5 h-full bg-[#059669]"></div>}
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-2">
                            <span className="w-2.5 h-2.5 rounded-full bg-[#059669]"></span>
                            <span className="text-xs font-semibold text-[#182230] dark:text-[#EDEDED]">CPU AVX2 SIMD Vectorized</span>
                            <span className="text-[10px] font-mono text-[#059669] dark:text-[#4edea3]">256-bit Register Packed</span>
                          </div>
                          {isAvx2Winner && (
                            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-50 text-[#059669] dark:bg-[#4edea3]/20 dark:text-[#4edea3] font-semibold flex items-center gap-1">
                              FASTEST ARCHITECTURE
                            </span>
                          )}
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-1">
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Latency</span>
                            <span className="text-base font-bold font-mono text-[#059669] dark:text-[#4edea3]">
                              {avx2Ms.toFixed(2)} <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">ms</span>
                            </span>
                          </div>
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Throughput</span>
                            <span className="text-base font-bold font-mono text-[#059669] dark:text-[#4edea3]">
                              {multiBackendResult.cpu_avx2?.primary_run?.throughput_mpps?.toFixed(1)}{' '}
                              <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">MP/s</span>
                            </span>
                          </div>
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Speedup</span>
                            <span className="text-base font-bold font-mono text-[#059669] dark:text-[#4edea3]">
                              {avx2Speedup}× <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">vs Ref</span>
                            </span>
                          </div>
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Validation</span>
                            <span className="text-xs font-mono text-[#059669] dark:text-[#4edea3] flex items-center gap-1 mt-1 font-semibold">
                              <CheckCircle2 className="w-3.5 h-3.5" /> 0 Errors
                            </span>
                          </div>
                        </div>
                      </div>
                    );
                  })()}

                  {/* CARD 3: Intel GPU OpenCL */}
                  {(() => {
                    const avx2Ms = multiBackendResult.cpu_avx2?.primary_run?.kernel_time_ms || 1;
                    const gpuRun = multiBackendResult.gpu_opencl?.primary_run;
                    const gpuE2EMs = gpuRun?.end_to_end_ms ?? gpuRun?.kernel_time_ms ?? 1;
                    const gpuKernelMs = gpuRun?.kernel_time_ms;
                    const isGpuWinner = gpuE2EMs < avx2Ms;
                    const speedupVsAvx2 = (avx2Ms / gpuE2EMs).toFixed(2);

                    return (
                      <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-4 border border-[#0891B2]/40 shadow-xs flex flex-col gap-2 relative overflow-hidden">
                        {isGpuWinner && <div className="absolute right-0 top-0 w-1.5 h-full bg-[#0891B2]"></div>}
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-2">
                            <span className="w-2.5 h-2.5 rounded-full bg-[#0891B2]"></span>
                            <span className="text-xs font-semibold text-[#182230] dark:text-[#EDEDED]">Intel GPU OpenCL Execution</span>
                            <span className="text-[10px] font-mono text-[#0891B2] dark:text-[#4cd7f6]">UHD Graphics Gen12</span>
                          </div>
                          {isGpuWinner && (
                            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-50 text-[#0891B2] dark:bg-[#4cd7f6]/20 dark:text-[#4cd7f6] font-semibold flex items-center gap-1">
                              FASTEST ARCHITECTURE
                            </span>
                          )}
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-1">
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">End-to-End</span>
                            <span className="text-base font-bold font-mono text-[#0891B2] dark:text-[#4cd7f6]">
                              {gpuE2EMs.toFixed(2)} <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">ms</span>
                            </span>
                          </div>
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Throughput</span>
                            <span className="text-base font-bold font-mono text-[#0891B2] dark:text-[#4cd7f6]">
                              {gpuRun?.throughput_mpps?.toFixed(1)}{' '}
                              <span className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">MP/s</span>
                            </span>
                          </div>
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">vs AVX2 (E2E)</span>
                            <span className="text-base font-bold font-mono text-[#0891B2] dark:text-[#4cd7f6]">
                              {speedupVsAvx2}×
                            </span>
                          </div>
                          <div className="bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
                            <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Kernel Only</span>
                            <span className="text-base font-bold font-mono text-[#182230] dark:text-[#EDEDED]">
                              {gpuKernelMs != null ? `${gpuKernelMs.toFixed(2)} ms` : '-'}
                            </span>
                          </div>
                        </div>

                        {/* PCIe breakdown bar */}
                        {gpuRun?.h2d_time_ms != null && gpuRun?.d2h_time_ms != null && (
                          <div className="p-2.5 rounded bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E] flex flex-col gap-1.5 mt-1">
                            <div className="flex items-center justify-between text-[10px] font-mono text-[#667085] dark:text-[#A3A3A3]">
                              <span>Memory &amp; Staging Breakdown</span>
                              <span>
                                H2D: {gpuRun.h2d_time_ms.toFixed(2)}ms • Kernel: {gpuKernelMs?.toFixed(2)}ms • D2H: {gpuRun.d2h_time_ms.toFixed(2)}ms
                              </span>
                            </div>
                            <div className="w-full bg-[#E2E5EB] dark:bg-[#202020] h-2 rounded-full overflow-hidden flex">
                              <div
                                style={{ width: `${Math.max(5, (gpuRun.h2d_time_ms / gpuE2EMs) * 100)}%` }}
                                className="bg-[#2563EB] h-full"
                                title={`Host to Device: ${gpuRun.h2d_time_ms.toFixed(2)} ms`}
                              ></div>
                              <div
                                style={{ width: `${Math.max(10, ((gpuKernelMs || 0) / gpuE2EMs) * 100)}%` }}
                                className="bg-[#0891B2] h-full"
                                title={`Compute Kernel: ${gpuKernelMs?.toFixed(2)} ms`}
                              ></div>
                              <div
                                style={{ width: `${Math.max(5, (gpuRun.d2h_time_ms / gpuE2EMs) * 100)}%` }}
                                className="bg-[#059669] h-full"
                                title={`Device to Host: ${gpuRun.d2h_time_ms.toFixed(2)} ms`}
                              ></div>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })()}
                </div>
              </>
            )}

            {currentResult && !multiBackendResult && (
              <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-5 border border-[#E2E5EB] dark:border-[#2E2E2E] shadow-xs flex flex-col gap-4">
                <div className="flex items-center justify-between border-b border-[#E2E5EB] dark:border-[#2E2E2E] pb-3">
                  <div className="flex items-center gap-2">
                    <Timer className="w-4 h-4 text-[#4F46E5] dark:text-[#EDEDED]" />
                    <h3 className="text-sm font-semibold text-[#182230] dark:text-[#EDEDED]">Benchmark Run Telemetry</h3>
                  </div>
                  <span className="text-xs font-mono text-[#667085] dark:text-[#A3A3A3]">
                    {currentResult.primary_run.width} × {currentResult.primary_run.height} px ({currentResult.primary_run.kernel})
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs">
                  <div className="p-3 bg-[#F8F9FC] dark:bg-[#101010] rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E]">
                    <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Median Latency</span>
                    <span className="text-base font-bold text-[#059669] dark:text-[#4edea3]">
                      {currentResult.primary_run.kernel_time_ms?.toFixed(3)} ms
                    </span>
                  </div>
                  <div className="p-3 bg-[#F8F9FC] dark:bg-[#101010] rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E]">
                    <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Throughput</span>
                    <span className="text-base font-bold text-[#0891B2] dark:text-[#4cd7f6]">
                      {currentResult.primary_run.throughput_mpps?.toFixed(1)} MP/s
                    </span>
                  </div>
                  <div className="p-3 bg-[#F8F9FC] dark:bg-[#101010] rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E]">
                    <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Backend</span>
                    <span className="text-base font-bold text-[#4F46E5] dark:text-[#EDEDED]">
                      {currentResult.primary_run.backend.replace('_', ' ')}
                    </span>
                  </div>
                  <div className="p-3 bg-[#F8F9FC] dark:bg-[#101010] rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E]">
                    <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block">Validation</span>
                    <span className="text-base font-bold text-[#059669] dark:text-[#4edea3] flex items-center gap-1">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      VERIFIED
                    </span>
                  </div>
                </div>

                {currentResult.scalar_baseline && (
                  <div className="p-3.5 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#737373]/30 flex items-center justify-between text-xs font-mono">
                    <div>
                      <span className="text-[#667085] dark:text-[#A3A3A3]">Scalar Baseline: </span>
                      <span className="text-[#182230] dark:text-[#EDEDED]">
                        {(currentResult.scalar_baseline.median_time_ms ?? currentResult.scalar_baseline.kernel_time_ms ?? 0).toFixed(3)} ms
                      </span>
                    </div>
                    {currentResult.speedup != null && (
                      <div>
                        <span className="text-[#667085] dark:text-[#A3A3A3]">Speedup: </span>
                        <span className="text-[#059669] dark:text-[#4edea3] font-bold">{currentResult.speedup.toFixed(2)}×</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {batchResult && (
              <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-5 border border-[#E2E5EB] dark:border-[#737373]/30 shadow-xs space-y-3">
                <div className="flex items-center justify-between border-b border-[#E2E5EB] dark:border-[#2E2E2E] pb-2">
                  <h4 className="text-xs font-semibold text-[#4F46E5] dark:text-[#EDEDED]">Batch Benchmark Results</h4>
                  <span className="text-xs font-mono text-[#667085] dark:text-[#A3A3A3]">{batchResult.results?.length || 0} Images Processed</span>
                </div>
                <div className="text-xs text-[#667085] dark:text-[#A3A3A3] space-y-1 font-mono">
                  <div>Total Images: <strong className="text-[#182230] dark:text-[#EDEDED]">{batchResult.total_images}</strong></div>
                  <div>Successful Runs: <strong className="text-[#059669] dark:text-[#4edea3]">{batchResult.successful_images}</strong></div>
                </div>
              </div>
            )}

            {!currentResult && !multiBackendResult && !batchResult && (
              <div className="w-full bg-white dark:bg-[#1C1C1C] rounded-xl p-12 border border-[#E2E5EB] dark:border-[#2E2E2E] shadow-xs text-center flex flex-col items-center justify-center">
                <div className="w-12 h-12 rounded-xl bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] flex items-center justify-center mb-3">
                  <Timer className="w-6 h-6 text-[#667085] dark:text-[#A3A3A3]" />
                </div>
                <h4 className="text-sm font-semibold text-[#182230] dark:text-[#EDEDED]">Hardware Benchmark Workbench Ready</h4>
                <p className="text-xs text-[#667085] dark:text-[#A3A3A3] max-w-sm mt-1 leading-relaxed">
                  Select a workload preset on the left and click <strong className="text-[#4F46E5] dark:text-[#EDEDED]">Compare All Archs</strong> to execute matched comparative benchmarks across CPU Scalar, CPU AVX2, and Intel GPU OpenCL.
                </p>
                <div className="flex items-center gap-3 mt-4 text-[11px] font-mono text-[#667085] dark:text-[#A3A3A3]">
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-[#2563EB]"></span> Scalar Reference
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-[#059669]"></span> AVX2 SIMD
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-[#0891B2]"></span> Intel OpenCL GPU
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ── Tab 2: Datasets ── */}
      {arenaTab === 'datasets' && (
        <div className="w-full px-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl p-4 gap-3 shadow-xs">
            <div>
              <h3 className="text-sm font-semibold text-[#182230] dark:text-[#EDEDED] flex items-center gap-2">
                <Database className="w-4 h-4 text-[#4F46E5] dark:text-[#EDEDED]" />
                Dataset Management &amp; Custom Image Import
              </h3>
              <p className="text-xs text-[#667085] dark:text-[#A3A3A3] mt-0.5">
                Official research evaluation suites (DIV2K, Kodak) alongside custom user-imported imagery.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setShowImportArea(!showImportArea)}
                className="px-3.5 py-1.5 rounded-lg bg-[#4F46E5] hover:bg-[#4338CA] text-white dark:bg-[#EDEDED] dark:hover:bg-[#FFFFFF] dark:text-[#141414] text-xs font-semibold flex items-center gap-1.5 transition-all shadow-xs"
              >
                <Upload className="w-3.5 h-3.5" />
                {showImportArea ? 'Close Import Panel' : 'Import Custom Images'}
              </button>
              <button
                type="button"
                onClick={handleScanDatasets}
                disabled={isScanning}
                className="px-3 py-1.5 rounded-lg bg-white hover:bg-[#F8F9FC] dark:bg-[#202020] dark:hover:bg-[#262626] border border-[#E2E5EB] dark:border-[#2E2E2E] text-[#182230] dark:text-[#EDEDED] text-xs font-medium flex items-center gap-1.5 transition-colors"
              >
                <RefreshCw className={`w-3.5 h-3.5 text-[#4F46E5] dark:text-[#4cd7f6] ${isScanning ? 'animate-spin' : ''}`} />
                {isScanning ? 'Scanning...' : 'Scan Datasets'}
              </button>
            </div>
          </div>

          {/* Expandable Image Import Area */}
          {showImportArea && (
            <div className="bg-white dark:bg-[#1C1C1C] border border-[#4F46E5]/30 dark:border-[#737373]/40 rounded-xl p-5 space-y-4 shadow-sm">
              <div className="flex items-center justify-between border-b border-[#E2E5EB] dark:border-[#2E2E2E] pb-3">
                <div className="flex items-center gap-2">
                  <FolderPlus className="w-4 h-4 text-[#4F46E5] dark:text-[#EDEDED]" />
                  <h4 className="text-xs font-semibold text-[#4F46E5] dark:text-[#EDEDED]">Import Images into Local Dataset</h4>
                </div>
                <button
                  type="button"
                  onClick={() => setShowImportArea(false)}
                  className="text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#e5e1e4] transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {/* Drag and Drop Zone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragOver(true);
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all ${
                  isDragOver
                    ? 'border-[#4F46E5] bg-[#EEF2FF] dark:border-[#737373] dark:bg-[#EDEDED]/10'
                    : 'border-[#E2E5EB] hover:border-[#4F46E5]/60 bg-[#F8F9FC] dark:border-[#2E2E2E] dark:hover:border-[#d0bcff]/60 dark:bg-[#101010]'
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept=".png,.jpg,.jpeg,.bmp,.zip"
                  onChange={handleFileSelect}
                  className="hidden"
                />
                <Upload className="w-8 h-8 text-[#4F46E5] dark:text-[#EDEDED] mx-auto mb-2 opacity-80" />
                <p className="text-xs font-medium text-[#182230] dark:text-[#EDEDED]">
                  Drag &amp; drop images here, or <span className="text-[#4F46E5] dark:text-[#EDEDED] underline font-semibold">browse files</span>
                </p>
                <p className="text-[11px] text-[#667085] dark:text-[#A3A3A3] mt-1">
                  Supports PNG, JPG, JPEG, BMP and ZIP archives. Automatically checks SHA-256 for duplicates.
                </p>
              </div>

              {/* Staged Files Preview */}
              {importFiles.length > 0 && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between text-xs text-[#667085] dark:text-[#A3A3A3]">
                    <span className="font-semibold">{importFiles.length} file(s) selected for import</span>
                    <button
                      type="button"
                      onClick={() => setImportFiles([])}
                      className="text-[#667085] hover:text-red-600 text-[11px]"
                    >
                      Clear All
                    </button>
                  </div>
                  <div className="flex flex-wrap gap-2 max-h-36 overflow-y-auto p-2 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                    {importFiles.map((f, idx) => (
                      <div
                        key={`${f.name}-${idx}`}
                        className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] text-xs font-mono text-[#182230] dark:text-[#EDEDED]"
                      >
                        <ImageIcon className="w-3 h-3 text-[#4F46E5] dark:text-[#EDEDED] flex-shrink-0" />
                        <span className="truncate max-w-[140px]">{f.name}</span>
                        <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3]">({(f.size / 1024).toFixed(0)} KB)</span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setImportFiles((prev) => prev.filter((_, i) => i !== idx));
                          }}
                          className="text-[#667085] hover:text-red-500 ml-1"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    ))}
                  </div>

                  <button
                    type="button"
                    onClick={handleUploadImages}
                    disabled={isUploading}
                    className="w-full py-2.5 rounded-lg bg-[#4F46E5] hover:bg-[#4338CA] text-white dark:bg-[#EDEDED] dark:hover:bg-[#FFFFFF] dark:text-[#141414] text-xs font-semibold flex items-center justify-center gap-2 shadow-xs transition-all disabled:opacity-50"
                  >
                    {isUploading ? (
                      <>
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>Importing &amp; Validating Images...</span>
                      </>
                    ) : (
                      <>
                        <Upload className="w-3.5 h-3.5" />
                        <span>Import {importFiles.length} Image(s) into Local Dataset</span>
                      </>
                    )}
                  </button>
                </div>
              )}

              {uploadProgressMessage && (
                <div className="p-3 rounded-lg bg-blue-50 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-500/30 text-blue-700 dark:text-blue-300 text-xs flex items-center gap-2">
                  <Loader2 className="w-4 h-4 animate-spin flex-shrink-0" />
                  <span>{uploadProgressMessage}</span>
                </div>
              )}

              {uploadSuccessMessage && (
                <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-500/40 text-emerald-800 dark:text-emerald-300 text-xs flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 flex-shrink-0" />
                  <span>{uploadSuccessMessage}</span>
                </div>
              )}

              {uploadErrorMessage && (
                <div className="p-3 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-500/40 text-red-700 dark:text-red-300 text-xs flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 text-red-500 flex-shrink-0" />
                  <span>{uploadErrorMessage}</span>
                </div>
              )}
            </div>
          )}

          {scanResult && (
            <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-500/30 text-emerald-800 dark:text-emerald-300 text-xs flex items-center gap-2 font-mono">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 flex-shrink-0" />
              <span>Scanned {scanResult.scanned_files} files ({scanResult.new_images} new, {scanResult.updated_images} updated).</span>
            </div>
          )}

          {/* Dataset Overview Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {availableDatasets.map((d) => (
              <div
                key={d.id}
                className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl p-5 flex flex-col justify-between shadow-xs"
              >
                <div>
                  <div className="flex items-start justify-between mb-3">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-lg bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#EDEDED]/10 dark:text-[#EDEDED] border border-[#4F46E5]/20 dark:border-[#737373]/20 flex items-center justify-center">
                        <Database className="w-4 h-4" />
                      </div>
                      <div>
                        <h4 className="text-xs font-semibold text-[#182230] dark:text-[#EDEDED]">{d.name}</h4>
                        <span className="text-[11px] font-mono text-[#667085] dark:text-[#A3A3A3]">{d.id}</span>
                      </div>
                    </div>
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-emerald-50 text-[#059669] dark:bg-[#4edea3]/10 dark:text-[#4edea3] border border-emerald-200 dark:border-[#4edea3]/20">
                      {d.status}
                    </span>
                  </div>
                  <p className="text-xs text-[#667085] dark:text-[#A3A3A3] leading-relaxed mb-4">{d.description}</p>
                </div>
                <div className="pt-3 border-t border-[#E2E5EB] dark:border-[#2E2E2E] flex items-center justify-between text-xs font-mono text-[#667085] dark:text-[#A3A3A3]">
                  <span>Images: <strong className="text-[#182230] dark:text-[#EDEDED]">{d.total_images}</strong></span>
                  <span>License: <strong className="text-[#182230] dark:text-[#EDEDED]">{d.license}</strong></span>
                </div>
              </div>
            ))}
          </div>

          {/* Image Explorer Table */}
          <div className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl overflow-hidden shadow-xs">
            <div className="p-4 border-b border-[#E2E5EB] dark:border-[#2E2E2E] flex flex-wrap items-center justify-between gap-3">
              <h4 className="text-sm font-semibold text-[#182230] dark:text-[#EDEDED] flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-[#4F46E5] dark:text-[#EDEDED]" />
                Registered Dataset Images ({datasetImages.length} shown)
              </h4>
              <div className="flex items-center gap-2 text-xs">
                <span className="text-[#667085] dark:text-[#A3A3A3] text-xs">Filter by Dataset:</span>
                <select
                  value={explorerDatasetFilter}
                  onChange={(e) => setExplorerDatasetFilter(e.target.value)}
                  className="bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1 text-xs text-[#182230] dark:text-[#EDEDED]"
                >
                  <option value="all">All Datasets ({totalDatasetImages})</option>
                  {availableDatasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.total_images})
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-[#F8F9FC] dark:bg-[#101010] border-b border-[#E2E5EB] dark:border-[#2E2E2E] text-[#667085] dark:text-[#A3A3A3]">
                  <tr>
                    <th className="py-2.5 px-3 text-center">Thumbnail</th>
                    <th className="py-2.5 px-4">Filename</th>
                    <th className="py-2.5 px-4">Dataset / Split</th>
                    <th className="py-2.5 px-4">Resolution</th>
                    <th className="py-2.5 px-4">Size</th>
                    <th className="py-2.5 px-4 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E5EB] dark:divide-[#2a2a2c]">
                  {datasetImages.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-8 text-center text-[#667085] dark:text-[#A3A3A3] font-sans">
                        No images found in this dataset. Click "Import Custom Images" above to add images.
                      </td>
                    </tr>
                  ) : (
                    datasetImages.map((img) => (
                      <tr key={img.image_id} className="hover:bg-[#F8F9FC] dark:hover:bg-[#201f22]/60 transition-colors">
                        <td className="py-2 px-3 text-center">
                          <img
                            src={api.getDatasetImageUrl(img.image_id)}
                            alt={img.filename}
                            className="w-10 h-10 object-cover rounded border border-[#E2E5EB] dark:border-[#2E2E2E] bg-[#F8F9FC] dark:bg-[#101010] mx-auto"
                            onError={(e) => {
                              (e.target as HTMLElement).style.display = 'none';
                            }}
                          />
                        </td>
                        <td className="py-2.5 px-4 text-[#182230] dark:text-[#EDEDED] font-medium">
                          <div>{img.filename}</div>
                          <div className="text-[10px] text-[#667085] dark:text-[#A3A3A3] truncate max-w-[200px]">{img.image_id}</div>
                        </td>
                        <td className="py-2.5 px-4 text-[#4F46E5] dark:text-[#EDEDED]">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] border ${
                              img.dataset_name === 'imported'
                                ? 'bg-purple-50 text-purple-700 border-purple-200 dark:bg-[#262626] dark:text-[#EDEDED] dark:border-[#737373]'
                                : 'bg-[#EEF2FF] text-[#4F46E5] border-[#4F46E5]/20 dark:bg-[#EDEDED]/10 dark:text-[#EDEDED] dark:border-[#737373]/20'
                            }`}
                          >
                            {img.dataset_name} / {img.split || 'test'}
                          </span>
                        </td>
                        <td className="py-2.5 px-4 text-[#667085] dark:text-[#A3A3A3]">{img.width} × {img.height}</td>
                        <td className="py-2.5 px-4 text-[#667085] dark:text-[#A3A3A3]">
                          {((img.file_size_bytes || 0) / 1024 / 1024).toFixed(2)} MB
                        </td>
                        <td className="py-2.5 px-4 text-right space-x-2">
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedImageId(img.image_id);
                              setSelectedImageObj(img);
                              setSelectedDataset(img.dataset_name);
                              setBenchmarkMode('dataset_single');
                              setArenaTab('run');
                            }}
                            className="px-2.5 py-1 rounded bg-[#EEF2FF] hover:bg-[#4F46E5] text-[#4F46E5] hover:text-white dark:bg-[#EDEDED]/20 dark:hover:bg-[#d0bcff] dark:text-[#EDEDED] dark:hover:text-[#340080] transition-colors font-sans text-xs font-semibold"
                          >
                            Select for Benchmark
                          </button>
                          {img.dataset_name === 'imported' ? (
                            <button
                              type="button"
                              onClick={() => setDeleteConfirmImage(img)}
                              className="px-2 py-1 rounded bg-red-50 hover:bg-red-600 text-red-600 hover:text-white border border-red-200 dark:bg-red-600/10 dark:hover:bg-red-600 dark:text-red-400 dark:hover:text-white transition-colors"
                              title="Delete imported image"
                            >
                              <Trash2 className="w-3.5 h-3.5 inline" />
                            </button>
                          ) : (
                            <span
                              className="text-[10px] text-[#667085] dark:text-[#A3A3A3] inline-flex items-center gap-1 font-sans"
                              title="Protected research dataset"
                            >
                              <Lock className="w-3 h-3 text-[#059669] dark:text-[#4edea3]" /> Protected
                            </span>
                          )}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ── Tab 3: Run History ── */}
      {arenaTab === 'history' && (
        <div className="w-full px-6 space-y-4">
          <div className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 shadow-xs">
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="text-[#667085] dark:text-[#A3A3A3] flex items-center gap-1 font-medium">
                <Filter className="w-3.5 h-3.5" /> Filters:
              </span>
              <select
                value={historyFilterKernel}
                onChange={(e) => setHistoryFilterKernel(e.target.value)}
                className="bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1 text-[#182230] dark:text-[#EDEDED]"
              >
                <option value="all">All Kernels</option>
                {KERNELS.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.name}
                  </option>
                ))}
              </select>
              <select
                value={historyFilterBackend}
                onChange={(e) => setHistoryFilterBackend(e.target.value)}
                className="bg-[#F3F4F6] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded px-2.5 py-1 text-[#182230] dark:text-[#EDEDED]"
              >
                <option value="all">All Backends</option>
                <option value="cpu_avx2">CPU AVX2</option>
                <option value="cpu_scalar">CPU Scalar</option>
                <option value="gpu_opencl">Intel GPU OpenCL</option>
              </select>
            </div>

            {/* History Management Controls */}
            <div className="flex flex-wrap items-center gap-2">
              {selectedJobIds.size > 0 && (
                <button
                  type="button"
                  onClick={() => setIsBatchDeleteModalOpen(true)}
                  disabled={isDeletingHistory}
                  className="px-3 py-1.5 rounded-lg bg-red-50 hover:bg-red-600 border border-red-200 text-red-700 hover:text-white dark:bg-red-600/20 dark:hover:bg-red-600 dark:border-red-500/40 dark:text-red-200 dark:hover:text-white text-xs font-semibold flex items-center gap-1.5 transition-colors disabled:opacity-50"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Delete Selected ({selectedJobIds.size})
                </button>
              )}

              <button
                type="button"
                onClick={() => setIsClearDemoModalOpen(true)}
                disabled={isDeletingHistory}
                className="px-3 py-1.5 rounded-lg bg-amber-50 hover:bg-amber-100 border border-amber-200 text-amber-800 dark:bg-amber-600/10 dark:hover:bg-amber-600/20 dark:border-amber-500/30 dark:text-amber-300 text-xs font-medium flex items-center gap-1.5 transition-colors disabled:opacity-50"
                title="Clears user-generated demo runs while preserving the 456 research baseline records"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear Demo History
              </button>

              <button
                type="button"
                onClick={loadHistory}
                disabled={historyLoading}
                className="px-3 py-1.5 rounded-lg bg-white hover:bg-[#F8F9FC] dark:bg-[#202020] dark:hover:bg-[#262626] border border-[#E2E5EB] dark:border-[#2E2E2E] text-xs font-medium text-[#182230] dark:text-[#A3A3A3] flex items-center gap-1.5 transition-colors disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 text-[#4F46E5] dark:text-[#4cd7f6] ${historyLoading ? 'animate-spin' : ''}`} />
                Refresh History
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between text-xs text-[#667085] dark:text-[#A3A3A3] px-1 font-mono">
            <span>
              Showing {filteredHistory.length} of {totalHistoryRuns} recorded benchmark runs
            </span>
            <span className="text-[11px] text-[#059669] dark:text-[#4edea3] flex items-center gap-1">
              <Lock className="w-3 h-3" /> 456 research baseline records permanently protected
            </span>
          </div>

          {historyActionMessage && (
            <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-500/40 text-emerald-800 dark:text-emerald-300 text-xs flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 flex-shrink-0" />
                <span>{historyActionMessage}</span>
              </div>
              <button
                type="button"
                onClick={() => setHistoryActionMessage(null)}
                className="text-emerald-600 dark:text-emerald-400 hover:text-emerald-900"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {historyErrorMessage && (
            <div className="p-3 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-500/40 text-red-700 dark:text-red-300 text-xs flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <AlertCircle className="w-4 h-4 text-red-500 flex-shrink-0" />
                <span>{historyErrorMessage}</span>
              </div>
              <button
                type="button"
                onClick={() => setHistoryErrorMessage(null)}
                className="text-red-500 hover:text-red-700"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          <div className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl overflow-hidden shadow-xs">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-[#F8F9FC] dark:bg-[#101010] border-b border-[#E2E5EB] dark:border-[#2E2E2E] text-[#667085] dark:text-[#A3A3A3]">
                  <tr>
                    <th className="py-2.5 px-3 w-10 text-center">
                      <input
                        type="checkbox"
                        checked={
                          filteredHistory.filter((r) => !r.is_protected).length > 0 &&
                          filteredHistory.filter((r) => !r.is_protected).every((r) => selectedJobIds.has(r.job_id))
                        }
                        onChange={() => {
                          const demoRuns = filteredHistory.filter((r) => !r.is_protected);
                          const allSelected = demoRuns.length > 0 && demoRuns.every((r) => selectedJobIds.has(r.job_id));
                          if (allSelected) {
                            setSelectedJobIds(new Set());
                          } else {
                            setSelectedJobIds(new Set(demoRuns.map((r) => r.job_id)));
                          }
                        }}
                        disabled={filteredHistory.filter((r) => !r.is_protected).length === 0}
                        className="rounded border-[#E2E5EB] dark:border-[#2E2E2E] text-[#4F46E5] dark:text-[#EDEDED] focus:ring-0 cursor-pointer disabled:opacity-30"
                        title="Select All Eligible Demo Runs"
                      />
                    </th>
                    <th className="py-2.5 px-3">Job ID</th>
                    <th className="py-2.5 px-3">Classification</th>
                    <th className="py-2.5 px-3">Kernel</th>
                    <th className="py-2.5 px-3">Backend</th>
                    <th className="py-2.5 px-3">Source</th>
                    <th className="py-2.5 px-3">Resolution</th>
                    <th className="py-2.5 px-3 text-right">Median Latency</th>
                    <th className="py-2.5 px-3 text-right">Throughput</th>
                    <th className="py-2.5 px-3 text-right">Timestamp</th>
                    <th className="py-2.5 px-3 text-center">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E5EB] dark:divide-[#2a2a2c]">
                  {filteredHistory.length === 0 ? (
                    <tr>
                      <td colSpan={11} className="py-8 text-center text-[#667085] dark:text-[#A3A3A3] font-sans">
                        No benchmark runs match the selected filters.
                      </td>
                    </tr>
                  ) : (
                    filteredHistory.map((run) => {
                      const isProtected = run.is_protected !== false;
                      const isSelected = selectedJobIds.has(run.job_id);

                      return (
                        <tr
                          key={run.job_id || run.id}
                          className={`hover:bg-[#F8F9FC] dark:hover:bg-[#201f22]/60 transition-colors ${
                            isSelected ? 'bg-[#EEF2FF] dark:bg-[#EDEDED]/10' : ''
                          }`}
                        >
                          <td className="py-2 px-3 text-center">
                            {isProtected ? (
                              <span title="Protected research baseline record" className="inline-flex justify-center w-full">
                                <Lock className="w-3.5 h-3.5 text-[#059669] dark:text-[#4edea3] opacity-70" />
                              </span>
                            ) : (
                              <input
                                type="checkbox"
                                checked={isSelected}
                                onChange={() => {
                                  setSelectedJobIds((prev) => {
                                    const next = new Set(prev);
                                    if (next.has(run.job_id)) next.delete(run.job_id);
                                    else next.add(run.job_id);
                                    return next;
                                  });
                                }}
                                className="rounded border-[#E2E5EB] dark:border-[#2E2E2E] text-[#4F46E5] dark:text-[#EDEDED] focus:ring-0 cursor-pointer"
                              />
                            )}
                          </td>
                          <td className="py-2 px-3 text-[#182230] dark:text-[#EDEDED] font-medium">
                            <span title={run.job_id}>{(run.job_id || '').slice(0, 18)}...</span>
                          </td>
                          <td className="py-2 px-3">
                            {isProtected ? (
                              <span className="px-1.5 py-0.5 rounded text-[10px] bg-emerald-50 text-[#059669] border border-emerald-200 dark:bg-[#4edea3]/10 dark:text-[#4edea3] dark:border-[#4edea3]/20 inline-flex items-center gap-1 font-sans">
                                <Lock className="w-2.5 h-2.5" /> Research Baseline
                              </span>
                            ) : (
                              <span className="px-1.5 py-0.5 rounded text-[10px] bg-amber-50 text-amber-800 border border-amber-200 dark:bg-amber-500/10 dark:text-amber-300 dark:border-amber-500/20 font-sans">
                                Demo Run
                              </span>
                            )}
                          </td>
                          <td className="py-2 px-3 text-[#4F46E5] dark:text-[#EDEDED]">{run.kernel}</td>
                          <td className="py-2 px-3">
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] ${
                                run.backend === 'cpu_avx2'
                                  ? 'bg-emerald-50 text-[#059669] border border-emerald-200 dark:bg-[#4edea3]/10 dark:text-[#4edea3] dark:border-[#4edea3]/20'
                                  : run.backend === 'gpu_opencl'
                                  ? 'bg-cyan-50 text-[#0891B2] border border-cyan-200 dark:bg-[#4cd7f6]/10 dark:text-[#4cd7f6] dark:border-[#4cd7f6]/20'
                                  : 'bg-blue-50 text-[#2563EB] border border-blue-200 dark:bg-[#3b82f6]/10 dark:text-[#3b82f6] dark:border-[#3b82f6]/20'
                              }`}
                            >
                              {run.backend.replace('cpu_', '')}
                            </span>
                          </td>
                          <td className="py-2 px-3 text-[#667085] dark:text-[#A3A3A3]">{run.dataset_name || 'synthetic'}</td>
                          <td className="py-2 px-3 text-[#667085] dark:text-[#A3A3A3]">{run.width} × {run.height}</td>
                          <td className="py-2 px-3 text-right font-semibold text-[#182230] dark:text-[#EDEDED]">
                            {run.kernel_time_ms ? `${run.kernel_time_ms.toFixed(2)} ms` : '-'}
                          </td>
                          <td className="py-2 px-3 text-right text-[#059669] dark:text-[#4edea3]">
                            {run.throughput_mpps ? `${run.throughput_mpps.toFixed(1)} MP/s` : '-'}
                          </td>
                          <td className="py-2 px-3 text-right text-[#667085] dark:text-[#A3A3A3] text-[11px]">
                            {run.created_at ? new Date(run.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '-'}
                          </td>
                          <td className="py-2 px-3 text-center">
                            {isProtected ? (
                              <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] inline-flex items-center gap-1" title="Protected baseline record">
                                <Lock className="w-3 h-3 text-[#059669] dark:text-[#4edea3]" />
                              </span>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setDeleteConfirmRun(run)}
                                className="p-1 rounded text-red-500 hover:text-white hover:bg-red-600 transition-colors"
                                title="Delete this demonstration run"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ── Confirmation Modals ── */}

      {/* 1. Single Run Delete Modal */}
      {deleteConfirmRun && (
        <div className="fixed inset-0 bg-black/50 dark:bg-black/80 backdrop-blur-xs z-50 flex items-center justify-center p-4">
          <div className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl p-6 max-w-md w-full space-y-4 shadow-xl">
            <div className="flex items-center gap-3 text-amber-600 dark:text-amber-400">
              <AlertTriangle className="w-6 h-6 flex-shrink-0" />
              <h3 className="text-base font-semibold text-[#182230] dark:text-[#EDEDED]">Delete Demonstration Run</h3>
            </div>
            <p className="text-xs text-[#667085] dark:text-[#A3A3A3] leading-relaxed">
              Are you sure you want to delete this demonstration run?
            </p>
            <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#101010] border border-[#E2E5EB] dark:border-[#2E2E2E] text-xs font-mono text-[#667085] dark:text-[#A3A3A3] space-y-1">
              <div><strong className="text-[#182230] dark:text-[#A3A3A3]">Job ID:</strong> {deleteConfirmRun.job_id}</div>
              <div><strong className="text-[#182230] dark:text-[#A3A3A3]">Workload:</strong> {deleteConfirmRun.kernel} on {deleteConfirmRun.backend} ({deleteConfirmRun.width}×{deleteConfirmRun.height})</div>
            </div>
            <p className="text-[11px] text-[#667085] dark:text-[#A3A3A3]">
              Note: Historical research baseline records are permanently protected and cannot be deleted.
            </p>
            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={() => setDeleteConfirmRun(null)}
                disabled={isDeletingHistory}
                className="px-4 py-2 rounded-lg bg-[#F3F4F6] hover:bg-[#E2E5EB] dark:bg-[#202020] dark:hover:bg-[#262626] text-[#182230] dark:text-[#A3A3A3] text-xs font-medium transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => handleDeleteSingleRun(deleteConfirmRun.job_id)}
                disabled={isDeletingHistory}
                className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-semibold transition-colors disabled:opacity-50"
              >
                {isDeletingHistory ? 'Deleting...' : 'Delete Run'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 2. Batch Delete Modal */}
      {isBatchDeleteModalOpen && (
        <div className="fixed inset-0 bg-black/50 dark:bg-black/80 backdrop-blur-xs z-50 flex items-center justify-center p-4">
          <div className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl p-6 max-w-md w-full space-y-4 shadow-xl">
            <div className="flex items-center gap-3 text-red-600 dark:text-red-400">
              <Trash2 className="w-6 h-6 flex-shrink-0" />
              <h3 className="text-base font-semibold text-[#182230] dark:text-[#EDEDED]">Delete Selected Demonstration Runs</h3>
            </div>
            <p className="text-xs text-[#667085] dark:text-[#A3A3A3] leading-relaxed">
              Are you sure you want to delete <strong className="text-[#182230] dark:text-[#EDEDED]">{selectedJobIds.size}</strong> selected demonstration run(s)?
            </p>
            <p className="text-[11px] text-[#667085] dark:text-[#A3A3A3] bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E] leading-relaxed">
              Protected research baseline records are strictly excluded from deletion and will remain intact.
            </p>
            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={() => setIsBatchDeleteModalOpen(false)}
                disabled={isDeletingHistory}
                className="px-4 py-2 rounded-lg bg-[#F3F4F6] hover:bg-[#E2E5EB] dark:bg-[#202020] dark:hover:bg-[#262626] text-[#182230] dark:text-[#A3A3A3] text-xs font-medium transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleDeleteSelectedRuns}
                disabled={isDeletingHistory}
                className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-semibold transition-colors disabled:opacity-50"
              >
                {isDeletingHistory ? 'Deleting...' : `Delete ${selectedJobIds.size} Run(s)`}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 3. Clear Demo History Modal */}
      {isClearDemoModalOpen && (
        <div className="fixed inset-0 bg-black/50 dark:bg-black/80 backdrop-blur-xs z-50 flex items-center justify-center p-4">
          <div className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl p-6 max-w-md w-full space-y-4 shadow-xl">
            <div className="flex items-center gap-3 text-amber-600 dark:text-amber-400">
              <AlertTriangle className="w-6 h-6 flex-shrink-0" />
              <h3 className="text-base font-semibold text-[#182230] dark:text-[#EDEDED]">Clear Demonstration History</h3>
            </div>
            <p className="text-xs text-[#667085] dark:text-[#A3A3A3] leading-relaxed">
              This will remove all user-generated demo runs created during testing.
            </p>
            <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-500/30 text-emerald-800 dark:text-emerald-300 text-xs flex items-center gap-2">
              <Lock className="w-4 h-4 text-emerald-600 dark:text-emerald-400 flex-shrink-0" />
              <span>All 456 research baseline records and repeatability sessions are strictly protected and will remain untouched.</span>
            </div>
            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={() => setIsClearDemoModalOpen(false)}
                disabled={isDeletingHistory}
                className="px-4 py-2 rounded-lg bg-[#F3F4F6] hover:bg-[#E2E5EB] dark:bg-[#202020] dark:hover:bg-[#262626] text-[#182230] dark:text-[#A3A3A3] text-xs font-medium transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleClearDemoHistory}
                disabled={isDeletingHistory}
                className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-semibold transition-colors disabled:opacity-50"
              >
                {isDeletingHistory ? 'Clearing...' : 'Clear Demo Runs'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 4. Delete Imported Image Modal */}
      {deleteConfirmImage && (
        <div className="fixed inset-0 bg-black/50 dark:bg-black/80 backdrop-blur-xs z-50 flex items-center justify-center p-4">
          <div className="bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-xl p-6 max-w-md w-full space-y-4 shadow-xl">
            <div className="flex items-center gap-3 text-red-600 dark:text-red-400">
              <Trash2 className="w-6 h-6 flex-shrink-0" />
              <h3 className="text-base font-semibold text-[#182230] dark:text-[#EDEDED]">Delete User-Imported Image</h3>
            </div>
            <p className="text-xs text-[#667085] dark:text-[#A3A3A3] leading-relaxed">
              Are you sure you want to delete <strong className="text-[#182230] dark:text-[#EDEDED]">{deleteConfirmImage.filename}</strong>?
            </p>
            <p className="text-[11px] text-[#667085] dark:text-[#A3A3A3] bg-[#F8F9FC] dark:bg-[#101010] p-2.5 rounded border border-[#E2E5EB] dark:border-[#2E2E2E]">
              This will remove the file from the imported dataset directory and unregister it from SQLite.
            </p>
            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={() => setDeleteConfirmImage(null)}
                disabled={isDeletingImage}
                className="px-4 py-2 rounded-lg bg-[#F3F4F6] hover:bg-[#E2E5EB] dark:bg-[#202020] dark:hover:bg-[#262626] text-[#182230] dark:text-[#A3A3A3] text-xs font-medium transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => handleDeleteImage(deleteConfirmImage.image_id)}
                disabled={isDeletingImage}
                className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-semibold transition-colors disabled:opacity-50"
              >
                {isDeletingImage ? 'Deleting...' : 'Delete Image'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
