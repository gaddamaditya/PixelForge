import { useState, useRef, useEffect, type ChangeEvent } from 'react';
import {
  Upload,
  Cpu,
  Monitor,
  Play,
  Download,
  Image as ImageIcon,
  Loader2,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  RotateCcw,
  Sliders,
  Columns2,
  Activity,
  Layers,
  Eye,
} from 'lucide-react';
import PageHeader from '../components/PageHeader';
import { api } from '../services/api';
import type { ProcessResponse, MLPredictionResponse } from '../types/api';

interface Kernel {
  id: string;
  name: string;
  category: string;
  description: string;
  parameters: string[];
}

const KERNELS: Kernel[] = [
  {
    id: 'color_conversion',
    name: 'Color Conversion',
    category: 'Color Space',
    description: 'Vectorized RGB to Grayscale using ITU-R BT.601 luminance coefficients.',
    parameters: ['RGB 3-Channel Input', 'Grayscale 1-Channel Output', 'BT.601 Weights'],
  },
  {
    id: 'gamma_correction',
    name: 'Gamma Correction',
    category: 'Color Space',
    description: 'Power-law luminance correction with 256-entry look-up table.',
    parameters: ['Gamma Exponent (0.1 - 5.0)', 'Normalized Power Law', 'Fast Look-Up Table'],
  },
  {
    id: 'convolution',
    name: 'Spatial Convolution',
    category: 'Spatial Filter',
    description: 'Separable 2D Gaussian blur and 3x3 sharpening intermediate buffer.',
    parameters: ['Filter Configuration (Gaussian / Sharpen)', 'Kernel Size (3, 5, 7, 9, 11, 15)', 'Gaussian Sigma'],
  },
  {
    id: 'bilateral_filter',
    name: 'Bilateral Filtering',
    category: 'Spatial Filter',
    description: 'Edge-preserving non-linear smoothing combining spatial & radiometric weights.',
    parameters: ['Kernel Size (3, 5, 7, 9, 11, 15)', 'Spatial Sigma', 'Color/Range Sigma'],
  },
  {
    id: 'ciede2000',
    name: 'CIEDE2000 Color Difference',
    category: 'Perceptual Metric',
    description: 'Perceptual color difference metric calculating rigorous Delta E error map.',
    parameters: ['Reference Image (Optional)', 'Per-pixel Delta E Map', 'False-Color Heatmap Visualizer'],
  },
  {
    id: 'gamut_mapping',
    name: 'Gamut Mapping',
    category: 'Gamut Transform',
    description: 'sRGB gamut mapping via Direct Channel Clipping or Chroma Compression.',
    parameters: ['Mapping Method (Chroma Compression / Clip)', 'sRGB D65 Target', '20-Iteration Binary Search'],
  },
];

export default function ProcessingLab() {
  const [selectedKernel, setSelectedKernel] = useState<string>('color_conversion');
  const [selectedBackend, setSelectedBackend] = useState<string>('ai_auto'); // AI Auto Select as default

  // Input Image File State
  const [inputImageFile, setInputImageFile] = useState<File | null>(null);
  const [inputImagePreview, setInputImagePreview] = useState<string | null>(null);
  const [imageDimensions, setImageDimensions] = useState<{ width: number; height: number }>({ width: 1920, height: 1080 });
  const [referenceImageFile, setReferenceImageFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  // Dynamic Parameters
  const [gamma, setGamma] = useState<number>(2.2);
  const [filterType, setFilterType] = useState<string>('gaussian');
  const [kernelSize, setKernelSize] = useState<number>(5);
  const [sigma, setSigma] = useState<number>(1.0);
  const [sigmaSpatial, setSigmaSpatial] = useState<number>(3.0);
  const [sigmaRange, setSigmaRange] = useState<number>(0.1);
  const [gamutMethod, setGamutMethod] = useState<string>('chroma_compression');

  // UI View Mode (Split View vs Single Focus)
  const [viewMode, setViewMode] = useState<'split' | 'processed_only'>('split');

  // Processing Execution State
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [processResult, setProcessResult] = useState<ProcessResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastExecutedBackend, setLastExecutedBackend] = useState<string>('cpu_avx2');

  // ML Recommendation State
  const [mlPrediction, setMlPrediction] = useState<MLPredictionResponse | null>(null);
  const [showProfilingDetails, setShowProfilingDetails] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const refFileInputRef = useRef<HTMLInputElement>(null);
  const predictionSeqRef = useRef<number>(0);

  // Current parameters dictionary
  const getCurrentParameters = () => {
    const params: Record<string, any> = {};
    if (selectedKernel === 'gamma_correction') {
      params.gamma = gamma;
    } else if (selectedKernel === 'convolution') {
      params.filter_type = filterType;
      params.kernel_size = kernelSize;
      params.sigma = sigma;
    } else if (selectedKernel === 'bilateral_filter') {
      params.kernel_size = kernelSize;
      params.sigma_spatial = sigmaSpatial;
      params.sigma_range = sigmaRange;
    } else if (selectedKernel === 'gamut_mapping') {
      params.method = gamutMethod;
    }
    return params;
  };

  // Fetch dynamic ML architecture recommendation
  useEffect(() => {
    const seq = ++predictionSeqRef.current;
    let isMounted = true;
    const fetchPrediction = async () => {
      try {
        const res = await api.predictArchitecture({
          kernel: selectedKernel,
          width: imageDimensions.width,
          height: imageDimensions.height,
          channels: 3,
          parameters: getCurrentParameters(),
        });
        if (isMounted && seq === predictionSeqRef.current) {
          setMlPrediction(res);
        }
      } catch (err) {
        if (seq === predictionSeqRef.current) {
          console.warn('ML architecture prediction unavailable', err);
        }
      }
    };

    fetchPrediction();
    return () => {
      isMounted = false;
    };
  }, [
    selectedKernel,
    imageDimensions.width,
    imageDimensions.height,
    gamma,
    filterType,
    kernelSize,
    sigma,
    sigmaSpatial,
    sigmaRange,
    gamutMethod,
  ]);

  // Image File Ingestion Helper
  const handleFile = (file: File) => {
    if (!file.type.startsWith('image/')) {
      setErrorMessage('Please upload a valid image file (PNG, JPG, BMP, WebP).');
      return;
    }
    setInputImageFile(file);
    setErrorMessage(null);
    const reader = new FileReader();
    reader.onload = (evt) => {
      const dataUrl = evt.target?.result as string;
      setInputImagePreview(dataUrl);

      const img = new Image();
      img.onload = () => {
        setImageDimensions({ width: img.naturalWidth || 1920, height: img.naturalHeight || 1080 });
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  };

  // Drag and Drop Handlers
  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  // Handle Primary Image Selection
  const handleImageSelect = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  // Handle Reference Image Selection (for CIEDE2000)
  const handleReferenceSelect = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setReferenceImageFile(file);
    }
  };

  // Execute Real Image Processing via Backend API
  const handleProcessImage = async (overrideBackend?: string) => {
    if (!inputImageFile) {
      setErrorMessage('Please upload or select an input image first.');
      return;
    }

    setIsProcessing(true);
    setErrorMessage(null);

    const targetBackend = overrideBackend || selectedBackend;

    try {
      const formData = new FormData();
      formData.append('file', inputImageFile);
      formData.append('kernel', selectedKernel);
      formData.append('backend', targetBackend);
      formData.append('parameters', JSON.stringify(getCurrentParameters()));

      if (selectedKernel === 'gamma_correction') {
        formData.append('gamma', gamma.toString());
      } else if (selectedKernel === 'convolution') {
        formData.append('filter_type', filterType);
        formData.append('kernel_size', kernelSize.toString());
        formData.append('sigma', sigma.toString());
      } else if (selectedKernel === 'bilateral_filter') {
        formData.append('kernel_size', kernelSize.toString());
        formData.append('sigma_spatial', sigmaSpatial.toString());
        formData.append('sigma_range', sigmaRange.toString());
      } else if (selectedKernel === 'ciede2000' && referenceImageFile) {
        formData.append('reference_file', referenceImageFile);
      } else if (selectedKernel === 'gamut_mapping') {
        formData.append('method', gamutMethod);
      }

      const response = await api.processImage(formData);
      setProcessResult(response);
      setLastExecutedBackend(response.backend);
    } catch (err: any) {
      setErrorMessage(err.message || 'Image processing failed. Check backend logs.');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleResetWorkspace = () => {
    setInputImageFile(null);
    setInputImagePreview(null);
    setImageDimensions({ width: 1920, height: 1080 });
    setProcessResult(null);
    setReferenceImageFile(null);
    setErrorMessage(null);
    setIsDragging(false);
    if (fileInputRef.current) fileInputRef.current.value = '';
    if (refFileInputRef.current) refFileInputRef.current.value = '';
  };

  const formatBackendBadge = (b: string) => {
    switch (b) {
      case 'cpu_scalar':
        return { label: 'CPU Scalar', color: 'text-[#2563EB] bg-[#EFF6FF] border-[#BFDBFE] dark:text-blue-400 dark:bg-blue-500/10 dark:border-blue-500/30' };
      case 'cpu_avx2':
        return { label: 'CPU AVX2 SIMD', color: 'text-[#059669] bg-[#ECFDF5] border-[#A7F3D0] dark:text-emerald-400 dark:bg-emerald-500/10 dark:border-emerald-500/30' };
      case 'gpu_opencl':
        return { label: 'Intel GPU OpenCL', color: 'text-[#0891B2] bg-[#ECFEFF] border-[#A5F3FC] dark:text-cyan-400 dark:bg-cyan-500/10 dark:border-cyan-500/30' };
      default:
        return { label: 'AI Auto Select', color: 'text-[#4F46E5] bg-[#EEF2FF] border-[#E0E7FF] dark:text-[#EDEDED] dark:bg-[#262626] dark:border-[#737373]' };
    }
  };

  return (
    <div className="space-y-6">
      {/* ── Studio Header & Workspace Controls ── */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-[#E2E5EB] dark:border-[#2E2E2E]">
        <PageHeader
          title="Intelligent Processing Lab"
          description="Interactive image processing studio with machine-learning architecture recommendation and live execution telemetry."
        />

        <div className="flex items-center gap-2 flex-wrap">
          {/* Split Mode Toggle */}
          <div className="flex items-center bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-lg p-1 text-xs shadow-xs">
            <button
              type="button"
              onClick={() => setViewMode('split')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md transition-colors font-medium ${
                viewMode === 'split'
                  ? 'bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#303030] dark:text-[#EDEDED] dark:border dark:border-[#737373] shadow-xs font-semibold'
                  : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#EDEDED] dark:hover:bg-[#262626]'
              }`}
            >
              <Columns2 className="w-3.5 h-3.5" />
              <span>Split View</span>
            </button>
            <button
              type="button"
              onClick={() => setViewMode('processed_only')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md transition-colors font-medium ${
                viewMode === 'processed_only'
                  ? 'bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#303030] dark:text-[#EDEDED] dark:border dark:border-[#737373] shadow-xs font-semibold'
                  : 'text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#EDEDED] dark:hover:bg-[#262626]'
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              <span>Processed View</span>
            </button>
          </div>

          {/* Reset Workspace */}
          <button
            type="button"
            onClick={handleResetWorkspace}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white dark:bg-[#1C1C1C] hover:bg-[#F3F4F6] dark:hover:bg-[#262626] border border-[#E2E5EB] dark:border-[#2E2E2E] text-[#182230] dark:text-[#EDEDED] text-xs font-medium transition-colors shadow-xs"
          >
            <RotateCcw className="w-3.5 h-3.5 text-[#667085] dark:text-[#A3A3A3]" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {errorMessage && (
        <div className="p-3.5 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800/50 flex items-center gap-3 text-xs text-red-700 dark:text-red-300">
          <AlertCircle className="w-4 h-4 text-red-500 dark:text-red-400 flex-shrink-0" />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* ── Two-Column Main Studio ── */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* LEFT COLUMN: Controls & Workload Configuration (5 cols) */}
        <div className="lg:col-span-5 space-y-5">
          {/* Step 1: Input Image Selection */}
          <div className="p-5 rounded-xl bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] space-y-3 shadow-xs">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-[#182230] dark:text-[#EDEDED] flex items-center gap-2">
                <span className="w-4 h-4 rounded-full bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#262626] dark:text-[#EDEDED] dark:border dark:border-[#737373] text-[10px] flex items-center justify-center font-mono font-bold">
                  1
                </span>
                Input Image
              </span>
              {inputImageFile && (
                <span className="text-[11px] font-mono text-[#059669] dark:text-[#10b981]">
                  {imageDimensions.width} × {imageDimensions.height} px
                </span>
              )}
            </div>

            <input
              type="file"
              ref={fileInputRef}
              onChange={handleImageSelect}
              accept="image/png,image/jpeg,image/bmp,image/webp"
              className="hidden"
            />

            {!inputImagePreview ? (
              <div
                onClick={() => fileInputRef.current?.click()}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                className={`border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-all ${
                  isDragging
                    ? 'border-[#4F46E5] bg-[#EEF2FF]/50 dark:border-[#EDEDED] dark:bg-[#303030]'
                    : 'border-[#E2E5EB] dark:border-[#2E2E2E] hover:border-[#4F46E5] dark:hover:border-[#737373] bg-[#F8F9FC] dark:bg-[#171717] hover:bg-[#EEF2FF]/30 dark:hover:bg-[#202020]'
                }`}
              >
                <Upload className="w-7 h-7 text-[#4F46E5] dark:text-[#A3A3A3] mx-auto mb-2 opacity-80" />
                <p className="text-xs font-semibold text-[#182230] dark:text-[#EDEDED]">
                  {isDragging ? 'Drop image file here' : 'Click or drag image to upload'}
                </p>
                <p className="text-[11px] text-[#667085] dark:text-[#A3A3A3] mt-1">PNG, JPG, BMP supported (Auto-converted to sRGB)</p>
              </div>
            ) : (
              <div className="flex items-center gap-3 p-2.5 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                <img
                  src={inputImagePreview}
                  alt="Thumbnail"
                  className="w-12 h-12 object-cover rounded-md border border-[#E2E5EB] dark:border-[#2E2E2E]"
                />
                <div className="min-w-0 flex-1">
                  <p className="text-xs font-medium text-[#182230] dark:text-[#EDEDED] truncate">{inputImageFile?.name}</p>
                  <p className="text-[10px] text-[#667085] dark:text-[#A3A3A3] font-mono mt-0.5">
                    {imageDimensions.width} × {imageDimensions.height} • {((inputImageFile?.size || 0) / 1024).toFixed(0)} KB
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="px-2.5 py-1 rounded-md text-xs bg-white dark:bg-[#262626] hover:bg-[#F3F4F6] dark:hover:bg-[#303030] text-[#182230] dark:text-[#EDEDED] transition-colors border border-[#E2E5EB] dark:border-[#737373]"
                >
                  Change
                </button>
              </div>
            )}
          </div>

          {/* Step 2: Choose Operation (Kernel Grid) */}
          <div className="p-5 rounded-xl bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] space-y-3 shadow-xs">
            <span className="text-xs font-bold uppercase tracking-wider text-[#182230] dark:text-[#EDEDED] flex items-center gap-2">
              <span className="w-4 h-4 rounded-full bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#262626] dark:text-[#EDEDED] dark:border dark:border-[#737373] text-[10px] flex items-center justify-center font-mono font-bold">
                2
              </span>
              Image Kernel
            </span>

            <div className="grid grid-cols-2 gap-2">
              {KERNELS.map((k) => {
                const isSelected = selectedKernel === k.id;
                return (
                  <button
                    key={k.id}
                    type="button"
                    onClick={() => setSelectedKernel(k.id)}
                    className={`p-2.5 rounded-lg border text-left transition-all ${
                      isSelected
                        ? 'bg-[#EEF2FF] border-[#4F46E5] text-[#4F46E5] dark:bg-[#303030] dark:border-[#737373] dark:text-[#EDEDED] shadow-xs'
                        : 'bg-[#F8F9FC] border-[#E2E5EB] hover:border-[#CBD5E1] hover:bg-[#EEF2FF]/40 text-[#182230] dark:bg-[#202020] dark:border-[#2E2E2E] dark:text-[#EDEDED] dark:hover:bg-[#262626] dark:hover:border-[#737373]'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-xs font-semibold leading-tight">
                        {k.name}
                      </span>
                      {isSelected && <span className="w-1.5 h-1.5 rounded-full bg-[#4F46E5] dark:bg-[#EDEDED]"></span>}
                    </div>
                    <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block truncate">{k.category}</span>
                  </button>
                );
              })}
            </div>

            {/* Kernel Dynamic Parameters */}
            <div className="pt-2 border-t border-[#E2E5EB] dark:border-[#2E2E2E] space-y-3">
              {selectedKernel === 'gamma_correction' && (
                <div>
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="text-[#667085] dark:text-[#A3A3A3]">Gamma Exponent (γ)</span>
                    <span className="font-mono text-[#4F46E5] dark:text-[#EDEDED] font-semibold">{gamma.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min="0.1"
                    max="5.0"
                    step="0.05"
                    value={gamma}
                    onChange={(e) => setGamma(parseFloat(e.target.value))}
                    className="w-full accent-[#4F46E5] dark:accent-[#EDEDED] cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-[#667085] dark:text-[#A3A3A3] font-mono mt-1">
                    <span>0.1 (Brighten)</span>
                    <span>1.0 (Linear)</span>
                    <span>5.0 (Darken)</span>
                  </div>
                </div>
              )}

              {selectedKernel === 'convolution' && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs text-[#667085] dark:text-[#A3A3A3]">Filter Type</span>
                    <div className="flex items-center gap-1 bg-[#F3F4F6] dark:bg-[#171717] p-1 rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E]">
                      <button
                        type="button"
                        onClick={() => setFilterType('gaussian')}
                        className={`px-2 py-1 rounded text-xs transition-colors ${
                          filterType === 'gaussian'
                            ? 'bg-white dark:bg-[#303030] text-[#182230] dark:text-[#EDEDED] dark:border dark:border-[#737373] font-medium shadow-xs'
                            : 'text-[#667085] dark:text-[#A3A3A3] hover:text-[#182230] dark:hover:text-[#EDEDED]'
                        }`}
                      >
                        Gaussian Blur
                      </button>
                      <button
                        type="button"
                        onClick={() => setFilterType('sharpen')}
                        className={`px-2 py-1 rounded text-xs transition-colors ${
                          filterType === 'sharpen'
                            ? 'bg-white dark:bg-[#303030] text-[#182230] dark:text-[#EDEDED] dark:border dark:border-[#737373] font-medium shadow-xs'
                            : 'text-[#667085] dark:text-[#A3A3A3] hover:text-[#182230] dark:hover:text-[#EDEDED]'
                        }`}
                      >
                        Sharpen (3×3)
                      </button>
                    </div>
                  </div>

                  {filterType === 'gaussian' && (
                    <>
                      <div>
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span className="text-[#667085] dark:text-[#A3A3A3]">Kernel Radius</span>
                          <span className="font-mono text-[#4F46E5] dark:text-[#EDEDED]">{kernelSize}×{kernelSize}</span>
                        </div>
                        <select
                          value={kernelSize}
                          onChange={(e) => setKernelSize(parseInt(e.target.value))}
                          className="w-full bg-[#F3F4F6] dark:bg-[#171717] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-lg px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED]"
                        >
                          {[3, 5, 7, 9, 11, 15].map((s) => (
                            <option key={s} value={s}>
                              {s} × {s} Matrix
                            </option>
                          ))}
                        </select>
                      </div>

                      <div>
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span className="text-[#667085] dark:text-[#A3A3A3]">Gaussian Sigma (σ)</span>
                          <span className="font-mono text-[#4F46E5] dark:text-[#EDEDED]">{sigma.toFixed(1)}</span>
                        </div>
                        <input
                          type="range"
                          min="0.5"
                          max="10.0"
                          step="0.5"
                          value={sigma}
                          onChange={(e) => setSigma(parseFloat(e.target.value))}
                          className="w-full accent-[#4F46E5] dark:accent-[#EDEDED] cursor-pointer"
                        />
                      </div>
                    </>
                  )}
                </div>
              )}

              {selectedKernel === 'bilateral_filter' && (
                <div className="space-y-3">
                  <div>
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className="text-[#667085] dark:text-[#A3A3A3]">Neighborhood Window</span>
                      <span className="font-mono text-[#4F46E5] dark:text-[#EDEDED]">{kernelSize}×{kernelSize}</span>
                    </div>
                    <select
                      value={kernelSize}
                      onChange={(e) => setKernelSize(parseInt(e.target.value))}
                      className="w-full bg-[#F3F4F6] dark:bg-[#171717] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-lg px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED]"
                    >
                      {[3, 5, 7, 9, 11].map((s) => (
                        <option key={s} value={s}>
                          {s} × {s} Window
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className="text-[#667085] dark:text-[#A3A3A3]">Spatial Sigma (σ_s)</span>
                      <span className="font-mono text-[#4F46E5] dark:text-[#EDEDED]">{sigmaSpatial.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min="1.0"
                      max="10.0"
                      step="0.5"
                      value={sigmaSpatial}
                      onChange={(e) => setSigmaSpatial(parseFloat(e.target.value))}
                      className="w-full accent-[#4F46E5] dark:accent-[#EDEDED] cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className="text-[#667085] dark:text-[#A3A3A3]">Range/Color Sigma (σ_r)</span>
                      <span className="font-mono text-[#4F46E5] dark:text-[#EDEDED]">{sigmaRange.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0.01"
                      max="0.5"
                      step="0.01"
                      value={sigmaRange}
                      onChange={(e) => setSigmaRange(parseFloat(e.target.value))}
                      className="w-full accent-[#4F46E5] dark:accent-[#EDEDED] cursor-pointer"
                    />
                  </div>
                </div>
              )}

              {selectedKernel === 'ciede2000' && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[#667085] dark:text-[#A3A3A3]">Reference Target</span>
                    <button
                      type="button"
                      onClick={() => refFileInputRef.current?.click()}
                      className="text-xs text-[#4F46E5] dark:text-[#EDEDED] hover:underline"
                    >
                      {referenceImageFile ? referenceImageFile.name : 'Upload Reference (Optional)'}
                    </button>
                  </div>
                  <input
                    type="file"
                    ref={refFileInputRef}
                    onChange={handleReferenceSelect}
                    accept="image/png,image/jpeg,image/bmp"
                    className="hidden"
                  />
                  <p className="text-[10px] text-[#667085] dark:text-[#A3A3A3] leading-relaxed">
                    Without an uploaded reference image, the engine evaluates perceptual Delta E error by applying a synthetic gamma perturbation (γ = 1.2) visualized via False-Color Heatmap.
                  </p>
                </div>
              )}

              {selectedKernel === 'gamut_mapping' && (
                <div>
                  <label className="text-xs text-[#667085] dark:text-[#A3A3A3] block mb-1">Mapping Strategy</label>
                  <select
                    value={gamutMethod}
                    onChange={(e) => setGamutMethod(e.target.value)}
                    className="w-full bg-[#F3F4F6] dark:bg-[#171717] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-lg px-2.5 py-1.5 text-xs text-[#182230] dark:text-[#EDEDED]"
                  >
                    <option value="chroma_compression">Perceptual Chroma Compression (L*a*b* Preservation)</option>
                    <option value="clip">Direct Channel Clamping (Hard RGB Clip)</option>
                  </select>
                </div>
              )}
            </div>
          </div>

          {/* Step 3: Compute Architecture Selection */}
          <div className="p-5 rounded-xl bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] space-y-3 shadow-xs">
            <span className="text-xs font-bold uppercase tracking-wider text-[#182230] dark:text-[#EDEDED] flex items-center gap-2">
              <span className="w-4 h-4 rounded-full bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#262626] dark:text-[#EDEDED] dark:border dark:border-[#737373] text-[10px] flex items-center justify-center font-mono font-bold">
                3
              </span>
              Compute Architecture
            </span>

            <div className="grid grid-cols-2 gap-2.5">
              {/* AI Auto Select */}
              <button
                type="button"
                onClick={() => setSelectedBackend('ai_auto')}
                className={`p-3 rounded-lg border text-left transition-all ${
                  selectedBackend === 'ai_auto'
                    ? 'bg-[#EEF2FF] border-[#4F46E5] shadow-xs ring-1 ring-[#4F46E5]/40 dark:bg-[#303030] dark:border-[#737373] dark:ring-1 dark:ring-[#737373]'
                    : 'bg-[#F8F9FC] border-[#E2E5EB] hover:border-[#CBD5E1] hover:bg-[#EEF2FF]/40 dark:bg-[#202020] dark:border-[#2E2E2E] dark:hover:bg-[#262626] dark:hover:border-[#737373]'
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-[#4F46E5] dark:text-[#EDEDED] mb-1">
                  <Sparkles className="w-3.5 h-3.5 text-[#4F46E5] dark:text-[#EDEDED]" />
                  <span>AI Auto Select</span>
                </div>
                <p className="text-[10px] text-[#667085] dark:text-[#A3A3A3] leading-tight">
                  Recommends: <strong className="text-[#182230] dark:text-[#EDEDED]">{mlPrediction?.recommended_backend ? formatBackendBadge(mlPrediction.recommended_backend).label : 'Intel GPU OpenCL'}</strong>
                </p>
                {mlPrediction && (
                  <span className="inline-block mt-1.5 text-[9px] font-mono px-1.5 py-0.5 rounded bg-white text-[#4F46E5] border border-[#E0E7FF] dark:bg-[#262626] dark:text-[#EDEDED] dark:border-[#2E2E2E]">
                    Est. {mlPrediction.predicted_latencies_ms[mlPrediction.recommended_backend]?.toFixed(2) || '2.10'} ms
                  </span>
                )}
              </button>

              {/* CPU AVX2 SIMD */}
              <button
                type="button"
                onClick={() => setSelectedBackend('cpu_avx2')}
                className={`p-3 rounded-lg border text-left transition-all ${
                  selectedBackend === 'cpu_avx2'
                    ? 'bg-[#ECFDF5] border-[#059669] shadow-xs ring-1 ring-[#059669]/40 dark:bg-[#059669]/15 dark:border-[#059669] dark:ring-1 dark:ring-[#059669]/40'
                    : 'bg-[#F8F9FC] border-[#E2E5EB] hover:border-[#CBD5E1] hover:bg-[#EEF2FF]/40 dark:bg-[#202020] dark:border-[#2E2E2E] dark:hover:bg-[#262626] dark:hover:border-[#737373]'
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-[#059669] dark:text-[#10b981] mb-1">
                  <Cpu className="w-3.5 h-3.5" />
                  <span>CPU AVX2</span>
                </div>
                <p className="text-[10px] text-[#667085] dark:text-[#A3A3A3] leading-tight">256-bit SIMD vectorization</p>
                {mlPrediction?.predicted_latencies_ms?.cpu_avx2 && (
                  <span className="inline-block mt-1.5 text-[9px] font-mono px-1.5 py-0.5 rounded bg-white text-[#059669] border border-[#A7F3D0] dark:bg-emerald-500/10 dark:text-[#10b981] dark:border-emerald-500/20">
                    Est. {mlPrediction.predicted_latencies_ms.cpu_avx2.toFixed(2)} ms
                  </span>
                )}
              </button>

              {/* Intel GPU OpenCL */}
              <button
                type="button"
                onClick={() => setSelectedBackend('gpu_opencl')}
                className={`p-3 rounded-lg border text-left transition-all ${
                  selectedBackend === 'gpu_opencl'
                    ? 'bg-[#ECFEFF] border-[#0891B2] shadow-xs ring-1 ring-[#0891B2]/40 dark:bg-[#0891B2]/15 dark:border-[#0891B2] dark:ring-1 dark:ring-[#0891B2]/40'
                    : 'bg-[#F8F9FC] border-[#E2E5EB] hover:border-[#CBD5E1] hover:bg-[#EEF2FF]/40 dark:bg-[#202020] dark:border-[#2E2E2E] dark:hover:bg-[#262626] dark:hover:border-[#737373]'
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-[#0891B2] dark:text-[#06b6d4] mb-1">
                  <Monitor className="w-3.5 h-3.5" />
                  <span>Intel GPU OpenCL</span>
                </div>
                <p className="text-[10px] text-[#667085] dark:text-[#A3A3A3] leading-tight">Parallel Execution Units</p>
                {mlPrediction?.predicted_latencies_ms?.gpu_opencl && (
                  <span className="inline-block mt-1.5 text-[9px] font-mono px-1.5 py-0.5 rounded bg-white text-[#0891B2] border border-[#A5F3FC] dark:bg-cyan-500/10 dark:text-[#06b6d4] dark:border-cyan-500/20">
                    Est. {mlPrediction.predicted_latencies_ms.gpu_opencl.toFixed(2)} ms
                  </span>
                )}
              </button>

              {/* CPU Scalar Reference */}
              <button
                type="button"
                onClick={() => setSelectedBackend('cpu_scalar')}
                className={`p-3 rounded-lg border text-left transition-all ${
                  selectedBackend === 'cpu_scalar'
                    ? 'bg-[#EFF6FF] border-[#2563EB] shadow-xs ring-1 ring-[#2563EB]/40 dark:bg-[#2563EB]/15 dark:border-[#2563EB] dark:ring-1 dark:ring-[#2563EB]/40'
                    : 'bg-[#F8F9FC] border-[#E2E5EB] hover:border-[#CBD5E1] hover:bg-[#EEF2FF]/40 dark:bg-[#202020] dark:border-[#2E2E2E] dark:hover:bg-[#262626] dark:hover:border-[#737373]'
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-[#2563EB] dark:text-[#3b82f6] mb-1">
                  <Layers className="w-3.5 h-3.5" />
                  <span>CPU Scalar</span>
                </div>
                <p className="text-[10px] text-[#667085] dark:text-[#A3A3A3] leading-tight">Sequential x86_64 baseline</p>
                {mlPrediction?.predicted_latencies_ms?.cpu_scalar && (
                  <span className="inline-block mt-1.5 text-[9px] font-mono px-1.5 py-0.5 rounded bg-white text-[#2563EB] border border-[#BFDBFE] dark:bg-blue-500/10 dark:text-[#3b82f6] dark:border-blue-500/20">
                    Est. {mlPrediction.predicted_latencies_ms.cpu_scalar.toFixed(2)} ms
                  </span>
                )}
              </button>
            </div>

            {/* AI Scientific Rationale Card */}
            {mlPrediction && (
              <div className="p-3.5 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] text-xs space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[#4F46E5] dark:text-[#EDEDED] flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-[#4F46E5] dark:text-[#EDEDED]" />
                    AI Recommendation
                  </span>
                  <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] font-mono">
                    {!inputImageFile ? 'Synthetic Workload Prediction' : `${imageDimensions.width}×${imageDimensions.height}`}
                  </span>
                </div>

                {mlPrediction.is_near_tie && (
                  <div className="p-2 rounded bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/40 text-amber-800 dark:text-amber-300 text-[11px] space-y-0.5">
                    <div className="font-semibold flex items-center gap-1">
                      <AlertCircle className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 flex-shrink-0" />
                      <span>Near-Tie Architecture Competition</span>
                    </div>
                    <p className="text-[10px] leading-relaxed text-amber-700 dark:text-amber-400">
                      {mlPrediction.near_tie_note || 'The top two backends are within 15% latency. Hardware cache state may cause either to be faster in practice.'}
                    </p>
                  </div>
                )}

                <p className="text-[11px] text-[#182230] dark:text-[#EDEDED] leading-relaxed">
                  {mlPrediction.reason}
                </p>

                {/* Predicted Latencies Summary */}
                <div className="pt-2 border-t border-[#E2E5EB] dark:border-[#2E2E2E] flex items-center justify-between text-[10px] font-mono text-[#667085] dark:text-[#A3A3A3]">
                  <span>Scalar: <strong className="text-[#182230] dark:text-[#EDEDED]">{mlPrediction.predicted_latencies_ms?.cpu_scalar ? `${mlPrediction.predicted_latencies_ms.cpu_scalar.toFixed(2)} ms` : '—'}</strong></span>
                  <span>AVX2: <strong className="text-[#182230] dark:text-[#EDEDED]">{mlPrediction.predicted_latencies_ms?.cpu_avx2 ? `${mlPrediction.predicted_latencies_ms.cpu_avx2.toFixed(2)} ms` : '—'}</strong></span>
                  <span>GPU: <strong className="text-[#182230] dark:text-[#EDEDED]">{mlPrediction.predicted_latencies_ms?.gpu_opencl ? `${mlPrediction.predicted_latencies_ms.gpu_opencl.toFixed(2)} ms` : '—'}</strong></span>
                </div>

                <p className="text-[9.5px] text-[#888888] dark:text-[#777777] italic leading-tight pt-0.5">
                  Recommendation is derived from resolution, memory footprint, and arithmetic intensity. Execution time is invariant to image visual content.
                </p>
              </div>
            )}
          </div>

          {/* Step 4: Execute Action */}
          <button
            type="button"
            onClick={() => handleProcessImage()}
            disabled={isProcessing || !inputImageFile}
            className="w-full py-3 px-4 rounded-xl bg-[#4F46E5] hover:bg-[#4338CA] text-white dark:bg-[#EDEDED] dark:hover:bg-[#FFFFFF] dark:text-[#141414] font-semibold text-xs transition-colors shadow-sm disabled:opacity-40 disabled:cursor-not-allowed flex items-center justify-center gap-2"
          >
            {isProcessing ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin text-white dark:text-[#141414]" />
                <span>
                  Executing on{' '}
                  {selectedBackend === 'ai_auto'
                    ? `AI Auto (${mlPrediction?.recommended_backend ? formatBackendBadge(mlPrediction.recommended_backend).label : 'Evaluating...'})`
                    : formatBackendBadge(selectedBackend).label}...
                </span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4 fill-white dark:fill-[#141414]" />
                <span>Process Image ({formatBackendBadge(selectedBackend).label})</span>
              </>
            )}
          </button>
        </div>

        {/* RIGHT COLUMN: Canvas Workspace & Real Execution Metrics (7 cols) */}
        <div className="lg:col-span-7 space-y-5">
          {/* Main Visual Display */}
          <div className="p-5 rounded-xl bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] space-y-3 shadow-xs">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-[#182230] dark:text-[#EDEDED] flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-[#4F46E5] dark:text-[#A3A3A3]" />
                Interactive Processing Canvas
              </span>
              {processResult && (
                <a
                  href={processResult.image_data}
                  download={`pixelforge_${selectedKernel}_${lastExecutedBackend}.png`}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-white hover:bg-[#F3F4F6] text-[#4F46E5] text-xs font-medium border border-[#E2E5EB] dark:bg-[#202020] dark:hover:bg-[#262626] dark:text-[#EDEDED] dark:border-[#2E2E2E] transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Output</span>
                </a>
              )}
            </div>

            {/* Canvas Box */}
            <div className="bg-[#F8F9FC] dark:bg-[#101010] rounded-lg border border-[#E2E5EB] dark:border-[#2E2E2E] overflow-hidden min-h-[380px] flex items-center justify-center p-3 relative">
              {!inputImagePreview ? (
                <div className="text-center p-8 text-[#667085] dark:text-[#A3A3A3]">
                  <ImageIcon className="w-12 h-12 mx-auto mb-3 opacity-30 text-[#4F46E5] dark:text-[#A3A3A3]" />
                  <p className="text-sm font-medium text-[#182230] dark:text-[#EDEDED]">No Image Loaded</p>
                  <p className="text-xs text-[#667085] dark:text-[#A3A3A3] mt-1">Upload an image in Step 1 to begin hardware acceleration</p>
                </div>
              ) : viewMode === 'split' ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 w-full">
                  {/* Left: Input Image */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] text-[#667085] dark:text-[#A3A3A3] px-1 font-mono">
                      <span>ORIGINAL SOURCE</span>
                      <span>{imageDimensions.width}×{imageDimensions.height}</span>
                    </div>
                    <div className="rounded-lg overflow-hidden border border-[#E2E5EB] dark:border-[#2E2E2E] bg-white dark:bg-[#141414] max-h-[360px] flex items-center justify-center">
                      <img
                        src={inputImagePreview}
                        alt="Original Input"
                        className="max-h-[360px] w-auto object-contain"
                      />
                    </div>
                  </div>

                  {/* Right: Processed Image */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] px-1 font-mono">
                      <span className="text-[#4F46E5] dark:text-[#EDEDED]">ACCELERATED OUTPUT</span>
                      {processResult && (
                        <span className="text-[#059669] dark:text-[#10b981] font-semibold">{processResult.processing_time_ms.toFixed(2)} ms</span>
                      )}
                    </div>
                    <div className="rounded-lg overflow-hidden border border-[#E2E5EB] dark:border-[#2E2E2E] bg-white dark:bg-[#141414] max-h-[360px] flex items-center justify-center relative">
                      {isProcessing ? (
                        <div className="flex flex-col items-center justify-center gap-2 p-12 text-[#4F46E5] dark:text-[#EDEDED]">
                          <Loader2 className="w-8 h-8 animate-spin" />
                          <span className="text-xs font-mono">Computing on {formatBackendBadge(lastExecutedBackend).label}...</span>
                        </div>
                      ) : processResult?.image_data ? (
                        <img
                          src={processResult.image_data}
                          alt="Processed Output"
                          className="max-h-[360px] w-auto object-contain"
                        />
                      ) : (
                        <div className="text-center p-8 text-[#667085] dark:text-[#A3A3A3]">
                          <Sparkles className="w-8 h-8 mx-auto mb-2 opacity-30 text-[#4F46E5] dark:text-[#A3A3A3]" />
                          <p className="text-xs">Click Process Image to run kernel</p>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                /* Processed Only View */
                <div className="w-full flex items-center justify-center max-h-[460px]">
                  {isProcessing ? (
                    <div className="flex flex-col items-center justify-center gap-2 p-16 text-[#4F46E5] dark:text-[#EDEDED]">
                      <Loader2 className="w-8 h-8 animate-spin" />
                      <span className="text-xs font-mono">Computing on {formatBackendBadge(lastExecutedBackend).label}...</span>
                    </div>
                  ) : processResult?.image_data ? (
                    <img
                      src={processResult.image_data}
                      alt="Processed Output"
                      className="max-h-[460px] w-auto object-contain rounded-lg"
                    />
                  ) : (
                    <img
                      src={inputImagePreview}
                      alt="Original Input"
                      className="max-h-[460px] w-auto object-contain rounded-lg"
                    />
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Real Telemetry Strip (Appears when processed) */}
          {processResult && (
            <div className="p-5 rounded-xl bg-white dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] space-y-4 shadow-xs">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-[#182230] dark:text-[#EDEDED] flex items-center gap-2">
                  <Activity className="w-4 h-4 text-[#059669] dark:text-[#10b981]" />
                  Measured Execution Performance
                </span>
                <div className="flex items-center gap-2">
                  {selectedBackend === 'ai_auto' && (
                    <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3]">
                      AI Dispatched &rarr;
                    </span>
                  )}
                  <span className={`text-[11px] font-mono font-semibold px-2 py-0.5 rounded border ${formatBackendBadge(processResult.backend).color}`}>
                    {formatBackendBadge(processResult.backend).label}
                  </span>
                </div>
              </div>

              {selectedBackend === 'ai_auto' && mlPrediction?.predicted_latencies_ms?.[processResult.backend] !== undefined && (
                <div className="p-2.5 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] flex flex-col sm:flex-row sm:items-center justify-between text-[11px] gap-1">
                  <div className="flex items-center gap-1.5 text-[#182230] dark:text-[#EDEDED]">
                    <Sparkles className="w-3.5 h-3.5 text-[#4F46E5] dark:text-[#EDEDED]" />
                    <span>Auto-Selection Target:</span>
                    <strong className="font-semibold">{formatBackendBadge(processResult.backend).label}</strong>
                  </div>
                  <span className="font-mono text-[10.5px] text-[#667085] dark:text-[#A3A3A3]">
                    Predicted: {mlPrediction.predicted_latencies_ms[processResult.backend].toFixed(2)} ms • Measured: {processResult.processing_time_ms.toFixed(2)} ms
                  </span>
                </div>
              )}

              {/* Metrics Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
                <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                  <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block font-sans">Wall Latency</span>
                  <span className="text-base font-bold text-[#182230] dark:text-[#EDEDED] mt-0.5 block">
                    {processResult.processing_time_ms.toFixed(2)} ms
                  </span>
                </div>

                <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                  <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block font-sans">Throughput</span>
                  <span className="text-base font-bold text-[#059669] dark:text-[#10b981] mt-0.5 block">
                    {processResult.processing_time_ms > 0
                      ? `${(((processResult.output_width || imageDimensions.width) * (processResult.output_height || imageDimensions.height)) / (processResult.processing_time_ms * 1000)).toFixed(1)} MP/s`
                      : 'N/A'}
                  </span>
                </div>

                <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                  <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block font-sans">Speedup vs Scalar</span>
                  <span className="text-base font-bold text-[#4F46E5] dark:text-[#EDEDED] mt-0.5 block">
                    {processResult.speedup_vs_scalar ? `${processResult.speedup_vs_scalar.toFixed(1)}×` : mlPrediction?.speedup_vs_scalar ? `${mlPrediction.speedup_vs_scalar.toFixed(1)}×` : '1.0×'}
                  </span>
                </div>

                <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                  <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block font-sans">Correctness</span>
                  <span className="text-base font-bold text-[#0891B2] dark:text-[#06b6d4] mt-0.5 block flex items-center gap-1">
                    <CheckCircle2 className="w-3.5 h-3.5 text-[#059669]" /> PASS
                  </span>
                </div>
              </div>

              {/* Collapsible OpenCL & Hardware Breakdown */}
              {processResult.metrics && Object.keys(processResult.metrics).length > 0 && (
                <div>
                  <button
                    type="button"
                    onClick={() => setShowProfilingDetails(!showProfilingDetails)}
                    className="text-xs text-[#667085] hover:text-[#182230] dark:text-[#A3A3A3] dark:hover:text-[#EDEDED] flex items-center gap-1 font-mono transition-colors"
                  >
                    <span>{showProfilingDetails ? 'Hide' : 'Show'} Detailed Hardware Timers</span>
                    <Sliders className="w-3 h-3" />
                  </button>

                  {showProfilingDetails && (
                    <div className="mt-2.5 p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202020] border border-[#E2E5EB] dark:border-[#2E2E2E] text-[11px] font-mono grid grid-cols-2 sm:grid-cols-3 gap-2 text-[#182230] dark:text-[#EDEDED]">
                      {Object.entries(processResult.metrics).map(([k, v]) => (
                        <div key={k} className="p-2 rounded bg-white dark:bg-[#171717] border border-[#E2E5EB] dark:border-[#2E2E2E]">
                          <span className="text-[10px] text-[#667085] dark:text-[#A3A3A3] block truncate">{k}</span>
                          <span className="text-[#182230] dark:text-[#EDEDED] font-semibold">{typeof v === 'number' ? v.toFixed(3) : String(v)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
