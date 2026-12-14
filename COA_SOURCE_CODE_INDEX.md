# PixelForge — Computer Organization & Architecture (COA) Source Code Index

This document provides university faculty and technical evaluators with an authoritative, organized index mapping the **PixelForge** source code files to the core **Computer Organization and Architecture (COA)** principles, hardware instruction sets, and memory paradigms implemented in this project.

---

## 🏛️ COA Architecture Overview

PixelForge evaluates heterogeneous computation across modern x86-64 microprocessors and integrated GPU execution units. The research platform directly explores:
1. **Instruction-Level Parallelism (ILP) & Vectorization:** 256-bit AVX2 SIMD registers (`ymm0`–`ymm15`) processing 8 single-precision floats or 32 8-bit integers per vector instruction via pipelined execution.
2. **Thread-Level Parallelism (TLP) & Symmetric Multiprocessing (SMP):** OpenMP work-sharing constructs distributing loop iterations across physical CPU cores.
3. **Massively Parallel SIMT GPU Computing:** OpenCL 2.0/3.0 kernel pipelines decomposing 2D image matrices into fine-grained work-groups and work-items.
4. **Memory Hierarchy & Locality of Reference:** L1/L2/L3 CPU cache line optimization, 256-entry Look-Up Tables (LUTs) with temporal locality, GPU `__constant` memory, and GPU `__local` scratchpad memory caching.
5. **Heterogeneous Memory Architectures:** Comparing conventional ephemeral allocation, persistent buffer pooling, host-backed buffer mapping (`CL_MEM_USE_HOST_PTR`), and Coarse-Grain Shared Virtual Memory (SVM).
6. **Hardware Roofline Modeling & ML Architecture Selection:** Real-time arithmetic intensity ($I = \text{FLOPs} / \text{Byte}$) feature extraction guiding dynamic runtime dispatch between Scalar, SIMD, and GPU architectures.

---

## 1. Native CPU Computing Engine (Scalar C++17 & AVX2 SIMD)

**Directory:** `compute/cpu/`  
**Shared Library Target:** `compute/cpu/build/libpixelforge_cpu.dll`  
**Build System:** `compute/cpu/CMakeLists.txt`

### 1.1 Hardware Capability Discovery & Runtime Dispatch
- **File:** `compute/cpu/src/cpu_engine.cpp` & `compute/cpu/include/cpu_engine.h`
- **COA Concept:** Dynamic CPUID instruction querying and OSXSAVE register inspection.
- **Key Functions:**
  - `isAVX2Supported()`: Uses `__cpuid` (leaf 7, subleaf 0, EBX bit 5) and `_xgetbv` (XCR0 bits 1 & 2) to ensure hardware and OS support for 256-bit `ymm` registers without causing illegal instruction faults (`SIGILL`).
  - `isOpenMPSupported()`: Queries compile-time OpenMP multi-threading runtime enablement.
  - `setNumThreads(int)` / `getNumThreads()`: Controls dynamic thread pool sizing via `omp_set_num_threads`.
  - C ABI Export Wrappers (`pf_cpu_has_avx2`, `pf_cpu_has_openmp`, `pf_cpu_set_num_threads`, `pf_cpu_get_num_threads`).

### 1.2 Kernel 1 — Color Space Conversion (RGB to BT.601 Grayscale)
- **Header:** `compute/cpu/include/kernels/color_conversion.h`
- **Implementation:** `compute/cpu/src/kernels/color_conversion.cpp`
- **COA Concepts:** SIMD Register Deinterleaving, Integer Zero-Extension, Fixed-Point Packing, Zero Stack Spill.
- **Key Functions:**
  - `rgbToGrayscaleScalarKernel()`: Baseline scalar floating-point accumulation ($Y = 0.299R + 0.587G + 0.114B + 0.5$).
  - `rgbToGrayscaleOpenMPKernel()`: Work-sharing loop parallelized via `#pragma omp parallel for schedule(static)`.
  - `rgbToGrayscaleAVX2KernelImpl()`:
    - Vector load: `_mm_loadu_si128` and `_mm_loadl_epi64` reading 24 contiguous unaligned bytes (8 RGB pixels).
    - Deinterleaving: SSSE3 `_mm_shuffle_epi8` with precomputed byte masks separating interleaved RGB channels into pure R, G, and B 128-bit vectors.
    - Zero-extension & conversion: `_mm256_cvtepu8_epi32` and `_mm256_cvtepi32_ps` widening 8-bit unsigned integers into 8 32-bit floats.
    - Vector arithmetic: `_mm256_mul_ps` and `_mm256_add_ps` computing 8 pixels simultaneously.
    - Saturated narrowing: `_mm256_cvttps_epi32`, `_mm_packus_epi32`, and `_mm_packus_epi16` packing 32-bit floats back into 8 packed bytes.
    - Register store: 64-bit integer store `_mm_cvtsi128_si64` committing 8 output pixels in a single instruction store operation.

### 1.3 Kernel 2 — Gamma Correction (Power-Law & Look-Up Table)
- **Header:** `compute/cpu/include/kernels/gamma_correction.h`
- **Implementation:** `compute/cpu/src/kernels/gamma_correction.cpp`
- **COA Concepts:** Cache Hierarchy Optimization, Temporal Locality, 256-Entry LUT Caching, Parallel Gather.
- **Key Functions:**
  - `buildGammaLUT()`: Generates a 256-entry precomputed table ($256 \times 1\text{ Byte} = 256\text{ Bytes}$), fitting comfortably within the CPU L1 Data Cache capacity ($<1\%$ of typical 32 KB L1D). This promotes high spatial and temporal locality, significantly reducing memory access latency compared to direct transcendental calculation (though L1 cache hits are not guaranteed for every access due to cold misses, context switches, or cache line evictions).
  - `gammaCorrectionScalarLUTKernel()`: Sequential L1 cache-resident pointer indexing.
  - `gammaCorrectionOpenMPKernel()`: Static thread block decomposition across L1/L2 cache partitions.
  - `gammaCorrectionAVX2Kernel()`: Parallel vectorized LUT gathers and vectorized polynomial approximations processing 32 bytes per iteration using 256-bit SIMD registers.

### 1.4 Kernel 3 — Spatial Convolution (Gaussian Blur & Laplacian Sharpening)
- **Header:** `compute/cpu/include/kernels/convolution.h`
- **Implementation:** `compute/cpu/src/kernels/convolution.cpp`
- **COA Concepts:** Algorithmic Separability ($O(K^2) \to O(2K)$), Spatial Locality, Stencil Vectorization, Pipelined FMA.
- **Key Functions:**
  - `buildGaussianKernel1D()`: Normalizes 1D Gaussian coefficients for separable decomposition.
  - `convolveSeparableGaussianScalar()`: Two-pass separable convolution reducing memory access complexity from $K^2 \cdot W \cdot H$ to $2K \cdot W \cdot H$.
  - `convolveSeparableGaussianAVX2()`:
    - Horizontal pass: 8-wide contiguous vector loads, multiplying stencil weights via Fused Multiply-Add (`_mm256_fmadd_ps`). Note on instruction timing: while individual FMA instructions have an execution latency of 4–5 clock cycles on x86-64 pipelines, pipelined execution across independent vector lanes achieves a high throughput (up to 2 vector FMAs retired per cycle on architectures with dual FMA ports).
    - Vertical pass: Sequential stride indexing leveraging L1 cache line prefetching across adjacent image rows.
  - `convolveSharpenScalar()` & `convolveSharpenAVX2()`: $3 \times 3$ Laplacian high-pass sharpening kernel with clamping.

### 1.5 Kernel 4 — Bilateral Filtering (Edge-Preserving Smoothing)
- **Header:** `compute/cpu/include/kernels/bilateral_filter.h`
- **Implementation:** `compute/cpu/src/kernels/bilateral_filter.cpp`
- **COA Concepts:** Compute-Bound Instruction Density, Non-Linear Kernel Pipelining, Two-Domain Gaussian Weighting.
- **Key Functions:**
  - `bilateralFilterScalarKernel()`: Joint spatial Euclidean distance weighting and photometric radiometric intensity weighting ($w = \exp(-d_s^2 / 2\sigma_s^2) \cdot \exp(-d_r^2 / 2\sigma_r^2)$).
  - `bilateralFilterOpenMPKernel()`: Multi-core dynamic scheduling balancing irregular photometric evaluation latency across cores.
  - `bilateralFilterAVX2Kernel()`: SIMD vectorized color-distance calculation evaluating 8 neighbor pixels simultaneously.

### 1.6 Kernel 5 — CIEDE2000 Perceptual Color Difference
- **Header:** `compute/cpu/include/kernels/ciede2000.h`
- **Implementation:** `compute/cpu/src/kernels/ciede2000.cpp`
- **COA Concepts:** Transcendental Mathematical Instruction Pipelining, Non-Linear Trigonometric Expansion, Branching Staging.
- **Key Functions:**
  - `rgbToLab()`: Linearizes non-linear sRGB, applies matrix transformation to CIE XYZ ($D_{65}$ white point), and applies cube-root transfer function into $L^*a^*b^*$.
  - `ciede2000ScalarKernel()`: Implements the full ISO/CIE 11664-6 standard ($a'$-axis chroma rotation, hue computation via `atan2`, geometric mean weighting $G$, mean hue $\bar{H}'$, hue rotation factor $R_T$, and parametric weighting $S_L, S_C, S_H$).
  - `ciede2000OpenMPKernel()`: Multi-core parallel chunk partitioning across image scanlines.

### 1.7 Kernel 6 — Gamut Mapping (Chroma Compression & Hard Clamping)
- **Header:** `compute/cpu/include/kernels/gamut_mapping.h`
- **Implementation:** `compute/cpu/src/kernels/gamut_mapping.cpp`
- **COA Concepts:** Iterative Binary Search Optimization, Fixed Convergence Depth, Vector Clamping.
- **Key Functions:**
  - `gamutMappingClipScalar()` & `gamutMappingClipAVX2()`: Hard channel boundary clamping ($[0, 255]$) via saturated min/max intrinsics (`_mm256_min_ps`, `_mm256_max_ps`).
  - `gamutMappingChromaScalar()` & `gamutMappingChromaAVX2()`: Perceptual sRGB boundary search preserving lightness ($L^*$) and hue angle ($h_{ab}$) while iteratively scaling chroma ($C^*$) over 20 binary search iterations.

---

## 2. OpenCL GPU Computing Engine (SIMT & Heterogeneous Memory)

**Kernel Directory:** `compute/opencl/kernels/`  
**Host Controller:** `backend/app/services/opencl_engine.py`

### 2.1 OpenCL Hardware Runtime Controller
- **File:** `backend/app/services/opencl_engine.py`
- **COA Concepts:** Asynchronous Command Queues, Profiling Events, Hardware Boundary Timers, Dynamic Discovery.
- **Key Routines:**
  - `_initialize_device()`: Interrogates system platforms for `CL_DEVICE_TYPE_GPU` (Intel UHD / Iris Xe Graphics, NVIDIA, AMD).
  - Explicit Profiling Timers: Measures microsecond hardware timestamps via `cl.profiling_info`:
    - $T_{\text{H2D}}$ (`CL_PROFILING_COMMAND_START` to `END` on buffer write / host-to-device transfer).
    - $T_{\text{Kernel}}$ (`CL_PROFILING_COMMAND_START` to `END` on pure GPU NDRange execution).
    - $T_{\text{D2H}}$ (`CL_PROFILING_COMMAND_START` to `END` on buffer readback / device-to-host transfer).
    - $T_{\text{Wall}}$ Monotonic host system clock measuring full dispatch-to-retirement latency.
    - *Hardware Note for Integrated GPUs:* On integrated architectures (such as Intel UHD / Iris Xe Graphics), the CPU and GPU reside on the same silicon die and share unified system DRAM. There is no physical PCIe bus. Observed $T_{\text{H2D}}$ and $T_{\text{D2H}}$ timings reflect driver buffer staging, page table mapping, cache maintenance (flush/invalidation), and command queue synchronization across the shared memory subsystem, rather than physical bus transit over PCIe.

### 2.2 OpenCL C GPU Kernels
- **`compute/opencl/kernels/color_conversion.cl`**:
  - `rgb_to_grayscale_kernel`: 2D NDRange grid mapping ($X = \text{width}, Y = \text{height}$). Coalesced 32-bit global memory access converting RGB pixels to luminance using OpenCL vector types.
- **`compute/opencl/kernels/gamma_correction.cl`**:
  - `gamma_correction_kernel`: Exploits GPU `__constant float* lut` memory cached in high-speed on-chip cache for instant warp-wide broadcasts.
- **`compute/opencl/kernels/convolution.cl`**:
  - `separable_gaussian_blur_x` & `separable_gaussian_blur_y`: 1D horizontal and vertical thread passes.
  - `sharpen_3x3_kernel`: 2D stencil with clamp-to-edge addressing.
- **`compute/opencl/kernels/bilateral_filter.cl`**:
  - `bilateral_filter_kernel`: Highly parallel thread mapping where each GPU work-item independently computes Euclidean spatial distances and intensity weights over a local neighborhood window.
- **`compute/opencl/kernels/ciede2000.cl`**:
  - `ciede2000_kernel`: Parallel transcendental evaluations utilizing GPU special-function hardware units (SFUs) for rapid evaluation of `atan2`, `sin`, `cos`, `exp`, and `sqrt`.
- **`compute/opencl/kernels/gamut_mapping.cl`**:
  - `gamut_mapping_clip_kernel`: Parallel clamping eliminating warp divergence.
  - `gamut_mapping_chroma_kernel`: 20-iteration binary search on GPU compute units with uniform loop bounds preventing SIMT thread divergence.

---

## 3. Heterogeneous Memory Management Strategies (Phase 5B)

**Directory:** `backend/app/services/`

### 3.1 Persistent Buffer Pooling Strategy
- **File:** `backend/app/services/phase_5b_1_buffer_manager.py`
- **COA Concept:** Allocation Latency Amortization, Buffer Lifecycle Decoupling.
- **Key Routines:**
  - `OpenCLBufferManager`: Maintains an LRU pool of pre-allocated GPU device memory buffers (`cl.Buffer`). Reuses existing allocations when buffer size matches or exceeds requested byte requirements, eliminating repeated `clCreateBuffer` and `clReleaseMemObject` driver overhead.

### 3.2 Host-Backed Buffer Memory Strategy (`CL_MEM_USE_HOST_PTR`)
- **File:** `backend/app/services/phase_5b_2_host_memory.py`
- **COA Concept:** Host-Backed Memory Mapping, Shared Physical DRAM Management.
- **Key Routines:**
  - `OpenCLHostMemoryManager`: Allocates OpenCL memory buffers using the `CL_MEM_USE_HOST_PTR` flag, synchronizing data access via `clEnqueueMapBuffer` and `clEnqueueUnmapMemObject`. On integrated CPU-GPU systems sharing physical DRAM, this mechanism is designed to eliminate redundant host-side shadow buffering when proper memory alignment (e.g., 64-byte or 4 KB page boundaries) is satisfied. However, zero-copy behavior is not unconditionally guaranteed across all operating conditions; if buffers are unaligned or driver cache coherency protocols dictate, the underlying driver may still perform implicit shadow copying or page migration.

### 3.3 Coarse-Grain Shared Virtual Memory (SVM)
- **File:** `backend/app/services/phase_5b_3_svm_prototype.py` & `scripts/query_svm_capabilities.py`
- **COA Concept:** Unified Virtual Address Spaces across Heterogeneous Processors.
- **Key Routines:**
  - Queries `CL_DEVICE_SVM_CAPABILITIES` (Coarse-grain buffer vs fine-grain buffer vs fine-grain system) to determine if host and device share virtual pointers directly without buffer handles.

---

## 4. Machine Learning Architecture Selection & Roofline Modeling

**Directory:** `backend/app/ml/`

### 4.1 Feature Extraction & Arithmetic Intensity Modeling
- **File:** `backend/app/ml/models.py`
- **COA Concepts:** Operational Intensity ($I = \text{FLOPs} / \text{Byte}$), Memory-Bound vs Compute-Bound Classification.
- **Key Routines:**
  - `extract_features()`: Extracts 21 pre-runtime hardware and algorithmic features:
    - Logarithmic pixel count $\log_{10}(W \cdot H)$
    - Total estimated arithmetic operations $\log_{10}(\text{FLOPs})$
    - Total memory bus transfer footprint $\log_{10}(\text{Bytes})$
    - Operational Arithmetic Intensity: $\frac{\text{FLOPs}}{\text{Byte}}$
  - `compute_physical_bounds()`: Implements analytical lower-bound heuristics to prevent non-physical linear extrapolation on large image resolutions. Note that the parameters used:
    - Host DDR4 memory throughput heuristic: $\approx 25\text{ GB/s}$
    - GPU host staging throughput heuristic: $\approx 3.5\text{ GB/s}$
    - OpenCL driver command queue dispatch floor: $\approx 0.85\text{ ms}$
    represent **analytical modeling assumptions and empirical heuristics** within the regression pipeline rather than hard-measured saturation limits of the underlying physical silicon.

### 4.2 Production Inference Service & Near-Tie Detection
- **File:** `backend/app/ml/service.py`
- **COA Concepts:** Cost-Sensitive Decision Theory, Selection Regret Minimization, Uncertainty Modeling.
- **Key Routines:**
  - `predict_recommendation()`: Computes expected latencies for `cpu_scalar`, `cpu_avx2`, and `gpu_opencl`.
  - Near-Tie Detector: When the top two candidate architectures differ by $<15\%$ or $<0.25\text{ ms}$, flags `is_near_tie = True` and surfaces architectural reasons (e.g. CPU cache state variance vs bus saturation) rather than presenting an arbitrary winner.

### 4.3 Training Pipeline & Empirical Research Database
- **File:** `backend/app/ml/trainer.py`
- **Databases & Artifacts:**
  - `backend/pixelforge_ml_training.db`: 1,029 audited empirical hardware measurement records across 27 distinct workloads and 7 image resolutions.
  - `backend/app/ml/model_artifact.json`: Serialized Log-Ridge regression coefficients.
  - `backend/app/ml/evaluation_metadata.json`: Serialized model validation metadata. Evaluators should note the distinction between evaluation stages:
    - **91.7% Selection Accuracy (11/12):** Achieved during the earlier grouped cross-validation fold over 12 held-out training workloads.
    - **83.3% Selection Accuracy (5/6):** Observed during subsequent practical hardware evaluations across the 6 representative workloads (and held-out test splits in `evaluation_metadata.json` and `test_ml_verification.py`), where the single suboptimal recommendation was 4K Color Conversion (a memory-bandwidth-bound workload where CPU Scalar outperformed AVX2 and GPU due to direct sequential cache streaming).

---

## 5. Architectural Verification & Benchmarking Test Suites

**Directory:** `backend/tests/` & `scripts/`

- **Native CPU Engine Parity:** `backend/tests/test_native_cpu.py` (Validates bitwise and numerical parity between Scalar and AVX2 across all 6 kernels).
- **OpenCL Correctness & Verification:** `backend/tests/test_opencl_correctness.py` (Validates OpenCL GPU kernel output against C++ scalar baseline).
- **Heterogeneous Memory Benchmarks:**
  - `scripts/run_phase_5b_1_benchmarks.py` (Buffer reuse pooling measurements).
  - `scripts/run_phase_5b_2_benchmarks.py` (Host-backed pinned memory measurements).
  - `scripts/run_phase_5b_2_2_benchmarks.py` (Disaggregated timing analysis).
- **Full Resolution Scaling Matrix:** `scripts/benchmark_real_dataset_matrix.py` (Executes automated benchmark scaling across Kodak and DIV2K image sets).

---

## 6. Summary Matrix: COA Concepts to Source Files

| COA Concept | Primary Implementation File | Relevant Functions / Constructs |
| :--- | :--- | :--- |
| **SIMD Register Deinterleaving** | `compute/cpu/src/kernels/color_conversion.cpp` | `_mm_shuffle_epi8`, `maskR0`, `maskG0`, `maskB0` |
| **Vector Widening & Conversion** | `compute/cpu/src/kernels/color_conversion.cpp` | `_mm256_cvtepu8_epi32`, `_mm256_cvtepi32_ps` |
| **Pipelined Fused Multiply-Add (FMA)** | `compute/cpu/src/kernels/convolution.cpp` | `_mm256_fmadd_ps` (pipelined vector FMA execution) |
| **Saturated Vector Narrowing** | `compute/cpu/src/kernels/color_conversion.cpp` | `_mm_packus_epi32`, `_mm_packus_epi16` |
| **Hardware Feature Discovery** | `compute/cpu/src/cpu_engine.cpp` | `isAVX2Supported()`, `__cpuid`, `_xgetbv` |
| **L1 Data Cache Temporal Locality**| `compute/cpu/src/kernels/gamma_correction.cpp` | `buildGammaLUT()`, 256-byte table footprint |
| **Multi-core Thread Decomposition**| `compute/cpu/src/kernels/bilateral_filter.cpp` | `#pragma omp parallel for schedule(dynamic)` |
| **2D Stencil Separability ($O(K^2) \to O(2K)$)**| `compute/cpu/src/kernels/convolution.cpp` | `convolveSeparableGaussianScalar/AVX2` |
| **Transcendental Unit Pipelining** | `compute/cpu/src/kernels/ciede2000.cpp` | `ciede2000ScalarKernel()`, `atan2`, `sin`, `cos` |
| **Iterative Search Vectorization** | `compute/cpu/src/kernels/gamut_mapping.cpp` | `gamutMappingChromaAVX2()`, 20-step binary search |
| **GPU Global Workgroup Grid** | `compute/opencl/kernels/color_conversion.cl` | `rgb_to_grayscale_kernel`, 2D NDRange |
| **GPU Constant Memory Broadcast** | `compute/opencl/kernels/gamma_correction.cl` | `__constant float* lut` cache broadcast |
| **GPU Hardware SFU Math** | `compute/opencl/kernels/ciede2000.cl` | `ciede2000_kernel`, GPU transcendental units |
| **Buffer Allocation Amortization**| `backend/app/services/phase_5b_1_buffer_manager.py`| `OpenCLBufferManager`, LRU buffer pooling |
| **Host-Backed Memory Mapping** | `backend/app/services/phase_5b_2_host_memory.py` | `CL_MEM_USE_HOST_PTR`, memory mapping synchronization |
| **Shared Virtual Memory (SVM)** | `backend/app/services/phase_5b_3_svm_prototype.py` | `CL_DEVICE_SVM_COARSE_GRAIN_BUFFER` |
| **Arithmetic Intensity Modeling** | `backend/app/ml/models.py` | `extract_features()`, $\text{FLOPs}/\text{Byte}$ |
| **Analytical Roofline Modeling Assumptions** | `backend/app/ml/models.py` | `compute_physical_bounds()`, 25 GB/s DDR4 & 3.5 GB/s staging heuristics |
| **Selection Regret Minimization** | `backend/app/ml/service.py` | `predict_recommendation()`, near-tie detection |
