# PixelForge — Heterogeneous Image Processing Benchmark Platform

**Course:** Computer Organization and Architecture (COA)  
**Topic:** Software CPU/GPU Architectural Analysis of Color-Image Kernels with ML-Based Architecture Selection

PixelForge is a full-stack benchmarking and interactive image-processing platform built to study how different computer architectures execute image-processing algorithms. It compares **CPU Scalar (C++17)**, **CPU AVX2 SIMD (256-bit vector intrinsics)**, and **Intel GPU (OpenCL)** across six color and spatial image-processing kernels, pairs timing measurements with algorithmic output parity checks, and integrates a lightweight **Machine Learning (Log-Ridge Regression)** engine to predict execution latency and recommend an execution backend prior to runtime.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Main Objectives](#2-main-objectives)
3. [Project Architecture](#3-project-architecture)
4. [Technologies and Tools Used](#4-technologies-and-tools-used)
5. [Compute Architectures (Scalar, AVX2 SIMD & OpenCL GPU)](#5-compute-architectures-scalar-avx2-simd--opencl-gpu)
6. [Implemented Image-Processing Kernels](#6-implemented-image-processing-kernels)
7. [Machine Learning Model & Architecture Selection](#7-machine-learning-model--architecture-selection)
8. [Benchmark Arena & Performance Measurement Methodology](#8-benchmark-arena--performance-measurement-methodology)
9. [Dashboard, Processing Lab & Analytics Features](#9-dashboard-processing-lab--analytics-features)
10. [Project Directory Structure](#10-project-directory-structure)
11. [Installation Requirements](#11-installation-requirements)
12. [Running the Backend & Frontend](#12-running-the-backend--frontend)
13. [Running Benchmarks & Automated Tests](#13-running-benchmarks--automated-tests)
14. [Expected Outputs & Sample Reports](#14-expected-outputs--sample-reports)
15. [COA Concepts Demonstrated](#15-coa-concepts-demonstrated)
16. [Known Limitations & Future Enhancements](#16-known-limitations--future-enhancements)

---

## 1. Problem Statement

Modern image-processing pipelines combine operations with sharply different compute-to-memory ratios:

- **Memory-bound point transforms** (e.g., RGB-to-grayscale conversion) perform only a handful of arithmetic operations per pixel, meaning offloading to an integrated GPU can cost more in command-queue dispatch, buffer staging, and synchronization than it saves in compute time.
- **Compute-bound spatial and perceptual transforms** (e.g., bilateral filtering, CIEDE2000 perceptual color difference) execute dozens to hundreds of floating-point and transcendental instructions per pixel, heavily favoring vector units or massively parallel GPU execution units as image resolution scales.

Choosing the optimal processor dynamically requires empirical benchmarking at consistent timing boundaries together with workload-aware architectural modeling.

---

## 2. Main Objectives

1. **Multi-Architecture Kernel Execution:** Implement six color and spatial image-processing kernels cleanly in C++17 (Scalar reference), 256-bit AVX2 SIMD intrinsics, and OpenCL C.
2. **Fair End-to-End & Disaggregated Profiling:** Measure pure kernel execution alongside OpenCL Host-to-Device (`T_h2d`), Device-to-Host (`T_d2h`), and monotonic end-to-end wall latency (`T_e2e`), plus compare memory management schemes (Conventional, Persistent Pool, Host-Backed `CL_MEM_USE_HOST_PTR`, and Coarse-Grain SVM capabilities).
3. **Output Correctness Verification:** Validate AVX2 and OpenCL GPU outputs against the C++ Scalar baseline using byte/LSB tolerance and perceptual $\Delta E_{00}$ parity checks.
4. **Pre-Runtime ML Architecture Selection:** Predict per-backend latency from image resolution, arithmetic complexity, and memory footprint features, flagging near-ties and extrapolation boundaries transparently.
5. **Interactive Exploration & Reproducible Reporting:** Provide a React + TypeScript web interface with interactive kernel testing, reproducible benchmarking, dataset management, history protection, and CSV/PDF academic report exports.

---

## 3. Project Architecture

```text
+-------------------------------------------------------------------+
|                   React 19 + TypeScript Frontend                  |
|  - Intelligent Processing Lab  (/)                                |
|  - Benchmark Arena             (/benchmarks)                      |
|  - Architecture Intelligence   (/intelligence)                    |
+---------------------------------+---------------------------------+
                                  | REST / JSON + Multipart FormData (/api/*)
                                  v
+-------------------------------------------------------------------+
|                     FastAPI Backend (Python)                      |
|  - API Layer (routes.py)        - Request Validation (schemas.py) |
|  - BenchmarkRunner (runner.py)  - Analytics & PDF/CSV Reports     |
|  - MLArchitectureService        - Dataset & History Protection    |
+-------+-------------------------+-------------------------+-------+
        | ctypes (C ABI)          | PyOpenCL                | SQLAlchemy ORM
        v                         v                         v
+-------------------+   +-------------------+   +-------------------+
| Native C++ Engine |   | OpenCL GPU Engine |   | SQLite Storage    |
| libpixelforge_cpu |   | 6 .cl Kernels     |   | - pixelforge.db   |
| - CPU Scalar      |   | - Conventional    |   | - pixelforge_ml_  |
| - AVX2 / SSSE3    |   | - Persistent Pool |   |   training.db     |
| - CPUID / OSXSAVE |   | - Host-Backed/SVM |   +-------------------+
+-------------------+   +-------------------+
```

Note: `compute/cuda/README.md` documents a planned offline CUDA roadmap; local execution uses CPU Scalar, CPU AVX2, and OpenCL GPU.

---

## 4. Technologies and Tools Used

| Layer | Technologies |
| :--- | :--- |
| **Native CPU Compute** | C++17, x86-64 AVX2 / SSSE3 / FMA intrinsics, CMake (`compute/cpu/CMakeLists.txt`), Ninja, MinGW-w64 / MSVC |
| **GPU Compute & Memory** | OpenCL C kernels (`compute/opencl/kernels/*.cl`), PyOpenCL (`>=2022.1`), custom persistent pooling & host-backed buffer managers |
| **Backend API & Data** | Python 3.10–3.14, FastAPI (`0.110.0`), Uvicorn (`0.29.0`), SQLAlchemy (`2.0.29`), Pydantic (`2.6.4`), SQLite |
| **Scientific / Reporting** | NumPy (`>=1.24.0`), Pillow (`>=9.0.0`), Matplotlib (`3.8.4`), FPDF2 (`2.7.8`) |
| **ML Engine** | Custom pure-NumPy Log-Ridge Regression, Empirical Nearest-Neighbor, Random Forest, and Gradient Boosting (`app/ml/`) |
| **Frontend Dashboard** | React 19 (`19.3.1`), TypeScript (`~7.0.2`), Vite (`8.3.6`), Tailwind CSS v4 (`@tailwindcss/vite`), Plotly (`plotly.js-dist-min`), Lucide React, React Router DOM |

---

## 5. Compute Architectures (Scalar, AVX2 SIMD & OpenCL GPU)

### 5.1 CPU Scalar (`cpu_scalar`)
- Sequential C++17 reference implementations compiled into `compute/cpu/build/libpixelforge_cpu.dll` (`compute/cpu/src/kernels/*.cpp`).
- Serves as both the baseline timing reference and the ground truth for numerical correctness verification.
- *Build configuration note:* In `compute/cpu/CMakeLists.txt`, `ENABLE_OPENMP` defaults to `OFF`; the included `libpixelforge_cpu.dll` reports `has_openmp() == False` and `max_threads() == 1` at runtime (and `pf_cpu_ciede2000_image` / `pf_cpu_gamut_mapping` in `cpu_engine.cpp` omit OpenMP dispatch switches).

### 5.2 CPU AVX2 SIMD (`cpu_avx2`)
- Guarded at runtime via `CPUID` (`leaf 7, subleaf 0, EBX bit 5`) and `XGETBV` (`XCR0` bits `1` & `2` for XMM/YMM OSXSAVE support) in `compute/cpu/src/kernels/color_conversion.cpp` (`isAVX2Supported()`), cleanly falling back to scalar if unsupported or when `PIXELFORGE_FORCE_SCALAR=1`.
- Vectorization scope varies honestly by kernel algorithm:
  - **Fully vectorized pixel pipeline (`color_conversion.cpp`):** Loads 24 interleaved RGB bytes (`_mm_loadu_si128` + `_mm_loadl_epi64`), deinterleaves via SSSE3 `_mm_shuffle_epi8`, widens (`_mm256_cvtepu8_epi32`, `_mm256_cvtepi32_ps`), computes BT.601 luminance in 8-wide float lanes, and narrows back with `_mm256_cvttps_epi32` / `_mm_packus_epi32` / `_mm_packus_epi16`.
  - **Vectorized transcendental math (`gamma_correction.cpp`):** Vectorizes power-law evaluation in 8-wide floats using IEEE-754 mantissa/exponent `log` + minimax polynomial `exp` approximation with `_mm256_fmadd_ps` (direct computation rather than a lookup table).
  - **Mixed / Hybrid AVX2 (`convolution.cpp`, `bilateral_filter.cpp`, `ciede2000.cpp`, `gamut_mapping.cpp`):** Convolution vectorizes the vertical Gaussian pass (`gaussianBlurAVX2Vertical`) and interior 3×3 sharpening while the horizontal Gaussian pass runs scalar; Bilateral filtering uses `fast_exp_avx2` fed by scalar stack gather/scatter arrays; CIEDE2000 accelerates `rgbToLabBatchAVX2` in `float` while executing the Delta E equations in scalar `double`; Gamut Mapping vectorizes direct RGB clamping (`_mm256_loadu_si256` / `storeu`) while perceptual chroma compression falls back to `gamutMappingScalarKernel`.

### 5.3 Intel OpenCL GPU (`gpu_opencl`) & Memory Strategies
- Dynamically queries OpenCL GPU platforms via PyOpenCL (`backend/app/services/opencl_engine.py`), compiling `.cl` programs from `compute/opencl/kernels/`.
- Records OpenCL profiling event intervals (`CL_PROFILING_COMMAND_START` to `END`) for `h2d_time_ms`, `kernel_time_ms`, and `d2h_time_ms` alongside monotonic host wall time `end_to_end_ms`.
- Implements three experimental buffer management modes for COA memory-hierarchy analysis:
  1. **`conventional`**: Ephemeral per-call OpenCL buffer allocation/release (default control baseline).
  2. **`persistent`** (`phase_5b_1_buffer_manager.py` — `OpenCLBufferManager`): Capacity-based LRU pooling to reuse device buffers across executions.
  3. **`host_backed`** (`phase_5b_2_host_memory.py` — `OpenCLHostMemoryManager`) plus Coarse-Grain SVM prototyping (`phase_5b_3_svm_prototype.py` — `CL_MEM_USE_HOST_PTR` mapping and `CL_DEVICE_SVM_CAPABILITIES` introspection).
- *Integrated GPU Architecture Reality:* On integrated GPUs (e.g., Intel UHD Graphics) sharing system DRAM with the CPU, there is no discrete PCIe transfer bus. Measured `T_h2d` and `T_d2h` reflect OpenCL driver buffer staging, virtual address mapping, cache maintenance, and queue synchronization overhead; zero-copy execution with `CL_MEM_USE_HOST_PTR` depends on alignment and driver coherency handling and is not unconditionally guaranteed.

---

## 6. Implemented Image-Processing Kernels

All six kernels operate across `cpu_scalar`, `cpu_avx2`, and `gpu_opencl`:

| Kernel ID | Name | Mathematical Operation | Parameters | Native C++ / OpenCL Entry Points |
| :--- | :--- | :--- | :--- | :--- |
| `color_conversion` | Color Conversion | ITU-R BT.601 RGB $\to$ 1-ch Grayscale ($Y = 0.299R + 0.587G + 0.114B + 0.5$) | `—` | `color_conversion.cpp` / `rgb_to_gray` |
| `gamma_correction` | Gamma Correction | Power-law luminance transform $V_{\text{out}} = 255 \cdot (V_{\text{in}}/255)^\gamma$ | `gamma` (`> 0`, default `2.2`) | `gamma_correction.cpp` / `gamma_correction` |
| `convolution` | Spatial Convolution | Separable 1D Gaussian blur (`horizontal` $\to$ `float` buffer $\to$ `vertical`) or 3×3 Laplacian sharpen ($5C - U - D - L - R$) | `filter_type` (`gaussian` \| `sharpen`), `kernel_size` (odd, default `5`), `sigma` (`> 0`, default `1.0`) | `convolution.cpp` / `gaussian_blur_horizontal`, `gaussian_blur_vertical`, `sharpen` |
| `bilateral_filter` | Bilateral Filtering | Edge-preserving smoothing weighting spatial Euclidean distance & RGB intensity difference | `kernel_size` (odd, default `5`), `sigma_spatial` (default `3.0`), `sigma_range` (default `0.1` CPU/UI) | `bilateral_filter.cpp` / `bilateral_filter` |
| `ciede2000` | CIEDE2000 Color Difference | sRGB $\to$ Linear $\to$ CIE XYZ ($D_{65}$) $\to$ CIELAB $\to$ ISO/CIE $\Delta E_{00}$ perceptual difference map | Optional `reference_file` (Processing Lab falls back to $\gamma=1.2$ perturbation & false-color heatmap) | `ciede2000.cpp` / `ciede2000_image` |
| `gamut_mapping` | Gamut Mapping | sRGB boundary mapping via hard RGB clamp (`clip`) or 20-iteration CIELCh chroma binary search (`chroma_compression`) | `method` (`chroma_compression` \| `clip`) | `gamut_mapping.cpp` / `gamut_mapping_clip`, `gamut_mapping_chroma` |

---

## 7. Machine Learning Model & Architecture Selection

Implemented in `backend/app/ml/`:

- **Training Dataset (`backend/pixelforge_ml_training.db`):** Contains **611** empirical benchmark rows covering **79 distinct workloads** (grouped split: **67** training workloads, **12** held-out test workloads), all **6** kernels, **3** backends (`cpu_scalar`, `cpu_avx2`, `gpu_opencl`), and **11 resolutions** (`128×128` up to `7680×4320`).
- **Pre-Execution Features (`models.py` — 21 `FEATURE_NAMES`):** `log10_pixels`, `aspect_ratio`, `channel_count`, `log10_flops`, `log10_memory_bytes`, `arithmetic_intensity` ($\text{FLOPs}/\text{Byte}$), `kernel_size`, `sigma_spatial`, `sigma_range`, `gamma`, `is_blur`, `is_sharpen`, `is_chroma_compression`, `is_clip`, `has_gpu`, and 6 one-hot kernel flags (`k_*`). *Measured timings are never used as prediction features.*
- **Models Evaluated (`trainer.py` & `evaluation_metadata.json` on the 12 held-out CV workloads):**

| Candidate Model | Selection Accuracy | MAE (ms) | RMSE (ms) | Mean Regret (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **Log-Ridge Regression** *(Selected)* | **91.7% (11/12)** | **1058.927** | **4817.495** | **0.0016** |
| Empirical Nearest-Neighbor | 91.7% (11/12) | 1135.469 | 4840.727 | 0.0016 |
| Random Forest Regressor | 91.7% (11/12) | 1165.954 | 4850.722 | 0.1003 |
| Gradient Boosting Regressor | 91.7% (11/12) | 1206.898 | 4851.131 | 0.1003 |

- **Analytical Bounds & Safeguards (`compute_physical_bounds`, `service.py`):**
  - Independent log-latency predictions per backend are clamped within analytical lower/upper bounds parameterized by modeling heuristics (`25 GB/s` host memory bandwidth assumption, `3.5 GB/s` GPU staging heuristic, and assumed dispatch floors of `0.85 ms` OpenCL, `0.04 ms` AVX2, and `0.08 ms` Scalar — these are modeling assumptions rather than measured silicon limits).
  - Detects near-ties when the top two backends differ by `<= 15%` or `<= 0.25 ms` (`is_near_tie`), flags micro-resolutions (`< 64×64`), flags extrapolations beyond `7680×4320`, and reports that latency depends on geometry/parameters rather than visual image pixel content.
  - *Transparency note:* The `91.7% (11/12)` score comes from the 67-workload CV evaluation recorded in `evaluation_metadata.json`; re-evaluating the retrained 79-workload `model_artifact.json` through live `ml_service.predict_recommendation()` (with `compute_physical_bounds` applied) yields `9/12` on the same held-out table due to the `0.85 ms` GPU dispatch floor on `512×512` convolution and upper-bound saturation on 8K workloads.

### Integration Flow
1. Frontend views call `POST /api/ml/predict` whenever image dimensions, kernel, or kernel parameters change.
2. When **AI Auto Select** (`ai_auto` / `auto`) is selected in `POST /api/process`, the backend invokes `ml_service.predict_recommendation()`, verifies OpenCL availability before dispatching to GPU (falling back to `cpu_avx2` if GPU is unavailable), runs the selected backend, and returns predicted vs measured latency metadata.

---

## 8. Benchmark Arena & Performance Measurement Methodology

- **Benchmark Modes (`BenchmarkArena.tsx` at `/benchmarks`):**
  - **Synthetic Input:** Generates deterministic spatial gradient/trigonometric RGB arrays (`16×16` up to `8192×8192`, with quick presets `256×256`, `720p`, `1080p`, `4K`) plus Theoretical ML Workload Predictor and optional Compare All Architectures execution.
  - **Dataset Single & Batch Modes:** Executes kernels across curated `Kodak` (`8` images, `768×512` / `512×768`) and `DIV2K` (`5` validation images, `2040×1356` / `2040×1368`) images or user-imported PNG/JPG/JPEG/BMP files.
  - **Research History Protection (`history_service.py`):** `backend/pixelforge.db` stores **507** runs (**456** immutable research baseline & repeatability records `id <= 456` / `session-repeatability-01` & `-02`, plus **51** post-baseline demonstration runs `id > 456`). Protected baseline records return HTTP `403` on delete/bulk-delete/clear-demo requests.
- **Timing Protocol (`backend/app/benchmark/runner.py`):**
  - Image decode, synthetic buffer allocation, and array generation occur strictly outside the timed loop.
  - Configurable `warmup` iterations (`0–100`) execute first and are discarded from timing arrays.
  - Measured `repetitions` (`1–500`) record monotonic CPU wall timings (`time.perf_counter()`) and OpenCL event timestamps (`h2d`, `kernel`, `d2h`, `end_to_end`), computing `median` (primary central tendency), `min`, `max`, `mean`, `stddev`, and `throughput_mpps = (width * height) / (median_sec * 1e6)`.
  - Parity validation runs automatically when Scalar baseline comparison is enabled.

---

## 9. Dashboard, Processing Lab & Analytics Features

The React 19 UI (`frontend/src/App.tsx`, Light/Dark theme toggle persisted in `localStorage`) provides three primary studios:

1. **Intelligent Processing Lab (`/`):** Upload/drag-and-drop images, select any of the 6 kernels with dynamic parameters, view real-time ML latency predictions and near-tie alerts, run `AI Auto Select` or manually select `CPU Scalar`, `CPU AVX2`, or `Intel GPU OpenCL`, inspect split/processed views, view measured telemetry, and download the processed PNG.
2. **Benchmark Arena (`/benchmarks`):** Configure and execute single-backend or all-architecture benchmarks across Synthetic, Single Image, or Batch Dataset modes; manage custom dataset imports with SHA-256 duplicate detection (`Datasets` tab); filter/delete user demo runs while preserving protected baseline history (`Run History` tab).
3. **Architecture Intelligence (`/intelligence`):** Focused 4-tab research dashboard with dataset filtering and CSV/PDF export (`FPDF2` + `Matplotlib`):
   - **Performance Overview:** Execution latency grouped bar chart (with linear/log toggle and throughput hover tooltips) + Scalar-to-AVX2 SIMD speedup chart.
   - **GPU & Memory:** Stacked horizontal breakdown (`T_h2d`, `T_kernel`, `T_d2h`, and driver residual overhead).
   - **Architecture Crossover:** Kernel $\times$ resolution winner matrix comparing Scalar, AVX2, and OpenCL GPU end-to-end latencies.
   - **ML Recommendation:** Model summary, 12-workload validation matrix, and collapsible candidate model comparison table (`MAE`, `RMSE`, selection accuracy, mean regret).

---

## 10. Project Directory Structure

```text
PixelForge/
├── .gitignore                        # Repository exclusions (preserves DLLs, DBs, .cl, datasets)
├── README.md                         # Project documentation (this file)
├── COA_SOURCE_CODE_INDEX.md          # Faculty index mapping COA concepts to source files
├── requirements.txt                  # Python runtime & research dependencies
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI entrypoint & lifespan initialization
│   │   ├── api/routes.py             # REST endpoints (/api/process, /benchmark, /datasets, /analytics, /ml, /reports)
│   │   ├── benchmark/runner.py       # Warmup/repetition protocol, parity check & DB persistence
│   │   ├── core/config.py            # Relative path resolution & CORS config
│   │   ├── database/                 # SQLAlchemy engine & table initialization
│   │   ├── ml/                       # Feature extraction, 4 regressors, trainer, service & JSON artifacts
│   │   ├── models/models.py          # ORM models (ImageRecord, BenchmarkRun, DatasetImage)
│   │   ├── schemas/schemas.py        # Pydantic request/response schemas
│   │   └── services/                 # native_cpu, opencl_engine, phase_5b_*, analytics, dataset, history, repeatability, report
│   ├── benchmarks/                   # Historical CSV/JSON timing arrays & audit manifests
│   ├── tests/                        # Pytest suites (API, native CPU, OpenCL, datasets, analytics, reports)
│   ├── pixelforge.db                 # Primary benchmark & dataset catalog SQLite DB (507 runs, 13 images)
│   └── pixelforge_ml_training.db     # Expanded ML training SQLite DB (611 runs across 79 workloads)
├── compute/
│   ├── cpu/
│   │   ├── CMakeLists.txt            # C++17 build specification (shared + static libs, tests, benchmarks)
│   │   ├── include/                  # C ABI headers & kernel declarations
│   │   ├── src/                      # C++ Scalar, AVX2, and OpenMP kernel implementations
│   │   ├── tests/                    # Native C++ unit & benchmark sources
│   │   └── build/libpixelforge_cpu.dll # Pre-built Windows DLL (+ MinGW runtime DLLs)
│   ├── opencl/kernels/               # 6 OpenCL C GPU kernel files (.cl)
│   └── cuda/README.md                # Offline CUDA roadmap documentation
├── datasets/
│   ├── original/Kodak/               # 8 Kodak reference PNG images
│   ├── original/DIV2K/DIV2K_valid_HR/# 5 DIV2K validation PNG images
│   ├── metadata/                     # Dataset registry metadata
│   └── imported/                     # User-uploaded images directory (runtime contents ignored in Git)
├── docs/
│   ├── ARCHITECTURE.md               # System design overview
│   ├── INSTALLATION.md               # Detailed environment setup guide
│   ├── USER_GUIDE.md                 # Dashboard and evaluation walkthrough
│   └── reports_sample/               # Sample exported CSV & PDF report
├── frontend/
│   ├── src/                          # Active React 19 TypeScript app (App, MainLayout, 3 pages, api/types, PlotlyChart)
│   ├── public/                       # Static SVG icons
│   ├── package.json                  # Frontend dependencies & scripts
│   ├── package-lock.json             # Locked npm dependency tree
│   └── vite.config.ts                # Vite configuration with /api -> localhost:8000 proxy
└── scripts/                          # CLI benchmark, dataset & verification scripts
```

---

## 11. Installation Requirements

- **OS:** Windows 10/11 x64 (pre-built `libpixelforge_cpu.dll` included) or Linux x64 (rebuild shared library via CMake)
- **CPU:** x86-64 processor (AVX2 + FMA recommended; automatic scalar fallback if absent)
- **GPU (Optional):** OpenCL 2.0/3.0 capable GPU + ICD driver (Intel UHD / Iris Xe Graphics, AMD, or NVIDIA; automatic CPU fallback if unavailable)
- **Python:** 3.10 – 3.14 (`pip install -r requirements.txt`; install `pytest` separately for test execution)
- **Node.js:** 18.0+ with `npm`
- **C++ Toolchain (Optional):** MinGW-w64 (GCC 11+) or MSVC + CMake + Ninja only if recompiling `compute/cpu`

---

## 12. Running the Backend & Frontend

Run commands from the **`PixelForge/`** repository root unless noted.

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### 2. Start Backend Server (Terminal 1)
```powershell
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
- **API Root / Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/api/health`

### 3. Start Frontend Development Server (Terminal 2)
```powershell
cd frontend
npm run dev
```
- **Web Dashboard:** `http://localhost:5173` (Vite proxies `/api` requests to `http://localhost:8000`)

### 4. Production Frontend Build & Lint
```powershell
cd frontend
npm run build   # Runs tsc -b && vite build -> frontend/dist/
npm run lint    # Runs oxlint
```

### 5. Optional Native C++ Recompilation (Windows MinGW + Ninja)
```powershell
cd compute/cpu
cmake -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cd ../..
```

---

## 13. Running Benchmarks & Automated Tests

- **Via Web UI:** Open `http://localhost:5173/benchmarks` to execute synthetic, single-image, or batch-dataset benchmarks across CPU Scalar, CPU AVX2, and OpenCL GPU, or compare all architectures simultaneously.
- **Via CLI Scripts (`scripts/`):**
  - `$env:PYTHONPATH="backend"; python scripts/verify_e2e.py` — In-memory `/api/process` parity test across all 6 kernels (does not mutate production DB).
  - `python scripts/query_svm_capabilities.py` — Read-only OpenCL SVM capability inspection.
  - Note: Scripts such as `scripts/benchmark_opencl_matrix.py`, `scripts/benchmark_real_dataset_matrix.py`, and `scripts/run_phase_5b_*.py` execute live hardware benchmarks and persist new rows into `backend/pixelforge.db`.
- **Automated Tests:**
  - **Native C++ Unit Tests:**
    ```powershell
    ctest --test-dir compute/cpu/build --output-on-failure
    ```
  - **Backend Core Pytest Suites (`conftest.py` isolates DB writes into a temporary SQLite file):**
    ```powershell
    pytest backend/tests/test_native_cpu.py backend/tests/test_opencl_correctness.py backend/tests/test_process_api.py backend/tests/test_analytics_api.py backend/tests/test_benchmark_api.py backend/tests/test_reports_api.py backend/tests/test_repeatability_api.py backend/tests/test_database.py -v
    ```
  - *Known test-suite caveats:* `backend/tests/test_ml_verification.py` fails pytest collection due to stale pre-refactor imports (`get_db_path`, `RidgeRegressor`); `test_dataset_service.py::test_zip_slip_rejection` fails on an exception string mismatch; and 11 checks inside legacy `test_phase_4c_*` / `test_phase_5*` files fail because they assert the older `311,296`-byte / `456`-row baseline against the current `344,064`-byte / `507`-row database.

---

## 14. Expected Outputs & Sample Reports

- **`POST /api/process`:** Returns JSON containing `status`, `kernel`, resolved `backend`, input/output dimensions, `processing_time_ms`, base64-encoded PNG `image_data`, OpenCL profiling breakdown (`h2d_time_ms`, `kernel_time_ms`, `d2h_time_ms` when GPU is used), and AI recommendation metadata when `ai_auto` is chosen.
- **`POST /api/ml/predict`:** Returns `recommended_backend`, per-backend `predicted_latencies_ms`, speedups vs Scalar/AVX2, `workload_support_status`, `is_near_tie` / `near_tie_note`, `physical_bounds`, and `reason`.
- **`POST /api/benchmark/run` & Exports:** Persists timing statistics (`min`, `max`, `mean`, `median`, `stddev`, `throughput_mpps`, `correctness_status`) and generates filtered CSV/PDF reports. Pre-generated reference artifacts are available in `docs/reports_sample/sample_export.csv` and `docs/reports_sample/sample_report.pdf`. *(Live browser screenshots of the final UI are not bundled in `docs/`.)*

---

## 15. COA Concepts Demonstrated

- **Data-Level Parallelism (DLP / SIMD):** 256-bit AVX2 and SSSE3 intrinsics (`_mm_shuffle_epi8`, `_mm256_fmadd_ps`, saturated pack/unpack) operating on 8 pixels/floats in parallel.
- **SIMT GPU Parallelism:** OpenCL 2D NDRange work-item decomposition mapped to GPU compute units, with `__constant` memory broadcast for convolution/bilateral weights and GPU special-function units for `ciede2000` / `gamut_mapping`.
- **Locality & Algorithmic Complexity Reduction:** Separable 2D Gaussian convolution reducing memory accesses per pixel from $O(K^2)$ to $O(2K)$ via contiguous row/column passes.
- **Unified Memory & Driver Staging Overhead:** Empirical isolation of `T_kernel` vs `T_h2d` / `T_d2h` / residual overhead across integrated CPU-GPU DRAM using Ephemeral, Persistent Pool, Host-Backed (`CL_MEM_USE_HOST_PTR`), and SVM strategies.
- **Hardware Capability Discovery:** Runtime `CPUID` / `XGETBV` OSXSAVE inspection and OpenCL ICD/device enumeration with safe fallback.
- **Roofline-Guided Workload Selection:** Arithmetic intensity ($\text{FLOPs}/\text{Byte}$) feature extraction and latency modeling to select the most efficient execution target before runtime.

---

## 16. Known Limitations & Future Enhancements

- **Enable OpenMP Multi-Threading Build:** Recompile with `-DENABLE_OPENMP=ON` and add OpenMP dispatch switches for `ciede2000` and `gamut_mapping` in `cpu_engine.cpp`.
- **Complete SIMD Vectorization Coverage:** Vectorize horizontal Gaussian convolution passes (`convolution.cpp`), direct `avx2` register gather/scatter in bilateral/CIEDE2000, and CIELCh chroma compression (`gamut_mapping.cpp`).
- **ML Bounds Calibration & Frontend Synchronization:** Calibrate `compute_physical_bounds` to avoid cross-kernel clamping saturation and wire Architecture Intelligence's validation matrix (`Visualization 5`) dynamically to `/api/ml/predict` instead of static fallback logic.
- **Test Maintenance & CI:** Update stale `test_ml_verification.py`, `test_zip_slip_rejection`, and Phase 4C/5B database size assertions so full-suite `pytest` passes cleanly, and implement the planned NVIDIA CUDA backend (`compute/cuda/`).
