# PixelForge — System Architecture Overview

## Platform Purpose

PixelForge is a research-oriented platform for analyzing image-processing performance across heterogeneous computing architectures. It is developed as an academic Computer Organization and Architecture (COA) project.

## High-Level Data Flow

```
User Interface (React)
       │
       ▼
  FastAPI Backend
       │
       ├──► Image Upload & Storage
       │
       ├──► Compute Backend Dispatch
       │         │
       │         ├──► CPU (C++ / OpenMP / AVX2)
       │         ├──► Intel GPU (OpenCL)
       │         └──► NVIDIA GPU (CUDA)
       │
       ├──► Benchmark Result Collection
       │         │
       │         └──► SQLite Database
       │
       ├──► Analytics & Visualization
       │
       └──► ML Workload Advisor
                 │
                 └──► Backend Recommendation
```

## Architecture Components

### Frontend (React + TypeScript)
- **Dashboard**: System status overview and project health
- **Image Processing Lab**: Upload images and apply kernels
- **Benchmark Arena**: Configure and run performance benchmarks
- **Architecture Analytics**: Visualize performance data with Plotly.js
- **Workload Advisor**: ML-powered backend recommendation
- **Dataset & History**: Manage images and track benchmark runs
- **Reports**: Generate and export experiment reports

### Backend (Python + FastAPI)
- **API Layer**: RESTful endpoints for all frontend operations
- **Database**: SQLAlchemy ORM with SQLite for development
- **Services**: Kernel metadata, backend status, benchmark orchestration
- **Benchmark Runner**: Dispatches workloads to compute backends

### Compute Backends

#### CPU (C++ / OpenMP / AVX2)
- Multi-threaded execution via OpenMP
- SIMD vectorization with AVX2/SSE4.2 intrinsics
- Direct memory access (no transfer overhead)
- Compiled as a shared library, invoked via Python subprocess or ctypes

#### Intel GPU (OpenCL)
- OpenCL 3.0 compute kernels
- Host-to-device and device-to-host memory transfers
- Work-group and work-item parallelism
- Kernel files stored as `.cl` source, compiled at runtime

#### NVIDIA GPU (CUDA)
- CUDA C++ kernels with thread block configuration
- Explicit memory management (cudaMalloc, cudaMemcpy)
- Warp-level parallelism and shared memory optimization
- **Kaggle Integration**: Since CUDA requires NVIDIA hardware, benchmarks will run on Kaggle's GPU instances via manual ZIP export/import

### CUDA Benchmarking via Kaggle

The CUDA pipeline uses an offline workflow:
1. Export kernel source and test images as a ZIP archive
2. Upload the archive to a Kaggle notebook environment
3. Execute benchmarks on Kaggle's NVIDIA GPU instances (e.g., Tesla T4/P100)
4. Collect timing results as JSON output
5. Download and import results into PixelForge's SQLite database
6. Results appear in the Analytics dashboard alongside CPU and OpenCL data

This approach enables NVIDIA GPU benchmarking without requiring local CUDA hardware.

### Database Schema

**ImageRecord**: Tracks uploaded images with dimensions, channels, and source dataset.

**BenchmarkRun**: Records benchmark execution results including:
- Kernel and backend identifiers
- Image dimensions and repetition count
- Timing metrics: kernel execution, host-to-device transfer, device-to-host transfer, end-to-end
- Throughput in megapixels per second
- Correctness verification status
- Hardware identification

### ML Workload Advisor (Phase 4)
- Trained on collected benchmark data
- Predicts execution time for a given workload configuration
- Recommends the optimal backend (CPU, OpenCL, or CUDA)
- Provides confidence scores and historical trend analysis

## Performance Metrics

The platform measures and compares:
1. **Kernel Execution Time** — Time spent in the compute kernel
2. **Host-to-Device Transfer Time** — Memory transfer to GPU (GPU backends only)
3. **Device-to-Host Transfer Time** — Memory transfer from GPU (GPU backends only)
4. **End-to-End Latency** — Total time including all overhead
5. **Throughput** — Megapixels processed per second
6. **Correctness** — Output verification against reference implementation

## Development Phases

| Phase | Focus | Status |
|-------|-------|--------|
| Phase 1 | Project Foundation | ✅ Current |
| Phase 2 | Compute Backends & Kernels | Planned |
| Phase 3 | Benchmarking & Analytics | Planned |
| Phase 4 | ML Advisor & Reports | Planned |
