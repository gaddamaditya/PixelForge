# PixelForge — Installation & Setup Guide

**Project:** PixelForge — Heterogeneous Image Processing Benchmark Platform  
**Target Environment:** Windows 10/11 x86-64 (MinGW-w64 / MSVC, OpenCL 2.0+, Python 3.10+, Node.js 18+)

---

## 1. System Requirements

### Hardware Requirements
- **CPU:** x86-64 processor with AVX2 and FMA support (Intel Core 6th Gen+ or AMD Zen+).
- **GPU:** OpenCL 2.0/2.1 compatible accelerator (Intel Iris Xe / UHD Graphics, AMD Radeon, or NVIDIA GeForce).
- **RAM:** Minimum 8 GB (16 GB recommended for 4K batch benchmarks).
- **Storage:** Minimum 2 GB free disk space.

### Software Prerequisites
- **Python:** Version 3.10 to 3.14 (with `pip` and `virtualenv`).
- **Node.js:** Version 18.0+ (with `npm`).
- **C++ Compiler:** MinGW-w64 (GCC 11+) or Microsoft Visual Studio 2022 C++ Build Tools with CMake 3.20+.
- **OpenCL Runtime:** Intel OpenCL NEO / Graphics Driver, NVIDIA CUDA Toolkit (for OpenCL ICD), or AMD ROCm/Catalyst.

---

## 2. Fast Setup (Quickstart)

### Step 2.1: Clone & Environment Preparation
```bash
git clone https://github.com/your-org/PixelForge.git
cd PixelForge
```

### Step 2.2: Python Backend Setup
```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate   # Windows PowerShell / CMD

# Install dependencies
pip install -r requirements.txt
```

### Step 2.3: Frontend Web Dashboard Setup
```bash
cd frontend
npm install
npm run build           # Builds production client to frontend/dist
cd ..
```

---

## 3. Native Compute Engine Compilation (Optional / Pre-Built)

PixelForge includes pre-built native binaries in `compute/cpu/build/` (`libpixelforge_cpu.dll` and runtime libraries). If rebuilding from source:

```bash
cd compute/cpu
mkdir build && cd build
cmake -G "Ninja" -DCMAKE_BUILD_TYPE=Release ..
ninja
cd ../../..
```

Verify compilation:
```bash
python -c "import app.services.native_cpu; print('Native CPU loaded successfully!')"
```

---

## 4. Running the Platform

### Start the FastAPI Backend Server
```bash
# From project root:
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
- API Documentation (Swagger UI): `http://127.0.0.1:8000/docs`
- API ReDoc: `http://127.0.0.1:8000/redoc`

### Start the React Frontend Dashboard
```bash
cd frontend
npm run dev
```
- Web Application: `http://localhost:5173`

---

## 5. Running Automated Verification & Tests

To execute the complete test suite:
```bash
# Run database CRUD and schema tests
pytest backend/tests/test_database.py

# Run native CPU SIMD/OpenMP unit tests
pytest backend/tests/test_native_cpu.py

# Run backend REST API test suite
pytest backend/tests/test_benchmark_api.py backend/tests/test_analytics_api.py backend/tests/test_reports_api.py

# Run full backend test suite
pytest backend/tests/
```

---

## 6. Standalone Benchmark Reproduction

To reproduce the peer-reviewed memory strategy benchmarks directly via CLI:
```bash
# Phase 5B.1: Persistent Buffer Reuse Benchmark
python scripts/run_phase_5b_1_benchmarks.py

# Phase 5B.2: Host-Backed Buffer Benchmark
python scripts/run_phase_5b_2_benchmarks.py

# Phase 5B.3.2: 3-Strategy Comparison (Persistent, Host-Backed, Coarse-Grain SVM)
python scripts/run_phase_5b_3_2_benchmarks.py

# Hardware SVM Capability Query
python scripts/query_svm_capabilities.py
```
Benchmark outputs, raw execution CSVs, and statistical logs are automatically persisted to `backend/benchmarks/` and registered in `backend/pixelforge.db`.
