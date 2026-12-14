# PixelForge — User & Evaluation Guide

**Project:** PixelForge — Heterogeneous Image Processing Benchmark Platform  
**Audience:** Evaluators, Academic Graders, Researchers, and Developers

---

## 1. Overview

PixelForge provides both a modern Web Dashboard (React 19 + TypeScript + TailwindCSS + Plotly) and a scriptable CLI environment for evaluating image processing performance across heterogeneous CPU, GPU, and unified memory architectures.

---

## 2. Web Application Interface

When the backend (`http://localhost:8000`) and frontend (`http://localhost:5173`) are running:

### 2.1 Dashboard & System Status
- **Device Detection:** Displays active CPU capabilities (AVX2, OpenMP max threads) and GPU platform (Intel OpenCL ICD, device name, compute units, global memory size).
- **Recent Runs:** Live feed of recent benchmark executions, average kernel execution times, and throughput.

### 2.2 Interactive Benchmark Execution
Navigate to **Benchmark Runner**:
1. **Workload Selection:** Select an image processing kernel:
   - Point operators: `grayscale`, `gamma_correction`
   - Spatial filters: `gaussian_blur` (3x3, 5x5, 7x7), `sharpen` (3x3), `bilateral_filter`
   - Color evaluation: `ciede2000`
   - Gamut mapping: `gamut_mapping` (sRGB to AdobeRGB, Lab conversion)
2. **Target Backend:** Select `CPU` (scalar / OpenMP / AVX2) or `OpenCL GPU` (Persistent Buffer, Host-Backed Buffer, or SVM).
3. **Dataset & Image Size:** Choose standard dataset images (Kodak 768x512, DIV2K 2K, 4K UHD) or upload a custom image.
4. **Execution Parameters:** Configure warmup runs (discarded from timing) and active measured iterations.
5. **Run Benchmark:** Click **Execute Benchmark**. The execution runs synchronously or backgrounded, streaming timing metrics to the UI.

### 2.3 Analytics & Visualization
Navigate to **Analytics View**:
- **Speedup Curves:** Comparative line charts displaying CPU vs GPU throughput (Megapixels/second) across image dimensions.
- **Crossover Point Analysis:** Identifies the precise image resolution where GPU compute throughput overcomes driver staging, memory transfer, and dispatch latency.
- **Latency Decomposition:** Stacked bar charts showing memory allocation, host-to-device transfer, kernel execution, and device-to-host readback time.
- **Repeatability & CV Analysis:** Coefficient of Variation (CV) distributions ensuring timing measurement stability across runs.

### 2.4 Reports & Data Export
Navigate to **Reports View**:
- **CSV Data Export:** One-click download of all raw execution records, timing distributions, and hardware telemetry.
- **PDF Research Report Generation:** Compiles an academic PDF report with benchmark summaries, hardware configurations, and embedded performance charts using `fpdf2` and `matplotlib`.

---

## 3. REST API Reference

The FastAPI backend exposes interactive OpenAPI documentation at `http://localhost:8000/docs`:

### Core Endpoints
- `GET /api/system/info`: Returns detected hardware devices, SIMD capabilities, and OpenCL extensions.
- `GET /api/datasets/`: Lists registered benchmark datasets and metadata.
- `POST /api/benchmark/run`: Dispatches a new synchronous or queued benchmark run.
- `GET /api/benchmark/runs`: Returns paginated benchmark runs with filtering by workload and backend.
- `GET /api/analytics/summary`: Returns aggregate speedup metrics, crossover resolutions, and latency breakdowns.
- `GET /api/repeatability/metrics`: Computes Coefficient of Variation (CV) and stability indices.
- `GET /api/reports/export/csv`: Generates and downloads a raw CSV export.
- `POST /api/reports/generate/pdf`: Generates and streams a formal PDF evaluation report.

---

## 4. Evaluation Checklist for Graders

To quickly demonstrate the project to academic evaluators:

1. **Verify Backend Health:**
   ```bash
   curl http://localhost:8000/api/system/info
   ```
2. **Execute a Live Benchmark:**
   Run an automated Gaussian Blur benchmark on Kodak image set:
   ```bash
   pytest backend/tests/test_benchmark_api.py -k "test_run_benchmark"
   ```
3. **Verify Database Records:**
   Check that runs are saved in SQLite database:
   ```bash
   python -c "import sqlite3; conn = sqlite3.connect('backend/pixelforge.db'); print('Total Runs in DB:', conn.execute('SELECT COUNT(*) FROM benchmark_runs').fetchone()[0])"
   ```
4. **Inspect Generated Artifacts:**
   Review sample exports in `docs/reports_sample/`:
   - `sample_export.csv`
   - `sample_report.pdf`
