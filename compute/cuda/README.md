# PixelForge — CUDA Compute Module

## Overview
NVIDIA GPU compute backend using CUDA C++ for image-processing kernel execution.

## Status
**Not implemented** — Planned for Phase 2.

## Architecture
- CUDA kernels will be compiled as `.cu` files in `kernels/`
- Host-side orchestration code in `scripts/`
- Kaggle notebooks for remote GPU execution in `notebooks/`

## Kaggle Integration
Since CUDA requires an NVIDIA GPU, benchmarking will use Kaggle's free GPU runtime:
1. Export the CUDA kernels and test images as a ZIP
2. Upload to Kaggle
3. Run benchmark notebooks on Kaggle's GPU instances
4. Download results as JSON/CSV
5. Import into PixelForge's SQLite database

## Planned Kernels
- Color Conversion
- Gamma Correction
- Convolution
- Bilateral Filtering
- CIEDE2000
- Gamut Mapping
