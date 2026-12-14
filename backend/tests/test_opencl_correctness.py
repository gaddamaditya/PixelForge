"""
PixelForge Phase 4A: OpenCL GPU Correctness & Hardware Verification Test Suite.

Verifies:
  1. Dynamic OpenCL hardware device discovery (no hardcoded device assumptions).
  2. Numerical parity of all 6 research kernels against the CPU golden reference:
     - Color Conversion (ITU-R BT.601)
     - Gamma Correction (Power-law normalized)
     - Spatial Convolution (Separable Gaussian Blur & Sharpening)
     - Bilateral Filtering (Spatial + Radiometric edge-preserving smoothing)
     - CIEDE2000 (Perceptual color difference Delta E map & mean error)
     - Gamut Mapping (Target sRGB direct clipping & chroma compression)
  3. Non-square and prime dimensions to verify workgroup boundary conditions.
  4. Precise error metrics: MaxAE (Maximum Absolute Error) and MAE (Mean Absolute Error).
  5. Independent latency measurements (H2D, Kernel, D2H, End-to-End).
  6. Parameter validation and error handling.
"""

import math
import numpy as np
import pytest

from app.services.native_cpu import get_native_cpu_engine
from app.services.opencl_engine import (
    OpenCLEngine,
    OpenCLUnavailableError,
    get_opencl_engine,
)


@pytest.fixture(scope="module")
def cl_engine() -> OpenCLEngine:
    """Fixture providing the singleton OpenCL engine."""
    engine = get_opencl_engine()
    if not engine.is_available:
        pytest.skip(f"OpenCL hardware unavailable: {engine.unavailable_reason}")
    return engine


@pytest.fixture(scope="module")
def cpu_engine():
    """Fixture providing the CPU golden reference engine."""
    return get_native_cpu_engine()


# ── Test 1: Device Discovery & Runtime Telemetry ────────────────────────────


def test_opencl_device_discovery(cl_engine: OpenCLEngine):
    """Verify runtime dynamic discovery of OpenCL hardware."""
    info = cl_engine.device_info
    assert info is not None
    assert len(info.device_name) > 0
    assert len(info.platform_name) > 0
    assert info.max_compute_units > 0
    assert info.max_work_group_size >= 64
    assert info.global_mem_size_bytes > 0
    # Confirm timing queue is active
    assert cl_engine.queue is not None
    assert cl_engine.context is not None


# ── Test 2: Kernel 1 — RGB to Grayscale Correctness ─────────────────────────


@pytest.mark.parametrize("shape", [(64, 64), (17, 23), (131, 77)])
def test_opencl_color_conversion_parity(cl_engine: OpenCLEngine, cpu_engine, shape):
    """Verify RGB to Grayscale against CPU scalar reference across non-square dimensions."""
    h, w = shape
    np.random.seed(42 + h + w)
    img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    gpu_gray, prof = cl_engine.rgb_to_gray(img)
    cpu_gray = cpu_engine.rgb_to_gray(img, mode="scalar")

    diff = np.abs(gpu_gray.astype(int) - cpu_gray.astype(int))
    max_ae = int(np.max(diff))
    mae = float(np.mean(diff))

    assert max_ae <= 1, f"MaxAE {max_ae} exceeds tolerance 1 LSB"
    assert mae <= 0.05, f"MAE {mae:.4f} exceeds tolerance 0.05 LSB"
    assert prof.kernel_time_ms > 0.0
    assert prof.end_to_end_ms > 0.0


# ── Test 3: Kernel 2 — Gamma Correction Correctness ──────────────────────────


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.2])
def test_opencl_gamma_correction_parity(cl_engine: OpenCLEngine, cpu_engine, gamma):
    """Verify Gamma Correction power-law against CPU scalar reference."""
    np.random.seed(101)
    img = np.random.randint(0, 256, (37, 43, 3), dtype=np.uint8)

    gpu_gamma, prof = cl_engine.gamma_correction(img, gamma=gamma)
    cpu_gamma = cpu_engine.gamma_correction(img, gamma=gamma, mode="scalar")

    diff = np.abs(gpu_gamma.astype(int) - cpu_gamma.astype(int))
    max_ae = int(np.max(diff))
    mae = float(np.mean(diff))

    assert max_ae <= 1, f"MaxAE {max_ae} exceeds tolerance 1 LSB for gamma={gamma}"
    assert mae <= 0.05, f"MAE {mae:.4f} exceeds tolerance 0.05 LSB"


# ── Test 4: Kernel 3 — Spatial Convolution Correctness ───────────────────────


@pytest.mark.parametrize(
    "kernel_size,sigma",
    [(3, 0.8), (5, 1.0), (7, 1.5)],
)
def test_opencl_gaussian_blur_parity(cl_engine: OpenCLEngine, cpu_engine, kernel_size, sigma):
    """Verify 2-pass separable Gaussian blur with border clamping against CPU reference."""
    np.random.seed(202)
    img = np.random.randint(0, 256, (33, 49, 3), dtype=np.uint8)

    gpu_blur, prof = cl_engine.gaussian_blur(img, kernel_size=kernel_size, sigma=sigma)
    cpu_blur = cpu_engine.gaussian_blur(img, kernel_size=kernel_size, sigma=sigma, mode="scalar")

    diff = np.abs(gpu_blur.astype(int) - cpu_blur.astype(int))
    max_ae = int(np.max(diff))
    mae = float(np.mean(diff))

    assert max_ae <= 1, f"MaxAE {max_ae} exceeds tolerance 1 LSB for k={kernel_size}"
    assert mae <= 0.05, f"MAE {mae:.4f} exceeds tolerance 0.05 LSB"


def test_opencl_sharpen_parity(cl_engine: OpenCLEngine, cpu_engine):
    """Verify 3x3 Laplacian sharpening against CPU scalar reference."""
    np.random.seed(303)
    img = np.random.randint(0, 256, (29, 31, 3), dtype=np.uint8)

    gpu_sharp, prof = cl_engine.sharpen(img)
    cpu_sharp = cpu_engine.sharpen(img, mode="scalar")

    diff = np.abs(gpu_sharp.astype(int) - cpu_sharp.astype(int))
    max_ae = int(np.max(diff))
    mae = float(np.mean(diff))

    assert max_ae <= 1, f"MaxAE {max_ae} exceeds tolerance 1 LSB for sharpening"
    assert mae <= 0.05, f"MAE {mae:.4f} exceeds tolerance 0.05 LSB"


# ── Test 5: Kernel 4 — Bilateral Filtering Correctness ───────────────────────


def test_opencl_bilateral_filter_parity(cl_engine: OpenCLEngine, cpu_engine):
    """Verify Bilateral filtering against CPU scalar reference on restrained test dimensions."""
    np.random.seed(404)
    img = np.random.randint(0, 256, (25, 27, 3), dtype=np.uint8)

    gpu_bila, prof = cl_engine.bilateral_filter(
        img, kernel_size=5, sigma_spatial=3.0, sigma_range=25.0
    )
    cpu_bila = cpu_engine.bilateral_filter(
        img, kernel_size=5, sigma_spatial=3.0, sigma_range=25.0, mode="scalar"
    )

    diff = np.abs(gpu_bila.astype(int) - cpu_bila.astype(int))
    max_ae = int(np.max(diff))
    mae = float(np.mean(diff))

    assert max_ae <= 2, f"MaxAE {max_ae} exceeds bilateral tolerance 2 LSB"
    assert mae <= 0.1, f"MAE {mae:.4f} exceeds bilateral tolerance 0.1 LSB"


# ── Test 6: Kernel 5 — CIEDE2000 Correctness ─────────────────────────────────


def test_opencl_ciede2000_parity(cl_engine: OpenCLEngine, cpu_engine):
    """
    Verify CIEDE2000 Delta E map and mean Delta E against CPU reference.
    Strictly verifies float Delta E values, NOT RGB pixel values.
    """
    np.random.seed(505)
    img1 = np.random.randint(0, 256, (23, 29, 3), dtype=np.uint8)
    # Generate perturbed secondary image
    img2 = np.clip(img1.astype(int) + np.random.randint(-15, 16, img1.shape), 0, 255).astype(np.uint8)

    gpu_demap, gpu_mde, prof = cl_engine.ciede2000_image(img1, img2)
    cpu_demap, cpu_mde = cpu_engine.ciede2000_image(img1, img2, mode="scalar")

    diff = np.abs(gpu_demap - cpu_demap)
    max_ae = float(np.max(diff))
    mae = float(np.mean(diff))
    mean_diff = abs(gpu_mde - cpu_mde)

    # Documented Delta E tolerances: MaxAE <= 0.05 dE, MAE <= 0.01 dE, MeanDiff <= 0.005 dE
    assert max_ae <= 0.05, f"MaxAE {max_ae:.4f} dE exceeds CIEDE2000 tolerance 0.05 dE"
    assert mae <= 0.01, f"MAE {mae:.4f} dE exceeds CIEDE2000 tolerance 0.01 dE"
    assert mean_diff <= 0.005, f"Mean error difference {mean_diff:.4f} dE exceeds 0.005 dE"


# ── Test 7: Kernel 6 — Gamut Mapping Correctness ─────────────────────────────


def test_opencl_gamut_mapping_clip_parity(cl_engine: OpenCLEngine, cpu_engine):
    """Verify direct sRGB gamut mapping clip (exact bitwise parity)."""
    np.random.seed(606)
    img = np.random.randint(0, 256, (24, 32, 3), dtype=np.uint8)

    gpu_clip, prof = cl_engine.gamut_mapping(img, method="clip")
    cpu_clip = cpu_engine.gamut_mapping(img, method="clip", mode="scalar")

    diff = np.abs(gpu_clip.astype(int) - cpu_clip.astype(int))
    max_ae = int(np.max(diff))
    assert max_ae == 0, f"Gamut clip divergence: MaxAE={max_ae} LSB"


def test_opencl_gamut_mapping_chroma_parity(cl_engine: OpenCLEngine, cpu_engine):
    """Verify perceptual CIELCh chroma compression against CPU reference."""
    np.random.seed(707)
    img = np.random.randint(0, 256, (21, 25, 3), dtype=np.uint8)

    gpu_chroma, prof = cl_engine.gamut_mapping(img, method="chroma_compression")
    cpu_chroma = cpu_engine.gamut_mapping(img, method="chroma_compression", mode="scalar")

    diff = np.abs(gpu_chroma.astype(int) - cpu_chroma.astype(int))
    max_ae = int(np.max(diff))
    mae = float(np.mean(diff))

    assert max_ae <= 2, f"Gamut chroma divergence: MaxAE={max_ae} LSB exceeds tolerance 2 LSB"
    assert mae <= 0.1, f"MAE {mae:.4f} exceeds tolerance 0.1 LSB"


# ── Test 8: Timing Independence & Boundary Verification ──────────────────────


def test_opencl_independent_timings(cl_engine: OpenCLEngine):
    """Verify H2D, Kernel, D2H, and E2E timings are independently captured."""
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    _, prof = cl_engine.rgb_to_gray(img)

    assert prof.h2d_time_ms >= 0.0, "H2D time must be non-negative"
    assert prof.kernel_time_ms >= 0.0, "Kernel time must be non-negative"
    assert prof.d2h_time_ms >= 0.0, "D2H time must be non-negative"
    assert prof.end_to_end_ms >= prof.kernel_time_ms, "E2E time must be >= kernel time"


# ── Test 9: Input Validation & Error Handling ────────────────────────────────


def test_opencl_parameter_validation(cl_engine: OpenCLEngine):
    """Verify proper exception handling on invalid inputs."""
    img = np.zeros((32, 32, 3), dtype=np.uint8)

    # Invalid gamma
    with pytest.raises(ValueError):
        cl_engine.gamma_correction(img, gamma=-1.0)

    # Even kernel size for convolution
    with pytest.raises(ValueError):
        cl_engine.gaussian_blur(img, kernel_size=4)

    # Negative sigma for bilateral filter
    with pytest.raises(ValueError):
        cl_engine.bilateral_filter(img, kernel_size=5, sigma_spatial=-1.0)

    # Dimension mismatch for CIEDE2000
    img_mismatch = np.zeros((32, 40, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        cl_engine.ciede2000_image(img, img_mismatch)
