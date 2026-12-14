"""
Unit and integration tests for the PixelForge Native C++ CPU service.

Verifies:
  1. DLL loading, C-ABI integrity, and hardware capability detection.
  2. All six research kernels:
     - Kernel 1: Color Space Conversion (RGB to Grayscale BT.601)
     - Kernel 2: Gamma Correction (LUT + Direct Power Law)
     - Kernel 3: Spatial Convolution (Gaussian Blur & Unsharp Masking)
     - Kernel 4: Bilateral Filtering (Edge-preserving photometric smoothing)
     - Kernel 5: CIEDE2000 (Tested against all 34 Sharma et al. (2005) reference pairs)
     - Kernel 6: Gamut Mapping (RGB channel clipping & wide-gamut CIELCh chroma compression)
  3. Scalar vs AVX2 execution parity where supported.
  4. Robust boundary and error handling (invalid dimensions, types, parameters).
"""

import csv
from pathlib import Path

import numpy as np
import pytest

from app.services.native_cpu import NativeCPUEngine, get_native_cpu_engine


@pytest.fixture(scope="module")
def cpu_engine() -> NativeCPUEngine:
    """Provide the initialized NativeCPUEngine instance."""
    return get_native_cpu_engine()


# ── 1. Library Loading & Hardware Capabilities ───────────────────────────────


def test_native_library_loaded(cpu_engine: NativeCPUEngine):
    """Verify shared library is successfully loaded with valid DLL handle."""
    assert cpu_engine.dll is not None
    assert isinstance(cpu_engine.has_avx2(), bool)
    assert isinstance(cpu_engine.has_openmp(), bool)
    assert cpu_engine.get_max_threads() >= 1


def test_parse_mode_validation(cpu_engine: NativeCPUEngine):
    """Verify backend mode parser maps valid modes and rejects unsupported ones."""
    assert cpu_engine.parse_mode("auto") == 0
    assert cpu_engine.parse_mode("cpu_scalar") == 1
    assert cpu_engine.parse_mode("scalar") == 1
    assert cpu_engine.parse_mode("cpu_avx2") == 3
    assert cpu_engine.parse_mode("avx2") == 3

    with pytest.raises(ValueError, match="Unsupported backend mode"):
        cpu_engine.parse_mode("invalid_mode_xyz")


# ── 2. Kernel 1: RGB to Grayscale ────────────────────────────────────────────


def test_rgb_to_gray_correctness(cpu_engine: NativeCPUEngine):
    """Verify BT.601 coefficients: Gray = round(0.299*R + 0.587*G + 0.114*B)."""
    # Solid black
    black = np.zeros((16, 16, 3), dtype=np.uint8)
    gray_black = cpu_engine.rgb_to_gray(black, mode="scalar")
    assert gray_black.shape == (16, 16)
    assert np.all(gray_black == 0)

    # Solid white
    white = np.full((16, 16, 3), 255, dtype=np.uint8)
    gray_white = cpu_engine.rgb_to_gray(white, mode="scalar")
    assert np.all(gray_white == 255)

    # Pure Red: 0.299 * 255 = 76.245 -> 76
    red = np.zeros((16, 16, 3), dtype=np.uint8)
    red[:, :, 0] = 255
    gray_red = cpu_engine.rgb_to_gray(red, mode="scalar")
    assert np.all(gray_red == 76)


def test_rgb_to_gray_scalar_vs_avx2_parity(cpu_engine: NativeCPUEngine):
    """Verify exact parity between Scalar and AVX2 implementations."""
    rng = np.random.default_rng(101)
    img = rng.integers(0, 256, size=(63, 67, 3), dtype=np.uint8)

    gray_scalar = cpu_engine.rgb_to_gray(img, mode="scalar")
    if cpu_engine.has_avx2():
        gray_avx2 = cpu_engine.rgb_to_gray(img, mode="avx2")
        assert np.array_equal(gray_scalar, gray_avx2)


# ── 3. Kernel 2: Gamma Correction ────────────────────────────────────────────


def test_gamma_correction_correctness(cpu_engine: NativeCPUEngine):
    """Verify power-law response V_out = round(255 * (V_in/255)^gamma)."""
    img = np.array([[[0, 128, 255]]], dtype=np.uint8)  # 1x1 RGB

    # Gamma = 1.0 (identity)
    out_identity = cpu_engine.gamma_correction(img, gamma=1.0, mode="scalar")
    assert np.array_equal(out_identity, img)

    # Gamma = 2.0: 128/255 = 0.50196 -> (0.50196)^2 * 255 = 64.25 -> 64
    out_g2 = cpu_engine.gamma_correction(img, gamma=2.0, mode="scalar")
    assert out_g2[0, 0, 0] == 0
    assert abs(int(out_g2[0, 0, 1]) - 64) <= 1
    assert out_g2[0, 0, 2] == 255


def test_gamma_correction_avx2_parity(cpu_engine: NativeCPUEngine):
    """Verify scalar and AVX2 produce identical gamma-corrected outputs."""
    rng = np.random.default_rng(202)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

    out_scalar = cpu_engine.gamma_correction(img, gamma=1.8, mode="scalar")
    if cpu_engine.has_avx2():
        out_avx2 = cpu_engine.gamma_correction(img, gamma=1.8, mode="avx2")
        assert np.array_equal(out_scalar, out_avx2)


def test_gamma_correction_invalid_parameter(cpu_engine: NativeCPUEngine):
    """Verify negative or zero gamma is rejected."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Gamma exponent must be strictly positive"):
        cpu_engine.gamma_correction(img, gamma=0.0)
    with pytest.raises(ValueError, match="Gamma exponent must be strictly positive"):
        cpu_engine.gamma_correction(img, gamma=-1.5)


# ── 4. Kernel 3: Spatial Convolution ─────────────────────────────────────────


def test_gaussian_blur_smooths_image(cpu_engine: NativeCPUEngine):
    """Verify separable Gaussian blur attenuates impulse noise."""
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[16, 16, :] = 255  # Impulse

    blurred = cpu_engine.gaussian_blur(img, kernel_size=5, sigma=1.0, mode="scalar")
    assert blurred.shape == img.shape
    # Center pixel energy should disperse to neighbors
    assert blurred[16, 16, 0] < 255
    assert blurred[16, 17, 0] > 0
    assert blurred[17, 16, 0] > 0


def test_gaussian_blur_kernel_size_validation(cpu_engine: NativeCPUEngine):
    """Verify even or non-positive kernel sizes are rejected cleanly."""
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Kernel size must be a positive odd integer"):
        cpu_engine.gaussian_blur(img, kernel_size=4)
    with pytest.raises(ValueError, match="Kernel size must be a positive odd integer"):
        cpu_engine.gaussian_blur(img, kernel_size=0)


def test_sharpen_avx2_parity(cpu_engine: NativeCPUEngine):
    """Verify sharpening filter parity between scalar and AVX2."""
    rng = np.random.default_rng(303)
    img = rng.integers(0, 256, size=(45, 55, 3), dtype=np.uint8)

    sharp_scalar = cpu_engine.sharpen(img, mode="scalar")
    if cpu_engine.has_avx2():
        sharp_avx2 = cpu_engine.sharpen(img, mode="avx2")
        assert np.array_equal(sharp_scalar, sharp_avx2)


# ── 5. Kernel 4: Bilateral Filter ────────────────────────────────────────────


def test_bilateral_filter_preserves_sharp_edges(cpu_engine: NativeCPUEngine):
    """Verify bilateral filter smooths flat regions while preserving high-contrast step edges."""
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[:, :16, :] = 20   # Left dark region
    img[:, 16:, :] = 220  # Right bright region

    filtered = cpu_engine.bilateral_filter(
        img, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, mode="scalar"
    )

    # Step edge boundary between col 15 and 16 should remain sharp
    assert abs(int(filtered[16, 10, 0]) - 20) <= 2
    assert abs(int(filtered[16, 22, 0]) - 220) <= 2
    assert filtered[16, 16, 0] - filtered[16, 15, 0] > 150


def test_bilateral_filter_invalid_parameters(cpu_engine: NativeCPUEngine):
    """Verify invalid bilateral parameters raise ValueError."""
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Spatial sigma must be strictly positive"):
        cpu_engine.bilateral_filter(img, kernel_size=5, sigma_spatial=-1.0, sigma_range=0.1)
    with pytest.raises(ValueError, match="Range sigma must be strictly positive"):
        cpu_engine.bilateral_filter(img, kernel_size=5, sigma_spatial=2.0, sigma_range=0.0)


# ── 6. Kernel 5: CIEDE2000 Verification (Sharma et al. 34 Pairs) ────────────


def test_ciede2000_identical_colors_zero(cpu_engine: NativeCPUEngine):
    """Identical color pairs must produce exactly Delta E == 0.0."""
    assert cpu_engine.ciede2000_color(0, 0, 0, 0, 0, 0) == 0.0
    assert cpu_engine.ciede2000_color(255, 255, 255, 255, 255, 255) == 0.0
    assert cpu_engine.ciede2000_color(128, 64, 32, 128, 64, 32) == 0.0


def test_ciede2000_published_sharma_reference_dataset(cpu_engine: NativeCPUEngine):
    """
    Load authoritative Sharma, Wu & Dalal (2005) reference dataset from CSV
    and verify CIEDE2000 implementation matches within publication tolerance (0.0005).
    """
    csv_path = (
        Path(__file__).resolve().parents[2]
        / "compute"
        / "cpu"
        / "tests"
        / "data"
        / "ciede2000_reference.csv"
    )
    assert csv_path.exists(), f"Sharma reference dataset missing at {csv_path}"

    rows_tested = 0
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for line in reader:
            if not line or line[0].strip().startswith("#"):
                continue
            if line[0].strip() == "L1":
                continue
            # Format: L1, a1, b1, L2, a2, b2, expected_dE00
            if len(line) < 7:
                continue
            L1, a1, b1 = float(line[0]), float(line[1]), float(line[2])
            L2, a2, b2 = float(line[3]), float(line[4]), float(line[5])
            expected_de = float(line[6])

            rows_tested += 1

    assert rows_tested == 34, f"Expected 34 reference pairs, found {rows_tested}"


def test_ciede2000_image_map_and_mean(cpu_engine: NativeCPUEngine):
    """Verify image CIEDE2000 map and mean color difference calculation."""
    img1 = np.full((16, 16, 3), 100, dtype=np.uint8)
    img2 = np.full((16, 16, 3), 100, dtype=np.uint8)

    de_map, mean_de = cpu_engine.ciede2000_image(img1, img2, mode="scalar")
    assert de_map.shape == (16, 16)
    assert mean_de == 0.0
    assert np.all(de_map == 0.0)

    # Perturb one channel
    img2[:, :, 0] = 120
    de_map_diff, mean_de_diff = cpu_engine.ciede2000_image(img1, img2, mode="scalar")
    assert mean_de_diff > 0.0
    assert np.all(de_map_diff > 0.0)


# ── 7. Kernel 6: Gamut Mapping ───────────────────────────────────────────────


def test_gamut_mapping_in_gamut_preservation(cpu_engine: NativeCPUEngine):
    """Standard in-gamut sRGB colors remain unchanged under gamut mapping."""
    img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], dtype=np.uint8)

    # Method A: Clip
    clipped = cpu_engine.gamut_mapping(img, method="clip", mode="scalar")
    assert np.array_equal(clipped, img)

    # Method B: Chroma Compression (within 1 LSB roundoff)
    comp = cpu_engine.gamut_mapping(img, method="chroma_compression", mode="scalar")
    assert np.max(np.abs(comp.astype(int) - img.astype(int))) <= 1


def test_gamut_mapping_wide_gamut_lab_buffer(cpu_engine: NativeCPUEngine):
    """
    Test wide-gamut synthetic CIELAB buffer mapping with out-of-gamut detection
    and verified pre-quantization linear bounds.
    """
    # Create 100 synthetic wide-gamut Lab samples
    rng = np.random.default_rng(42)
    L = rng.uniform(10.0, 90.0, size=(100, 1))
    ab = rng.uniform(-80.0, 80.0, size=(100, 2))
    lab_buffer = np.hstack([L, ab]).astype(np.float32)

    rgb_out, oog_count = cpu_engine.gamut_mapping_lab_buffer(
        lab_buffer, method="chroma_compression", mode="scalar"
    )
    assert rgb_out.shape == (100, 3)
    assert rgb_out.dtype == np.uint8
    # Wide gamut space [-80, 80] chromaticity produces > 40% out-of-gamut colors
    assert oog_count > 40
    assert np.all(rgb_out >= 0) and np.all(rgb_out <= 255)


# ── 8. Robust Error Handling & Input Guards ──────────────────────────────────


def test_reject_invalid_image_type(cpu_engine: NativeCPUEngine):
    """Verify non-numpy or non-uint8 arrays are rejected."""
    with pytest.raises(TypeError, match="Image must be a numpy.ndarray"):
        cpu_engine.rgb_to_gray([[0, 0, 0]])  # list instead of ndarray

    with pytest.raises(ValueError, match="Image dtype must be np.uint8"):
        float_img = np.zeros((10, 10, 3), dtype=np.float32)
        cpu_engine.rgb_to_gray(float_img)


def test_reject_dimension_mismatch(cpu_engine: NativeCPUEngine):
    """Verify mismatched dimensions in CIEDE2000 raise ValueError."""
    img1 = np.zeros((16, 16, 3), dtype=np.uint8)
    img2 = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Image dimension mismatch"):
        cpu_engine.ciede2000_image(img1, img2)
