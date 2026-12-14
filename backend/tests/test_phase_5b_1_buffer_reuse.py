import hashlib
import numpy as np
import pytest
from pathlib import Path

EXPECTED_DB_SHA256 = "57cfe99f028a06a01a1b7ce552c1c88e9e1bffb9b75d2063fc3887f3cc0a5ef4"
EXPECTED_DB_SIZE = 311296

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = BASE_DIR / "backend" / "pixelforge.db"


@pytest.fixture(scope="module")
def cl_engine():
    """Retrieve singleton OpenCL engine and ensure availability."""
    from app.services.opencl_engine import get_opencl_engine
    engine = get_opencl_engine()
    if not engine.is_available:
        pytest.skip(f"OpenCL hardware unavailable: {engine.unavailable_reason}")
    yield engine
    # Cleanup after test module finishes
    engine.cleanup_buffers()


def test_database_immutability():
    """Verify that pixelforge.db is 100% unaltered."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    data = DB_PATH.read_bytes()
    assert len(data) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(data)}"
    actual_hash = hashlib.sha256(data).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB SHA-256 mismatch: {actual_hash}"


def test_color_conversion_conventional_vs_persistent_parity(cl_engine):
    """Verify color conversion output equality between conventional and persistent buffer strategies."""
    cl_engine.cleanup_buffers()
    img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)

    # Conventional execution
    out_conv, prof_conv = cl_engine.rgb_to_gray(img, buffer_strategy="conventional")
    assert prof_conv.buffer_reused is False
    assert prof_conv.buf_alloc_time_ms >= 0.0

    # Persistent execution (cold run: alloc)
    out_pers_cold, prof_cold = cl_engine.rgb_to_gray(img, buffer_strategy="persistent")
    assert prof_cold.buffer_reused is False

    # Persistent execution (hot run: reuse)
    out_pers_hot, prof_hot = cl_engine.rgb_to_gray(img, buffer_strategy="persistent")
    assert prof_hot.buffer_reused is True
    assert prof_hot.reuse_lookup_time_ms >= 0.0

    # Numerical parity
    np.testing.assert_array_equal(out_conv, out_pers_cold)
    np.testing.assert_array_equal(out_conv, out_pers_hot)
    assert not np.isnan(out_pers_hot).any()


def test_all_six_kernels_parity_and_reuse(cl_engine):
    """Verify parity and buffer reuse across all six image processing kernels."""
    cl_engine.cleanup_buffers()
    h, w = 120, 160
    img1 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    img2 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    # 1. Gamma Correction
    out_c, _ = cl_engine.gamma_correction(img1, gamma=2.2, buffer_strategy="conventional")
    out_p1, pr1 = cl_engine.gamma_correction(img1, gamma=2.2, buffer_strategy="persistent")
    out_p2, pr2 = cl_engine.gamma_correction(img1, gamma=2.2, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c, out_p1)
    np.testing.assert_array_equal(out_c, out_p2)
    assert pr2.buffer_reused is True

    # 2. Gaussian Blur
    out_c, _ = cl_engine.gaussian_blur(img1, kernel_size=5, sigma=1.0, buffer_strategy="conventional")
    out_p1, pr1 = cl_engine.gaussian_blur(img1, kernel_size=5, sigma=1.0, buffer_strategy="persistent")
    out_p2, pr2 = cl_engine.gaussian_blur(img1, kernel_size=5, sigma=1.0, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c, out_p1)
    np.testing.assert_array_equal(out_c, out_p2)
    assert pr2.buffer_reused is True

    # 3. Sharpen
    out_c, _ = cl_engine.sharpen(img1, buffer_strategy="conventional")
    out_p1, pr1 = cl_engine.sharpen(img1, buffer_strategy="persistent")
    out_p2, pr2 = cl_engine.sharpen(img1, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c, out_p1)
    np.testing.assert_array_equal(out_c, out_p2)
    assert pr2.buffer_reused is True

    # 4. Bilateral Filter
    out_c, _ = cl_engine.bilateral_filter(img1, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="conventional")
    out_p1, pr1 = cl_engine.bilateral_filter(img1, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="persistent")
    out_p2, pr2 = cl_engine.bilateral_filter(img1, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c, out_p1)
    np.testing.assert_array_equal(out_c, out_p2)
    assert pr2.buffer_reused is True

    # 5. CIEDE2000
    map_c, mean_c, _ = cl_engine.ciede2000_image(img1, img2, buffer_strategy="conventional")
    map_p1, mean_p1, pr1 = cl_engine.ciede2000_image(img1, img2, buffer_strategy="persistent")
    map_p2, mean_p2, pr2 = cl_engine.ciede2000_image(img1, img2, buffer_strategy="persistent")
    np.testing.assert_allclose(map_c, map_p1, atol=1e-5)
    np.testing.assert_allclose(map_c, map_p2, atol=1e-5)
    assert abs(mean_c - mean_p2) < 1e-5
    assert pr2.buffer_reused is True

    # 6. Gamut Mapping (Chroma)
    out_c, _ = cl_engine.gamut_mapping(img1, method="chroma_compression", buffer_strategy="conventional")
    out_p1, pr1 = cl_engine.gamut_mapping(img1, method="chroma_compression", buffer_strategy="persistent")
    out_p2, pr2 = cl_engine.gamut_mapping(img1, method="chroma_compression", buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c, out_p1)
    np.testing.assert_array_equal(out_c, out_p2)
    assert pr2.buffer_reused is True


def test_buffer_resizing_on_increasing_and_decreasing_dimensions(cl_engine):
    """Verify capacity-based pooling when workload dimensions change dynamically."""
    cl_engine.cleanup_buffers()

    # Small image (64x64)
    img_small = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    out1, prof1 = cl_engine.rgb_to_gray(img_small, buffer_strategy="persistent")
    assert prof1.buffer_reused is False

    # Second run of small image (reuse)
    out2, prof2 = cl_engine.rgb_to_gray(img_small, buffer_strategy="persistent")
    assert prof2.buffer_reused is True
    np.testing.assert_array_equal(out1, out2)

    # Increasing dimensions (128x128) -> Requires larger buffer (resize/realloc)
    img_med = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    out_med, prof_med = cl_engine.rgb_to_gray(img_med, buffer_strategy="persistent")
    assert prof_med.buffer_reused is False  # Reallocated to accommodate 128x128
    assert out_med.shape == (128, 128)

    # Decreasing dimensions (64x64) -> Existing 128x128 buffer has sufficient capacity!
    out_small2, prof_small2 = cl_engine.rgb_to_gray(img_small, buffer_strategy="persistent")
    assert prof_small2.buffer_reused is True  # Reused larger capacity buffer
    assert out_small2.shape == (64, 64)
    np.testing.assert_array_equal(out1, out_small2)


def test_buffer_cleanup_and_reset(cl_engine):
    """Verify that cleanup_buffers resets pool and allows subsequent execution without error."""
    img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    cl_engine.rgb_to_gray(img, buffer_strategy="persistent")

    usage_before = cl_engine.get_buffer_memory_usage()
    assert usage_before["active_buffer_count"] > 0
    assert usage_before["current_pooled_bytes"] > 0

    # Trigger explicit cleanup
    cl_engine.cleanup_buffers()

    usage_after = cl_engine.get_buffer_memory_usage()
    assert usage_after["active_buffer_count"] == 0
    assert usage_after["current_pooled_bytes"] == 0

    # Ensure subsequent call re-allocates properly
    out, prof = cl_engine.rgb_to_gray(img, buffer_strategy="persistent")
    assert prof.buffer_reused is False
    assert out.shape == (64, 64)
