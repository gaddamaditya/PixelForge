"""
PixelForge Phase 5B.2.2: Timing Boundary Correction & Validation Test Suite
Verifies:
1. Database immutability (SHA-256 and byte size of pixelforge.db).
2. Decoupled timing instrumentation for host-backed OpenCL memory:
   - Kernel execution wait (kernel_wait_ms) is measured independently from buffer mapping (map_time_ms).
   - Host input staging (host_input_staging_ms) and host output copy (host_output_copy_ms) are measured explicitly.
   - Unmeasured / inapplicable transfer metrics (h2d_time_ms, d2h_time_ms) are None (not 0.0).
   - Residual latency is strictly non-negative (no double-counting of kernel execution).
3. Three-way numerical parity (conventional vs. persistent vs. host_backed) is fully preserved.
4. Scale-dependent timing consistency across synthetic (256x256), Kodak (768x512), and DIV2K (2040x1356).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pytest

try:
    import pyopencl as cl
    _PYOPENCL_AVAILABLE = True
except ImportError:
    cl = None
    _PYOPENCL_AVAILABLE = False

from app.services.opencl_engine import get_opencl_engine

EXPECTED_DB_SHA256 = "57cfe99f028a06a01a1b7ce552c1c88e9e1bffb9b75d2063fc3887f3cc0a5ef4"
EXPECTED_DB_SIZE = 311296

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = BASE_DIR / "backend" / "pixelforge.db"


@pytest.fixture(scope="module")
def cl_engine():
    """Retrieve singleton OpenCL engine and ensure availability."""
    engine = get_opencl_engine()
    if not engine.is_available:
        pytest.skip(f"OpenCL hardware unavailable: {engine.unavailable_reason}")
    yield engine
    engine.cleanup_buffers()


# ============================================================================
# 1. Database Immutability Check
# ============================================================================

def test_database_immutability():
    """Verify that pixelforge.db is completely unaltered by Phase 5B.2.2."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    data = DB_PATH.read_bytes()
    assert len(data) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(data)}"
    actual_hash = hashlib.sha256(data).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB SHA-256 mismatch: {actual_hash}"


# ============================================================================
# 2. Timing Boundary Decoupling & Null Semantics Verification
# ============================================================================

def test_host_backed_timing_boundaries_and_null_semantics(cl_engine):
    """
    Verify that in host_backed mode:
    - h2d_time_ms and d2h_time_ms are None (not 0.0).
    - kernel_wait_ms, map_time_ms, host_input_staging_ms, host_output_copy_ms are float > 0.
    - residual_time_ms >= 0.0.
    """
    cl_engine.cleanup_buffers()
    img = np.random.randint(0, 256, (512, 768, 3), dtype=np.uint8)

    _, prof = cl_engine.gaussian_blur(img, kernel_size=5, sigma=1.0, buffer_strategy="host_backed")

    # Verify unmeasured flags are None, not 0.0
    assert prof.h2d_time_ms is None, f"Expected h2d_time_ms to be None, got {prof.h2d_time_ms}"
    assert prof.d2h_time_ms is None, f"Expected d2h_time_ms to be None, got {prof.d2h_time_ms}"
    assert prof.sync_time_ms is None, f"Expected sync_time_ms to be None, got {prof.sync_time_ms}"

    # Verify separated timing boundaries
    assert prof.kernel_wait_ms is not None and prof.kernel_wait_ms > 0.0
    assert prof.map_time_ms is not None and prof.map_time_ms >= 0.0
    assert prof.host_input_staging_ms is not None and prof.host_input_staging_ms > 0.0
    assert prof.host_output_copy_ms is not None and prof.host_output_copy_ms > 0.0
    assert prof.unmap_time_ms is not None and prof.unmap_time_ms >= 0.0

    # Verify non-negative residual (no double counting)
    assert prof.residual_time_ms is not None
    assert prof.residual_time_ms >= 0.0, f"Residual time must be non-negative, got {prof.residual_time_ms}"

    # Verify accounting integrity: accounted <= end_to_end + delta
    accounted = (
        (prof.host_input_staging_ms or 0.0)
        + (prof.reuse_lookup_time_ms or 0.0)
        + (prof.buf_alloc_time_ms or 0.0)
        + (prof.host_alloc_time_ms or 0.0)
        + prof.kernel_wait_ms
        + prof.map_time_ms
        + prof.host_output_copy_ms
        + prof.unmap_time_ms
    )
    assert accounted <= prof.end_to_end_ms + 0.05, f"Accounted ({accounted}) exceeded e2e ({prof.end_to_end_ms})"


def test_conventional_and_persistent_timing_fields(cl_engine):
    """
    Verify that in conventional and persistent modes:
    - h2d_time_ms and d2h_time_ms are valid floats > 0.
    - host-backed specific fields are None.
    - residual_time_ms >= 0.0.
    """
    cl_engine.cleanup_buffers()
    img = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)

    # Conventional
    _, prof_c = cl_engine.gaussian_blur(img, kernel_size=5, sigma=1.0, buffer_strategy="conventional")
    assert prof_c.h2d_time_ms is not None and prof_c.h2d_time_ms > 0.0
    assert prof_c.d2h_time_ms is not None and prof_c.d2h_time_ms > 0.0
    assert prof_c.host_input_staging_ms is None
    assert prof_c.kernel_wait_ms is None
    assert prof_c.host_output_copy_ms is None
    assert prof_c.map_time_ms is None
    assert prof_c.unmap_time_ms is None
    assert prof_c.residual_time_ms is not None and prof_c.residual_time_ms >= 0.0

    # Persistent
    _, prof_p = cl_engine.gaussian_blur(img, kernel_size=5, sigma=1.0, buffer_strategy="persistent")
    assert prof_p.h2d_time_ms is not None and prof_p.h2d_time_ms > 0.0
    assert prof_p.d2h_time_ms is not None and prof_p.d2h_time_ms > 0.0
    assert prof_p.host_input_staging_ms is None
    assert prof_p.residual_time_ms is not None and prof_p.residual_time_ms >= 0.0


# ============================================================================
# 3. Three-Way Numerical Parity Check Across All 7 Operations
# ============================================================================

def test_three_way_numerical_parity_all_ops(cl_engine):
    """Ensure all 7 operations maintain exact numerical parity after timing fixes."""
    cl_engine.cleanup_buffers()
    h, w = 120, 160
    np.random.seed(12345)
    img1 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    img2 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    ops = [
        ("rgb_to_gray", lambda s: cl_engine.rgb_to_gray(img1, buffer_strategy=s)[0]),
        ("gamma_correction", lambda s: cl_engine.gamma_correction(img1, gamma=1.8, buffer_strategy=s)[0]),
        ("gaussian_blur", lambda s: cl_engine.gaussian_blur(img1, kernel_size=5, sigma=1.2, buffer_strategy=s)[0]),
        ("sharpen", lambda s: cl_engine.sharpen(img1, buffer_strategy=s)[0]),
        ("bilateral_filter", lambda s: cl_engine.bilateral_filter(img1, kernel_size=5, sigma_spatial=2.5, sigma_range=0.15, buffer_strategy=s)[0]),
        ("ciede2000", lambda s: cl_engine.ciede2000_image(img1, img2, buffer_strategy=s)[0]),
        ("gamut_chroma", lambda s: cl_engine.gamut_mapping(img1, method="chroma_compression", buffer_strategy=s)[0]),
        ("gamut_clip", lambda s: cl_engine.gamut_mapping(img1, method="clip", buffer_strategy=s)[0]),
    ]

    for op_name, fn in ops:
        res_c = fn("conventional")
        res_p = fn("persistent")
        res_h = fn("host_backed")

        if op_name == "ciede2000":
            np.testing.assert_allclose(res_c, res_p, atol=1e-5, err_msg=f"{op_name} persistent mismatch")
            np.testing.assert_allclose(res_c, res_h, atol=1e-5, err_msg=f"{op_name} host_backed mismatch")
        else:
            np.testing.assert_array_equal(res_c, res_p, err_msg=f"{op_name} persistent mismatch")
            np.testing.assert_array_equal(res_c, res_h, err_msg=f"{op_name} host_backed mismatch")


# ============================================================================
# 4. Multi-Scale Timing Integrity Check (Synthetic, Kodak, DIV2K)
# ============================================================================

@pytest.mark.parametrize("shape,op_name", [
    ((256, 256, 3), "gaussian_blur"),
    ((512, 768, 3), "bilateral_filter"),
    ((1356, 2040, 3), "gaussian_blur"),
])
def test_multiscale_timing_integrity(cl_engine, shape, op_name):
    """
    Verify across multiple scales that map_time_ms does NOT track kernel execution time
    and that residual_time_ms is strictly non-negative.
    """
    cl_engine.cleanup_buffers()
    img = np.random.randint(0, 256, shape, dtype=np.uint8)

    if op_name == "gaussian_blur":
        _, prof = cl_engine.gaussian_blur(img, kernel_size=5, sigma=1.0, buffer_strategy="host_backed")
    else:
        _, prof = cl_engine.bilateral_filter(img, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="host_backed")

    assert prof.residual_time_ms >= 0.0
    # Map time should be small buffer pointer/coherency map (< 5 ms even on DIV2K), not the whole kernel duration
    assert prof.map_time_ms < 15.0, f"Map time appears to block on kernel: {prof.map_time_ms} ms"
    assert prof.kernel_wait_ms > 0.0
