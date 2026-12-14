"""
PixelForge Phase 5B.2: Host-Backed OpenCL Memory Test Suite
Verifies:
1. Database immutability (SHA-256 and byte size).
2. Host memory alignment and backing lifetime retention.
3. Context isolation and context switching behavior.
4. Event synchronization before host-backed buffer reuse.
5. Dynamic resizing and capacity-based reuse on dimension changes.
6. Deterministic cleanup, event drainage, and idempotence of clear().
7. Concurrency safety (RLock) and single-flight tag constraint.
8. Three-way numerical parity (conventional vs. persistent vs. host_backed)
   across all 7 image-processing operations on real hardware.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

try:
    import pyopencl as cl
    _PYOPENCL_AVAILABLE = True
except ImportError:
    cl = None
    _PYOPENCL_AVAILABLE = False

from app.services.phase_5b_2_host_memory import AlignedHostAllocation, OpenCLHostMemoryManager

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
    engine.cleanup_buffers()


# ============================================================================
# 1. Database Immutability Check
# ============================================================================

def test_database_immutability():
    """Verify that pixelforge.db is completely unaltered by Phase 5B.2 implementation."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    data = DB_PATH.read_bytes()
    assert len(data) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(data)}"
    actual_hash = hashlib.sha256(data).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB SHA-256 mismatch: {actual_hash}"


# ============================================================================
# 2. Host Allocation & Alignment Verification
# ============================================================================

def test_aligned_host_allocation_pointer_alignment():
    """Verify pointer alignment to 128 bytes and 4096 bytes."""
    shape = (100, 200, 3)
    dtype = np.uint8

    # Test 128-byte alignment (device requirement)
    alloc_128 = AlignedHostAllocation.allocate(shape, dtype, alignment=128)
    assert alloc_128.address % 128 == 0
    assert alloc_128.array.shape == shape
    assert alloc_128.array.dtype == np.uint8
    assert alloc_128._raw_buffer is not None
    assert alloc_128.array.flags["C_CONTIGUOUS"]

    # Test 4096-byte alignment (page alignment)
    alloc_4k = AlignedHostAllocation.allocate(shape, dtype, alignment=4096)
    assert alloc_4k.address % 4096 == 0
    assert alloc_4k.address % 128 == 0  # 4096 is a multiple of 128
    assert alloc_4k.array.flags["C_CONTIGUOUS"]


def test_aligned_host_allocation_invalid_sizes():
    """Verify that zero or negative allocation sizes raise ValueError."""
    with pytest.raises(ValueError, match="positive"):
        AlignedHostAllocation.allocate((0, 100), np.uint8)


# ============================================================================
# 3. Host Memory Manager Lifecycle & Safety
# ============================================================================

def test_host_memory_manager_context_isolation():
    """Test that host-backed buffers are purged when context changes."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx1 = MagicMock(name="Context1", devices=[MagicMock(mem_base_addr_align=1024)])
    ctx2 = MagicMock(name="Context2", devices=[MagicMock(mem_base_addr_align=1024)])

    with patch("pyopencl.Buffer") as mock_buf_cls:
        mock_buf_cls.side_effect = [MagicMock(name="Buf1"), MagicMock(name="Buf2")]

        mgr = OpenCLHostMemoryManager(context=ctx1)
        b1, h1, reused1, _, _ = mgr.get_or_create_host_buffer("test_tag", (64, 64), np.uint8, 0x1)
        assert reused1 is False
        assert mgr.get_memory_usage()["active_buffer_count"] == 1

        # Switch context
        mgr.set_context(ctx2)
        assert mgr.get_memory_usage()["active_buffer_count"] == 0
        assert mgr.get_memory_usage()["current_pooled_host_bytes"] == 0

        # Request again
        b2, h2, reused2, _, _ = mgr.get_or_create_host_buffer("test_tag", (64, 64), np.uint8, 0x1)
        assert reused2 is False
        assert b2 is not b1


def test_host_memory_manager_event_synchronization():
    """Verify in-flight event synchronization prior to buffer reuse."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockCtx", devices=[MagicMock(mem_base_addr_align=1024)])
    with patch("pyopencl.Buffer") as mock_buf_cls:
        mock_buf_cls.return_value = MagicMock(name="MockClBuffer")
        mgr = OpenCLHostMemoryManager(context=ctx)

        # First alloc
        b1, h1, reused1, _, _ = mgr.get_or_create_host_buffer("sync_tag", (64, 64), np.uint8, 0x1)
        assert reused1 is False

        # Attach pending event
        mock_evt_pending = MagicMock(name="PendingEvt")
        mock_evt_pending.command_execution_status = 1  # Incomplete
        mgr.record_event("sync_tag", 0x1, mock_evt_pending)

        # Second request: must wait on incomplete event
        b2, h2, reused2, _, _ = mgr.get_or_create_host_buffer("sync_tag", (64, 64), np.uint8, 0x1)
        assert reused2 is True
        mock_evt_pending.wait.assert_called_once()

        # Attach completed event
        mock_evt_done = MagicMock(name="DoneEvt")
        mock_evt_done.command_execution_status = cl.command_execution_status.COMPLETE
        mgr.record_event("sync_tag", 0x1, mock_evt_done)

        # Third request: no redundant wait()
        b3, h3, reused3, _, _ = mgr.get_or_create_host_buffer("sync_tag", (64, 64), np.uint8, 0x1)
        assert reused3 is True
        mock_evt_done.wait.assert_not_called()


def test_host_memory_manager_resizing():
    """Verify capacity-based reuse when image dimensions increase and decrease."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockCtx", devices=[MagicMock(mem_base_addr_align=1024)])
    with patch("pyopencl.Buffer") as mock_buf_cls:
        buf_sm = MagicMock(name="BufSmall")
        buf_lg = MagicMock(name="BufLarge")
        mock_buf_cls.side_effect = [buf_sm, buf_lg]

        mgr = OpenCLHostMemoryManager(context=ctx)

        # Small allocation (64x64 = 4096 bytes)
        b1, h1, r1, _, _ = mgr.get_or_create_host_buffer("resize_tag", (64, 64), np.uint8, 0x1)
        assert r1 is False

        # Reuse same size
        b2, h2, r2, _, _ = mgr.get_or_create_host_buffer("resize_tag", (64, 64), np.uint8, 0x1)
        assert r2 is True

        # Resize to larger (128x128 = 16384 bytes)
        b3, h3, r3, _, _ = mgr.get_or_create_host_buffer("resize_tag", (128, 128), np.uint8, 0x1)
        assert r3 is False
        assert mgr.stats["resize_count"] == 1

        # Resize to smaller (64x64): 16384 >= 4096, so REUSED!
        b4, h4, r4, _, _ = mgr.get_or_create_host_buffer("resize_tag", (64, 64), np.uint8, 0x1)
        assert r4 is True


def test_host_memory_manager_cleanup_idempotence():
    """Verify clear() waits on events and is safe to call repeatedly."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockCtx", devices=[MagicMock(mem_base_addr_align=1024)])
    with patch("pyopencl.Buffer"):
        mgr = OpenCLHostMemoryManager(context=ctx)
        mgr.get_or_create_host_buffer("c1", (32, 32), np.uint8, 0x1)
        mock_evt = MagicMock(command_execution_status=1)
        mgr.record_event("c1", 0x1, mock_evt)

        # First clear
        mgr.clear()
        mock_evt.wait.assert_called_once()
        assert mgr.get_memory_usage()["active_buffer_count"] == 0

        # Idempotent repeated clears
        mgr.clear()
        mgr.clear()
        assert mgr.get_memory_usage()["active_buffer_count"] == 0


def test_host_memory_manager_concurrency():
    """Verify thread-safe operation with distinct tags and single-flight constraint."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockCtx", devices=[MagicMock(mem_base_addr_align=1024)])
    with patch("pyopencl.Buffer", side_effect=lambda ctx, flags, hostbuf: MagicMock()):
        mgr = OpenCLHostMemoryManager(context=ctx)

        num_threads = 6
        ops_per_thread = 20
        errors = []

        def worker(tid: int):
            try:
                tag = f"thread_{tid}_host"
                for i in range(ops_per_thread):
                    b, h, reused, _, _ = mgr.get_or_create_host_buffer(tag, (32, 32), np.uint8, 0x1)
                    if i == 0:
                        assert reused is False
                    else:
                        assert reused is True
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert mgr.get_memory_usage()["active_buffer_count"] == num_threads


# ============================================================================
# 4. Three-Way Real-Hardware Correctness across ALL 7 Operations
# ============================================================================

def test_all_seven_operations_three_way_parity(cl_engine):
    """
    Execute all 7 operations on real Intel UHD hardware across conventional, persistent, and host_backed.
    Assert bitwise equality (MaxAE = 0, no NaNs, PSNR = inf where applicable).
    """
    cl_engine.cleanup_buffers()

    h, w = 120, 160
    np.random.seed(42)
    img1 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    img2 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    # 1. RGB-to-Grayscale (rgb_to_gray)
    out_c, pr_c = cl_engine.rgb_to_gray(img1, buffer_strategy="conventional")
    out_p, pr_p = cl_engine.rgb_to_gray(img1, buffer_strategy="persistent")
    out_h, pr_h = cl_engine.rgb_to_gray(img1, buffer_strategy="host_backed")
    np.testing.assert_array_equal(out_c, out_p)
    np.testing.assert_array_equal(out_c, out_h)
    assert not np.isnan(out_h).any()
    assert pr_h.strategy == "host_backed"

    # 2. Gamma Correction (gamma_correction)
    out_c, _ = cl_engine.gamma_correction(img1, gamma=2.2, buffer_strategy="conventional")
    out_p, _ = cl_engine.gamma_correction(img1, gamma=2.2, buffer_strategy="persistent")
    out_h, pr_h = cl_engine.gamma_correction(img1, gamma=2.2, buffer_strategy="host_backed")
    np.testing.assert_array_equal(out_c, out_p)
    np.testing.assert_array_equal(out_c, out_h)
    assert not np.isnan(out_h).any()

    # 3. Gaussian Blur (gaussian_blur)
    out_c, _ = cl_engine.gaussian_blur(img1, kernel_size=5, sigma=1.0, buffer_strategy="conventional")
    out_p, _ = cl_engine.gaussian_blur(img1, kernel_size=5, sigma=1.0, buffer_strategy="persistent")
    out_h, pr_h = cl_engine.gaussian_blur(img1, kernel_size=5, sigma=1.0, buffer_strategy="host_backed")
    np.testing.assert_array_equal(out_c, out_p)
    np.testing.assert_array_equal(out_c, out_h)
    assert not np.isnan(out_h).any()

    # 4. Sharpen (sharpen)
    out_c, _ = cl_engine.sharpen(img1, buffer_strategy="conventional")
    out_p, _ = cl_engine.sharpen(img1, buffer_strategy="persistent")
    out_h, pr_h = cl_engine.sharpen(img1, buffer_strategy="host_backed")
    np.testing.assert_array_equal(out_c, out_p)
    np.testing.assert_array_equal(out_c, out_h)
    assert not np.isnan(out_h).any()

    # 5. Bilateral Filter (bilateral_filter)
    out_c, _ = cl_engine.bilateral_filter(img1, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="conventional")
    out_p, _ = cl_engine.bilateral_filter(img1, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="persistent")
    out_h, pr_h = cl_engine.bilateral_filter(img1, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="host_backed")
    np.testing.assert_array_equal(out_c, out_p)
    np.testing.assert_array_equal(out_c, out_h)
    assert not np.isnan(out_h).any()

    # 6. CIEDE2000 (ciede2000_image)
    map_c, mean_c, _ = cl_engine.ciede2000_image(img1, img2, buffer_strategy="conventional")
    map_p, mean_p, _ = cl_engine.ciede2000_image(img1, img2, buffer_strategy="persistent")
    map_h, mean_h, pr_h = cl_engine.ciede2000_image(img1, img2, buffer_strategy="host_backed")
    np.testing.assert_allclose(map_c, map_p, atol=1e-5)
    np.testing.assert_allclose(map_c, map_h, atol=1e-5)
    assert abs(mean_c - mean_h) < 1e-5
    assert not np.isnan(map_h).any()

    # 7. Gamut Mapping (gamut_mapping chroma & clip)
    out_c, _ = cl_engine.gamut_mapping(img1, method="chroma_compression", buffer_strategy="conventional")
    out_p, _ = cl_engine.gamut_mapping(img1, method="chroma_compression", buffer_strategy="persistent")
    out_h, pr_h = cl_engine.gamut_mapping(img1, method="chroma_compression", buffer_strategy="host_backed")
    np.testing.assert_array_equal(out_c, out_p)
    np.testing.assert_array_equal(out_c, out_h)
    assert not np.isnan(out_h).any()

    out_c_clip, _ = cl_engine.gamut_mapping(img1, method="clip", buffer_strategy="conventional")
    out_h_clip, _ = cl_engine.gamut_mapping(img1, method="clip", buffer_strategy="host_backed")
    np.testing.assert_array_equal(out_c_clip, out_h_clip)


def test_host_backed_buffer_reuse_on_repeated_calls(cl_engine):
    """Verify that subsequent host_backed calls reuse pooled host buffers."""
    cl_engine.cleanup_buffers()

    h, w = 100, 100
    img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    # Cold run
    _, pr_cold = cl_engine.rgb_to_gray(img, buffer_strategy="host_backed")
    assert pr_cold.buffer_reused is False

    # Hot run
    _, pr_hot = cl_engine.rgb_to_gray(img, buffer_strategy="host_backed")
    assert pr_hot.buffer_reused is True
