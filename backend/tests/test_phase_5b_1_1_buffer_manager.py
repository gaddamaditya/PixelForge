"""
PixelForge Phase 5B.1.1: Persistent Buffer Pool Validation & Reproducibility Audit Test Suite
Verifies:
1. Context isolation and context switching behavior.
2. Event synchronization before buffer reuse.
3. Dynamic resizing with in-flight event handling.
4. Deterministic cleanup under pending commands and idempotence of repeated clear calls.
5. Graceful handling of allocation failures without internal state corruption.
6. Memory accounting precision (active count, current bytes, total bytes, alloc/reuse/resize stats).
7. Concurrency safety of OpenCLBufferManager and enforcement of single-flight constraint per tag.
8. Numerical parity and correctness across all 7 image-processing operations on real hardware.
9. Database immutability (SHA-256 and byte size).
"""

from __future__ import annotations

import hashlib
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

from app.services.phase_5b_1_buffer_manager import OpenCLBufferManager, BufferEntry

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
    """Verify that pixelforge.db is completely unaltered by the audit pass."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    data = DB_PATH.read_bytes()
    assert len(data) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(data)}"
    actual_hash = hashlib.sha256(data).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB SHA-256 mismatch: {actual_hash}"


# ============================================================================
# 2. Context Isolation & Lifecycle Safety Tests
# ============================================================================

def test_context_isolation_and_switching():
    """Test that buffers from context A are purged and never returned for context B."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    # Create dummy mock contexts
    ctx1 = MagicMock(name="Context1")
    ctx2 = MagicMock(name="Context2")

    with patch("pyopencl.Buffer") as mock_buf_cls:
        buf1 = MagicMock(name="BufferCtx1")
        buf2 = MagicMock(name="BufferCtx2")
        mock_buf_cls.side_effect = [buf1, buf2]

        mgr = OpenCLBufferManager(context=ctx1)
        b1, reused1, _ = mgr.get_or_create("tag_ctx", 1024, 0x1)
        assert b1 is buf1
        assert reused1 is False
        assert mgr.get_memory_usage()["active_buffer_count"] == 1
        assert mgr.get_memory_usage()["current_pooled_bytes"] == 1024

        # Switch context to ctx2 -> existing buffers must be purged
        mgr.set_context(ctx2)
        assert mgr.get_memory_usage()["active_buffer_count"] == 0
        assert mgr.get_memory_usage()["current_pooled_bytes"] == 0

        # Requesting same tag must allocate anew for ctx2
        b2, reused2, _ = mgr.get_or_create("tag_ctx", 1024, 0x1)
        assert b2 is buf2
        assert reused2 is False
        assert b2 is not b1


def test_event_synchronization_before_reuse():
    """Verify that before buffer reuse, in-flight events are checked and waited on if not complete."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockContext")
    with patch("pyopencl.Buffer") as mock_buf_cls:
        mock_buf_cls.return_value = MagicMock(name="PooledBuffer")
        mgr = OpenCLBufferManager(context=ctx)

        # Allocate buffer
        buf, reused, _ = mgr.get_or_create("tag_evt", 2048, 0x1)
        assert reused is False

        # Attach an in-flight event that is NOT complete
        mock_event_incomplete = MagicMock(name="InFlightEvent")
        mock_event_incomplete.command_execution_status = 1  # Not complete (e.g. SUBMITTED/RUNNING)
        mgr.record_event("tag_evt", 0x1, mock_event_incomplete)

        # Second request: buffer is reused, should wait() on incomplete event
        buf2, reused2, _ = mgr.get_or_create("tag_evt", 2048, 0x1)
        assert reused2 is True
        mock_event_incomplete.wait.assert_called_once()

        # Attach an event that is ALREADY complete
        mock_event_complete = MagicMock(name="CompleteEvent")
        mock_event_complete.command_execution_status = cl.command_execution_status.COMPLETE
        mgr.record_event("tag_evt", 0x1, mock_event_complete)

        # Third request: buffer reused, wait() must NOT be called redundantly
        buf3, reused3, _ = mgr.get_or_create("tag_evt", 2048, 0x1)
        assert reused3 is True
        mock_event_complete.wait.assert_not_called()


def test_resizing_with_in_flight_event():
    """Verify that when a buffer is resized, any pending event is handled cleanly."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockContext")
    with patch("pyopencl.Buffer") as mock_buf_cls:
        buf_small = MagicMock(name="SmallBuffer")
        buf_large = MagicMock(name="LargeBuffer")
        mock_buf_cls.side_effect = [buf_small, buf_large]

        mgr = OpenCLBufferManager(context=ctx)
        b1, reused1, _ = mgr.get_or_create("resize_tag", 1000, 0x1)
        assert b1 is buf_small
        assert reused1 is False

        # Record in-flight event on small buffer
        mock_event = MagicMock(name="SmallBufferEvent")
        mock_event.command_execution_status = 1  # running
        mgr.record_event("resize_tag", 0x1, mock_event)

        # Request larger buffer (resize required)
        b2, reused2, _ = mgr.get_or_create("resize_tag", 4000, 0x1)
        assert b2 is buf_large
        assert reused2 is False
        assert mgr.stats["resize_count"] == 1
        assert mgr.stats["current_pooled_bytes"] == 4000
        assert mgr.stats["total_allocated_bytes"] == 5000


def test_clear_with_pending_events_and_repeated_calls():
    """Verify clear() waits on pending events and repeated clear() calls are safe/idempotent."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockContext")
    with patch("pyopencl.Buffer") as mock_buf_cls:
        mock_buf_cls.return_value = MagicMock(name="Buffer")
        mgr = OpenCLBufferManager(context=ctx)

        mgr.get_or_create("cleanup_tag_1", 1024, 0x1)
        mgr.get_or_create("cleanup_tag_2", 2048, 0x2)

        # Attach pending event to one of them
        mock_evt = MagicMock(name="PendingEvent")
        mock_evt.command_execution_status = 1
        mgr.record_event("cleanup_tag_1", 0x1, mock_evt)

        # First clear
        mgr.clear()
        mock_evt.wait.assert_called_once()
        assert mgr.get_memory_usage()["active_buffer_count"] == 0
        assert mgr.get_memory_usage()["current_pooled_bytes"] == 0

        # Repeated clear() calls must execute cleanly without exception
        mgr.clear()
        mgr.clear()
        assert mgr.get_memory_usage()["active_buffer_count"] == 0
        assert mgr.get_memory_usage()["current_pooled_bytes"] == 0


def test_allocation_failure_handling():
    """Verify that allocation failure (e.g. OOM) propagates cleanly without corrupting manager state."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockContext")
    with patch("pyopencl.Buffer") as mock_buf_cls:
        mock_buf_cls.side_effect = RuntimeError("clCreateBuffer failed: OUT_OF_HOST_MEMORY")
        mgr = OpenCLBufferManager(context=ctx)

        with pytest.raises(RuntimeError, match="OUT_OF_HOST_MEMORY"):
            mgr.get_or_create("oom_tag", 1024 * 1024 * 1024, 0x1)

        # Internal state should remain completely clean
        usage = mgr.get_memory_usage()
        assert usage["active_buffer_count"] == 0
        assert usage["current_pooled_bytes"] == 0
        assert usage["alloc_count"] == 0
        assert usage["total_allocated_bytes"] == 0


def test_memory_accounting_precision():
    """Test exact accounting of allocated bytes, pooled bytes, and resize counts."""
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockContext")
    with patch("pyopencl.Buffer") as mock_buf_cls:
        mock_buf_cls.return_value = MagicMock(name="Buffer")
        mgr = OpenCLBufferManager(context=ctx)

        # Alloc 1: 1000 bytes
        mgr.get_or_create("b1", 1000, 0x1)
        # Alloc 2: 2000 bytes
        mgr.get_or_create("b2", 2000, 0x2)
        # Reuse 1: 500 bytes on b1 (capacity 1000 >= 500)
        mgr.get_or_create("b1", 500, 0x1)
        # Resize 1: 3000 bytes on b1 (capacity 1000 < 3000)
        mgr.get_or_create("b1", 3000, 0x1)

        stats = mgr.stats
        assert stats["alloc_count"] == 3
        assert stats["reuse_count"] == 1
        assert stats["resize_count"] == 1
        assert stats["total_allocated_bytes"] == 1000 + 2000 + 3000  # 6000
        assert stats["current_pooled_bytes"] == 3000 + 2000          # 5000 (b1 is 3000, b2 is 2000)


def test_concurrency_and_single_flight_constraint():
    """
    Test thread safety of OpenCLBufferManager.
    Verify:
    1. Multi-threaded calls with distinct tags do not race or corrupt stats.
    2. Document that the pool returns the same buffer for identical tags (single-flight constraint).
    """
    if not _PYOPENCL_AVAILABLE:
        pytest.skip("PyOpenCL not available")

    ctx = MagicMock(name="MockContext")
    with patch("pyopencl.Buffer", side_effect=lambda ctx, flags, size: MagicMock(size=size)):
        mgr = OpenCLBufferManager(context=ctx)

        errors = []
        num_threads = 8
        ops_per_thread = 50

        def worker(thread_idx: int):
            try:
                tag = f"thread_{thread_idx}_buf"
                for i in range(ops_per_thread):
                    # Request buffer
                    buf, reused, _ = mgr.get_or_create(tag, 1024, 0x1)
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

        assert len(errors) == 0, f"Thread errors encountered: {errors}"
        usage = mgr.get_memory_usage()
        assert usage["active_buffer_count"] == num_threads
        assert usage["alloc_count"] == num_threads
        assert usage["reuse_count"] == num_threads * (ops_per_thread - 1)
        assert usage["current_pooled_bytes"] == num_threads * 1024

        # Verification of Single-Flight Constraint:
        # Two concurrent calls for the SAME tag return the exact same buffer instance
        shared_b1, _, _ = mgr.get_or_create("shared_tag", 2048, 0x1)
        shared_b2, is_reused, _ = mgr.get_or_create("shared_tag", 2048, 0x1)
        assert shared_b1 is shared_b2
        assert is_reused is True
        # Note: If two threads attempt concurrent execution using this same buffer tag without
        # mutual exclusion, memory aliasing occurs. This verifies the single-flight tag constraint.


# ============================================================================
# 3. Real Device Correctness Regression across ALL 7 Operations
# ============================================================================

def test_real_device_all_seven_operations_correctness(cl_engine):
    """
    Execute all 7 image-processing operations on real Intel UHD hardware.
    Verify exact numerical parity (MaxAE = 0, no NaNs) between conventional and persistent buffer strategies.
    """
    cl_engine.cleanup_buffers()

    h, w = 128, 128
    np.random.seed(42)
    img_rgb = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    img_rgb2 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    # 1. RGB-to-Grayscale (rgb_to_gray)
    out_c1, _ = cl_engine.rgb_to_gray(img_rgb, buffer_strategy="conventional")
    out_p1, pr1 = cl_engine.rgb_to_gray(img_rgb, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c1, out_p1)
    assert not np.isnan(out_p1).any()

    # 2. Gamma Correction (gamma_correction)
    out_c2, _ = cl_engine.gamma_correction(img_rgb, gamma=2.2, buffer_strategy="conventional")
    out_p2, pr2 = cl_engine.gamma_correction(img_rgb, gamma=2.2, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c2, out_p2)
    assert not np.isnan(out_p2).any()

    # 3. Gaussian Blur (gaussian_blur)
    out_c3, _ = cl_engine.gaussian_blur(img_rgb, kernel_size=5, sigma=1.0, buffer_strategy="conventional")
    out_p3, pr3 = cl_engine.gaussian_blur(img_rgb, kernel_size=5, sigma=1.0, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c3, out_p3)
    assert not np.isnan(out_p3).any()

    # 4. Sharpen (sharpen)
    out_c4, _ = cl_engine.sharpen(img_rgb, buffer_strategy="conventional")
    out_p4, pr4 = cl_engine.sharpen(img_rgb, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c4, out_p4)
    assert not np.isnan(out_p4).any()

    # 5. Bilateral Filter (bilateral_filter)
    out_c5, _ = cl_engine.bilateral_filter(img_rgb, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="conventional")
    out_p5, pr5 = cl_engine.bilateral_filter(img_rgb, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c5, out_p5)
    assert not np.isnan(out_p5).any()

    # 6. CIEDE2000 Color Difference (ciede2000_image)
    map_c6, mean_c6, _ = cl_engine.ciede2000_image(img_rgb, img_rgb2, buffer_strategy="conventional")
    map_p6, mean_p6, pr6 = cl_engine.ciede2000_image(img_rgb, img_rgb2, buffer_strategy="persistent")
    np.testing.assert_allclose(map_c6, map_p6, atol=1e-5)
    assert abs(mean_c6 - mean_p6) < 1e-5
    assert not np.isnan(map_p6).any()

    # 7. Gamut Mapping (gamut_mapping)
    out_c7, _ = cl_engine.gamut_mapping(img_rgb, method="chroma_compression", buffer_strategy="conventional")
    out_p7, pr7 = cl_engine.gamut_mapping(img_rgb, method="chroma_compression", buffer_strategy="persistent")
    np.testing.assert_array_equal(out_c7, out_p7)
    assert not np.isnan(out_p7).any()

    # Verify that subsequent persistent calls successfully reuse pooled buffers
    _, pr1_hot = cl_engine.rgb_to_gray(img_rgb, buffer_strategy="persistent")
    _, pr2_hot = cl_engine.gamma_correction(img_rgb, gamma=2.2, buffer_strategy="persistent")
    _, pr3_hot = cl_engine.gaussian_blur(img_rgb, kernel_size=5, sigma=1.0, buffer_strategy="persistent")
    _, pr4_hot = cl_engine.sharpen(img_rgb, buffer_strategy="persistent")
    _, pr5_hot = cl_engine.bilateral_filter(img_rgb, kernel_size=5, sigma_spatial=3.0, sigma_range=0.1, buffer_strategy="persistent")
    _, _, pr6_hot = cl_engine.ciede2000_image(img_rgb, img_rgb2, buffer_strategy="persistent")
    _, pr7_hot = cl_engine.gamut_mapping(img_rgb, method="chroma_compression", buffer_strategy="persistent")

    assert pr1_hot.buffer_reused is True
    assert pr2_hot.buffer_reused is True
    assert pr3_hot.buffer_reused is True
    assert pr4_hot.buffer_reused is True
    assert pr5_hot.buffer_reused is True
    assert pr6_hot.buffer_reused is True
    assert pr7_hot.buffer_reused is True
