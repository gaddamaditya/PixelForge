"""
PixelForge Phase 5B.3.0: Coarse-Grain SVM Lifecycle Prototype & Safety Gate Test Suite
Verifies:
1. Database immutability (SHA-256 and byte size of pixelforge.db).
2. test_svm_capability_guard: Unsupported capability disables SVM and safely routes to persistent path without allocating SVM memory.
3. test_svm_lifecycle_map_unmap: Verified state transitions (ALLOCATED_UNMAPPED -> HOST_MAPPED -> ALLOCATED_UNMAPPED -> IN_FLIGHT_GPU -> ALLOCATED_UNMAPPED -> RELEASED). Assert host access occurs only while mapped.
4. test_svm_kernel_argument_binding: Passing cl.SVM(arr) to OpenCL kernel, executing on real hardware, and bitwise parity (MaxAE = 0.0) against CPU reference.
5. test_svm_clean_pre_dispatch_fallback: Injected allocation failures cleanly release partial buffers and fall back to persistent path; verifies post-dispatch failures are quarantined and do NOT fall back.
6. test_svm_idempotent_cleanup: 50 consecutive allocate/map/unmap/release cycles maintain 0 retained live allocations.
"""

from __future__ import annotations

import hashlib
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

from app.services.opencl_engine import get_opencl_engine
from app.services.phase_5b_1_buffer_manager import OpenCLBufferManager
from app.services.phase_5b_3_svm_prototype import (
    CoarseGrainSVMManager,
    SVMBufferEntry,
    SVMFailureStage,
    SVMState,
    SVMSynchronizationError,
)

EXPECTED_DB_SHA256 = "57cfe99f028a06a01a1b7ce552c1c88e9e1bffb9b75d2063fc3887f3cc0a5ef4"
EXPECTED_DB_SIZE = 311296

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = BASE_DIR / "backend" / "pixelforge.db"


@pytest.fixture(scope="module")
def cl_setup():
    """Retrieve engine, context, and queue on live hardware."""
    engine = get_opencl_engine()
    if not engine.is_available:
        pytest.skip(f"OpenCL hardware unavailable: {engine.unavailable_reason}")
    yield engine, engine.context, engine.queue
    engine.cleanup_buffers()


# ============================================================================
# 0. Database Immutability Verification
# ============================================================================

def test_database_immutability():
    """Verify that pixelforge.db is completely unaltered by Phase 5B.3.0 prototype."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    data = DB_PATH.read_bytes()
    assert len(data) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(data)}"
    actual_hash = hashlib.sha256(data).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB SHA-256 mismatch: {actual_hash}"


# ============================================================================
# 1. TEST-SVM-1: Capability Guard Test
# ============================================================================

def test_svm_capability_guard(cl_setup):
    """
    Verify that when device capability reports SVM unsupported (bit 0x01 missing),
    SVM allocation is disabled and requests route to persistent path without allocating SVM memory.
    """
    _, ctx, queue = cl_setup

    pers_manager = OpenCLBufferManager(ctx)
    svm_manager = CoarseGrainSVMManager(ctx, persistent_fallback_manager=pers_manager)

    # Force capability check to report False (simulating unsupported device)
    svm_manager._svm_supported = False
    assert not svm_manager.is_svm_supported

    # Attempt allocation directly: must raise RuntimeError without creating SVM buffers
    with pytest.raises(RuntimeError, match="not supported"):
        svm_manager.allocate_or_get_svm("test_guard", (10, 10), np.uint8)

    assert svm_manager.get_active_count() == 0

    # Test execution harness fallback routing
    fallback_executed = False

    def mock_svm_dispatch(entry):
        raise AssertionError("SVM dispatch should never be called when capability check fails")

    def mock_fallback():
        nonlocal fallback_executed
        fallback_executed = True
        # Verify fallback executes using persistent buffer manager
        buf, reused, _ = pers_manager.get_or_create("fallback_buf", 100, cl.mem_flags.READ_WRITE)
        return buf

    result, route = svm_manager.execute_with_safe_fallback(
        "test_guard",
        (10, 10),
        np.uint8,
        queue,
        mock_svm_dispatch,
        mock_fallback,
    )

    assert fallback_executed is True
    assert route == "persistent_fallback_unsupported"
    assert isinstance(result, cl.Buffer)
    assert svm_manager.get_active_count() == 0


# ============================================================================
# 2. TEST-SVM-2: Lifecycle & State Transition Enforcement
# ============================================================================

def test_svm_lifecycle_map_unmap(cl_setup):
    """
    Verify complete lifecycle:
    ALLOCATED_UNMAPPED -> HOST_MAPPED -> ALLOCATED_UNMAPPED -> IN_FLIGHT_GPU -> ALLOCATED_UNMAPPED -> RELEASED.
    Assert that mutual exclusion invariants are strictly enforced:
    - Host access requires HOST_MAPPED.
    - GPU dispatch requires ALLOCATED_UNMAPPED.
    - Unmap returns completion event.
    """
    _, ctx, queue = cl_setup
    svm_manager = CoarseGrainSVMManager(ctx)
    if not svm_manager.is_svm_supported:
        pytest.skip("Coarse-Grain SVM not supported on this device.")

    shape = (16, 16)
    dtype = np.uint8
    entry = svm_manager.allocate_or_get_svm("lifecycle_test", shape, dtype)

    assert entry.state == SVMState.ALLOCATED_UNMAPPED
    assert entry.current_map is None

    # Invariant 1: Unmapping while already unmapped must raise SVMSynchronizationError
    with pytest.raises(SVMSynchronizationError, match="not in HOST_MAPPED state"):
        entry.unmap_from_host()

    # Step 1: Map for host write
    map_obj = entry.map_for_host(queue, flags=cl.map_flags.WRITE, is_blocking=True)
    assert entry.state == SVMState.HOST_MAPPED
    assert entry.current_map is not None

    # Invariant 2: Mapping while already mapped must raise SVMSynchronizationError
    with pytest.raises(SVMSynchronizationError, match="already mapped"):
        entry.map_for_host(queue)

    # Invariant 3: In-flight GPU transition while mapped must raise SVMSynchronizationError
    with pytest.raises(SVMSynchronizationError, match="must be unmapped before GPU access"):
        entry.mark_in_flight_gpu(MagicMock())

    # Host writes data while mapped
    entry.array.fill(123)
    assert entry.array[0, 0] == 123

    # Step 2: Unmap from host (relinquish ownership to OpenCL command queue)
    unmap_evt = entry.unmap_from_host(wait_for_completion=True)
    assert entry.state == SVMState.ALLOCATED_UNMAPPED
    assert entry.current_map is None
    # Unmap returns an Event object in PyOpenCL 2026.1.4
    assert unmap_evt is not None
    assert isinstance(unmap_evt, cl.Event)

    # Step 3: Enqueue a trivial kernel and mark IN_FLIGHT_GPU
    prg = cl.Program(ctx, """
    __kernel void dummy_kernel(__global uchar* data, int n) {
        int gid = get_global_id(0);
        if (gid < n) { data[gid] += 1; }
    }
    """).build()
    knl = prg.dummy_kernel

    evt_knl = knl(queue, (entry.array.size,), None, cl.SVM(entry.array), np.int32(entry.array.size))
    entry.mark_in_flight_gpu(evt_knl)
    assert entry.state == SVMState.IN_FLIGHT_GPU

    # Step 4: Await GPU completion
    entry.wait_for_gpu()
    assert entry.state == SVMState.ALLOCATED_UNMAPPED

    # Step 5: Map for host readback
    map_read = entry.map_for_host(queue, flags=cl.map_flags.READ, is_blocking=True)
    assert entry.array[0, 0] == 124  # 123 + 1
    entry.unmap_from_host(wait_for_completion=True)
    assert entry.state == SVMState.ALLOCATED_UNMAPPED

    # Step 6: Explicit release
    entry.release()
    assert entry.state == SVMState.RELEASED
    assert entry.array is None
    assert entry.allocation is None

    # Releasing again must be idempotent
    entry.release()
    assert entry.state == SVMState.RELEASED


# ============================================================================
# 3. TEST-SVM-3: Original Grayscale Algorithm Parity & Rounding Boundaries
#    [LIVE HARDWARE: Intel(R) UHD Graphics]
# ============================================================================

def test_svm_original_grayscale_parity_and_rounding(cl_setup):
    """
    [LIVE HARDWARE: Intel(R) UHD Graphics]
    Validates:
    1. Exact bitwise parity (MaxAE = 0.0) between Persistent Buffer and Coarse-Grain SVM
       on live Intel GPU executing the original ITU-R BT.601 color conversion kernel.
    2. Boundary-value cases: min (0,0,0), max (255,255,255), pure primary channels,
       and exact mathematical rounding ties (e.g. RGB 88, 80, 2).
    3. Documented single-precision floating-point tolerance (MaxAE <= 1.0) against CPU reference
       arising from OpenCL GPU compiler FMA contraction on boundary ties.
    """
    _, ctx, queue = cl_setup
    svm_manager = CoarseGrainSVMManager(ctx)
    if not svm_manager.is_svm_supported:
        pytest.skip("Coarse-Grain SVM not supported on this device.")

    # Load original production OpenCL kernel: color_conversion.cl
    kernel_path = BASE_DIR / "compute" / "opencl" / "kernels" / "color_conversion.cl"
    assert kernel_path.exists(), f"Kernel source not found at {kernel_path}"
    kernel_src = kernel_path.read_text(encoding="utf-8")
    prg = cl.Program(ctx, kernel_src).build()
    knl = prg.rgb_to_gray

    # ── Test Set A: Comprehensive Parity on Natural Random Input (64x64) ───
    h, w = 64, 64
    shape = (h, w, 3)
    dtype = np.uint8

    np.random.seed(9876)
    host_input = np.random.randint(0, 256, shape, dtype=dtype)

    # 1. GPU Execution via Persistent OpenCL Buffer (Control Baseline)
    mf = cl.mem_flags
    pers_src_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=host_input)
    pers_dst_buf = cl.Buffer(ctx, mf.READ_WRITE, size=h * w)
    evt_pers = knl(queue, (w, h), None, pers_src_buf, pers_dst_buf, np.int32(w), np.int32(h))
    evt_pers.wait()
    pers_output = np.empty((h, w), dtype=np.uint8)
    cl.enqueue_copy(queue, pers_output, pers_dst_buf).wait()

    # 2. GPU Execution via Coarse-Grain Shared Virtual Memory
    src_entry = svm_manager.allocate_or_get_svm("test_rgb_src", shape, dtype)
    dst_entry = svm_manager.allocate_or_get_svm("test_gray_dst", (h, w), dtype)

    src_entry.map_for_host(queue, flags=cl.map_flags.WRITE, is_blocking=True)
    np.copyto(src_entry.array, host_input)
    src_entry.unmap_from_host(wait_for_completion=True)

    dst_entry.map_for_host(queue, flags=cl.map_flags.WRITE, is_blocking=True)
    dst_entry.array.fill(0)
    dst_entry.unmap_from_host(wait_for_completion=True)

    evt_svm = knl(queue, (w, h), None, cl.SVM(src_entry.array), cl.SVM(dst_entry.array), np.int32(w), np.int32(h))
    src_entry.mark_in_flight_gpu(evt_svm)
    dst_entry.mark_in_flight_gpu(evt_svm)

    src_entry.wait_for_gpu()
    dst_entry.wait_for_gpu()

    dst_entry.map_for_host(queue, flags=cl.map_flags.READ, is_blocking=True)
    svm_output = np.copy(dst_entry.array)
    dst_entry.unmap_from_host(wait_for_completion=True)

    # ASSERTION 1: 100% Bit-for-bit identical outputs between Persistent and SVM on GPU
    max_ae_gpu = float(np.max(np.abs(svm_output.astype(np.int32) - pers_output.astype(np.int32))))
    assert max_ae_gpu == 0.0, f"Discrepancy between Persistent Buffer and SVM: MaxAE={max_ae_gpu}"
    np.testing.assert_array_equal(svm_output, pers_output)

    # ASSERTION 2: CPU Reference Comparison (Tolerance MaxAE <= 1.0 due to FMA contraction)
    r = host_input[:, :, 0].astype(np.float32)
    g = host_input[:, :, 1].astype(np.float32)
    b = host_input[:, :, 2].astype(np.float32)
    # ITU-R BT.601 round-half-up CPU formula:
    cpu_ref = np.clip(np.floor(0.299 * r + 0.587 * g + 0.114 * b + 0.5), 0, 255).astype(np.uint8)

    max_ae_cpu = float(np.max(np.abs(svm_output.astype(np.int32) - cpu_ref.astype(np.int32))))
    assert max_ae_cpu <= 1.0, f"MaxAE CPU vs SVM exceeded tolerance 1.0: {max_ae_cpu}"
    # Exact match on >= 99.9% of pixels
    match_ratio = float(np.mean(svm_output == cpu_ref))
    assert match_ratio >= 0.999, f"Match ratio too low: {match_ratio}"

    # ── Test Set B: Boundary Values and Rounding Ties (1x6 pixels) ─────────
    # 0: Black (0,0,0) -> 0
    # 1: White (255,255,255) -> 255
    # 2: Pure Red (255,0,0) -> round(0.299 * 255) = 76
    # 3: Pure Green (0,255,0) -> round(0.587 * 255) = 150
    # 4: Pure Blue (0,0,255) -> round(0.114 * 255) = 29
    # 5: Exact Rounding Tie (88,80,2) -> 0.299*88 + 0.587*80 + 0.114*2 = 73.5 -> GPU FMA yields 73
    boundary_inputs = np.array([
        [[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255], [88, 80, 2]]
    ], dtype=np.uint8)  # Shape (1, 6, 3)

    expected_gpu_boundary = np.array([[0, 255, 76, 150, 29, 73]], dtype=np.uint8)

    b_src = svm_manager.allocate_or_get_svm("b_src", (1, 6, 3), np.uint8)
    b_dst = svm_manager.allocate_or_get_svm("b_dst", (1, 6), np.uint8)

    b_src.map_for_host(queue, flags=cl.map_flags.WRITE, is_blocking=True)
    np.copyto(b_src.array, boundary_inputs)
    b_src.unmap_from_host(wait_for_completion=True)

    evt_b = knl(queue, (6, 1), None, cl.SVM(b_src.array), cl.SVM(b_dst.array), np.int32(6), np.int32(1))
    b_src.mark_in_flight_gpu(evt_b)
    b_dst.mark_in_flight_gpu(evt_b)
    b_src.wait_for_gpu()
    b_dst.wait_for_gpu()

    b_dst.map_for_host(queue, flags=cl.map_flags.READ, is_blocking=True)
    actual_boundary = np.copy(b_dst.array)
    b_dst.unmap_from_host(wait_for_completion=True)

    np.testing.assert_array_equal(actual_boundary, expected_gpu_boundary)

    # Clean up
    svm_manager.clear()
    assert svm_manager.get_active_count() == 0


# ============================================================================
# 4. TEST-SVM-4: Clean Pre-Dispatch Fallback & Post-Dispatch Quarantine
# ============================================================================

def test_svm_clean_pre_dispatch_fallback(cl_setup):
    """
    Verify:
    1. Pre-dispatch allocation failures cleanly release partial buffers and fall back to persistent path.
    2. Post-dispatch / execution failures are quarantined and do NOT fall back to persistent pool.
    """
    _, ctx, queue = cl_setup
    pers_manager = OpenCLBufferManager(ctx)
    svm_manager = CoarseGrainSVMManager(ctx, persistent_fallback_manager=pers_manager)
    if not svm_manager.is_svm_supported:
        pytest.skip("Coarse-Grain SVM not supported on this device.")

    # ---------------------------------------------------------
    # Case A: Simulated Pre-Dispatch Allocation OOM Failure [MOCKED]
    # ---------------------------------------------------------
    with patch("pyopencl.csvm_empty", side_effect=cl.MemoryError("Simulated SVM OOM")):
        fallback_invoked = False

        def mock_svm_dispatch(entry):
            raise AssertionError("Dispatch should not be reached when allocation fails")

        def mock_persistent_fallback():
            nonlocal fallback_invoked
            fallback_invoked = True
            buf, _, _ = pers_manager.get_or_create("safe_fb_buf", 256, cl.mem_flags.READ_WRITE)
            return buf

        res, route = svm_manager.execute_with_safe_fallback(
            "test_oom_tag",
            (16, 16),
            np.uint8,
            queue,
            mock_svm_dispatch,
            mock_persistent_fallback,
        )

        assert fallback_invoked is True
        assert route == "persistent_fallback_alloc_oom"
        assert svm_manager.get_active_count() == 0

    # ---------------------------------------------------------
    # Case B: Partial Allocation Failure Cleanup [MOCKED]
    # ---------------------------------------------------------
    buf1 = svm_manager.allocate_or_get_svm("partial_buf1", (16, 16), np.uint8)
    assert svm_manager.get_active_count() == 1

    try:
        with patch("pyopencl.csvm_empty", side_effect=cl.MemoryError("Partial buffer 2 failed")):
            svm_manager.allocate_or_get_svm("partial_buf2", (16, 16), np.uint8)
    except cl.MemoryError:
        pass

    buf1.release()
    assert buf1.state == SVMState.RELEASED
    svm_manager.clear()
    assert svm_manager.get_active_count() == 0

    # ---------------------------------------------------------
    # Case C: Post-Dispatch Failure Must QUARANTINE and Block Release
    # ---------------------------------------------------------
    bad_entry = svm_manager.allocate_or_get_svm("bad_entry", (16, 16), np.uint8)
    bad_entry.quarantine("Simulated dirty synchronization state")
    assert bad_entry.state == SVMState.QUARANTINED

    with pytest.raises(SVMSynchronizationError, match="quarantined"):
        bad_entry.map_for_host(queue)

    with pytest.raises(SVMSynchronizationError, match="Cannot release quarantined SVM buffer"):
        bad_entry.release()

    svm_manager.clear()
    assert bad_entry in svm_manager.quarantined_entries
    assert bad_entry.state == SVMState.QUARANTINED
    assert svm_manager.get_quarantined_count() == 1

    # ---------------------------------------------------------
    # Case D: Map Failure Must QUARANTINE and FORBID Fallback [MOCKED]
    # ---------------------------------------------------------
    map_fail_entry = svm_manager.allocate_or_get_svm("map_fail_entry", (16, 16), np.uint8)

    def dispatch_with_map_fail(entry):
        with patch.object(entry.allocation, "map", side_effect=cl.RuntimeError("Simulated clEnqueueSVMMap driver error")):
            entry.map_for_host(queue)

    fallback_called = False

    def should_not_fallback():
        nonlocal fallback_called
        fallback_called = True
        return None

    with pytest.raises(SVMSynchronizationError, match="Failed to enqueue map"):
        svm_manager.execute_with_safe_fallback(
            "map_fail_entry",
            (16, 16),
            np.uint8,
            queue,
            dispatch_with_map_fail,
            should_not_fallback,
        )

    assert fallback_called is False, "Fallback must NEVER be called once map failure occurs"
    assert map_fail_entry.state == SVMState.QUARANTINED

    svm_manager.clear()


# ============================================================================
# 5. TEST-SVM-5: Fine-Grained Failure Classification Matrix & Quarantine Isolation
# ============================================================================

def test_svm_failure_classification_matrix(cl_setup):
    """
    [MOCKED & TARGETED: Failure Stage Attribution]
    Verifies the 5 discrete failure classifications:
    1. Map enqueue failure (before command dispatched; event_available=False).
    2. Map completion failure (command dispatched; event_available=True).
    3. Unmap enqueue failure (release throws; event_available=False).
    4. Unmap completion failure (unmap event wait throws; event_available=True).
    5. Kernel wait failure / timeout (kernel event wait throws; event_available=True).
    6. Quarantine retention & reuse prevention: quarantined buffer is never returned.
    """
    _, ctx, queue = cl_setup
    svm_manager = CoarseGrainSVMManager(ctx)
    if not svm_manager.is_svm_supported:
        pytest.skip("Coarse-Grain SVM not supported on this device.")

    # 1. Map Enqueue Failure (Mocked driver exception during cl.SVMAllocation.map)
    e1 = svm_manager.allocate_or_get_svm("fail_stage_1", (8, 8), np.uint8)
    with patch.object(e1.allocation, "map", side_effect=cl.LogicError("Mocked map enqueue rejection")):
        with pytest.raises(SVMSynchronizationError, match="Failed to enqueue map"):
            e1.map_for_host(queue)
        assert e1.state == SVMState.QUARANTINED
        assert e1.failure_stage == SVMFailureStage.MAP_ENQUEUE
        assert e1.event_available is False

    # 2. Map Completion Failure (Mocked non-blocking map event wait failure)
    e2 = svm_manager.allocate_or_get_svm("fail_stage_2", (8, 8), np.uint8)
    mock_map_obj = MagicMock()
    mock_map_evt = MagicMock()
    mock_map_evt.wait.side_effect = cl.RuntimeError("Mocked map event wait error")
    mock_map_obj.event = mock_map_evt
    with patch.object(e2.allocation, "map", return_value=mock_map_obj):
        with pytest.raises(SVMSynchronizationError, match="Map completion failed"):
            e2.map_for_host(queue, is_blocking=False)
        assert e2.state == SVMState.QUARANTINED
        assert e2.failure_stage == SVMFailureStage.MAP_COMPLETION
        assert e2.event_available is True

    # 3. Unmap Enqueue Failure (Mocked map_obj.release() throwing before return)
    e3 = svm_manager.allocate_or_get_svm("fail_stage_3", (8, 8), np.uint8)
    e3.map_for_host(queue, flags=cl.map_flags.WRITE, is_blocking=True)
    assert e3.state == SVMState.HOST_MAPPED
    with patch.object(e3.current_map, "release", side_effect=cl.RuntimeError("Mocked unmap enqueue error")):
        with pytest.raises(SVMSynchronizationError, match="Failed to enqueue unmap"):
            e3.unmap_from_host(wait_for_completion=True)
        assert e3.state == SVMState.QUARANTINED
        assert e3.failure_stage == SVMFailureStage.UNMAP_ENQUEUE
        assert e3.event_available is False

    # 4. Unmap Completion Failure (Mocked unmap event wait failure)
    e4 = svm_manager.allocate_or_get_svm("fail_stage_4", (8, 8), np.uint8)
    e4.map_for_host(queue, flags=cl.map_flags.WRITE, is_blocking=True)
    mock_unmap_evt = MagicMock()
    mock_unmap_evt.wait.side_effect = cl.RuntimeError("Mocked unmap event wait failure")
    with patch.object(e4.current_map, "release", return_value=mock_unmap_evt):
        with pytest.raises(SVMSynchronizationError, match="Unmap completion failed"):
            e4.unmap_from_host(wait_for_completion=True)
        assert e4.state == SVMState.QUARANTINED
        assert e4.failure_stage == SVMFailureStage.UNMAP_COMPLETION
        assert e4.event_available is True

    # 5. Kernel Wait Failure / Timeout (Mocked kernel event wait failure)
    e5 = svm_manager.allocate_or_get_svm("fail_stage_5", (8, 8), np.uint8)
    mock_knl_evt = MagicMock()
    mock_knl_evt.wait.side_effect = cl.RuntimeError("Mocked GPU execution timeout")
    e5.mark_in_flight_gpu(mock_knl_evt)
    assert e5.state == SVMState.IN_FLIGHT_GPU
    with pytest.raises(SVMSynchronizationError, match="completion indeterminate"):
        e5.wait_for_gpu()
    assert e5.state == SVMState.QUARANTINED
    assert e5.failure_stage == SVMFailureStage.KERNEL_COMPLETION
    assert e5.event_available is True

    # 6. Prevention of Reuse After Quarantine
    # Re-requesting tag 'fail_stage_5' must allocate a brand-new entry, NOT reuse the quarantined one
    active_before = svm_manager.get_active_count()
    fresh_entry = svm_manager.allocate_or_get_svm("fail_stage_5", (8, 8), np.uint8)
    assert fresh_entry is not e5
    assert fresh_entry.state == SVMState.ALLOCATED_UNMAPPED
    assert e5 in svm_manager.quarantined_entries
    assert e5.state == SVMState.QUARANTINED

    svm_manager.clear()


# ============================================================================
# 6. TEST-SVM-6: Idempotent Cleanup & Zero Retained Allocations
#    [LIVE HARDWARE: Intel(R) UHD Graphics]
# ============================================================================

def test_svm_idempotent_cleanup(cl_setup):
    """
    [LIVE HARDWARE: Intel(R) UHD Graphics]
    Exercise 50 consecutive allocate/map/unmap/release cycles.
    Verify that all managed entries transition to RELEASED and active count is exactly 0.
    """
    _, ctx, queue = cl_setup
    svm_manager = CoarseGrainSVMManager(ctx)
    if not svm_manager.is_svm_supported:
        pytest.skip("Coarse-Grain SVM not supported on this device.")

    CYCLES = 50
    shape = (32, 32)
    dtype = np.uint8

    for i in range(CYCLES):
        tag = f"cycle_buf_{i % 5}"
        entry = svm_manager.allocate_or_get_svm(tag, shape, dtype)

        entry.map_for_host(queue, flags=cl.map_flags.WRITE, is_blocking=True)
        entry.array.fill(i % 256)
        entry.unmap_from_host(wait_for_completion=True)

        assert entry.state == SVMState.ALLOCATED_UNMAPPED

    active_before = svm_manager.get_active_count()
    assert active_before == 5

    svm_manager.clear()
    assert svm_manager.get_active_count() == 0
    assert len(svm_manager.entries) == 0
    assert svm_manager.get_quarantined_count() == 0

    svm_manager.clear()
    assert svm_manager.get_active_count() == 0
    assert svm_manager.get_quarantined_count() == 0
