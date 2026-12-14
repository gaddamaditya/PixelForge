"""
PixelForge Phase 5B.3.0: Isolated Coarse-Grain SVM Lifecycle Prototype
Implements the contract defined in Phase 5B.2.8:
- Direct capability checking via CL_DEVICE_SVM_CAPABILITIES bitmask (0x01).
- Explicit lifecycle state tracking: UNALLOCATED, ALLOCATED_UNMAPPED, HOST_MAPPED, IN_FLIGHT_GPU, QUARANTINED, RELEASED.
- Strict mutual exclusion: Host CPU may access memory only while HOST_MAPPED.
- Explicit unmap completion enforcement before kernel enqueue.
- Delineated failure matrix: Safe pre-dispatch fallback vs. Quarantine on ambiguous/dirty states.
- Clean integration with Phase 5B.1 persistent buffer pool for verified safe fallback paths.
- Completely isolated from production benchmark paths.
"""

from __future__ import annotations

import enum
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import pyopencl as cl
    _PYOPENCL_AVAILABLE = True
except ImportError:
    cl = None
    _PYOPENCL_AVAILABLE = False

from app.services.phase_5b_1_buffer_manager import OpenCLBufferManager

logger = logging.getLogger(__name__)


class SVMState(enum.Enum):
    """Explicit lifecycle states for Coarse-Grain SVM memory allocations."""
    UNALLOCATED = "UNALLOCATED"
    ALLOCATED_UNMAPPED = "ALLOCATED_UNMAPPED"  # Buffer exists; neither host nor GPU is actively accessing
    HOST_MAPPED = "HOST_MAPPED"                # Mapped to host; Host CPU has exclusive access; GPU must not touch
    IN_FLIGHT_GPU = "IN_FLIGHT_GPU"            # Unmapped from host; GPU kernel has ownership; Host must not touch
    QUARANTINED = "QUARANTINED"                # Failure occurred; ownership or completion uncertain; never reused
    RELEASED = "RELEASED"                      # Freed via explicit release()


class SVMFailureStage(enum.Enum):
    """Delineated failure stages for fine-grained failure attribution."""
    NONE = "NONE"
    MAP_ENQUEUE = "MAP_ENQUEUE"                # Failed before/during map enqueue
    MAP_COMPLETION = "MAP_COMPLETION"          # Map enqueued, but completion/event-wait failed
    UNMAP_ENQUEUE = "UNMAP_ENQUEUE"            # Failed before/during unmap enqueue
    UNMAP_COMPLETION = "UNMAP_COMPLETION"      # Unmap enqueued, but completion/event-wait failed
    KERNEL_ENQUEUE = "KERNEL_ENQUEUE"          # Kernel enqueue rejected
    KERNEL_COMPLETION = "KERNEL_COMPLETION"    # Kernel enqueued, but completion/event-wait failed or timed out


class SVMSynchronizationError(RuntimeError):
    """Raised when an SVM ownership or synchronization invariant is violated."""
    pass


class SVMBufferEntry:
    """
    Wraps an array allocated via cl.csvm_empty and enforces coarse-grain synchronization rules.
    Retains explicit reference to array.base (cl.SVMAllocation) and tracks lifecycle state.
    """

    def __init__(
        self,
        tag: str,
        shape: Tuple[int, ...],
        dtype: np.dtype,
        array: np.ndarray,
        allocation: Any,  # SVMAllocation
    ):
        self.tag = tag
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.array = array
        self.allocation = allocation
        self.state = SVMState.ALLOCATED_UNMAPPED
        self.current_map: Optional[Any] = None  # cl.SVMMap
        self.last_event: Optional[Any] = None   # cl.Event
        self.lock = threading.Lock()
        self.quarantine_reason: Optional[str] = None
        self.failure_stage = SVMFailureStage.NONE
        self.event_available: bool = False

    @property
    def svm_ptr(self) -> int:
        return self.allocation.svm_ptr

    @property
    def size_bytes(self) -> int:
        return self.allocation.size

    def map_for_host(self, queue: Any, flags: int = None, is_blocking: bool = True) -> Any:
        """
        Map buffer for host CPU access.
        Must only be called when ALLOCATED_UNMAPPED.
        Distinguishes map enqueue failure from map completion failure.
        """
        with self.lock:
            if self.state == SVMState.QUARANTINED:
                raise SVMSynchronizationError(
                    f"Cannot map quarantined SVM buffer '{self.tag}': stage={self.failure_stage.value}, "
                    f"event_available={self.event_available}, reason={self.quarantine_reason}"
                )
            if self.state == SVMState.RELEASED:
                raise SVMSynchronizationError(f"Cannot map released SVM buffer '{self.tag}'")
            if self.state == SVMState.HOST_MAPPED:
                raise SVMSynchronizationError(f"SVM buffer '{self.tag}' is already mapped to host")
            if self.state == SVMState.IN_FLIGHT_GPU:
                # If there is an in-flight kernel, wait for it before mapping
                if self.last_event is not None:
                    try:
                        self.last_event.wait()
                    except Exception as e:
                        self.failure_stage = SVMFailureStage.KERNEL_COMPLETION
                        self.event_available = True
                        self.quarantine(f"In-flight kernel wait failed during map acquisition: {e}")
                        raise SVMSynchronizationError(f"Failed to await in-flight kernel for '{self.tag}': {e}") from e
                self.state = SVMState.ALLOCATED_UNMAPPED

            if flags is None:
                flags = cl.map_flags.READ | cl.map_flags.WRITE

            # Stage 1: Enqueue Map
            try:
                map_obj = self.allocation.map(queue, is_blocking=is_blocking, flags=flags)
            except Exception as e:
                self.failure_stage = SVMFailureStage.MAP_ENQUEUE
                self.event_available = False
                self.quarantine(f"Driver map enqueue failed: {e}")
                raise SVMSynchronizationError(f"Failed to enqueue map for SVM buffer '{self.tag}': {e}") from e

            # Stage 2: Event Wait / Completion (if non-blocking map requested)
            if hasattr(map_obj, "event") and map_obj.event is not None:
                self.last_event = map_obj.event
                self.event_available = True
                if not is_blocking:
                    try:
                        map_obj.event.wait()
                    except Exception as e:
                        self.failure_stage = SVMFailureStage.MAP_COMPLETION
                        self.quarantine(f"Map event wait failed: {e}")
                        raise SVMSynchronizationError(f"Map completion failed for '{self.tag}': {e}") from e
            else:
                self.event_available = False

            self.current_map = map_obj
            self.state = SVMState.HOST_MAPPED
            self.failure_stage = SVMFailureStage.NONE
            return map_obj

    def unmap_from_host(self, wait_for_completion: bool = True) -> Optional[Any]:
        """
        Unmap buffer from host CPU, relinquishing host access before GPU kernel launch.
        Must only be called when HOST_MAPPED.
        Distinguishes unmap enqueue failure from unmap completion failure.
        """
        with self.lock:
            if self.state != SVMState.HOST_MAPPED or self.current_map is None:
                raise SVMSynchronizationError(f"Cannot unmap SVM buffer '{self.tag}': not in HOST_MAPPED state ({self.state})")

            # Stage 1: Enqueue Unmap
            try:
                unmap_evt = self.current_map.release()
            except Exception as e:
                self.failure_stage = SVMFailureStage.UNMAP_ENQUEUE
                self.event_available = False
                self.quarantine(f"Driver unmap enqueue failed: {e}")
                raise SVMSynchronizationError(f"Failed to enqueue unmap for SVM buffer '{self.tag}': {e}") from e

            self.current_map = None
            self.last_event = unmap_evt
            self.event_available = unmap_evt is not None

            # Stage 2: Completion Wait
            if wait_for_completion and unmap_evt is not None:
                try:
                    unmap_evt.wait()
                except Exception as e:
                    self.failure_stage = SVMFailureStage.UNMAP_COMPLETION
                    self.quarantine(f"Driver unmap event wait failed: {e}")
                    raise SVMSynchronizationError(f"Unmap completion failed for '{self.tag}': {e}") from e

            self.state = SVMState.ALLOCATED_UNMAPPED
            self.failure_stage = SVMFailureStage.NONE
            return unmap_evt

    def mark_in_flight_gpu(self, kernel_event: Any) -> None:
        """
        Mark that a GPU kernel has been enqueued using this buffer.
        Buffer must be unmapped from host (ALLOCATED_UNMAPPED or already IN_FLIGHT_GPU).
        """
        with self.lock:
            if self.state not in (SVMState.ALLOCATED_UNMAPPED, SVMState.IN_FLIGHT_GPU):
                self.failure_stage = SVMFailureStage.KERNEL_ENQUEUE
                raise SVMSynchronizationError(
                    f"Invariant violated: attempting to enqueue GPU kernel on SVM buffer '{self.tag}' "
                    f"in state {self.state}. Memory must be unmapped before GPU access."
                )
            self.last_event = kernel_event
            self.event_available = kernel_event is not None
            self.state = SVMState.IN_FLIGHT_GPU
            self.failure_stage = SVMFailureStage.NONE

    def wait_for_gpu(self) -> None:
        """
        Wait for in-flight GPU kernel to retire.
        A failure or timeout is treated as indeterminate completion: the device
        may still be actively executing or referencing physical memory.
        The buffer is permanently QUARANTINED and cannot be freed or reused.
        """
        with self.lock:
            if self.state == SVMState.IN_FLIGHT_GPU and self.last_event is not None:
                self.event_available = True
                try:
                    self.last_event.wait()
                    self.state = SVMState.ALLOCATED_UNMAPPED
                    self.failure_stage = SVMFailureStage.NONE
                except Exception as e:
                    self.failure_stage = SVMFailureStage.KERNEL_COMPLETION
                    self.quarantine(f"In-flight GPU kernel execution failed or wait aborted: {e}")
                    raise SVMSynchronizationError(
                        f"GPU execution failed or completion indeterminate for '{self.tag}': {e}. "
                        f"Buffer is permanently quarantined and cannot be released or reused."
                    ) from e

    def quarantine(self, reason: str) -> None:
        """
        Mark allocation as quarantined.
        Memory state or GPU completion is indeterminate.
        Quarantined memory will never be reused and can never be released by application code.
        It must remain strongly referenced until process exit/context teardown.
        """
        self.state = SVMState.QUARANTINED
        self.quarantine_reason = reason
        logger.error(
            f"SVM Buffer '{self.tag}' QUARANTINED: stage={self.failure_stage.value}, "
            f"event_available={self.event_available}, reason={reason}"
        )

    def release(self) -> None:
        """
        Safely release SVM memory.
        Must only be called when ALLOCATED_UNMAPPED.
        Forbidden if HOST_MAPPED, IN_FLIGHT_GPU, or QUARANTINED.
        """
        with self.lock:
            if self.state == SVMState.QUARANTINED:
                raise SVMSynchronizationError(
                    f"Cannot release quarantined SVM buffer '{self.tag}': ownership or device completion is unresolved. "
                    f"Failure stage: {self.failure_stage.value}, event_available: {self.event_available}. "
                    f"Quarantined allocations must remain held to prevent memory corruption until process teardown. "
                    f"Reason: {self.quarantine_reason}"
                )
            if self.state == SVMState.HOST_MAPPED:
                raise SVMSynchronizationError(f"Cannot release SVM buffer '{self.tag}' while HOST_MAPPED. Unmap first.")
            if self.state == SVMState.IN_FLIGHT_GPU:
                raise SVMSynchronizationError(f"Cannot release SVM buffer '{self.tag}' while IN_FLIGHT_GPU. Wait for kernel completion.")
            if self.state == SVMState.RELEASED:
                return  # Idempotent

            try:
                if hasattr(self.allocation, "release"):
                    self.allocation.release()
            except Exception as e:
                logger.warning(f"Error during explicit release of '{self.tag}': {e}")
            finally:
                self.state = SVMState.RELEASED
                self.array = None
                self.allocation = None


class CoarseGrainSVMManager:
    """
    Isolated prototype manager for coarse-grain SVM allocations.
    Provides explicit capability discovery, lifecycle management, safe pre-dispatch fallback,
    and quarantining on ambiguous driver errors.
    """

    def __init__(self, context: Any = None, persistent_fallback_manager: Optional[OpenCLBufferManager] = None):
        self.context = context
        self.persistent_manager = persistent_fallback_manager or OpenCLBufferManager(context)
        self.entries: Dict[str, SVMBufferEntry] = {}
        self.quarantined_entries: List[SVMBufferEntry] = []
        self._lock = threading.RLock()
        self._svm_supported: Optional[bool] = None

    @property
    def is_svm_supported(self) -> bool:
        """Query device capability bitmask directly from OpenCL runtime."""
        if self._svm_supported is not None:
            return self._svm_supported

        if not _PYOPENCL_AVAILABLE or self.context is None:
            self._svm_supported = False
            return False

        try:
            dev = self.context.devices[0]
            if hasattr(cl.device_info, "SVM_CAPABILITIES"):
                caps = dev.get_info(cl.device_info.SVM_CAPABILITIES)
                coarse_bit = getattr(cl.device_svm_capabilities, "COARSE_GRAIN_BUFFER", 0x01)
                self._svm_supported = bool(caps & coarse_bit)
            else:
                self._svm_supported = False
        except Exception as e:
            logger.warning(f"Failed to query SVM capabilities: {e}")
            self._svm_supported = False

        return self._svm_supported

    def allocate_or_get_svm(
        self,
        tag: str,
        shape: Tuple[int, ...],
        dtype: Any,
        alignment: int = 128,
    ) -> SVMBufferEntry:
        """
        Allocate a coarse-grain SVM buffer wrapped in an SVMBufferEntry.
        If a clean, unquarantined entry matching (shape, dtype) exists, returns it.
        """
        if not self.is_svm_supported:
            raise RuntimeError("Coarse-Grain Buffer SVM is not supported on this OpenCL device.")

        dt = np.dtype(dtype)
        with self._lock:
            # Check existing cached entry
            if tag in self.entries:
                entry = self.entries[tag]
                if entry.state == SVMState.QUARANTINED:
                    # Move to quarantined list and re-allocate fresh
                    self.quarantined_entries.append(entry)
                    del self.entries[tag]
                elif entry.state == SVMState.RELEASED:
                    del self.entries[tag]
                elif entry.shape == shape and entry.dtype == dt:
                    # Wait for any prior GPU work to finish so it is in clean state
                    if entry.state == SVMState.IN_FLIGHT_GPU:
                        entry.wait_for_gpu()
                    return entry
                else:
                    # Shape or dtype changed; release old and create new
                    entry.release()
                    del self.entries[tag]

            # Allocate new coarse-grain buffer via PyOpenCL
            try:
                arr = cl.csvm_empty(self.context, shape, dt, alignment=alignment)
                alloc = arr.base
                if not isinstance(alloc, cl.SVMAllocation):
                    raise RuntimeError(f"Unexpected arr.base type: {type(alloc)}; expected cl.SVMAllocation")
                entry = SVMBufferEntry(tag, shape, dt, arr, alloc)
                self.entries[tag] = entry
                return entry
            except Exception as e:
                # Allocation failed before creation
                raise

    def get_active_count(self) -> int:
        """Return count of active unreleased, unquarantined entries."""
        with self._lock:
            return sum(1 for e in self.entries.values() if e.state not in (SVMState.RELEASED, SVMState.QUARANTINED))

    def get_quarantined_count(self) -> int:
        """Return count of permanently quarantined entries."""
        with self._lock:
            return len(self.quarantined_entries)

    def clear(self) -> None:
        """
        Safely release clean managed SVM allocations.
        Quarantined allocations are preserved in quarantined_entries and never released or reused.
        """
        with self._lock:
            for tag, entry in list(self.entries.items()):
                if entry.state == SVMState.QUARANTINED:
                    if entry not in self.quarantined_entries:
                        self.quarantined_entries.append(entry)
                    continue

                try:
                    if entry.state == SVMState.HOST_MAPPED and entry.current_map is not None:
                        entry.unmap_from_host(wait_for_completion=True)
                    if entry.state == SVMState.IN_FLIGHT_GPU:
                        entry.wait_for_gpu()
                    entry.release()
                except Exception as e:
                    entry.quarantine(f"Clear cleanup exception: {e}")
                    if entry not in self.quarantined_entries:
                        self.quarantined_entries.append(entry)
            self.entries.clear()

    # ── Safe Pre-Dispatch Fallback Execution Harness ─────────────────────────

    def execute_with_safe_fallback(
        self,
        tag: str,
        shape: Tuple[int, ...],
        dtype: Any,
        queue: Any,
        svm_dispatch_fn: Any,
        fallback_fn: Any,
    ) -> Tuple[Any, str]:
        """
        Executes svm_dispatch_fn using Coarse-Grain SVM under strict safety contracts:
        1. Capability fallback: If SVM is unsupported, safely routes to persistent pool without SVM allocation.
        2. Pre-dispatch allocation fallback: If pure allocation (csvm_empty) fails, any clean sibling buffers
           are safely released and persistent fallback proceeds.
        3. Post-allocation / Map / GPU failures: If mapping fails or GPU execution fails, the buffer enters
           QUARANTINED. Fallback to persistent buffer is STRICTLY FORBIDDEN because driver/queue state is uncertain.
           The exception is re-raised to abort the pipeline and trigger context isolation.
        """
        # 1. Capability check fallback
        if not self.is_svm_supported:
            logger.info("SVM unsupported on device; taking safe pre-dispatch fallback to persistent buffer pool.")
            return fallback_fn(), "persistent_fallback_unsupported"

        # 2. Attempt clean SVM allocation before any driver commands
        entry: Optional[SVMBufferEntry] = None
        try:
            entry = self.allocate_or_get_svm(tag, shape, dtype)
        except cl.MemoryError as e:
            # Clean allocation failure: no work enqueued, no GPU references exist
            logger.warning(f"SVM allocation MemoryError for '{tag}'; safely falling back to persistent pool: {e}")
            if entry is not None and entry.state == SVMState.ALLOCATED_UNMAPPED:
                entry.release()
            return fallback_fn(), "persistent_fallback_alloc_oom"
        except Exception as e:
            # Other pre-dispatch allocation error before driver command
            logger.warning(f"SVM pre-dispatch allocation error for '{tag}'; safely falling back to persistent pool: {e}")
            if entry is not None and entry.state == SVMState.ALLOCATED_UNMAPPED:
                entry.release()
            return fallback_fn(), "persistent_fallback_pre_dispatch_error"

        # 3. Execute SVM dispatch function (involves map/unmap/kernel enqueue)
        # Any failure here is post-allocation. If map_for_host or kernel execution fails,
        # the entry is QUARANTINED and fallback is strictly forbidden.
        try:
            return svm_dispatch_fn(entry), "coarse_grain_svm"
        except Exception as e:
            logger.error(
                f"SVM dispatch/map/kernel failure for '{tag}': {e}. "
                f"Fallback to persistent buffer is forbidden due to uncertain driver/memory state. Aborting."
            )
            raise
