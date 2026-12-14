"""
PixelForge Phase 5B.1: Persistent OpenCL Buffer Manager
Manages capacity-based persistent buffer pooling, tracking, synchronization,
and deterministic lifecycle cleanup across OpenCL image-processing kernels.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

try:
    import pyopencl as cl
    _PYOPENCL_AVAILABLE = True
except ImportError:
    cl = None
    _PYOPENCL_AVAILABLE = False


@dataclass
class BufferEntry:
    """Represents a pooled OpenCL buffer and its lifecycle metadata."""
    cl_buffer: Any
    capacity_bytes: int
    mem_flags: int
    tag: str
    last_event: Optional[Any] = None
    last_used: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class OpenCLBufferManager:
    """
    Capacity-based persistent buffer manager for OpenCL.
    Pools buffers by (tag, mem_flags), resizes when capacity is exceeded,
    synchronizes in-flight execution events, and tracks allocation/reuse stats.
    """

    def __init__(self, context: Any = None):
        self._context = context
        self._buffers: Dict[Tuple[str, int], BufferEntry] = {}
        self._lock = threading.RLock()  # Re-entrant lock to prevent deadlocks
        self.stats = {
            "alloc_count": 0,
            "reuse_count": 0,
            "resize_count": 0,
            "total_allocated_bytes": 0,
            "current_pooled_bytes": 0,
        }

    def set_context(self, context: Any) -> None:
        """Set or update the OpenCL context."""
        with self._lock:
            if self._context != context:
                self.clear()
                self._context = context

    def get_or_create(
        self,
        tag: str,
        required_bytes: int,
        mem_flags: int,
        queue: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, bool, float]:
        """
        Retrieve a pooled buffer of sufficient capacity or allocate a new one.
        Returns: (cl_buffer, is_reused, lookup_or_alloc_time_ms)
        """
        if not _PYOPENCL_AVAILABLE or self._context is None:
            raise RuntimeError("PyOpenCL context is not initialized in OpenCLBufferManager.")

        key = (tag, int(mem_flags))
        t_start = time.perf_counter()

        with self._lock:
            entry = self._buffers.get(key)

            # Check if an existing buffer has sufficient capacity
            if entry is not None and entry.capacity_bytes >= required_bytes:
                # Synchronize previous in-flight event only if not yet complete
                if entry.last_event is not None:
                    try:
                        if (
                            hasattr(entry.last_event, "command_execution_status")
                            and entry.last_event.command_execution_status != cl.command_execution_status.COMPLETE
                        ):
                            entry.last_event.wait()
                    except Exception:
                        pass
                    entry.last_event = None

                entry.last_used = time.time()
                if metadata:
                    entry.metadata.update(metadata)
                self.stats["reuse_count"] += 1

                t_end = time.perf_counter()
                reuse_lookup_ms = (t_end - t_start) * 1000.0
                return entry.cl_buffer, True, reuse_lookup_ms

            # Need allocation: either new or resize (capacity exceeded)
            is_resize = entry is not None
            if is_resize:
                # Free old buffer from tracking
                self.stats["current_pooled_bytes"] -= entry.capacity_bytes
                self.stats["resize_count"] += 1

            # Allocate new OpenCL buffer with required capacity
            new_buf = cl.Buffer(self._context, mem_flags, size=required_bytes)
            new_entry = BufferEntry(
                cl_buffer=new_buf,
                capacity_bytes=required_bytes,
                mem_flags=mem_flags,
                tag=tag,
                metadata=metadata or {},
            )
            self._buffers[key] = new_entry

            self.stats["alloc_count"] += 1
            self.stats["total_allocated_bytes"] += required_bytes
            self.stats["current_pooled_bytes"] += required_bytes

            t_end = time.perf_counter()
            alloc_time_ms = (t_end - t_start) * 1000.0
            return new_buf, False, alloc_time_ms

    def record_event(self, tag: str, mem_flags: int, event: Any) -> None:
        """Register completion event to track buffer in-flight state."""
        key = (tag, int(mem_flags))
        with self._lock:
            entry = self._buffers.get(key)
            if entry is not None:
                entry.last_event = event

    def clear(self) -> None:
        """Deterministic cleanup of all pooled buffers and reset of pool stats."""
        with self._lock:
            for entry in self._buffers.values():
                if entry.last_event is not None:
                    try:
                        if (
                            hasattr(entry.last_event, "command_execution_status")
                            and entry.last_event.command_execution_status != cl.command_execution_status.COMPLETE
                        ):
                            entry.last_event.wait()
                    except Exception:
                        pass
                entry.cl_buffer = None
                entry.last_event = None

            self._buffers.clear()
            self.stats["current_pooled_bytes"] = 0

    def get_memory_usage(self) -> Dict[str, Any]:
        """Return diagnostic metrics of the buffer pool."""
        with self._lock:
            return {
                "active_buffer_count": len(self._buffers),
                "current_pooled_bytes": self.stats["current_pooled_bytes"],
                "current_pooled_mb": round(self.stats["current_pooled_bytes"] / (1024 * 1024), 4),
                "total_allocated_bytes": self.stats["total_allocated_bytes"],
                "alloc_count": self.stats["alloc_count"],
                "reuse_count": self.stats["reuse_count"],
                "resize_count": self.stats["resize_count"],
            }
