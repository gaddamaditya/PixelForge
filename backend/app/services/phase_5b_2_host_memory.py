"""
PixelForge Phase 5B.2: Host-Backed OpenCL Memory Manager
Manages contiguous aligned host memory allocations and associated CL_MEM_USE_HOST_PTR
OpenCL buffers on Intel UHD Graphics, with capacity-based pooling, lifecycle synchronization,
and deterministic resource teardown.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import pyopencl as cl
    _PYOPENCL_AVAILABLE = True
except ImportError:
    cl = None
    _PYOPENCL_AVAILABLE = False


@dataclass
class AlignedHostAllocation:
    """
    Contiguous host memory allocation guaranteed to satisfy or exceed device alignment requirements.
    Retains explicit reference to the underlying raw buffer to prevent premature garbage collection.
    """
    shape: Tuple[int, ...]
    dtype: np.dtype
    alignment: int
    nbytes: int
    array: np.ndarray
    address: int
    _raw_buffer: np.ndarray
    is_mapped: bool = False

    @classmethod
    def allocate(
        cls,
        shape: Tuple[int, ...],
        dtype: Any,
        alignment: int = 4096,
    ) -> "AlignedHostAllocation":
        """
        Allocate a contiguous host buffer aligned to `alignment` bytes (default 4096 / page-aligned).
        """
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        if nbytes <= 0:
            raise ValueError(f"Host allocation size must be positive: got {nbytes} bytes for shape {shape}")

        # Allocate raw backing memory with padding for pointer alignment
        raw = np.empty(nbytes + alignment, dtype=np.uint8)
        raw_addr = raw.__array_interface__["data"][0]
        offset = (alignment - (raw_addr % alignment)) % alignment

        # Slice aligned chunk and reshape view
        slice_view = raw[offset : offset + nbytes].view(dt).reshape(shape)
        aligned_addr = slice_view.__array_interface__["data"][0]

        if aligned_addr % alignment != 0:
            raise RuntimeError(
                f"Host allocation failed alignment: address 0x{aligned_addr:x} "
                f"is not aligned to {alignment} bytes requirement."
            )

        return cls(
            shape=shape,
            dtype=dt,
            alignment=alignment,
            nbytes=nbytes,
            array=slice_view,
            address=aligned_addr,
            _raw_buffer=raw,
            is_mapped=False,
        )


@dataclass
class HostBufferEntry:
    """Represents a pooled host-backed OpenCL buffer, its backing host allocation, and lifecycle metadata."""
    cl_buffer: Any
    host_alloc: AlignedHostAllocation
    capacity_bytes: int
    mem_flags: int
    tag: str
    last_event: Optional[Any] = None
    last_used: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class HostBufferResult(tuple):
    """
    Subclass of 5-tuple for full backward compatibility with:
    cl_buffer, host_alloc, is_reused, host_alloc_time_ms, cl_buf_create_time_ms = mgr.get_or_create_host_buffer(...)
    Exposes disaggregated timing attributes for Phase 5B.2.2.
    """
    def __new__(
        cls,
        cl_buffer: Any,
        host_alloc: AlignedHostAllocation,
        is_reused: bool,
        host_alloc_time_ms: float,
        cl_buf_create_time_ms: float,
        staging_time_ms: float = 0.0,
        lookup_time_ms: float = 0.0,
    ) -> "HostBufferResult":
        instance = super().__new__(
            cls,
            (cl_buffer, host_alloc, is_reused, host_alloc_time_ms, cl_buf_create_time_ms),
        )
        instance.cl_buffer = cl_buffer
        instance.cl_buf = cl_buffer
        instance.host_alloc = host_alloc
        instance.is_reused = is_reused
        instance.host_alloc_time_ms = host_alloc_time_ms
        instance.host_alloc_ms = host_alloc_time_ms
        instance.cl_buf_create_time_ms = cl_buf_create_time_ms
        instance.cl_buf_ms = cl_buf_create_time_ms
        instance.staging_time_ms = staging_time_ms
        instance.lookup_time_ms = lookup_time_ms
        return instance


class OpenCLHostMemoryManager:
    """
    Manages aligned host allocations and capacity-pooled CL_MEM_USE_HOST_PTR OpenCL buffers.
    Pools host-backed buffers by (tag, mem_flags), resizes when capacity is exceeded,
    tracks memory lifecycle, synchronizes in-flight events, and provides thread-safe access.
    """

    def __init__(self, context: Any = None, alignment: int = 4096):
        self._context = context
        self.alignment = alignment
        self._buffers: Dict[Tuple[str, int], HostBufferEntry] = {}
        self._lock = threading.RLock()
        self.stats = {
            "host_alloc_count": 0,
            "cl_buf_create_count": 0,
            "reuse_count": 0,
            "resize_count": 0,
            "total_allocated_host_bytes": 0,
            "current_pooled_host_bytes": 0,
            "peak_pooled_host_bytes": 0,
        }
        self._update_alignment_from_context()

    def _update_alignment_from_context(self) -> None:
        """Inspect device alignment requirement if context is available."""
        if self._context is not None and _PYOPENCL_AVAILABLE:
            try:
                devices = self._context.devices
                if devices:
                    dev_align_bytes = devices[0].mem_base_addr_align // 8
                    self.alignment = max(self.alignment, dev_align_bytes)
            except Exception:
                pass

    def set_context(self, context: Any) -> None:
        """Set or update the OpenCL context, purging existing pooled handles."""
        with self._lock:
            if self._context != context:
                self.clear()
                self._context = context
                self._update_alignment_from_context()

    def get_or_create_host_buffer(
        self,
        tag: str,
        shape: Tuple[int, ...],
        dtype: Any,
        mem_flags: int,
        host_data: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> HostBufferResult:
        """
        Retrieve or allocate an aligned host buffer and associated CL_MEM_USE_HOST_PTR OpenCL buffer.
        If host_data is provided, it is copied into the host allocation before cl.Buffer creation (or upon reuse).
        Returns HostBufferResult (a 5-tuple subclass unpacking to (cl_buffer, host_alloc, is_reused, host_alloc_time_ms, cl_buf_create_time_ms)
        with explicit .staging_time_ms and .lookup_time_ms properties).
        """
        if not _PYOPENCL_AVAILABLE or self._context is None:
            raise RuntimeError("PyOpenCL context is not initialized in OpenCLHostMemoryManager.")

        dt = np.dtype(dtype)
        required_bytes = int(np.prod(shape)) * dt.itemsize
        key = (tag, int(mem_flags))

        t_lookup0 = time.perf_counter()

        with self._lock:
            entry = self._buffers.get(key)

            # Check if existing buffer has sufficient capacity
            if entry is not None and entry.capacity_bytes >= required_bytes:
                # Synchronize previous in-flight event if not yet complete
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
                t_lookup_ms = (time.perf_counter() - t_lookup0) * 1000.0

                t_copy_ms = 0.0
                if host_data is not None:
                    t_c0 = time.perf_counter()
                    np.copyto(entry.host_alloc.array, host_data)
                    t_copy_ms = (time.perf_counter() - t_c0) * 1000.0

                return HostBufferResult(
                    entry.cl_buffer,
                    entry.host_alloc,
                    True,
                    0.0,
                    0.0,
                    staging_time_ms=t_copy_ms,
                    lookup_time_ms=t_lookup_ms,
                )

            # Needs new allocation (cold start or resize)
            is_resize = entry is not None
            if is_resize:
                if entry.last_event is not None:
                    try:
                        if (
                            hasattr(entry.last_event, "command_execution_status")
                            and entry.last_event.command_execution_status != cl.command_execution_status.COMPLETE
                        ):
                            entry.last_event.wait()
                    except Exception:
                        pass
                self.stats["current_pooled_host_bytes"] -= entry.capacity_bytes
                self.stats["resize_count"] += 1

            t_lookup_ms = (time.perf_counter() - t_lookup0) * 1000.0

            # 1. Allocate aligned contiguous host memory
            t_h0 = time.perf_counter()
            host_alloc = AlignedHostAllocation.allocate(shape, dt, alignment=self.alignment)
            t_h_ms = (time.perf_counter() - t_h0) * 1000.0

            # 2. Stage host input data if provided
            t_copy_ms = 0.0
            if host_data is not None:
                t_c0 = time.perf_counter()
                np.copyto(host_alloc.array, host_data)
                t_copy_ms = (time.perf_counter() - t_c0) * 1000.0

            # 3. Create OpenCL CL_MEM_USE_HOST_PTR buffer
            t_cl0 = time.perf_counter()
            cl_flags = mem_flags | cl.mem_flags.USE_HOST_PTR
            cl_buffer = cl.Buffer(self._context, cl_flags, hostbuf=host_alloc.array)
            t_cl_ms = (time.perf_counter() - t_cl0) * 1000.0

            new_entry = HostBufferEntry(
                cl_buffer=cl_buffer,
                host_alloc=host_alloc,
                capacity_bytes=required_bytes,
                mem_flags=mem_flags,
                tag=tag,
                metadata=metadata or {},
            )
            self._buffers[key] = new_entry

            self.stats["host_alloc_count"] += 1
            self.stats["cl_buf_create_count"] += 1
            self.stats["total_allocated_host_bytes"] += required_bytes
            self.stats["current_pooled_host_bytes"] += required_bytes
            if self.stats["current_pooled_host_bytes"] > self.stats["peak_pooled_host_bytes"]:
                self.stats["peak_pooled_host_bytes"] = self.stats["current_pooled_host_bytes"]

            return HostBufferResult(
                cl_buffer,
                host_alloc,
                False,
                t_h_ms,
                t_cl_ms,
                staging_time_ms=t_copy_ms,
                lookup_time_ms=t_lookup_ms,
            )

    def record_event(self, tag: str, mem_flags: int, event: Any) -> None:
        """Register completion event to track buffer in-flight state."""
        key = (tag, int(mem_flags))
        with self._lock:
            entry = self._buffers.get(key)
            if entry is not None:
                entry.last_event = event

    def clear(self) -> None:
        """Deterministic cleanup: waits on in-flight events and releases OpenCL handles and host allocations."""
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
                entry.host_alloc = None
                entry.last_event = None

            self._buffers.clear()
            self.stats["current_pooled_host_bytes"] = 0

    def get_memory_usage(self) -> Dict[str, Any]:
        """Return diagnostic metrics of the host-backed memory manager."""
        with self._lock:
            return {
                "active_buffer_count": len(self._buffers),
                "current_pooled_host_bytes": self.stats["current_pooled_host_bytes"],
                "current_pooled_host_mb": round(self.stats["current_pooled_host_bytes"] / (1024 * 1024), 4),
                "peak_pooled_host_bytes": self.stats["peak_pooled_host_bytes"],
                "peak_pooled_host_mb": round(self.stats["peak_pooled_host_bytes"] / (1024 * 1024), 4),
                "total_allocated_host_bytes": self.stats["total_allocated_host_bytes"],
                "host_alloc_count": self.stats["host_alloc_count"],
                "cl_buf_create_count": self.stats["cl_buf_create_count"],
                "reuse_count": self.stats["reuse_count"],
                "resize_count": self.stats["resize_count"],
                "alignment_bytes": self.alignment,
            }
