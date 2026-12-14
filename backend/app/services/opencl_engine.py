"""
PixelForge OpenCL Engine.

Provides hardware-accelerated image-processing execution using OpenCL C kernels
executed on detected GPU/accelerator hardware (such as Intel UHD Graphics).

Key Architecture Protocols:
  - Dynamic runtime discovery (never assumes or hardcodes hardware).
  - Explicit timing boundaries:
      * h2d_time_ms: Host-to-Device buffer transfer/staging time (OpenCL profiling event).
      * kernel_time_ms: Pure GPU kernel execution time (OpenCL profiling event).
      * d2h_time_ms: Device-to-Host buffer readback time (OpenCL profiling event).
      * end_to_end_ms: Total monotonic wall-clock latency (perf_counter).
      * Note: On Intel Integrated GPUs, memory is physically shared; H2D and D2H
        measure driver staging and unified memory caching overhead, not PCIe latency.
  - Phase 5 Heterogeneous Memory Strategies:
      * 'conventional': Ephemeral buffer allocation per execution (Control baseline).
      * 'persistent': Capacity-based persistent buffer pooling via OpenCLBufferManager.
  - Zero simulated/mocked GPU timing: If hardware is unavailable, raises OpenCLUnavailableError.
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Lazy / safe import of pyopencl to ensure graceful fallback if driver is absent
try:
    import pyopencl as cl
    _PYOPENCL_IMPORTED = True
except ImportError:
    cl = None
    _PYOPENCL_IMPORTED = False

from .phase_5b_1_buffer_manager import OpenCLBufferManager
from .phase_5b_2_host_memory import OpenCLHostMemoryManager


class OpenCLUnavailableError(RuntimeError):
    """Raised when OpenCL hardware or context cannot be initialized."""
    pass


@dataclass
class OpenCLDeviceInfo:
    platform_name: str
    platform_vendor: str
    platform_version: str
    device_name: str
    device_vendor: str
    device_type: str
    device_version: str
    driver_version: str
    max_compute_units: int
    max_work_group_size: int
    global_mem_size_bytes: int
    is_integrated: bool


@dataclass
class OpenCLProfileResult:
    h2d_time_ms: Optional[float]
    kernel_time_ms: float
    d2h_time_ms: Optional[float]
    end_to_end_ms: float
    # Phase 5 Heterogeneous Memory Instrumentation
    buf_alloc_time_ms: Optional[float] = None
    reuse_lookup_time_ms: Optional[float] = None
    sync_time_ms: Optional[float] = None
    buffer_reused: bool = False
    # Phase 5B.2 Host-Backed Memory Instrumentation
    host_alloc_time_ms: Optional[float] = None
    map_time_ms: Optional[float] = None
    unmap_time_ms: Optional[float] = None
    strategy: str = "conventional"
    # Phase 5B.2.2 Disaggregated Timing Instrumentation
    host_input_staging_ms: Optional[float] = None
    kernel_wait_ms: Optional[float] = None
    host_output_copy_ms: Optional[float] = None
    residual_time_ms: Optional[float] = None


class OpenCLEngine:
    """Manages OpenCL runtime, compilation, buffers, and execution."""

    _instance = None

    def __init__(self, kernels_dir: Path | None = None):
        self.kernels_dir = kernels_dir or (
            Path(__file__).resolve().parent.parent.parent.parent / "compute" / "opencl" / "kernels"
        )
        self.is_available = False
        self.device_info: OpenCLDeviceInfo | None = None
        self.unavailable_reason: str | None = None
        self.context: Any = None
        self.queue: Any = None
        self._programs: dict[str, Any] = {}
        self._kernels: dict[str, Any] = {}
        self.buffer_manager = OpenCLBufferManager()
        self.host_memory_manager = OpenCLHostMemoryManager()

        self._initialize_device()

    def _initialize_device(self) -> None:
        """Dynamically detect and initialize OpenCL platform and GPU device."""
        if not _PYOPENCL_IMPORTED:
            self.unavailable_reason = "PyOpenCL Python package is not installed."
            return

        try:
            platforms = cl.get_platforms()
            if not platforms:
                self.unavailable_reason = "No OpenCL platforms found on this system."
                return

            # Priority 1: Search for CL_DEVICE_TYPE_GPU
            selected_platform = None
            selected_device = None

            for p in platforms:
                gpus = p.get_devices(device_type=cl.device_type.GPU)
                if gpus:
                    selected_platform = p
                    selected_device = gpus[0]
                    break

            # Priority 2: Fall back to any device if no GPU is found
            if selected_device is None:
                for p in platforms:
                    devs = p.get_devices()
                    if devs:
                        selected_platform = p
                        selected_device = devs[0]
                        break

            if selected_device is None:
                self.unavailable_reason = "No OpenCL-compatible compute devices found."
                return

            # Create context and profiling-enabled command queue
            self.context = cl.Context([selected_device])
            self.queue = cl.CommandQueue(
                self.context,
                properties=cl.command_queue_properties.PROFILING_ENABLE,
            )
            self.buffer_manager.set_context(self.context)
            self.host_memory_manager.set_context(self.context)

            dev_type_str = cl.device_type.to_string(selected_device.type)
            # Determine if integrated: Intel UHD/Iris or shared host memory
            is_integrated = (
                "intel" in selected_device.vendor.lower()
                and ("uhd" in selected_device.name.lower() or "iris" in selected_device.name.lower() or "hd" in selected_device.name.lower())
            ) or bool(selected_device.type & cl.device_type.GPU and "intel" in selected_device.name.lower())

            self.device_info = OpenCLDeviceInfo(
                platform_name=str(selected_platform.name).strip(),
                platform_vendor=str(selected_platform.vendor).strip(),
                platform_version=str(selected_platform.version).strip(),
                device_name=str(selected_device.name).strip(),
                device_vendor=str(selected_device.vendor).strip(),
                device_type=dev_type_str,
                device_version=str(selected_device.version).strip(),
                driver_version=str(selected_device.driver_version).strip(),
                max_compute_units=int(selected_device.max_compute_units),
                max_work_group_size=int(selected_device.max_work_group_size),
                global_mem_size_bytes=int(selected_device.global_mem_size),
                is_integrated=is_integrated,
            )
            self.is_available = True
            # Pre-compile programs to ensure thread safety and eliminate request JIT latency
            self._precompile_all_programs()

        except Exception as e:
            self.is_available = False
            self.unavailable_reason = f"OpenCL initialization failed: {e}"

    def _precompile_all_programs(self) -> None:
        """Pre-compile all kernel files in the main thread with cache_dir=None."""
        kernel_files = [
            "color_conversion.cl",
            "gamma_correction.cl",
            "convolution.cl",
            "bilateral_filter.cl",
            "ciede2000.cl",
            "gamut_mapping.cl",
        ]
        for kf in kernel_files:
            try:
                self.get_program(kf)
            except Exception as e:
                # Precompilation non-fatal at init; individual calls report details
                pass

    def ensure_available(self) -> None:
        """Raise OpenCLUnavailableError if OpenCL GPU acceleration is not operational."""
        if not self.is_available or self.context is None or self.queue is None:
            reason = self.unavailable_reason or "OpenCL GPU runtime is not initialized."
            raise OpenCLUnavailableError(f"OpenCL hardware execution unavailable: {reason}")

    def get_program(self, kernel_file: str) -> Any:
        """Retrieve or compile OpenCL program from source."""
        self.ensure_available()
        if kernel_file in self._programs:
            return self._programs[kernel_file]

        src_path = self.kernels_dir / kernel_file
        if not src_path.exists():
            raise FileNotFoundError(f"OpenCL kernel source not found at: {src_path}")

        source = src_path.read_text(encoding="utf-8")
        try:
            # -cl-fast-relaxed-math provides standard GPU numerical optimizations
            # cache_dir=None bypasses system temp cache permission restrictions on Windows
            prog = cl.Program(self.context, source).build(options=["-cl-fast-relaxed-math"], cache_dir=None)
            self._programs[kernel_file] = prog
            return prog
        except Exception as e:
            raise RuntimeError(f"Failed to compile OpenCL program '{kernel_file}': {e}") from e

    def get_kernel(self, kernel_file: str, kernel_name: str) -> Any:
        """Retrieve kernel function object from compiled program."""
        key = f"{kernel_file}::{kernel_name}"
        if key in self._kernels:
            return self._kernels[key]

        prog = self.get_program(kernel_file)
        try:
            knl = getattr(prog, kernel_name)
            self._kernels[key] = knl
            return knl
        except AttributeError:
            raise RuntimeError(f"Kernel function '{kernel_name}' not found in program '{kernel_file}'")

    def cleanup_buffers(self) -> None:
        """Release all pooled buffers in the buffer manager and host memory manager."""
        if hasattr(self, "buffer_manager") and self.buffer_manager is not None:
            self.buffer_manager.clear()
        if hasattr(self, "host_memory_manager") and self.host_memory_manager is not None:
            self.host_memory_manager.clear()

    def get_buffer_memory_usage(self) -> Dict[str, Any]:
        """Return active buffer pool and host memory statistics."""
        usage: Dict[str, Any] = {}
        if hasattr(self, "buffer_manager") and self.buffer_manager is not None:
            usage.update(self.buffer_manager.get_memory_usage())
        if hasattr(self, "host_memory_manager") and self.host_memory_manager is not None:
            usage["host_memory"] = self.host_memory_manager.get_memory_usage()
        return usage

    # ── Kernel 1: Color Conversion (RGB to Grayscale) ────────────────────────

    def rgb_to_gray(
        self, image: np.ndarray, buffer_strategy: str = "conventional"
    ) -> Tuple[np.ndarray, OpenCLProfileResult]:
        """
        Convert RGB image to Grayscale using ITU-R BT.601 on OpenCL GPU.
        Returns: (gray_array [H, W], profile_result)
        """
        self.ensure_available()
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image: got shape {image.shape}")

        height, width, _ = image.shape
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty((height, width), dtype=np.uint8)

        knl = self.get_kernel("color_conversion.cl", "rgb_to_gray")
        mf = cl.mem_flags

        # Total wall-clock timing start
        t_wall_start = time.perf_counter()

        if buffer_strategy == "host_backed":
            src_res = self.host_memory_manager.get_or_create_host_buffer(
                "rgb_to_gray_src", src.shape, src.dtype, mf.READ_ONLY, host_data=src
            )
            dst_res = self.host_memory_manager.get_or_create_host_buffer(
                "rgb_to_gray_dst", dst.shape, dst.dtype, mf.READ_WRITE
            )
            src_buf, src_host = src_res.cl_buffer, src_res.host_alloc
            dst_buf, dst_host = dst_res.cl_buffer, dst_res.host_alloc
            buffer_reused = src_res.is_reused and dst_res.is_reused

            host_input_staging_ms = round(src_res.staging_time_ms + dst_res.staging_time_ms, 4)
            reuse_lookup_time_ms = round(src_res.lookup_time_ms + dst_res.lookup_time_ms, 4) if buffer_reused else None
            host_alloc_time_ms = round(src_res.host_alloc_time_ms + dst_res.host_alloc_time_ms, 4) if not buffer_reused else None
            buf_alloc_time_ms = round(src_res.cl_buf_create_time_ms + dst_res.cl_buf_create_time_ms, 4) if not buffer_reused else None

            global_size = (width, height)
            evt_kernel = knl(
                self.queue,
                global_size,
                None,
                src_buf,
                dst_buf,
                np.int32(width),
                np.int32(height),
            )

            # Explicit kernel synchronization to decouple kernel execution from map timing
            t_wait_s = time.perf_counter()
            evt_kernel.wait()
            kernel_wait_ms = (time.perf_counter() - t_wait_s) * 1000.0

            # Pure mapping timing (kernel already completed)
            t_map_s = time.perf_counter()
            mapped_dst, evt_map = cl.enqueue_map_buffer(
                self.queue,
                dst_buf,
                cl.map_flags.READ,
                offset=0,
                shape=dst.shape,
                dtype=dst.dtype,
                is_blocking=True,
            )
            map_time_ms = (time.perf_counter() - t_map_s) * 1000.0

            # Host output copy timing
            t_out_s = time.perf_counter()
            np.copyto(dst, mapped_dst)
            host_output_copy_ms = (time.perf_counter() - t_out_s) * 1000.0

            # Unmap timing
            t_unmap_s = time.perf_counter()
            mapped_dst.base.release()
            unmap_time_ms = (time.perf_counter() - t_unmap_s) * 1000.0

            self.host_memory_manager.record_event("rgb_to_gray_src", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("rgb_to_gray_dst", mf.READ_WRITE, evt_map or evt_kernel)

            t_wall_end = time.perf_counter()
            kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
            e2e_ms = (t_wall_end - t_wall_start) * 1000.0

            non_overlap_accounted = (
                host_input_staging_ms +
                (reuse_lookup_time_ms or 0.0) +
                (host_alloc_time_ms or 0.0) +
                (buf_alloc_time_ms or 0.0) +
                kernel_wait_ms +
                map_time_ms +
                host_output_copy_ms +
                unmap_time_ms
            )
            residual_ms = max(0.0, e2e_ms - non_overlap_accounted)

            profile = OpenCLProfileResult(
                h2d_time_ms=None,
                kernel_time_ms=round(kernel_ms, 4),
                d2h_time_ms=None,
                end_to_end_ms=round(e2e_ms, 4),
                buf_alloc_time_ms=buf_alloc_time_ms,
                reuse_lookup_time_ms=reuse_lookup_time_ms,
                sync_time_ms=None,
                buffer_reused=buffer_reused,
                host_alloc_time_ms=host_alloc_time_ms,
                map_time_ms=round(map_time_ms, 4),
                unmap_time_ms=round(unmap_time_ms, 4),
                strategy="host_backed",
                host_input_staging_ms=round(host_input_staging_ms, 4),
                kernel_wait_ms=round(kernel_wait_ms, 4),
                host_output_copy_ms=round(host_output_copy_ms, 4),
                residual_time_ms=round(residual_ms, 4),
            )
            return dst, profile

        elif buffer_strategy == "persistent":
            src_buf, reused_src, t_src = self.buffer_manager.get_or_create(
                "rgb_to_gray_src", src.nbytes, mf.READ_ONLY
            )
            dst_buf, reused_dst, t_dst = self.buffer_manager.get_or_create(
                "rgb_to_gray_dst", dst.nbytes, mf.WRITE_ONLY
            )
            buffer_reused = reused_src and reused_dst
            if buffer_reused:
                buf_alloc_time_ms = None
                reuse_lookup_time_ms = round(t_src + t_dst, 4)
            else:
                buf_alloc_time_ms = round(t_src + t_dst, 4)
                reuse_lookup_time_ms = None
        else:
            t_alloc_start = time.perf_counter()
            src_buf = cl.Buffer(self.context, mf.READ_ONLY, src.nbytes)
            dst_buf = cl.Buffer(self.context, mf.WRITE_ONLY, dst.nbytes)
            t_alloc_end = time.perf_counter()
            buf_alloc_time_ms = round((t_alloc_end - t_alloc_start) * 1000.0, 4)
            reuse_lookup_time_ms = None
            buffer_reused = False

        evt_h2d = cl.enqueue_copy(self.queue, src_buf, src, is_blocking=False)

        # Kernel dispatch with 2D global work items
        global_size = (width, height)
        evt_kernel = knl(
            self.queue,
            global_size,
            None,
            src_buf,
            dst_buf,
            np.int32(width),
            np.int32(height),
            wait_for=[evt_h2d],
        )

        # Device-to-Host transfer
        evt_d2h = cl.enqueue_copy(self.queue, dst, dst_buf, is_blocking=True, wait_for=[evt_kernel])

        if buffer_strategy == "persistent":
            self.buffer_manager.record_event("rgb_to_gray_src", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("rgb_to_gray_dst", mf.WRITE_ONLY, evt_d2h)

        # Total wall-clock timing end
        t_wall_end = time.perf_counter()

        # Extract independent OpenCL profiling event timings (nanoseconds -> milliseconds)
        h2d_ms = (evt_h2d.profile.end - evt_h2d.profile.start) / 1e6
        kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
        d2h_ms = (evt_d2h.profile.end - evt_d2h.profile.start) / 1e6
        e2e_ms = (t_wall_end - t_wall_start) * 1000.0

        setup_overhead = (buf_alloc_time_ms or 0.0) + (reuse_lookup_time_ms or 0.0)
        residual_ms = max(0.0, e2e_ms - (setup_overhead + h2d_ms + kernel_ms + d2h_ms))

        profile = OpenCLProfileResult(
            h2d_time_ms=round(h2d_ms, 4),
            kernel_time_ms=round(kernel_ms, 4),
            d2h_time_ms=round(d2h_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            buf_alloc_time_ms=buf_alloc_time_ms,
            reuse_lookup_time_ms=reuse_lookup_time_ms,
            sync_time_ms=None,
            buffer_reused=buffer_reused,
            host_alloc_time_ms=None,
            map_time_ms=None,
            unmap_time_ms=None,
            strategy=buffer_strategy,
            host_input_staging_ms=None,
            kernel_wait_ms=None,
            host_output_copy_ms=None,
            residual_time_ms=round(residual_ms, 4),
        )
        return dst, profile

    # ── Kernel 2: Gamma Correction ───────────────────────────────────────────

    def gamma_correction(
        self, image: np.ndarray, gamma: float = 2.2, buffer_strategy: str = "conventional"
    ) -> Tuple[np.ndarray, OpenCLProfileResult]:
        """
        Apply power-law gamma correction V_out = 255 * (V_in/255)^gamma on OpenCL GPU.
        Returns: (corrected_image, profile_result)
        """
        self.ensure_available()
        if gamma <= 0.0 or not math.isfinite(gamma):
            raise ValueError(f"Gamma exponent must be strictly positive and finite: got {gamma}")

        total_elements = image.size
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        knl = self.get_kernel("gamma_correction.cl", "gamma_correction")
        mf = cl.mem_flags

        t_wall_start = time.perf_counter()

        if buffer_strategy == "host_backed":
            src_res = self.host_memory_manager.get_or_create_host_buffer(
                "gamma_src", src.shape, src.dtype, mf.READ_ONLY, host_data=src
            )
            dst_res = self.host_memory_manager.get_or_create_host_buffer(
                "gamma_dst", dst.shape, dst.dtype, mf.READ_WRITE
            )
            src_buf, src_host = src_res.cl_buffer, src_res.host_alloc
            dst_buf, dst_host = dst_res.cl_buffer, dst_res.host_alloc
            buffer_reused = src_res.is_reused and dst_res.is_reused

            host_input_staging_ms = round(src_res.staging_time_ms + dst_res.staging_time_ms, 4)
            reuse_lookup_time_ms = round(src_res.lookup_time_ms + dst_res.lookup_time_ms, 4) if buffer_reused else None
            host_alloc_time_ms = round(src_res.host_alloc_time_ms + dst_res.host_alloc_time_ms, 4) if not buffer_reused else None
            buf_alloc_time_ms = round(src_res.cl_buf_create_time_ms + dst_res.cl_buf_create_time_ms, 4) if not buffer_reused else None

            evt_kernel = knl(
                self.queue,
                (total_elements,),
                None,
                src_buf,
                dst_buf,
                np.int32(total_elements),
                np.float32(gamma),
            )

            # Explicit kernel synchronization before mapping
            t_wait_s = time.perf_counter()
            evt_kernel.wait()
            kernel_wait_ms = (time.perf_counter() - t_wait_s) * 1000.0

            # Pure mapping timing
            t_map_s = time.perf_counter()
            mapped_dst, evt_map = cl.enqueue_map_buffer(
                self.queue,
                dst_buf,
                cl.map_flags.READ,
                offset=0,
                shape=dst.shape,
                dtype=dst.dtype,
                is_blocking=True,
            )
            map_time_ms = (time.perf_counter() - t_map_s) * 1000.0

            # Host output copy timing
            t_out_s = time.perf_counter()
            np.copyto(dst, mapped_dst)
            host_output_copy_ms = (time.perf_counter() - t_out_s) * 1000.0

            # Unmap timing
            t_unmap_s = time.perf_counter()
            mapped_dst.base.release()
            unmap_time_ms = (time.perf_counter() - t_unmap_s) * 1000.0

            self.host_memory_manager.record_event("gamma_src", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("gamma_dst", mf.READ_WRITE, evt_map or evt_kernel)

            t_wall_end = time.perf_counter()
            kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
            e2e_ms = (t_wall_end - t_wall_start) * 1000.0

            non_overlap_accounted = (
                host_input_staging_ms +
                (reuse_lookup_time_ms or 0.0) +
                (host_alloc_time_ms or 0.0) +
                (buf_alloc_time_ms or 0.0) +
                kernel_wait_ms +
                map_time_ms +
                host_output_copy_ms +
                unmap_time_ms
            )
            residual_ms = max(0.0, e2e_ms - non_overlap_accounted)

            profile = OpenCLProfileResult(
                h2d_time_ms=None,
                kernel_time_ms=round(kernel_ms, 4),
                d2h_time_ms=None,
                end_to_end_ms=round(e2e_ms, 4),
                buf_alloc_time_ms=buf_alloc_time_ms,
                reuse_lookup_time_ms=reuse_lookup_time_ms,
                sync_time_ms=None,
                buffer_reused=buffer_reused,
                host_alloc_time_ms=host_alloc_time_ms,
                map_time_ms=round(map_time_ms, 4),
                unmap_time_ms=round(unmap_time_ms, 4),
                strategy="host_backed",
                host_input_staging_ms=round(host_input_staging_ms, 4),
                kernel_wait_ms=round(kernel_wait_ms, 4),
                host_output_copy_ms=round(host_output_copy_ms, 4),
                residual_time_ms=round(residual_ms, 4),
            )
            return dst, profile

        elif buffer_strategy == "persistent":
            src_buf, reused_src, t_src = self.buffer_manager.get_or_create(
                "gamma_src", src.nbytes, mf.READ_ONLY
            )
            dst_buf, reused_dst, t_dst = self.buffer_manager.get_or_create(
                "gamma_dst", dst.nbytes, mf.WRITE_ONLY
            )
            buffer_reused = reused_src and reused_dst
            if buffer_reused:
                buf_alloc_time_ms = None
                reuse_lookup_time_ms = round(t_src + t_dst, 4)
            else:
                buf_alloc_time_ms = round(t_src + t_dst, 4)
                reuse_lookup_time_ms = None
        else:
            t_alloc_start = time.perf_counter()
            src_buf = cl.Buffer(self.context, mf.READ_ONLY, src.nbytes)
            dst_buf = cl.Buffer(self.context, mf.WRITE_ONLY, dst.nbytes)
            t_alloc_end = time.perf_counter()
            buf_alloc_time_ms = round((t_alloc_end - t_alloc_start) * 1000.0, 4)
            reuse_lookup_time_ms = None
            buffer_reused = False

        evt_h2d = cl.enqueue_copy(self.queue, src_buf, src, is_blocking=False)

        evt_kernel = knl(
            self.queue,
            (total_elements,),
            None,
            src_buf,
            dst_buf,
            np.int32(total_elements),
            np.float32(gamma),
            wait_for=[evt_h2d],
        )

        evt_d2h = cl.enqueue_copy(self.queue, dst, dst_buf, is_blocking=True, wait_for=[evt_kernel])

        if buffer_strategy == "persistent":
            self.buffer_manager.record_event("gamma_src", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("gamma_dst", mf.WRITE_ONLY, evt_d2h)

        t_wall_end = time.perf_counter()

        h2d_ms = (evt_h2d.profile.end - evt_h2d.profile.start) / 1e6
        kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
        d2h_ms = (evt_d2h.profile.end - evt_d2h.profile.start) / 1e6
        e2e_ms = (t_wall_end - t_wall_start) * 1000.0

        setup_overhead = (buf_alloc_time_ms or 0.0) + (reuse_lookup_time_ms or 0.0)
        residual_ms = max(0.0, e2e_ms - (setup_overhead + h2d_ms + kernel_ms + d2h_ms))

        profile = OpenCLProfileResult(
            h2d_time_ms=round(h2d_ms, 4),
            kernel_time_ms=round(kernel_ms, 4),
            d2h_time_ms=round(d2h_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            buf_alloc_time_ms=buf_alloc_time_ms,
            reuse_lookup_time_ms=reuse_lookup_time_ms,
            sync_time_ms=None,
            buffer_reused=buffer_reused,
            host_alloc_time_ms=None,
            map_time_ms=None,
            unmap_time_ms=None,
            strategy=buffer_strategy,
            host_input_staging_ms=None,
            kernel_wait_ms=None,
            host_output_copy_ms=None,
            residual_time_ms=round(residual_ms, 4),
        )
        return dst, profile

    # ── Kernel 3: Spatial Convolution (Gaussian Blur & Sharpen) ──────────────

    def gaussian_blur(
        self, image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0, buffer_strategy: str = "conventional"
    ) -> Tuple[np.ndarray, OpenCLProfileResult]:
        """
        Two-pass separable Gaussian blur on OpenCL GPU with clamped borders.
        Returns: (blurred_image, profile_result)
        """
        self.ensure_available()
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image: got shape {image.shape}")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"Gaussian kernel_size must be positive odd integer: got {kernel_size}")
        if sigma <= 0.0 or not math.isfinite(sigma):
            raise ValueError(f"Gaussian sigma must be positive: got {sigma}")

        height, width, _ = image.shape
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        # Generate 1D normalized Gaussian weights matching CPU implementation
        radius = kernel_size // 2
        two_sigma_sq = 2.0 * sigma * sigma
        k_indices = np.arange(-radius, radius + 1, dtype=np.float32)
        weights = np.exp(-(k_indices ** 2) / two_sigma_sq)
        weights = (weights / np.sum(weights)).astype(np.float32)

        knl_h = self.get_kernel("convolution.cl", "gaussian_blur_horizontal")
        knl_v = self.get_kernel("convolution.cl", "gaussian_blur_vertical")
        mf = cl.mem_flags
        inter_nbytes = width * height * 3 * 4  # Float intermediate buffer

        t_wall_start = time.perf_counter()

        if buffer_strategy == "host_backed":
            src_res = self.host_memory_manager.get_or_create_host_buffer(
                "gaussian_src", src.shape, src.dtype, mf.READ_ONLY, host_data=src
            )
            w_res = self.host_memory_manager.get_or_create_host_buffer(
                "gaussian_weights", weights.shape, weights.dtype, mf.READ_ONLY, host_data=weights
            )
            inter_buf, reused_inter, t_inter = self.buffer_manager.get_or_create(
                "gaussian_inter", inter_nbytes, mf.READ_WRITE
            )
            dst_res = self.host_memory_manager.get_or_create_host_buffer(
                "gaussian_dst", dst.shape, dst.dtype, mf.READ_WRITE
            )
            src_buf, src_host = src_res.cl_buffer, src_res.host_alloc
            w_buf, w_host = w_res.cl_buffer, w_res.host_alloc
            dst_buf, dst_host = dst_res.cl_buffer, dst_res.host_alloc

            buffer_reused = src_res.is_reused and w_res.is_reused and reused_inter and dst_res.is_reused
            host_input_staging_ms = round(src_res.staging_time_ms + w_res.staging_time_ms, 4)

            lookup_sum = src_res.lookup_time_ms + w_res.lookup_time_ms + (t_inter if reused_inter else 0.0) + dst_res.lookup_time_ms
            alloc_sum = src_res.host_alloc_time_ms + w_res.host_alloc_time_ms + dst_res.host_alloc_time_ms
            cl_alloc_sum = src_res.cl_buf_create_time_ms + w_res.cl_buf_create_time_ms + (t_inter if not reused_inter else 0.0) + dst_res.cl_buf_create_time_ms

            reuse_lookup_time_ms = round(lookup_sum, 4) if buffer_reused else None
            host_alloc_time_ms = round(alloc_sum, 4) if not buffer_reused else None
            buf_alloc_time_ms = round(cl_alloc_sum, 4) if not buffer_reused else None

            global_size = (width, height)
            evt_k1 = knl_h(
                self.queue,
                global_size,
                None,
                src_buf,
                inter_buf,
                w_buf,
                np.int32(width),
                np.int32(height),
                np.int32(kernel_size),
            )
            evt_k2 = knl_v(
                self.queue,
                global_size,
                None,
                inter_buf,
                dst_buf,
                w_buf,
                np.int32(width),
                np.int32(height),
                np.int32(kernel_size),
                wait_for=[evt_k1],
            )

            # Explicit kernel synchronization to eliminate map timing overlap
            t_wait_s = time.perf_counter()
            evt_k2.wait()
            kernel_wait_ms = (time.perf_counter() - t_wait_s) * 1000.0

            # Pure mapping timing (both kernel passes completed)
            t_map_s = time.perf_counter()
            mapped_dst, evt_map = cl.enqueue_map_buffer(
                self.queue,
                dst_buf,
                cl.map_flags.READ,
                offset=0,
                shape=dst.shape,
                dtype=dst.dtype,
                is_blocking=True,
            )
            map_time_ms = (time.perf_counter() - t_map_s) * 1000.0

            # Host output copy timing
            t_out_s = time.perf_counter()
            np.copyto(dst, mapped_dst)
            host_output_copy_ms = (time.perf_counter() - t_out_s) * 1000.0

            # Unmap timing
            t_unmap_s = time.perf_counter()
            mapped_dst.base.release()
            unmap_time_ms = (time.perf_counter() - t_unmap_s) * 1000.0

            self.host_memory_manager.record_event("gaussian_src", mf.READ_ONLY, evt_k1)
            self.host_memory_manager.record_event("gaussian_weights", mf.READ_ONLY, evt_k2)
            self.buffer_manager.record_event("gaussian_inter", mf.READ_WRITE, evt_k2)
            self.host_memory_manager.record_event("gaussian_dst", mf.READ_WRITE, evt_map or evt_k2)

            t_wall_end = time.perf_counter()
            k1_ms = (evt_k1.profile.end - evt_k1.profile.start) / 1e6
            k2_ms = (evt_k2.profile.end - evt_k2.profile.start) / 1e6
            kernel_ms = k1_ms + k2_ms
            e2e_ms = (t_wall_end - t_wall_start) * 1000.0

            non_overlap_accounted = (
                host_input_staging_ms +
                (reuse_lookup_time_ms or 0.0) +
                (host_alloc_time_ms or 0.0) +
                (buf_alloc_time_ms or 0.0) +
                kernel_wait_ms +
                map_time_ms +
                host_output_copy_ms +
                unmap_time_ms
            )
            residual_ms = max(0.0, e2e_ms - non_overlap_accounted)

            profile = OpenCLProfileResult(
                h2d_time_ms=None,
                kernel_time_ms=round(kernel_ms, 4),
                d2h_time_ms=None,
                end_to_end_ms=round(e2e_ms, 4),
                buf_alloc_time_ms=buf_alloc_time_ms,
                reuse_lookup_time_ms=reuse_lookup_time_ms,
                sync_time_ms=None,
                buffer_reused=buffer_reused,
                host_alloc_time_ms=host_alloc_time_ms,
                map_time_ms=round(map_time_ms, 4),
                unmap_time_ms=round(unmap_time_ms, 4),
                strategy="host_backed",
                host_input_staging_ms=round(host_input_staging_ms, 4),
                kernel_wait_ms=round(kernel_wait_ms, 4),
                host_output_copy_ms=round(host_output_copy_ms, 4),
                residual_time_ms=round(residual_ms, 4),
            )
            return dst, profile

        elif buffer_strategy == "persistent":
            src_buf, reused_src, t_src = self.buffer_manager.get_or_create(
                "gaussian_src", src.nbytes, mf.READ_ONLY
            )
            weights_buf, reused_w, t_w = self.buffer_manager.get_or_create(
                "gaussian_weights", weights.nbytes, mf.READ_ONLY
            )
            inter_buf, reused_inter, t_inter = self.buffer_manager.get_or_create(
                "gaussian_inter", inter_nbytes, mf.READ_WRITE
            )
            dst_buf, reused_dst, t_dst = self.buffer_manager.get_or_create(
                "gaussian_dst", dst.nbytes, mf.WRITE_ONLY
            )
            buffer_reused = reused_src and reused_w and reused_inter and reused_dst
            if buffer_reused:
                buf_alloc_time_ms = None
                reuse_lookup_time_ms = round(t_src + t_w + t_inter + t_dst, 4)
            else:
                buf_alloc_time_ms = round(t_src + t_w + t_inter + t_dst, 4)
                reuse_lookup_time_ms = None
        else:
            t_alloc_start = time.perf_counter()
            src_buf = cl.Buffer(self.context, mf.READ_ONLY, src.nbytes)
            weights_buf = cl.Buffer(self.context, mf.READ_ONLY, weights.nbytes)
            inter_buf = cl.Buffer(self.context, mf.READ_WRITE, inter_nbytes)
            dst_buf = cl.Buffer(self.context, mf.WRITE_ONLY, dst.nbytes)
            t_alloc_end = time.perf_counter()
            buf_alloc_time_ms = round((t_alloc_end - t_alloc_start) * 1000.0, 4)
            reuse_lookup_time_ms = None
            buffer_reused = False

        evt_h2d_src = cl.enqueue_copy(self.queue, src_buf, src, is_blocking=False)
        evt_h2d_w = cl.enqueue_copy(self.queue, weights_buf, weights, is_blocking=False)

        global_size = (width, height)

        # Pass 1: Horizontal
        evt_k1 = knl_h(
            self.queue,
            global_size,
            None,
            src_buf,
            inter_buf,
            weights_buf,
            np.int32(width),
            np.int32(height),
            np.int32(kernel_size),
            wait_for=[evt_h2d_src, evt_h2d_w],
        )

        # Pass 2: Vertical
        evt_k2 = knl_v(
            self.queue,
            global_size,
            None,
            inter_buf,
            dst_buf,
            weights_buf,
            np.int32(width),
            np.int32(height),
            np.int32(kernel_size),
            wait_for=[evt_k1],
        )

        # Device-to-Host transfer
        evt_d2h = cl.enqueue_copy(self.queue, dst, dst_buf, is_blocking=True, wait_for=[evt_k2])

        if buffer_strategy == "persistent":
            self.buffer_manager.record_event("gaussian_src", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("gaussian_weights", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("gaussian_inter", mf.READ_WRITE, evt_d2h)
            self.buffer_manager.record_event("gaussian_dst", mf.WRITE_ONLY, evt_d2h)

        t_wall_end = time.perf_counter()

        h2d_ms = (evt_h2d_src.profile.end - evt_h2d_src.profile.start) / 1e6
        k1_ms = (evt_k1.profile.end - evt_k1.profile.start) / 1e6
        k2_ms = (evt_k2.profile.end - evt_k2.profile.start) / 1e6
        kernel_ms = k1_ms + k2_ms
        d2h_ms = (evt_d2h.profile.end - evt_d2h.profile.start) / 1e6
        e2e_ms = (t_wall_end - t_wall_start) * 1000.0

        setup_overhead = (buf_alloc_time_ms or 0.0) + (reuse_lookup_time_ms or 0.0)
        residual_ms = max(0.0, e2e_ms - (setup_overhead + h2d_ms + kernel_ms + d2h_ms))

        profile = OpenCLProfileResult(
            h2d_time_ms=round(h2d_ms, 4),
            kernel_time_ms=round(kernel_ms, 4),
            d2h_time_ms=round(d2h_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            buf_alloc_time_ms=buf_alloc_time_ms,
            reuse_lookup_time_ms=reuse_lookup_time_ms,
            sync_time_ms=None,
            buffer_reused=buffer_reused,
            host_alloc_time_ms=None,
            map_time_ms=None,
            unmap_time_ms=None,
            strategy=buffer_strategy,
            host_input_staging_ms=None,
            kernel_wait_ms=None,
            host_output_copy_ms=None,
            residual_time_ms=round(residual_ms, 4),
        )
        return dst, profile

    def sharpen(
        self, image: np.ndarray, buffer_strategy: str = "conventional"
    ) -> Tuple[np.ndarray, OpenCLProfileResult]:
        """
        3x3 5-point discrete Laplacian sharpening on OpenCL GPU with clamped borders.
        Returns: (sharpened_image, profile_result)
        """
        self.ensure_available()
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image: got shape {image.shape}")

        height, width, _ = image.shape
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        knl = self.get_kernel("convolution.cl", "sharpen")
        mf = cl.mem_flags

        t_wall_start = time.perf_counter()

        if buffer_strategy == "host_backed":
            src_res = self.host_memory_manager.get_or_create_host_buffer(
                "sharpen_src", src.shape, src.dtype, mf.READ_ONLY, host_data=src
            )
            dst_res = self.host_memory_manager.get_or_create_host_buffer(
                "sharpen_dst", dst.shape, dst.dtype, mf.READ_WRITE
            )
            src_buf, src_host = src_res.cl_buffer, src_res.host_alloc
            dst_buf, dst_host = dst_res.cl_buffer, dst_res.host_alloc
            buffer_reused = src_res.is_reused and dst_res.is_reused

            host_input_staging_ms = round(src_res.staging_time_ms + dst_res.staging_time_ms, 4)
            reuse_lookup_time_ms = round(src_res.lookup_time_ms + dst_res.lookup_time_ms, 4) if buffer_reused else None
            host_alloc_time_ms = round(src_res.host_alloc_time_ms + dst_res.host_alloc_time_ms, 4) if not buffer_reused else None
            buf_alloc_time_ms = round(src_res.cl_buf_create_time_ms + dst_res.cl_buf_create_time_ms, 4) if not buffer_reused else None

            global_size = (width, height)
            evt_kernel = knl(
                self.queue,
                global_size,
                None,
                src_buf,
                dst_buf,
                np.int32(width),
                np.int32(height),
            )

            # Explicit kernel synchronization to decouple kernel execution from map timing
            t_wait_s = time.perf_counter()
            evt_kernel.wait()
            kernel_wait_ms = (time.perf_counter() - t_wait_s) * 1000.0

            # Pure mapping timing (kernel already completed)
            t_map_s = time.perf_counter()
            mapped_dst, evt_map = cl.enqueue_map_buffer(
                self.queue,
                dst_buf,
                cl.map_flags.READ,
                offset=0,
                shape=dst.shape,
                dtype=dst.dtype,
                is_blocking=True,
            )
            map_time_ms = (time.perf_counter() - t_map_s) * 1000.0

            # Host output copy timing
            t_out_s = time.perf_counter()
            np.copyto(dst, mapped_dst)
            host_output_copy_ms = (time.perf_counter() - t_out_s) * 1000.0

            # Unmap timing
            t_unmap_s = time.perf_counter()
            mapped_dst.base.release()
            unmap_time_ms = (time.perf_counter() - t_unmap_s) * 1000.0

            self.host_memory_manager.record_event("sharpen_src", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("sharpen_dst", mf.READ_WRITE, evt_map or evt_kernel)

            t_wall_end = time.perf_counter()
            kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
            e2e_ms = (t_wall_end - t_wall_start) * 1000.0

            non_overlap_accounted = (
                host_input_staging_ms +
                (reuse_lookup_time_ms or 0.0) +
                (host_alloc_time_ms or 0.0) +
                (buf_alloc_time_ms or 0.0) +
                kernel_wait_ms +
                map_time_ms +
                host_output_copy_ms +
                unmap_time_ms
            )
            residual_ms = max(0.0, e2e_ms - non_overlap_accounted)

            profile = OpenCLProfileResult(
                h2d_time_ms=None,
                kernel_time_ms=round(kernel_ms, 4),
                d2h_time_ms=None,
                end_to_end_ms=round(e2e_ms, 4),
                buf_alloc_time_ms=buf_alloc_time_ms,
                reuse_lookup_time_ms=reuse_lookup_time_ms,
                sync_time_ms=None,
                buffer_reused=buffer_reused,
                host_alloc_time_ms=host_alloc_time_ms,
                map_time_ms=round(map_time_ms, 4),
                unmap_time_ms=round(unmap_time_ms, 4),
                strategy="host_backed",
                host_input_staging_ms=round(host_input_staging_ms, 4),
                kernel_wait_ms=round(kernel_wait_ms, 4),
                host_output_copy_ms=round(host_output_copy_ms, 4),
                residual_time_ms=round(residual_ms, 4),
            )
            return dst, profile

        elif buffer_strategy == "persistent":
            src_buf, reused_src, t_src = self.buffer_manager.get_or_create(
                "sharpen_src", src.nbytes, mf.READ_ONLY
            )
            dst_buf, reused_dst, t_dst = self.buffer_manager.get_or_create(
                "sharpen_dst", dst.nbytes, mf.WRITE_ONLY
            )
            buffer_reused = reused_src and reused_dst
            if buffer_reused:
                buf_alloc_time_ms = None
                reuse_lookup_time_ms = round(t_src + t_dst, 4)
            else:
                buf_alloc_time_ms = round(t_src + t_dst, 4)
                reuse_lookup_time_ms = None
        else:
            t_alloc_start = time.perf_counter()
            src_buf = cl.Buffer(self.context, mf.READ_ONLY, src.nbytes)
            dst_buf = cl.Buffer(self.context, mf.WRITE_ONLY, dst.nbytes)
            t_alloc_end = time.perf_counter()
            buf_alloc_time_ms = round((t_alloc_end - t_alloc_start) * 1000.0, 4)
            reuse_lookup_time_ms = None
            buffer_reused = False

        evt_h2d = cl.enqueue_copy(self.queue, src_buf, src, is_blocking=False)

        global_size = (width, height)
        evt_kernel = knl(
            self.queue,
            global_size,
            None,
            src_buf,
            dst_buf,
            np.int32(width),
            np.int32(height),
            wait_for=[evt_h2d],
        )

        evt_d2h = cl.enqueue_copy(self.queue, dst, dst_buf, is_blocking=True, wait_for=[evt_kernel])

        if buffer_strategy == "persistent":
            self.buffer_manager.record_event("sharpen_src", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("sharpen_dst", mf.WRITE_ONLY, evt_d2h)

        t_wall_end = time.perf_counter()

        h2d_ms = (evt_h2d.profile.end - evt_h2d.profile.start) / 1e6
        kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
        d2h_ms = (evt_d2h.profile.end - evt_d2h.profile.start) / 1e6
        e2e_ms = (t_wall_end - t_wall_start) * 1000.0

        setup_overhead = (buf_alloc_time_ms or 0.0) + (reuse_lookup_time_ms or 0.0)
        residual_ms = max(0.0, e2e_ms - (setup_overhead + h2d_ms + kernel_ms + d2h_ms))

        profile = OpenCLProfileResult(
            h2d_time_ms=round(h2d_ms, 4),
            kernel_time_ms=round(kernel_ms, 4),
            d2h_time_ms=round(d2h_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            buf_alloc_time_ms=buf_alloc_time_ms,
            reuse_lookup_time_ms=reuse_lookup_time_ms,
            sync_time_ms=None,
            buffer_reused=buffer_reused,
            host_alloc_time_ms=None,
            map_time_ms=None,
            unmap_time_ms=None,
            strategy=buffer_strategy,
            host_input_staging_ms=None,
            kernel_wait_ms=None,
            host_output_copy_ms=None,
            residual_time_ms=round(residual_ms, 4),
        )
        return dst, profile

    # ── Kernel 4: Bilateral Filtering ────────────────────────────────────────

    def bilateral_filter(
        self,
        image: np.ndarray,
        kernel_size: int = 5,
        sigma_spatial: float = 3.0,
        sigma_range: float = 0.1,
        buffer_strategy: str = "conventional",
    ) -> Tuple[np.ndarray, OpenCLProfileResult]:
        """
        Edge-preserving bilateral noise reduction combining spatial and radiometric Gaussian weights.
        Returns: (filtered_image, profile_result)
        """
        self.ensure_available()
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image: got shape {image.shape}")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"Bilateral kernel_size must be positive odd integer: got {kernel_size}")
        if sigma_spatial <= 0.0 or sigma_range <= 0.0:
            raise ValueError(f"Bilateral sigmas must be positive: spatial={sigma_spatial}, range={sigma_range}")

        height, width, _ = image.shape
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        # Precompute 2D spatial Gaussian weights matching CPU computeSpatialWeights()
        radius = kernel_size // 2
        two_sigma_s_sq = 2.0 * sigma_spatial * sigma_spatial
        two_sigma_r_sq = float(2.0 * sigma_range * sigma_range)

        dy, dx = np.meshgrid(
            np.arange(-radius, radius + 1, dtype=np.float32),
            np.arange(-radius, radius + 1, dtype=np.float32),
            indexing="ij",
        )
        spatial_weights = np.exp(-(dx ** 2 + dy ** 2) / two_sigma_s_sq).astype(np.float32)
        spatial_flat = np.ascontiguousarray(spatial_weights.flatten(), dtype=np.float32)

        knl = self.get_kernel("bilateral_filter.cl", "bilateral_filter")
        mf = cl.mem_flags

        t_wall_start = time.perf_counter()

        if buffer_strategy == "host_backed":
            src_res = self.host_memory_manager.get_or_create_host_buffer(
                "bilateral_src", src.shape, src.dtype, mf.READ_ONLY, host_data=src
            )
            w_res = self.host_memory_manager.get_or_create_host_buffer(
                "bilateral_weights", spatial_flat.shape, spatial_flat.dtype, mf.READ_ONLY, host_data=spatial_flat
            )
            dst_res = self.host_memory_manager.get_or_create_host_buffer(
                "bilateral_dst", dst.shape, dst.dtype, mf.READ_WRITE
            )
            src_buf, src_host = src_res.cl_buffer, src_res.host_alloc
            w_buf, w_host = w_res.cl_buffer, w_res.host_alloc
            dst_buf, dst_host = dst_res.cl_buffer, dst_res.host_alloc

            buffer_reused = src_res.is_reused and w_res.is_reused and dst_res.is_reused
            host_input_staging_ms = round(src_res.staging_time_ms + w_res.staging_time_ms, 4)

            lookup_sum = src_res.lookup_time_ms + w_res.lookup_time_ms + dst_res.lookup_time_ms
            alloc_sum = src_res.host_alloc_time_ms + w_res.host_alloc_time_ms + dst_res.host_alloc_time_ms
            cl_alloc_sum = src_res.cl_buf_create_time_ms + w_res.cl_buf_create_time_ms + dst_res.cl_buf_create_time_ms

            reuse_lookup_time_ms = round(lookup_sum, 4) if buffer_reused else None
            host_alloc_time_ms = round(alloc_sum, 4) if not buffer_reused else None
            buf_alloc_time_ms = round(cl_alloc_sum, 4) if not buffer_reused else None

            global_size = (width, height)
            evt_kernel = knl(
                self.queue,
                global_size,
                None,
                src_buf,
                dst_buf,
                w_buf,
                np.int32(width),
                np.int32(height),
                np.int32(kernel_size),
                np.float32(two_sigma_r_sq),
            )

            # Explicit kernel synchronization to eliminate map timing overlap
            t_wait_s = time.perf_counter()
            evt_kernel.wait()
            kernel_wait_ms = (time.perf_counter() - t_wait_s) * 1000.0

            # Pure mapping timing (kernel already completed)
            t_map_s = time.perf_counter()
            mapped_dst, evt_map = cl.enqueue_map_buffer(
                self.queue,
                dst_buf,
                cl.map_flags.READ,
                offset=0,
                shape=dst.shape,
                dtype=dst.dtype,
                is_blocking=True,
            )
            map_time_ms = (time.perf_counter() - t_map_s) * 1000.0

            # Host output copy timing
            t_out_s = time.perf_counter()
            np.copyto(dst, mapped_dst)
            host_output_copy_ms = (time.perf_counter() - t_out_s) * 1000.0

            # Unmap timing
            t_unmap_s = time.perf_counter()
            mapped_dst.base.release()
            unmap_time_ms = (time.perf_counter() - t_unmap_s) * 1000.0

            self.host_memory_manager.record_event("bilateral_src", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("bilateral_weights", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("bilateral_dst", mf.READ_WRITE, evt_map or evt_kernel)

            t_wall_end = time.perf_counter()
            kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
            e2e_ms = (t_wall_end - t_wall_start) * 1000.0

            non_overlap_accounted = (
                host_input_staging_ms +
                (reuse_lookup_time_ms or 0.0) +
                (host_alloc_time_ms or 0.0) +
                (buf_alloc_time_ms or 0.0) +
                kernel_wait_ms +
                map_time_ms +
                host_output_copy_ms +
                unmap_time_ms
            )
            residual_ms = max(0.0, e2e_ms - non_overlap_accounted)

            profile = OpenCLProfileResult(
                h2d_time_ms=None,
                kernel_time_ms=round(kernel_ms, 4),
                d2h_time_ms=None,
                end_to_end_ms=round(e2e_ms, 4),
                buf_alloc_time_ms=buf_alloc_time_ms,
                reuse_lookup_time_ms=reuse_lookup_time_ms,
                sync_time_ms=None,
                buffer_reused=buffer_reused,
                host_alloc_time_ms=host_alloc_time_ms,
                map_time_ms=round(map_time_ms, 4),
                unmap_time_ms=round(unmap_time_ms, 4),
                strategy="host_backed",
                host_input_staging_ms=round(host_input_staging_ms, 4),
                kernel_wait_ms=round(kernel_wait_ms, 4),
                host_output_copy_ms=round(host_output_copy_ms, 4),
                residual_time_ms=round(residual_ms, 4),
            )
            return dst, profile

        elif buffer_strategy == "persistent":
            src_buf, reused_src, t_src = self.buffer_manager.get_or_create(
                "bilateral_src", src.nbytes, mf.READ_ONLY
            )
            weights_buf, reused_w, t_w = self.buffer_manager.get_or_create(
                "bilateral_weights", spatial_flat.nbytes, mf.READ_ONLY
            )
            dst_buf, reused_dst, t_dst = self.buffer_manager.get_or_create(
                "bilateral_dst", dst.nbytes, mf.WRITE_ONLY
            )
            buffer_reused = reused_src and reused_w and reused_dst
            if buffer_reused:
                buf_alloc_time_ms = None
                reuse_lookup_time_ms = round(t_src + t_w + t_dst, 4)
            else:
                buf_alloc_time_ms = round(t_src + t_w + t_dst, 4)
                reuse_lookup_time_ms = None
        else:
            t_alloc_start = time.perf_counter()
            src_buf = cl.Buffer(self.context, mf.READ_ONLY, src.nbytes)
            weights_buf = cl.Buffer(self.context, mf.READ_ONLY, spatial_flat.nbytes)
            dst_buf = cl.Buffer(self.context, mf.WRITE_ONLY, dst.nbytes)
            t_alloc_end = time.perf_counter()
            buf_alloc_time_ms = round((t_alloc_end - t_alloc_start) * 1000.0, 4)
            reuse_lookup_time_ms = None
            buffer_reused = False

        evt_h2d_src = cl.enqueue_copy(self.queue, src_buf, src, is_blocking=False)
        evt_h2d_w = cl.enqueue_copy(self.queue, weights_buf, spatial_flat, is_blocking=False)

        global_size = (width, height)
        evt_kernel = knl(
            self.queue,
            global_size,
            None,
            src_buf,
            dst_buf,
            weights_buf,
            np.int32(width),
            np.int32(height),
            np.int32(kernel_size),
            np.float32(two_sigma_r_sq),
            wait_for=[evt_h2d_src, evt_h2d_w],
        )

        evt_d2h = cl.enqueue_copy(self.queue, dst, dst_buf, is_blocking=True, wait_for=[evt_kernel])

        if buffer_strategy == "persistent":
            self.buffer_manager.record_event("bilateral_src", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("bilateral_weights", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("bilateral_dst", mf.WRITE_ONLY, evt_d2h)

        t_wall_end = time.perf_counter()

        h2d_ms = (evt_h2d_src.profile.end - evt_h2d_src.profile.start) / 1e6
        kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
        d2h_ms = (evt_d2h.profile.end - evt_d2h.profile.start) / 1e6
        e2e_ms = (t_wall_end - t_wall_start) * 1000.0

        setup_overhead = (buf_alloc_time_ms or 0.0) + (reuse_lookup_time_ms or 0.0)
        residual_ms = max(0.0, e2e_ms - (setup_overhead + h2d_ms + kernel_ms + d2h_ms))

        profile = OpenCLProfileResult(
            h2d_time_ms=round(h2d_ms, 4),
            kernel_time_ms=round(kernel_ms, 4),
            d2h_time_ms=round(d2h_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            buf_alloc_time_ms=buf_alloc_time_ms,
            reuse_lookup_time_ms=reuse_lookup_time_ms,
            sync_time_ms=None,
            buffer_reused=buffer_reused,
            host_alloc_time_ms=None,
            map_time_ms=None,
            unmap_time_ms=None,
            strategy=buffer_strategy,
            host_input_staging_ms=None,
            kernel_wait_ms=None,
            host_output_copy_ms=None,
            residual_time_ms=round(residual_ms, 4),
        )
        return dst, profile

    # ── Kernel 5: CIEDE2000 ──────────────────────────────────────────────────

    def ciede2000_image(
        self, image1: np.ndarray, image2: np.ndarray, buffer_strategy: str = "conventional"
    ) -> Tuple[np.ndarray, float, OpenCLProfileResult]:
        """
        Compute per-pixel perceptual difference map and mean Delta E 2000 between two images on OpenCL GPU.
        Returns: (delta_e_map: float32 ndarray [H, W], mean_delta_e: float, profile_result)
        """
        self.ensure_available()
        if image1.shape != image2.shape or image1.ndim != 3 or image1.shape[2] != 3:
            raise ValueError(f"Images must have identical (H, W, 3) shapes: got {image1.shape} vs {image2.shape}")

        height, width, _ = image1.shape
        src1 = np.ascontiguousarray(image1, dtype=np.uint8)
        src2 = np.ascontiguousarray(image2, dtype=np.uint8)
        de_map = np.empty((height, width), dtype=np.float32)

        knl = self.get_kernel("ciede2000.cl", "ciede2000_image")
        mf = cl.mem_flags

        t_wall_start = time.perf_counter()

        if buffer_strategy == "host_backed":
            buf1_res = self.host_memory_manager.get_or_create_host_buffer(
                "ciede_buf1", src1.shape, src1.dtype, mf.READ_ONLY, host_data=src1
            )
            buf2_res = self.host_memory_manager.get_or_create_host_buffer(
                "ciede_buf2", src2.shape, src2.dtype, mf.READ_ONLY, host_data=src2
            )
            dst_res = self.host_memory_manager.get_or_create_host_buffer(
                "ciede_dst", de_map.shape, de_map.dtype, mf.READ_WRITE
            )
            buf1, host1 = buf1_res.cl_buffer, buf1_res.host_alloc
            buf2, host2 = buf2_res.cl_buffer, buf2_res.host_alloc
            dst_buf, dst_host = dst_res.cl_buffer, dst_res.host_alloc

            buffer_reused = buf1_res.is_reused and buf2_res.is_reused and dst_res.is_reused
            host_input_staging_ms = round(buf1_res.staging_time_ms + buf2_res.staging_time_ms, 4)

            lookup_sum = buf1_res.lookup_time_ms + buf2_res.lookup_time_ms + dst_res.lookup_time_ms
            alloc_sum = buf1_res.host_alloc_time_ms + buf2_res.host_alloc_time_ms + dst_res.host_alloc_time_ms
            cl_alloc_sum = buf1_res.cl_buf_create_time_ms + buf2_res.cl_buf_create_time_ms + dst_res.cl_buf_create_time_ms

            reuse_lookup_time_ms = round(lookup_sum, 4) if buffer_reused else None
            host_alloc_time_ms = round(alloc_sum, 4) if not buffer_reused else None
            buf_alloc_time_ms = round(cl_alloc_sum, 4) if not buffer_reused else None

            global_size = (width, height)
            evt_kernel = knl(
                self.queue,
                global_size,
                None,
                buf1,
                buf2,
                dst_buf,
                np.int32(width),
                np.int32(height),
            )

            # Explicit kernel synchronization to decouple kernel execution from map timing
            t_wait_s = time.perf_counter()
            evt_kernel.wait()
            kernel_wait_ms = (time.perf_counter() - t_wait_s) * 1000.0

            # Pure mapping timing (kernel already completed)
            t_map_s = time.perf_counter()
            mapped_dst, evt_map = cl.enqueue_map_buffer(
                self.queue,
                dst_buf,
                cl.map_flags.READ,
                offset=0,
                shape=de_map.shape,
                dtype=de_map.dtype,
                is_blocking=True,
            )
            map_time_ms = (time.perf_counter() - t_map_s) * 1000.0

            # Host output copy timing
            t_out_s = time.perf_counter()
            np.copyto(de_map, mapped_dst)
            host_output_copy_ms = (time.perf_counter() - t_out_s) * 1000.0

            # Unmap timing
            t_unmap_s = time.perf_counter()
            mapped_dst.base.release()
            unmap_time_ms = (time.perf_counter() - t_unmap_s) * 1000.0

            self.host_memory_manager.record_event("ciede_buf1", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("ciede_buf2", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("ciede_dst", mf.READ_WRITE, evt_map or evt_kernel)

            t_wall_end = time.perf_counter()
            mean_de = float(np.mean(de_map))
            kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
            e2e_ms = (t_wall_end - t_wall_start) * 1000.0

            non_overlap_accounted = (
                host_input_staging_ms +
                (reuse_lookup_time_ms or 0.0) +
                (host_alloc_time_ms or 0.0) +
                (buf_alloc_time_ms or 0.0) +
                kernel_wait_ms +
                map_time_ms +
                host_output_copy_ms +
                unmap_time_ms
            )
            residual_ms = max(0.0, e2e_ms - non_overlap_accounted)

            profile = OpenCLProfileResult(
                h2d_time_ms=None,
                kernel_time_ms=round(kernel_ms, 4),
                d2h_time_ms=None,
                end_to_end_ms=round(e2e_ms, 4),
                buf_alloc_time_ms=buf_alloc_time_ms,
                reuse_lookup_time_ms=reuse_lookup_time_ms,
                sync_time_ms=None,
                buffer_reused=buffer_reused,
                host_alloc_time_ms=host_alloc_time_ms,
                map_time_ms=round(map_time_ms, 4),
                unmap_time_ms=round(unmap_time_ms, 4),
                strategy="host_backed",
                host_input_staging_ms=round(host_input_staging_ms, 4),
                kernel_wait_ms=round(kernel_wait_ms, 4),
                host_output_copy_ms=round(host_output_copy_ms, 4),
                residual_time_ms=round(residual_ms, 4),
            )
            return de_map, mean_de, profile

        elif buffer_strategy == "persistent":
            buf1, reused_1, t_1 = self.buffer_manager.get_or_create(
                "ciede_buf1", src1.nbytes, mf.READ_ONLY
            )
            buf2, reused_2, t_2 = self.buffer_manager.get_or_create(
                "ciede_buf2", src2.nbytes, mf.READ_ONLY
            )
            dst_buf, reused_dst, t_dst = self.buffer_manager.get_or_create(
                "ciede_dst", de_map.nbytes, mf.WRITE_ONLY
            )
            buffer_reused = reused_1 and reused_2 and reused_dst
            if buffer_reused:
                buf_alloc_time_ms = None
                reuse_lookup_time_ms = round(t_1 + t_2 + t_dst, 4)
            else:
                buf_alloc_time_ms = round(t_1 + t_2 + t_dst, 4)
                reuse_lookup_time_ms = None
        else:
            t_alloc_start = time.perf_counter()
            buf1 = cl.Buffer(self.context, mf.READ_ONLY, src1.nbytes)
            buf2 = cl.Buffer(self.context, mf.READ_ONLY, src2.nbytes)
            dst_buf = cl.Buffer(self.context, mf.WRITE_ONLY, de_map.nbytes)
            t_alloc_end = time.perf_counter()
            buf_alloc_time_ms = round((t_alloc_end - t_alloc_start) * 1000.0, 4)
            reuse_lookup_time_ms = None
            buffer_reused = False

        evt_h2d_1 = cl.enqueue_copy(self.queue, buf1, src1, is_blocking=False)
        evt_h2d_2 = cl.enqueue_copy(self.queue, buf2, src2, is_blocking=False)

        global_size = (width, height)
        evt_kernel = knl(
            self.queue,
            global_size,
            None,
            buf1,
            buf2,
            dst_buf,
            np.int32(width),
            np.int32(height),
            wait_for=[evt_h2d_1, evt_h2d_2],
        )

        evt_d2h = cl.enqueue_copy(self.queue, de_map, dst_buf, is_blocking=True, wait_for=[evt_kernel])

        if buffer_strategy == "persistent":
            self.buffer_manager.record_event("ciede_buf1", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("ciede_buf2", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("ciede_dst", mf.WRITE_ONLY, evt_d2h)

        t_wall_end = time.perf_counter()

        mean_de = float(np.mean(de_map))

        h2d_ms = ((evt_h2d_1.profile.end - evt_h2d_1.profile.start) + (evt_h2d_2.profile.end - evt_h2d_2.profile.start)) / 1e6
        kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
        d2h_ms = (evt_d2h.profile.end - evt_d2h.profile.start) / 1e6
        e2e_ms = (t_wall_end - t_wall_start) * 1000.0

        setup_overhead = (buf_alloc_time_ms or 0.0) + (reuse_lookup_time_ms or 0.0)
        residual_ms = max(0.0, e2e_ms - (setup_overhead + h2d_ms + kernel_ms + d2h_ms))

        profile = OpenCLProfileResult(
            h2d_time_ms=round(h2d_ms, 4),
            kernel_time_ms=round(kernel_ms, 4),
            d2h_time_ms=round(d2h_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            buf_alloc_time_ms=buf_alloc_time_ms,
            reuse_lookup_time_ms=reuse_lookup_time_ms,
            sync_time_ms=None,
            buffer_reused=buffer_reused,
            host_alloc_time_ms=None,
            map_time_ms=None,
            unmap_time_ms=None,
            strategy=buffer_strategy,
            host_input_staging_ms=None,
            kernel_wait_ms=None,
            host_output_copy_ms=None,
            residual_time_ms=round(residual_ms, 4),
        )
        return de_map, mean_de, profile

    # ── Kernel 6: Gamut Mapping ──────────────────────────────────────────────

    def gamut_mapping(
        self, image: np.ndarray, method: str = "chroma_compression", buffer_strategy: str = "conventional"
    ) -> Tuple[np.ndarray, OpenCLProfileResult]:
        """
        Map image colors into target sRGB gamut volume on OpenCL GPU.
        method: 'clip' (direct clamp/identity copy for sRGB) or 'chroma_compression'.
        Returns: (mapped_image, profile_result)
        """
        self.ensure_available()
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image: got shape {image.shape}")

        height, width, _ = image.shape
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        method_norm = method.strip().lower()
        mf = cl.mem_flags

        t_wall_start = time.perf_counter()

        if buffer_strategy == "host_backed":
            src_res = self.host_memory_manager.get_or_create_host_buffer(
                "gamut_src", src.shape, src.dtype, mf.READ_ONLY, host_data=src
            )
            dst_res = self.host_memory_manager.get_or_create_host_buffer(
                "gamut_dst", dst.shape, dst.dtype, mf.READ_WRITE
            )

            src_buf, src_host, reused_src = src_res.cl_buf, src_res.host_alloc, src_res.is_reused
            dst_buf, dst_host, reused_dst = dst_res.cl_buf, dst_res.host_alloc, dst_res.is_reused

            buffer_reused = reused_src and reused_dst
            buf_alloc_time_ms = (src_res.cl_buf_ms + dst_res.cl_buf_ms) if not buffer_reused else None
            host_alloc_time_ms = (src_res.host_alloc_ms + dst_res.host_alloc_ms) if not buffer_reused else None
            reuse_lookup_time_ms = (src_res.lookup_time_ms + dst_res.lookup_time_ms) if buffer_reused else None
            host_input_staging_ms = src_res.staging_time_ms

            if method_norm in ("clip", "0"):
                knl = self.get_kernel("gamut_mapping.cl", "gamut_mapping_clip")
                total_bytes = src.nbytes
                evt_kernel = knl(
                    self.queue,
                    (total_bytes,),
                    None,
                    src_buf,
                    dst_buf,
                    np.int32(total_bytes),
                )
            else:
                knl = self.get_kernel("gamut_mapping.cl", "gamut_mapping_chroma")
                global_size = (width, height)
                evt_kernel = knl(
                    self.queue,
                    global_size,
                    None,
                    src_buf,
                    dst_buf,
                    np.int32(width),
                    np.int32(height),
                )

            t_wait_s = time.perf_counter()
            evt_kernel.wait()
            kernel_wait_ms = (time.perf_counter() - t_wait_s) * 1000.0

            t_map_s = time.perf_counter()
            mapped_dst, evt_map = cl.enqueue_map_buffer(
                self.queue,
                dst_buf,
                cl.map_flags.READ,
                offset=0,
                shape=dst.shape,
                dtype=dst.dtype,
                is_blocking=True,
            )
            map_time_ms = (time.perf_counter() - t_map_s) * 1000.0

            t_copy_s = time.perf_counter()
            np.copyto(dst, mapped_dst)
            host_output_copy_ms = (time.perf_counter() - t_copy_s) * 1000.0

            t_unmap_s = time.perf_counter()
            mapped_dst.base.release()
            unmap_time_ms = (time.perf_counter() - t_unmap_s) * 1000.0

            self.host_memory_manager.record_event("gamut_src", mf.READ_ONLY, evt_kernel)
            self.host_memory_manager.record_event("gamut_dst", mf.READ_WRITE, evt_map or evt_kernel)

            t_wall_end = time.perf_counter()
            kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
            e2e_ms = (t_wall_end - t_wall_start) * 1000.0

            accounted_ms = (
                (host_input_staging_ms or 0.0)
                + (reuse_lookup_time_ms or 0.0)
                + (buf_alloc_time_ms or 0.0)
                + (host_alloc_time_ms or 0.0)
                + kernel_wait_ms
                + map_time_ms
                + host_output_copy_ms
                + unmap_time_ms
            )
            residual_ms = max(0.0, e2e_ms - accounted_ms)

            profile = OpenCLProfileResult(
                h2d_time_ms=None,
                kernel_time_ms=round(kernel_ms, 4),
                d2h_time_ms=None,
                end_to_end_ms=round(e2e_ms, 4),
                buf_alloc_time_ms=round(buf_alloc_time_ms, 4) if buf_alloc_time_ms is not None else None,
                reuse_lookup_time_ms=round(reuse_lookup_time_ms, 4) if reuse_lookup_time_ms is not None else None,
                sync_time_ms=None,
                buffer_reused=buffer_reused,
                host_alloc_time_ms=round(host_alloc_time_ms, 4) if host_alloc_time_ms is not None else None,
                map_time_ms=round(map_time_ms, 4),
                unmap_time_ms=round(unmap_time_ms, 4),
                strategy="host_backed",
                host_input_staging_ms=round(host_input_staging_ms, 4),
                kernel_wait_ms=round(kernel_wait_ms, 4),
                host_output_copy_ms=round(host_output_copy_ms, 4),
                residual_time_ms=round(residual_ms, 4),
            )
            return dst, profile

        elif buffer_strategy == "persistent":
            src_buf, reused_src, t_src = self.buffer_manager.get_or_create(
                "gamut_src", src.nbytes, mf.READ_ONLY
            )
            dst_buf, reused_dst, t_dst = self.buffer_manager.get_or_create(
                "gamut_dst", dst.nbytes, mf.WRITE_ONLY
            )
            buffer_reused = reused_src and reused_dst
            if buffer_reused:
                buf_alloc_time_ms = 0.0
                reuse_lookup_time_ms = t_src + t_dst
            else:
                buf_alloc_time_ms = t_src + t_dst
                reuse_lookup_time_ms = 0.0
        else:
            t_alloc_start = time.perf_counter()
            src_buf = cl.Buffer(self.context, mf.READ_ONLY, src.nbytes)
            dst_buf = cl.Buffer(self.context, mf.WRITE_ONLY, dst.nbytes)
            t_alloc_end = time.perf_counter()
            buf_alloc_time_ms = (t_alloc_end - t_alloc_start) * 1000.0
            reuse_lookup_time_ms = 0.0
            buffer_reused = False

        evt_h2d = cl.enqueue_copy(self.queue, src_buf, src, is_blocking=False)

        if method_norm in ("clip", "0"):
            knl = self.get_kernel("gamut_mapping.cl", "gamut_mapping_clip")
            total_bytes = src.nbytes
            evt_kernel = knl(
                self.queue,
                (total_bytes,),
                None,
                src_buf,
                dst_buf,
                np.int32(total_bytes),
                wait_for=[evt_h2d],
            )
        else:
            knl = self.get_kernel("gamut_mapping.cl", "gamut_mapping_chroma")
            global_size = (width, height)
            evt_kernel = knl(
                self.queue,
                global_size,
                None,
                src_buf,
                dst_buf,
                np.int32(width),
                np.int32(height),
                wait_for=[evt_h2d],
            )

        evt_d2h = cl.enqueue_copy(self.queue, dst, dst_buf, is_blocking=True, wait_for=[evt_kernel])

        if buffer_strategy == "persistent":
            self.buffer_manager.record_event("gamut_src", mf.READ_ONLY, evt_d2h)
            self.buffer_manager.record_event("gamut_dst", mf.WRITE_ONLY, evt_d2h)

        t_wall_end = time.perf_counter()

        h2d_ms = (evt_h2d.profile.end - evt_h2d.profile.start) / 1e6
        kernel_ms = (evt_kernel.profile.end - evt_kernel.profile.start) / 1e6
        d2h_ms = (evt_d2h.profile.end - evt_d2h.profile.start) / 1e6
        e2e_ms = (t_wall_end - t_wall_start) * 1000.0

        setup_overhead = (buf_alloc_time_ms or 0.0) + (reuse_lookup_time_ms or 0.0)
        residual_ms = max(0.0, e2e_ms - (setup_overhead + h2d_ms + kernel_ms + d2h_ms))

        profile = OpenCLProfileResult(
            h2d_time_ms=round(h2d_ms, 4),
            kernel_time_ms=round(kernel_ms, 4),
            d2h_time_ms=round(d2h_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            buf_alloc_time_ms=buf_alloc_time_ms,
            reuse_lookup_time_ms=reuse_lookup_time_ms,
            sync_time_ms=None,
            buffer_reused=buffer_reused,
            host_alloc_time_ms=None,
            map_time_ms=None,
            unmap_time_ms=None,
            strategy=buffer_strategy,
            host_input_staging_ms=None,
            kernel_wait_ms=None,
            host_output_copy_ms=None,
            residual_time_ms=round(residual_ms, 4),
        )
        return dst, profile


def get_opencl_engine() -> OpenCLEngine:
    """Return the singleton instance of the OpenCL engine."""
    global _opencl_engine_instance
    if _opencl_engine_instance is None:
        _opencl_engine_instance = OpenCLEngine()
    return _opencl_engine_instance


_opencl_engine_instance: OpenCLEngine | None = None
