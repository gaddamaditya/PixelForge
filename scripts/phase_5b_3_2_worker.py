"""
PixelForge Phase 5B.3.2: Dedicated Child-Process Benchmark Worker
Executes controlled three-way benchmarks (Persistent vs Host-Backed vs Coarse-Grain SVM)
for a specified workload under strict non-overlapping timing contracts and bitwise correctness checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Add backend directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

try:
    import pyopencl as cl
except ImportError:
    cl = None

from app.services.opencl_engine import get_opencl_engine
from app.services.phase_5b_3_svm_prototype import (
    CoarseGrainSVMManager,
    SVMBufferEntry,
    SVMFailureStage,
    SVMState,
    SVMSynchronizationError,
)

WARMUPS = 5
REPETITIONS = 30


# ── Benchmark Implementation for Coarse-Grain SVM ─────────────────────────────

class SVMWorkloadExecutor:
    """Executes OpenCL image processing kernels using Coarse-Grain SVM."""

    def __init__(self, engine: Any, svm_manager: CoarseGrainSVMManager):
        self.engine = engine
        self.ctx = engine.context
        self.queue = engine.queue
        self.svm = svm_manager

    def execute_color_conversion(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """ITU-R BT.601 RGB to Grayscale via Coarse-Grain SVM."""
        t_entry = time.perf_counter_ns()
        h, w, _ = image.shape
        knl = self.engine.get_kernel("color_conversion.cl", "rgb_to_gray")

        # 1. Input preparation
        t_prep_start = time.perf_counter_ns()
        src_entry = self.svm.allocate_or_get_svm("cc_src", image.shape, np.uint8)
        dst_entry = self.svm.allocate_or_get_svm("cc_dst", (h, w), np.uint8)
        t_in_prep_ms = (time.perf_counter_ns() - t_prep_start) / 1e6

        # 2. Input map
        t_map_start = time.perf_counter_ns()
        src_entry.map_for_host(self.queue, flags=cl.map_flags.WRITE, is_blocking=True)
        t_in_map_ms = (time.perf_counter_ns() - t_map_start) / 1e6

        # 3. Host input copy
        t_copy_start = time.perf_counter_ns()
        np.copyto(src_entry.array, image)
        t_in_copy_ms = (time.perf_counter_ns() - t_copy_start) / 1e6

        # 4. Input unmap
        t_unmap_start = time.perf_counter_ns()
        src_entry.unmap_from_host(wait_for_completion=True)
        t_in_unmap_ms = (time.perf_counter_ns() - t_unmap_start) / 1e6

        # 5. Kernel execution & wait
        t_knl_start = time.perf_counter_ns()
        evt_knl = knl(
            self.queue,
            (w, h),
            None,
            cl.SVM(src_entry.array),
            cl.SVM(dst_entry.array),
            np.int32(w),
            np.int32(h),
        )
        src_entry.mark_in_flight_gpu(evt_knl)
        dst_entry.mark_in_flight_gpu(evt_knl)
        src_entry.wait_for_gpu()
        dst_entry.wait_for_gpu()
        t_knl_wait_ms = (time.perf_counter_ns() - t_knl_start) / 1e6
        t_knl_device_ms = (evt_knl.profile.end - evt_knl.profile.start) / 1e6

        # 6. Output map
        t_out_map_start = time.perf_counter_ns()
        dst_entry.map_for_host(self.queue, flags=cl.map_flags.READ, is_blocking=True)
        t_out_map_ms = (time.perf_counter_ns() - t_out_map_start) / 1e6

        # 7. Host output copy
        t_out_copy_start = time.perf_counter_ns()
        dst = np.copy(dst_entry.array)
        t_out_copy_ms = (time.perf_counter_ns() - t_out_copy_start) / 1e6

        # 8. Output unmap
        t_out_unmap_start = time.perf_counter_ns()
        dst_entry.unmap_from_host(wait_for_completion=True)
        t_out_unmap_ms = (time.perf_counter_ns() - t_out_unmap_start) / 1e6

        t_e2e_ms = (time.perf_counter_ns() - t_entry) / 1e6

        sum_intervals = (
            t_in_prep_ms + t_in_map_ms + t_in_copy_ms + t_in_unmap_ms +
            t_knl_wait_ms + t_out_map_ms + t_out_copy_ms + t_out_unmap_ms
        )
        residual_ms = t_e2e_ms - sum_intervals

        timing = {
            "t_in_prep_ms": t_in_prep_ms,
            "t_in_map_ms": t_in_map_ms,
            "t_in_copy_ms": t_in_copy_ms,
            "t_in_unmap_ms": t_in_unmap_ms,
            "t_knl_wait_ms": t_knl_wait_ms,
            "t_out_map_ms": t_out_map_ms,
            "t_out_copy_ms": t_out_copy_ms,
            "t_out_unmap_ms": t_out_unmap_ms,
            "t_knl_device_ms": t_knl_device_ms,
            "t_e2e_ms": t_e2e_ms,
            "residual_ms": residual_ms,
        }
        return dst, timing

    def execute_gamma_correction(self, image: np.ndarray, gamma: float = 2.2) -> Tuple[np.ndarray, Dict[str, float]]:
        """Power-law gamma correction via Coarse-Grain SVM."""
        t_entry = time.perf_counter_ns()
        tot = image.size
        knl = self.engine.get_kernel("gamma_correction.cl", "gamma_correction")

        t_prep_start = time.perf_counter_ns()
        src_entry = self.svm.allocate_or_get_svm("gamma_src", image.shape, np.uint8)
        dst_entry = self.svm.allocate_or_get_svm("gamma_dst", image.shape, np.uint8)
        t_in_prep_ms = (time.perf_counter_ns() - t_prep_start) / 1e6

        t_map_start = time.perf_counter_ns()
        src_entry.map_for_host(self.queue, flags=cl.map_flags.WRITE, is_blocking=True)
        t_in_map_ms = (time.perf_counter_ns() - t_map_start) / 1e6

        t_copy_start = time.perf_counter_ns()
        np.copyto(src_entry.array, image)
        t_in_copy_ms = (time.perf_counter_ns() - t_copy_start) / 1e6

        t_unmap_start = time.perf_counter_ns()
        src_entry.unmap_from_host(wait_for_completion=True)
        t_in_unmap_ms = (time.perf_counter_ns() - t_unmap_start) / 1e6

        t_knl_start = time.perf_counter_ns()
        evt_knl = knl(
            self.queue,
            (tot,),
            None,
            cl.SVM(src_entry.array),
            cl.SVM(dst_entry.array),
            np.int32(tot),
            np.float32(gamma),
        )
        src_entry.mark_in_flight_gpu(evt_knl)
        dst_entry.mark_in_flight_gpu(evt_knl)
        src_entry.wait_for_gpu()
        dst_entry.wait_for_gpu()
        t_knl_wait_ms = (time.perf_counter_ns() - t_knl_start) / 1e6
        t_knl_device_ms = (evt_knl.profile.end - evt_knl.profile.start) / 1e6

        t_out_map_start = time.perf_counter_ns()
        dst_entry.map_for_host(self.queue, flags=cl.map_flags.READ, is_blocking=True)
        t_out_map_ms = (time.perf_counter_ns() - t_out_map_start) / 1e6

        t_out_copy_start = time.perf_counter_ns()
        dst = np.copy(dst_entry.array)
        t_out_copy_ms = (time.perf_counter_ns() - t_out_copy_start) / 1e6

        t_out_unmap_start = time.perf_counter_ns()
        dst_entry.unmap_from_host(wait_for_completion=True)
        t_out_unmap_ms = (time.perf_counter_ns() - t_out_unmap_start) / 1e6

        t_e2e_ms = (time.perf_counter_ns() - t_entry) / 1e6
        sum_intervals = (
            t_in_prep_ms + t_in_map_ms + t_in_copy_ms + t_in_unmap_ms +
            t_knl_wait_ms + t_out_map_ms + t_out_copy_ms + t_out_unmap_ms
        )
        residual_ms = t_e2e_ms - sum_intervals

        timing = {
            "t_in_prep_ms": t_in_prep_ms,
            "t_in_map_ms": t_in_map_ms,
            "t_in_copy_ms": t_in_copy_ms,
            "t_in_unmap_ms": t_in_unmap_ms,
            "t_knl_wait_ms": t_knl_wait_ms,
            "t_out_map_ms": t_out_map_ms,
            "t_out_copy_ms": t_out_copy_ms,
            "t_out_unmap_ms": t_out_unmap_ms,
            "t_knl_device_ms": t_knl_device_ms,
            "t_e2e_ms": t_e2e_ms,
            "residual_ms": residual_ms,
        }
        return dst, timing

    def execute_gaussian_blur(self, image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> Tuple[np.ndarray, Dict[str, float]]:
        """Two-pass separable Gaussian blur via Coarse-Grain SVM."""
        t_entry = time.perf_counter_ns()
        h, w, _ = image.shape
        knl_h = self.engine.get_kernel("convolution.cl", "gaussian_blur_horizontal")
        knl_v = self.engine.get_kernel("convolution.cl", "gaussian_blur_vertical")

        t_prep_start = time.perf_counter_ns()
        radius = kernel_size // 2
        two_sigma_sq = 2.0 * sigma * sigma
        k_indices = np.arange(-radius, radius + 1, dtype=np.float32)
        weights = np.exp(-(k_indices ** 2) / two_sigma_sq)
        weights = (weights / np.sum(weights)).astype(np.float32)

        src_entry = self.svm.allocate_or_get_svm("gauss_src", image.shape, np.uint8)
        w_entry = self.svm.allocate_or_get_svm("gauss_w", weights.shape, np.float32)
        inter_entry = self.svm.allocate_or_get_svm("gauss_inter", (h, w, 3), np.float32)
        dst_entry = self.svm.allocate_or_get_svm("gauss_dst", image.shape, np.uint8)
        t_in_prep_ms = (time.perf_counter_ns() - t_prep_start) / 1e6

        # Map both inputs
        t_map_start = time.perf_counter_ns()
        src_entry.map_for_host(self.queue, flags=cl.map_flags.WRITE, is_blocking=True)
        w_entry.map_for_host(self.queue, flags=cl.map_flags.WRITE, is_blocking=True)
        t_in_map_ms = (time.perf_counter_ns() - t_map_start) / 1e6

        # Copy inputs
        t_copy_start = time.perf_counter_ns()
        np.copyto(src_entry.array, image)
        np.copyto(w_entry.array, weights)
        t_in_copy_ms = (time.perf_counter_ns() - t_copy_start) / 1e6

        # Unmap inputs
        t_unmap_start = time.perf_counter_ns()
        src_entry.unmap_from_host(wait_for_completion=True)
        w_entry.unmap_from_host(wait_for_completion=True)
        t_in_unmap_ms = (time.perf_counter_ns() - t_unmap_start) / 1e6

        # Enqueue pass 1 and pass 2
        t_knl_start = time.perf_counter_ns()
        global_size = (w, h)
        evt_h = knl_h(
            self.queue,
            global_size,
            None,
            cl.SVM(src_entry.array),
            cl.SVM(inter_entry.array),
            cl.SVM(w_entry.array),
            np.int32(w),
            np.int32(h),
            np.int32(kernel_size),
        )
        src_entry.mark_in_flight_gpu(evt_h)
        inter_entry.mark_in_flight_gpu(evt_h)
        w_entry.mark_in_flight_gpu(evt_h)

        evt_v = knl_v(
            self.queue,
            global_size,
            None,
            cl.SVM(inter_entry.array),
            cl.SVM(dst_entry.array),
            cl.SVM(w_entry.array),
            np.int32(w),
            np.int32(h),
            np.int32(kernel_size),
        )
        inter_entry.mark_in_flight_gpu(evt_v)
        dst_entry.mark_in_flight_gpu(evt_v)

        src_entry.wait_for_gpu()
        inter_entry.wait_for_gpu()
        w_entry.wait_for_gpu()
        dst_entry.wait_for_gpu()
        t_knl_wait_ms = (time.perf_counter_ns() - t_knl_start) / 1e6
        t_knl_device_ms = ((evt_h.profile.end - evt_h.profile.start) + (evt_v.profile.end - evt_v.profile.start)) / 1e6

        # Output map
        t_out_map_start = time.perf_counter_ns()
        dst_entry.map_for_host(self.queue, flags=cl.map_flags.READ, is_blocking=True)
        t_out_map_ms = (time.perf_counter_ns() - t_out_map_start) / 1e6

        # Output copy
        t_out_copy_start = time.perf_counter_ns()
        dst = np.copy(dst_entry.array)
        t_out_copy_ms = (time.perf_counter_ns() - t_out_copy_start) / 1e6

        # Output unmap
        t_out_unmap_start = time.perf_counter_ns()
        dst_entry.unmap_from_host(wait_for_completion=True)
        t_out_unmap_ms = (time.perf_counter_ns() - t_out_unmap_start) / 1e6

        t_e2e_ms = (time.perf_counter_ns() - t_entry) / 1e6
        sum_intervals = (
            t_in_prep_ms + t_in_map_ms + t_in_copy_ms + t_in_unmap_ms +
            t_knl_wait_ms + t_out_map_ms + t_out_copy_ms + t_out_unmap_ms
        )
        residual_ms = t_e2e_ms - sum_intervals

        timing = {
            "t_in_prep_ms": t_in_prep_ms,
            "t_in_map_ms": t_in_map_ms,
            "t_in_copy_ms": t_in_copy_ms,
            "t_in_unmap_ms": t_in_unmap_ms,
            "t_knl_wait_ms": t_knl_wait_ms,
            "t_out_map_ms": t_out_map_ms,
            "t_out_copy_ms": t_out_copy_ms,
            "t_out_unmap_ms": t_out_unmap_ms,
            "t_knl_device_ms": t_knl_device_ms,
            "t_e2e_ms": t_e2e_ms,
            "residual_ms": residual_ms,
        }
        return dst, timing

    def execute_bilateral_filter(
        self,
        image: np.ndarray,
        kernel_size: int = 5,
        sigma_spatial: float = 3.0,
        sigma_range: float = 0.1,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Edge-preserving bilateral filter via Coarse-Grain SVM."""
        t_entry = time.perf_counter_ns()
        h, w, _ = image.shape
        knl = self.engine.get_kernel("bilateral_filter.cl", "bilateral_filter")

        t_prep_start = time.perf_counter_ns()
        radius = kernel_size // 2
        two_sigma_s_sq = 2.0 * sigma_spatial * sigma_spatial
        two_sigma_r_sq = float(2.0 * sigma_range * sigma_range)
        dy, dx = np.meshgrid(
            np.arange(-radius, radius + 1, dtype=np.float32),
            np.arange(-radius, radius + 1, dtype=np.float32),
            indexing="ij",
        )
        sp_weights = np.exp(-(dx ** 2 + dy ** 2) / two_sigma_s_sq).astype(np.float32)
        sp_flat = np.ascontiguousarray(sp_weights.flatten(), dtype=np.float32)

        src_entry = self.svm.allocate_or_get_svm("bi_src", image.shape, np.uint8)
        w_entry = self.svm.allocate_or_get_svm("bi_w", sp_flat.shape, np.float32)
        dst_entry = self.svm.allocate_or_get_svm("bi_dst", image.shape, np.uint8)
        t_in_prep_ms = (time.perf_counter_ns() - t_prep_start) / 1e6

        t_map_start = time.perf_counter_ns()
        src_entry.map_for_host(self.queue, flags=cl.map_flags.WRITE, is_blocking=True)
        w_entry.map_for_host(self.queue, flags=cl.map_flags.WRITE, is_blocking=True)
        t_in_map_ms = (time.perf_counter_ns() - t_map_start) / 1e6

        t_copy_start = time.perf_counter_ns()
        np.copyto(src_entry.array, image)
        np.copyto(w_entry.array, sp_flat)
        t_in_copy_ms = (time.perf_counter_ns() - t_copy_start) / 1e6

        t_unmap_start = time.perf_counter_ns()
        src_entry.unmap_from_host(wait_for_completion=True)
        w_entry.unmap_from_host(wait_for_completion=True)
        t_in_unmap_ms = (time.perf_counter_ns() - t_unmap_start) / 1e6

        t_knl_start = time.perf_counter_ns()
        global_size = (w, h)
        evt_knl = knl(
            self.queue,
            global_size,
            None,
            cl.SVM(src_entry.array),
            cl.SVM(dst_entry.array),
            cl.SVM(w_entry.array),
            np.int32(w),
            np.int32(h),
            np.int32(kernel_size),
            np.float32(two_sigma_r_sq),
        )
        src_entry.mark_in_flight_gpu(evt_knl)
        w_entry.mark_in_flight_gpu(evt_knl)
        dst_entry.mark_in_flight_gpu(evt_knl)
        src_entry.wait_for_gpu()
        w_entry.wait_for_gpu()
        dst_entry.wait_for_gpu()
        t_knl_wait_ms = (time.perf_counter_ns() - t_knl_start) / 1e6
        t_knl_device_ms = (evt_knl.profile.end - evt_knl.profile.start) / 1e6

        t_out_map_start = time.perf_counter_ns()
        dst_entry.map_for_host(self.queue, flags=cl.map_flags.READ, is_blocking=True)
        t_out_map_ms = (time.perf_counter_ns() - t_out_map_start) / 1e6

        t_out_copy_start = time.perf_counter_ns()
        dst = np.copy(dst_entry.array)
        t_out_copy_ms = (time.perf_counter_ns() - t_out_copy_start) / 1e6

        t_out_unmap_start = time.perf_counter_ns()
        dst_entry.unmap_from_host(wait_for_completion=True)
        t_out_unmap_ms = (time.perf_counter_ns() - t_out_unmap_start) / 1e6

        t_e2e_ms = (time.perf_counter_ns() - t_entry) / 1e6
        sum_intervals = (
            t_in_prep_ms + t_in_map_ms + t_in_copy_ms + t_in_unmap_ms +
            t_knl_wait_ms + t_out_map_ms + t_out_copy_ms + t_out_unmap_ms
        )
        residual_ms = t_e2e_ms - sum_intervals

        timing = {
            "t_in_prep_ms": t_in_prep_ms,
            "t_in_map_ms": t_in_map_ms,
            "t_in_copy_ms": t_in_copy_ms,
            "t_in_unmap_ms": t_in_unmap_ms,
            "t_knl_wait_ms": t_knl_wait_ms,
            "t_out_map_ms": t_out_map_ms,
            "t_out_copy_ms": t_out_copy_ms,
            "t_out_unmap_ms": t_out_unmap_ms,
            "t_knl_device_ms": t_knl_device_ms,
            "t_e2e_ms": t_e2e_ms,
            "residual_ms": residual_ms,
        }
        return dst, timing


# ── Execution Worker Logic ───────────────────────────────────────────────────

def run_workload_worker(
    workload_idx: int,
    workload_name: str,
    target_label: str,
    img_shape: Tuple[int, int, int],
    params: Dict[str, Any],
    rand_seed: int,
    order_seed: int,
) -> Dict[str, Any]:
    """Execute the 3 strategies in randomized interleaved order for a single workload."""
    engine = get_opencl_engine()
    engine.ensure_available()
    svm_manager = CoarseGrainSVMManager(engine.context)
    if not svm_manager.is_svm_supported:
        raise RuntimeError("SVM hardware capabilities unavailable in worker process.")

    svm_executor = SVMWorkloadExecutor(engine, svm_manager)

    # Re-generate input image deterministically using seed 1337
    np.random.seed(1337)
    _ = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)  # Advance PRNG state
    _ = np.random.randint(0, 256, (512, 768, 3), dtype=np.uint8)
    _ = np.random.randint(0, 256, (1356, 2040, 3), dtype=np.uint8)

    # Specific seed generation
    np.random.seed(rand_seed)
    image = np.random.randint(0, 256, img_shape, dtype=np.uint8)

    # Pre-warm pools
    engine.cleanup_buffers()
    svm_manager.clear()

    # Pre-compute reference output for correctness
    if workload_name == "color_conversion":
        ref_output, _ = engine.rgb_to_gray(image, buffer_strategy="persistent")
    elif workload_name == "gamma_correction":
        ref_output, _ = engine.gamma_correction(image, gamma=params["gamma"], buffer_strategy="persistent")
    elif workload_name == "gaussian_blur":
        ref_output, _ = engine.gaussian_blur(image, kernel_size=params["kernel_size"], sigma=params["sigma"], buffer_strategy="persistent")
    elif workload_name == "bilateral_filter":
        ref_output, _ = engine.bilateral_filter(image, kernel_size=params["kernel_size"], sigma_spatial=params["sigma_spatial"], sigma_range=params["sigma_range"], buffer_strategy="persistent")
    else:
        raise ValueError(f"Unknown workload: {workload_name}")

    # Warmups: 5 unmeasured warmups per strategy
    for _ in range(WARMUPS):
        if workload_name == "color_conversion":
            engine.rgb_to_gray(image, buffer_strategy="persistent")
            engine.rgb_to_gray(image, buffer_strategy="host_backed")
            svm_executor.execute_color_conversion(image)
        elif workload_name == "gamma_correction":
            engine.gamma_correction(image, gamma=params["gamma"], buffer_strategy="persistent")
            engine.gamma_correction(image, gamma=params["gamma"], buffer_strategy="host_backed")
            svm_executor.execute_gamma_correction(image, gamma=params["gamma"])
        elif workload_name == "gaussian_blur":
            engine.gaussian_blur(image, kernel_size=params["kernel_size"], sigma=params["sigma"], buffer_strategy="persistent")
            engine.gaussian_blur(image, kernel_size=params["kernel_size"], sigma=params["sigma"], buffer_strategy="host_backed")
            svm_executor.execute_gaussian_blur(image, kernel_size=params["kernel_size"], sigma=params["sigma"])
        elif workload_name == "bilateral_filter":
            engine.bilateral_filter(image, kernel_size=params["kernel_size"], sigma_spatial=params["sigma_spatial"], sigma_range=params["sigma_range"], buffer_strategy="persistent")
            engine.bilateral_filter(image, kernel_size=params["kernel_size"], sigma_spatial=params["sigma_spatial"], sigma_range=params["sigma_range"], buffer_strategy="host_backed")
            svm_executor.execute_bilateral_filter(image, kernel_size=params["kernel_size"], sigma_spatial=params["sigma_spatial"], sigma_range=params["sigma_range"])

    # Measured repetitions: 30 iterations in randomized interleaved order
    strategies = ["persistent", "host_backed", "coarse_grain_svm"]
    rng_order = np.random.RandomState(order_seed)

    raw_records: List[Dict[str, Any]] = []
    correctness_records: List[Dict[str, Any]] = []
    execution_sequence: List[str] = []

    for rep in range(REPETITIONS):
        # Permute strategies for this repetition
        permuted_strategies = list(rng_order.permutation(strategies))

        for strat in permuted_strategies:
            execution_sequence.append(f"rep_{rep}_{strat}")
            out: Optional[np.ndarray] = None
            t_record: Dict[str, Any] = {
                "workload_idx": workload_idx,
                "workload_name": workload_name,
                "target_resolution": target_label,
                "repetition": rep,
                "strategy": strat,
            }

            if strat == "coarse_grain_svm":
                if workload_name == "color_conversion":
                    out, tim = svm_executor.execute_color_conversion(image)
                elif workload_name == "gamma_correction":
                    out, tim = svm_executor.execute_gamma_correction(image, gamma=params["gamma"])
                elif workload_name == "gaussian_blur":
                    out, tim = svm_executor.execute_gaussian_blur(image, kernel_size=params["kernel_size"], sigma=params["sigma"])
                elif workload_name == "bilateral_filter":
                    out, tim = svm_executor.execute_bilateral_filter(image, kernel_size=params["kernel_size"], sigma_spatial=params["sigma_spatial"], sigma_range=params["sigma_range"])
                t_record.update(tim)
            elif strat == "persistent":
                t_entry = time.perf_counter_ns()
                if workload_name == "color_conversion":
                    out, prof = engine.rgb_to_gray(image, buffer_strategy="persistent")
                elif workload_name == "gamma_correction":
                    out, prof = engine.gamma_correction(image, gamma=params["gamma"], buffer_strategy="persistent")
                elif workload_name == "gaussian_blur":
                    out, prof = engine.gaussian_blur(image, kernel_size=params["kernel_size"], sigma=params["sigma"], buffer_strategy="persistent")
                elif workload_name == "bilateral_filter":
                    out, prof = engine.bilateral_filter(image, kernel_size=params["kernel_size"], sigma_spatial=params["sigma_spatial"], sigma_range=params["sigma_range"], buffer_strategy="persistent")
                t_e2e_ms = (time.perf_counter_ns() - t_entry) / 1e6

                t_record.update({
                    "t_in_prep_ms": prof.buf_alloc_time_ms or 0.0,
                    "t_in_map_ms": 0.0,
                    "t_in_copy_ms": prof.h2d_time_ms or 0.0,
                    "t_in_unmap_ms": 0.0,
                    "t_knl_wait_ms": prof.kernel_time_ms,
                    "t_out_map_ms": 0.0,
                    "t_out_copy_ms": prof.d2h_time_ms or 0.0,
                    "t_out_unmap_ms": 0.0,
                    "t_knl_device_ms": prof.kernel_time_ms,
                    "t_e2e_ms": t_e2e_ms,
                    "residual_ms": prof.residual_time_ms or 0.0,
                })
            elif strat == "host_backed":
                t_entry = time.perf_counter_ns()
                if workload_name == "color_conversion":
                    out, prof = engine.rgb_to_gray(image, buffer_strategy="host_backed")
                elif workload_name == "gamma_correction":
                    out, prof = engine.gamma_correction(image, gamma=params["gamma"], buffer_strategy="host_backed")
                elif workload_name == "gaussian_blur":
                    out, prof = engine.gaussian_blur(image, kernel_size=params["kernel_size"], sigma=params["sigma"], buffer_strategy="host_backed")
                elif workload_name == "bilateral_filter":
                    out, prof = engine.bilateral_filter(image, kernel_size=params["kernel_size"], sigma_spatial=params["sigma_spatial"], sigma_range=params["sigma_range"], buffer_strategy="host_backed")
                t_e2e_ms = (time.perf_counter_ns() - t_entry) / 1e6

                t_record.update({
                    "t_in_prep_ms": prof.host_alloc_time_ms or 0.0,
                    "t_in_map_ms": prof.host_input_staging_ms or 0.0,
                    "t_in_copy_ms": 0.0,
                    "t_in_unmap_ms": 0.0,
                    "t_knl_wait_ms": prof.kernel_wait_ms or prof.kernel_time_ms,
                    "t_out_map_ms": prof.map_time_ms or 0.0,
                    "t_out_copy_ms": prof.host_output_copy_ms or 0.0,
                    "t_out_unmap_ms": prof.unmap_time_ms or 0.0,
                    "t_knl_device_ms": prof.kernel_time_ms,
                    "t_e2e_ms": t_e2e_ms,
                    "residual_ms": prof.residual_time_ms or 0.0,
                })

            raw_records.append(t_record)

            # Numerical Correctness Parity Validation
            max_ae = float(np.max(np.abs(out.astype(np.int32) - ref_output.astype(np.int32))))
            mean_ae = float(np.mean(np.abs(out.astype(np.int32) - ref_output.astype(np.int32))))
            passed = bool(max_ae == 0.0)

            correctness_records.append({
                "workload_idx": workload_idx,
                "workload_name": workload_name,
                "target_resolution": target_label,
                "repetition": rep,
                "strategy": strat,
                "max_ae": max_ae,
                "mean_ae": mean_ae,
                "passed": passed,
            })

            if not passed:
                raise AssertionError(f"Correctness parity failed on rep {rep} for {strat}: MaxAE={max_ae}")

    # Cleanup
    svm_manager.clear()
    engine.cleanup_buffers()

    return {
        "raw_records": raw_records,
        "correctness_records": correctness_records,
        "execution_sequence": execution_sequence,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload_idx", type=int, required=True)
    parser.add_argument("--workload_name", type=str, required=True)
    parser.add_argument("--target_label", type=str, required=True)
    parser.add_argument("--shape", type=str, required=True)
    parser.add_argument("--params", type=str, required=True)
    parser.add_argument("--rand_seed", type=int, required=True)
    parser.add_argument("--order_seed", type=int, required=True)
    parser.add_argument("--output_file", type=str, required=True)

    args = parser.parse_args()
    shape = tuple(map(int, args.shape.split(",")))
    params = json.loads(args.params)

    res = run_workload_worker(
        workload_idx=args.workload_idx,
        workload_name=args.workload_name,
        target_label=args.target_label,
        img_shape=shape,
        params=params,
        rand_seed=args.rand_seed,
        order_seed=args.order_seed,
    )

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
