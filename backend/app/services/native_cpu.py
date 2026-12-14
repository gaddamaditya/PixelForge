"""
PixelForge CPU Engine — Native C++ ctypes integration service.

Provides high-performance, validated Python bindings for the 6 core research
kernels compiled inside libpixelforge_cpu.dll:
  1. Color Space Conversion (RGB to Grayscale)
  2. Gamma Correction (LUT + Direct Power Law)
  3. Spatial Convolution (Separable Gaussian Blur & Sharpening)
  4. Bilateral Filtering (Edge-preserving photometric smoothing)
  5. CIEDE2000 (Perceptual color difference & image heatmap)
  6. Gamut Mapping (RGB channel clipping & perceptual CIELCh chroma compression)
"""

import ctypes
import os
from ctypes import POINTER, c_double, c_float, c_int, c_size_t, c_uint8
from pathlib import Path
from typing import Tuple

import numpy as np

from app.core.config import settings


class NativeCPUEngine:
    """Wrapper and dispatcher for the native C++ CPU shared library."""

    _instance = None

    def __init__(self, lib_path: Path | None = None):
        target_path = lib_path or settings.NATIVE_LIBRARY_PATH
        if not target_path.exists():
            raise FileNotFoundError(
                f"PixelForge native CPU library not found at: '{target_path}'. "
                "Ensure native build has completed ('cmake --build build --config Release')."
            )

        # On Windows, register the DLL directory so runtime dependencies (libstdc++, etc.) are resolved
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(target_path.parent.resolve()))
            except Exception:
                pass

        try:
            self.dll = ctypes.CDLL(str(target_path.resolve()))
        except Exception as e:
            raise RuntimeError(
                f"Failed to load native CPU library from '{target_path}': {e}"
            ) from e

        self._configure_function_signatures()

    def _configure_function_signatures(self) -> None:
        """Explicitly declare C ABI argument and return types for type safety."""
        # Hardware capabilities
        self.dll.pf_cpu_has_avx2.argtypes = []
        self.dll.pf_cpu_has_avx2.restype = c_int

        self.dll.pf_cpu_has_openmp.argtypes = []
        self.dll.pf_cpu_has_openmp.restype = c_int

        self.dll.pf_cpu_set_num_threads.argtypes = [c_int]
        self.dll.pf_cpu_set_num_threads.restype = None

        self.dll.pf_cpu_get_num_threads.argtypes = []
        self.dll.pf_cpu_get_num_threads.restype = c_int

        self.dll.pf_cpu_get_max_threads.argtypes = []
        self.dll.pf_cpu_get_max_threads.restype = c_int

        # Kernel 1: RGB to Grayscale
        self.dll.pf_cpu_rgb_to_gray.argtypes = [
            c_int,  # width
            c_int,  # height
            POINTER(c_uint8),  # in_rgb
            POINTER(c_uint8),  # out_gray
            c_int,  # mode
        ]
        self.dll.pf_cpu_rgb_to_gray.restype = c_int

        # Kernel 2: Gamma Correction
        self.dll.pf_cpu_gamma_correction.argtypes = [
            c_int,  # width
            c_int,  # height
            c_int,  # channels
            POINTER(c_uint8),  # src_data
            POINTER(c_uint8),  # dst_data
            c_float,  # gamma
            c_int,  # mode
        ]
        self.dll.pf_cpu_gamma_correction.restype = c_int

        # Kernel 3: Spatial Convolution (Gaussian Blur & Sharpen)
        self.dll.pf_cpu_gaussian_blur.argtypes = [
            c_int,  # width
            c_int,  # height
            POINTER(c_uint8),  # src_data
            POINTER(c_uint8),  # dst_data
            c_int,  # kernel_size
            c_float,  # sigma
            c_int,  # mode
        ]
        self.dll.pf_cpu_gaussian_blur.restype = c_int

        self.dll.pf_cpu_sharpen.argtypes = [
            c_int,  # width
            c_int,  # height
            POINTER(c_uint8),  # src_data
            POINTER(c_uint8),  # dst_data
            c_int,  # mode
        ]
        self.dll.pf_cpu_sharpen.restype = c_int

        # Kernel 4: Bilateral Filter
        self.dll.pf_cpu_bilateral_filter.argtypes = [
            c_int,  # width
            c_int,  # height
            c_int,  # channels
            POINTER(c_uint8),  # src_data
            POINTER(c_uint8),  # dst_data
            c_int,  # kernel_size
            c_float,  # sigma_spatial
            c_float,  # sigma_range
            c_int,  # mode
        ]
        self.dll.pf_cpu_bilateral_filter.restype = c_int

        # Kernel 5: CIEDE2000
        self.dll.pf_cpu_ciede2000_color.argtypes = [
            c_uint8, c_uint8, c_uint8,  # r1, g1, b1
            c_uint8, c_uint8, c_uint8,  # r2, g2, b2
            POINTER(c_double),  # out_delta_e
        ]
        self.dll.pf_cpu_ciede2000_color.restype = c_int

        self.dll.pf_cpu_ciede2000_image.argtypes = [
            c_int,  # width
            c_int,  # height
            POINTER(c_uint8),  # img1_rgb
            POINTER(c_uint8),  # img2_rgb
            POINTER(c_float),  # out_delta_e_map
            POINTER(c_double),  # out_mean_delta_e
            c_int,  # mode
        ]
        self.dll.pf_cpu_ciede2000_image.restype = c_int

        # Kernel 6: Gamut Mapping
        self.dll.pf_cpu_gamut_mapping.argtypes = [
            c_int,  # width
            c_int,  # height
            POINTER(c_uint8),  # in_rgb
            POINTER(c_uint8),  # out_rgb
            c_int,  # method (0: CLIP, 1: CHROMA_COMPRESSION)
            c_int,  # mode
        ]
        self.dll.pf_cpu_gamut_mapping.restype = c_int

        self.dll.pf_cpu_gamut_mapping_color.argtypes = [
            c_double, c_double, c_double,  # L, C, h
            POINTER(c_uint8), POINTER(c_uint8), POINTER(c_uint8),  # out_r, out_g, out_b
            c_int,  # method
        ]
        self.dll.pf_cpu_gamut_mapping_color.restype = c_int

        self.dll.pf_cpu_gamut_mapping_lab_buffer.argtypes = [
            c_size_t,  # num_pixels
            POINTER(c_float),  # in_lab_floats
            POINTER(c_uint8),  # out_rgb
            c_int,  # method
            c_int,  # mode
            POINTER(c_size_t),  # out_oog_count
        ]
        self.dll.pf_cpu_gamut_mapping_lab_buffer.restype = c_int

    # ── Capability Queries ───────────────────────────────────────────────────

    def has_avx2(self) -> bool:
        """Returns True if CPU hardware and binary support AVX2 SIMD instructions."""
        return bool(self.dll.pf_cpu_has_avx2())

    def has_openmp(self) -> bool:
        """Returns True if OpenMP multithreading is available."""
        return bool(self.dll.pf_cpu_has_openmp())

    def get_max_threads(self) -> int:
        """Returns maximum hardware thread count."""
        return int(self.dll.pf_cpu_get_max_threads())

    # ── Mode Parsing ─────────────────────────────────────────────────────────

    def parse_mode(self, mode: str) -> int:
        """
        Translates human-readable execution mode strings into native C-API integer codes.
          'auto'        -> 0
          'cpu_scalar'  -> 1 (or 'scalar')
          'cpu_openmp'  -> 2 (or 'openmp')
          'cpu_avx2'    -> 3 (or 'avx2')
        """
        mode_lower = mode.strip().lower()
        mapping = {
            "auto": 0,
            "scalar": 1,
            "cpu_scalar": 1,
            "openmp": 2,
            "cpu_openmp": 2,
            "avx2": 3,
            "cpu_avx2": 3,
        }
        if mode_lower not in mapping:
            raise ValueError(
                f"Unsupported backend mode '{mode}'. "
                f"Valid choices are: 'auto', 'cpu_scalar', 'cpu_avx2', 'cpu_openmp'."
            )
        mode_code = mapping[mode_lower]
        if mode_code == 3 and not self.has_avx2():
            raise RuntimeError(
                "Execution mode 'cpu_avx2' requested, but AVX2 SIMD is not supported on this host/binary."
            )
        return mode_code

    # ── Input Validation ─────────────────────────────────────────────────────

    @staticmethod
    def _validate_image_array(
        image: np.ndarray, expected_channels: int | None = None
    ) -> Tuple[int, int, int]:
        """Validate shape, type, and memory alignment of an input image buffer."""
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Image must be a numpy.ndarray: got {type(image)}")
        if image.dtype != np.uint8:
            raise ValueError(f"Image dtype must be np.uint8: got {image.dtype}")
        if image.ndim == 2:
            height, width = image.shape
            channels = 1
        elif image.ndim == 3:
            height, width, channels = image.shape
            if channels not in (1, 3):
                raise ValueError(f"Image must have 1 or 3 channels: got {channels}")
        else:
            raise ValueError(f"Image must have 2 or 3 dimensions: got shape {image.shape}")

        if width <= 0 or height <= 0:
            raise ValueError(f"Image dimensions must be strictly positive: got {width}x{height}")

        if expected_channels is not None and channels != expected_channels:
            raise ValueError(
                f"Kernel expects {expected_channels}-channel image: got {channels} channels."
            )

        return width, height, channels

    # ── Kernel 1: RGB to Grayscale ───────────────────────────────────────────

    def rgb_to_gray(self, image: np.ndarray, mode: str = "auto") -> np.ndarray:
        """
        Convert 3-channel RGB image to 1-channel Grayscale using ITU-R BT.601 coefficients.
        """
        width, height, channels = self._validate_image_array(image, expected_channels=3)
        mode_code = self.parse_mode(mode)

        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty((height, width), dtype=np.uint8)

        rc = self.dll.pf_cpu_rgb_to_gray(
            width,
            height,
            src.ctypes.data_as(POINTER(c_uint8)),
            dst.ctypes.data_as(POINTER(c_uint8)),
            mode_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_rgb_to_gray failed with return code {rc}")
        return dst

    # ── Kernel 2: Gamma Correction ───────────────────────────────────────────

    def gamma_correction(
        self, image: np.ndarray, gamma: float = 2.2, mode: str = "auto"
    ) -> np.ndarray:
        """
        Apply power-law luminance gamma correction (V_out = 255 * (V_in/255)^gamma).
        """
        width, height, channels = self._validate_image_array(image)
        if gamma <= 0.0 or not np.isfinite(gamma):
            raise ValueError(f"Gamma exponent must be strictly positive and finite: got {gamma}")

        mode_code = self.parse_mode(mode)
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        rc = self.dll.pf_cpu_gamma_correction(
            width,
            height,
            channels,
            src.ctypes.data_as(POINTER(c_uint8)),
            dst.ctypes.data_as(POINTER(c_uint8)),
            c_float(gamma),
            mode_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_gamma_correction failed with return code {rc}")
        return dst

    # ── Kernel 3: Spatial Convolution (Gaussian Blur & Sharpen) ─────────────

    def gaussian_blur(
        self, image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0, mode: str = "auto"
    ) -> np.ndarray:
        """
        Apply separable 2D Gaussian blur with clamp-to-edge boundary condition.
        """
        width, height, channels = self._validate_image_array(image, expected_channels=3)
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"Kernel size must be a positive odd integer: got {kernel_size}")
        if sigma <= 0.0 or not np.isfinite(sigma):
            raise ValueError(f"Gaussian sigma must be strictly positive and finite: got {sigma}")

        mode_code = self.parse_mode(mode)
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        rc = self.dll.pf_cpu_gaussian_blur(
            width,
            height,
            src.ctypes.data_as(POINTER(c_uint8)),
            dst.ctypes.data_as(POINTER(c_uint8)),
            kernel_size,
            c_float(sigma),
            mode_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_gaussian_blur failed with return code {rc}")
        return dst

    def sharpen(self, image: np.ndarray, mode: str = "auto") -> np.ndarray:
        """
        Apply unsharp masking / standard 3x3 sharpening filter.
        """
        width, height, channels = self._validate_image_array(image, expected_channels=3)
        mode_code = self.parse_mode(mode)

        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        rc = self.dll.pf_cpu_sharpen(
            width,
            height,
            src.ctypes.data_as(POINTER(c_uint8)),
            dst.ctypes.data_as(POINTER(c_uint8)),
            mode_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_sharpen failed with return code {rc}")
        return dst

    # ── Kernel 4: Bilateral Filter ───────────────────────────────────────────

    def bilateral_filter(
        self,
        image: np.ndarray,
        kernel_size: int = 5,
        sigma_spatial: float = 3.0,
        sigma_range: float = 0.1,
        mode: str = "auto",
    ) -> np.ndarray:
        """
        Apply edge-preserving bilateral filtering across spatial and range Gaussian domains.
        """
        width, height, channels = self._validate_image_array(image)
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"Kernel size must be a positive odd integer: got {kernel_size}")
        if sigma_spatial <= 0.0 or not np.isfinite(sigma_spatial):
            raise ValueError(f"Spatial sigma must be strictly positive: got {sigma_spatial}")
        if sigma_range <= 0.0 or not np.isfinite(sigma_range):
            raise ValueError(f"Range sigma must be strictly positive: got {sigma_range}")

        mode_code = self.parse_mode(mode)
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        rc = self.dll.pf_cpu_bilateral_filter(
            width,
            height,
            channels,
            src.ctypes.data_as(POINTER(c_uint8)),
            dst.ctypes.data_as(POINTER(c_uint8)),
            kernel_size,
            c_float(sigma_spatial),
            c_float(sigma_range),
            mode_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_bilateral_filter failed with return code {rc}")
        return dst

    # ── Kernel 5: CIEDE2000 ──────────────────────────────────────────────────

    def ciede2000_color(
        self,
        r1: int, g1: int, b1: int,
        r2: int, g2: int, b2: int,
    ) -> float:
        """Compute CIEDE2000 color difference between two sRGB 8-bit triples."""
        out_de = c_double(0.0)
        rc = self.dll.pf_cpu_ciede2000_color(
            c_uint8(r1), c_uint8(g1), c_uint8(b1),
            c_uint8(r2), c_uint8(g2), c_uint8(b2),
            ctypes.byref(out_de),
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_ciede2000_color failed with return code {rc}")
        return float(out_de.value)

    def ciede2000_image(
        self, image1: np.ndarray, image2: np.ndarray, mode: str = "auto"
    ) -> Tuple[np.ndarray, float]:
        """
        Compute per-pixel perceptual difference map and mean Delta E 2000 between two images.
        Returns: (delta_e_map: float32 ndarray [H, W], mean_delta_e: float)
        """
        w1, h1, c1 = self._validate_image_array(image1, expected_channels=3)
        w2, h2, c2 = self._validate_image_array(image2, expected_channels=3)
        if (w1, h1, c1) != (w2, h2, c2):
            raise ValueError(
                f"Image dimension mismatch for CIEDE2000: {w1}x{h1}x{c1} vs {w2}x{h2}x{c2}"
            )

        mode_code = self.parse_mode(mode)
        src1 = np.ascontiguousarray(image1, dtype=np.uint8)
        src2 = np.ascontiguousarray(image2, dtype=np.uint8)

        de_map = np.empty((h1, w1), dtype=np.float32)
        mean_de = c_double(0.0)

        rc = self.dll.pf_cpu_ciede2000_image(
            w1,
            h1,
            src1.ctypes.data_as(POINTER(c_uint8)),
            src2.ctypes.data_as(POINTER(c_uint8)),
            de_map.ctypes.data_as(POINTER(c_float)),
            ctypes.byref(mean_de),
            mode_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_ciede2000_image failed with return code {rc}")
        return de_map, float(mean_de.value)

    # ── Kernel 6: Gamut Mapping ──────────────────────────────────────────────

    def gamut_mapping(
        self, image: np.ndarray, method: str = "chroma_compression", mode: str = "auto"
    ) -> np.ndarray:
        """
        Map image colors into target sRGB gamut volume.
          method: 'clip' (direct RGB clamp) or 'chroma_compression' (perceptual CIELCh search).
        """
        width, height, channels = self._validate_image_array(image, expected_channels=3)
        method_norm = method.strip().lower()
        if method_norm in ("clip", "0"):
            method_code = 0
        elif method_norm in ("chroma_compression", "chroma", "1"):
            method_code = 1
        else:
            raise ValueError(
                f"Unknown gamut mapping method '{method}'. Choose 'clip' or 'chroma_compression'."
            )

        mode_code = self.parse_mode(mode)
        src = np.ascontiguousarray(image, dtype=np.uint8)
        dst = np.empty_like(src)

        rc = self.dll.pf_cpu_gamut_mapping(
            width,
            height,
            src.ctypes.data_as(POINTER(c_uint8)),
            dst.ctypes.data_as(POINTER(c_uint8)),
            method_code,
            mode_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_gamut_mapping failed with return code {rc}")
        return dst

    def gamut_mapping_color(
        self, L: float, C: float, h: float, method: str = "chroma_compression"
    ) -> Tuple[int, int, int]:
        """Gamut map an arbitrary CIELCh cylindrical color into 8-bit sRGB (R, G, B)."""
        method_code = 0 if method.strip().lower() == "clip" else 1
        out_r, out_g, out_b = c_uint8(0), c_uint8(0), c_uint8(0)

        rc = self.dll.pf_cpu_gamut_mapping_color(
            c_double(L), c_double(C), c_double(h),
            ctypes.byref(out_r), ctypes.byref(out_g), ctypes.byref(out_b),
            method_code,
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_gamut_mapping_color failed with return code {rc}")
        return int(out_r.value), int(out_g.value), int(out_b.value)

    def gamut_mapping_lab_buffer(
        self, lab_buffer: np.ndarray, method: str = "chroma_compression", mode: str = "auto"
    ) -> Tuple[np.ndarray, int]:
        """
        Map a continuous array of CIELAB colors [N, 3] (L, a, b) into 8-bit sRGB [N, 3].
        Returns: (rgb_out: np.ndarray uint8 [N, 3], out_of_gamut_count: int)
        """
        if not isinstance(lab_buffer, np.ndarray):
            raise TypeError("lab_buffer must be a numpy.ndarray")
        if lab_buffer.ndim != 2 or lab_buffer.shape[1] != 3:
            raise ValueError(f"lab_buffer must have shape (N, 3): got {lab_buffer.shape}")

        num_pixels = lab_buffer.shape[0]
        if num_pixels == 0:
            raise ValueError("lab_buffer cannot be empty")

        method_code = 0 if method.strip().lower() == "clip" else 1
        mode_code = self.parse_mode(mode)

        src = np.ascontiguousarray(lab_buffer, dtype=np.float32)
        dst = np.empty((num_pixels, 3), dtype=np.uint8)
        oog_count = c_size_t(0)

        rc = self.dll.pf_cpu_gamut_mapping_lab_buffer(
            num_pixels,
            src.ctypes.data_as(POINTER(c_float)),
            dst.ctypes.data_as(POINTER(c_uint8)),
            method_code,
            mode_code,
            ctypes.byref(oog_count),
        )
        if rc != 0:
            raise RuntimeError(f"Native pf_cpu_gamut_mapping_lab_buffer failed with return code {rc}")
        return dst, int(oog_count.value)


# Global singleton helper
_cpu_engine_instance: NativeCPUEngine | None = None


def get_native_cpu_engine() -> NativeCPUEngine:
    """Retrieve the global NativeCPUEngine singleton."""
    global _cpu_engine_instance
    if _cpu_engine_instance is None:
        _cpu_engine_instance = NativeCPUEngine()
    return _cpu_engine_instance
