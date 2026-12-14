# PixelForge — CPU Compute Engine

## 1. Overview

The CPU Compute Engine is a modular, high-performance C++17 library designed for evaluating image-processing algorithms on modern multi-core x86_64 architectures (Intel Alder Lake Core i3-1215U: 2 Performance cores + 4 Efficient cores, 8 logical threads).

It provides three execution tiers for each kernel:
1. **Scalar C++ Reference**: Portable, deterministic baseline implementation.
2. **OpenMP Parallel**: Multi-threaded work sharing over image rows/chunks.
3. **AVX2 SIMD**: 256-bit vectorized compute with runtime CPUID detection and scalar tail handling for arbitrary non-vector-aligned resolutions.

---

## 2. Directory Structure

```
compute/cpu/
├── include/
│   ├── image_types.h              # Image container with strict validation & bounds check
│   ├── cpu_engine.h               # CPUEngine facade & extern "C" bindings
│   └── kernels/
│       └── color_conversion.h     # RGB-to-Grayscale kernel declarations & execution modes
├── src/
│   ├── cpu_engine.cpp             # CPUEngine implementation & C-API wrappers
│   └── kernels/
│       └── color_conversion.cpp   # Scalar, OpenMP, and AVX2 kernel implementations
├── tests/
│   ├── test_color_conversion.cpp      # Comprehensive synthetic correctness test suite
│   └── benchmark_color_conversion.cpp # Precision wall-clock benchmark utility
├── CMakeLists.txt                 # Modern CMake build system
└── README.md
```

---

## 3. Kernel 1: RGB to Grayscale Luminance Conversion

### Mathematical Specification
Based on ITU-R BT.601 luminance standard:
$$Y = \text{round}(0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B)$$

### Implementations

- **Scalar Reference (`rgbToGrayscaleScalar`)**:
  Computes exact luminance per pixel with float rounding (`+ 0.5f`).
- **OpenMP (`rgbToGrayscaleOpenMP`)**:
  Uses `#pragma omp parallel for schedule(static)` to divide the pixel buffer across CPU threads. Falls back to scalar if OpenMP is not available.
- **AVX2 SIMD (`rgbToGrayscaleAVX2`)**:
  Processes 8 pixels (24 bytes RGB input) per iteration using 256-bit vector operations (`_mm256_load_ps`, `_mm256_mul_ps`, `_mm256_add_ps`, `_mm256_cvttps_epi32`, and integer pack store). Remainder pixels are safely processed via an exact scalar tail with zero buffer overruns.

---

## 4. Build Instructions

### Prerequisites
- CMake 3.20+
- C++17 compliant compiler (`cl.exe`, `g++`, or `clang++` / `zig c++`)
- Ninja or Make

### Compiling with CMake
```bash
cd compute/cpu
mkdir build && cd build

# Configure with CMake (auto-detects OpenMP and AVX2)
cmake .. -G "Ninja"

# Build all targets (libraries, tests, benchmark)
cmake --build .
```

### Running Correctness Tests
```bash
./test_color_conversion
```

### Running Benchmarks
```bash
# Run with default 30 iterations across multiple resolutions
./benchmark_color_conversion 30
```

---

## 5. Python Integration Architecture

The CPU engine is designed to interface with the FastAPI backend in Phase 2 through two decoupled mechanisms:

### Option A: Shared Library via Python `ctypes` (In-Process, Zero Serialization Overhead)

The shared library `pixelforge_cpu.dll` (or `.so`) exports C-linkage entry points:

```python
import ctypes
import numpy as np

# Load compiled shared library
lib = ctypes.CDLL("./build/libpixelforge_cpu.dll")

# Define signature
lib.pf_cpu_rgb_to_gray.argtypes = [
    ctypes.c_int,                          # width
    ctypes.c_int,                          # height
    ctypes.POINTER(ctypes.c_uint8),        # rgb_data
    ctypes.POINTER(ctypes.c_uint8),        # gray_data
    ctypes.c_int                           # mode: 0=Auto, 1=Scalar, 2=OpenMP, 3=AVX2
]
lib.pf_cpu_rgb_to_gray.restype = ctypes.c_int

def rgb_to_grayscale(img_rgb: np.ndarray, mode: int = 0) -> np.ndarray:
    h, w, c = img_rgb.shape
    assert c == 3 and img_rgb.dtype == np.uint8
    gray = np.empty((h, w), dtype=np.uint8)
    
    rgb_ptr = img_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    gray_ptr = gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    
    ret = lib.pf_cpu_rgb_to_gray(w, h, rgb_ptr, gray_ptr, mode)
    if ret != 0:
        raise RuntimeError(f"CPU Kernel failed with error code: {ret}")
    return gray
```

### Option B: Subprocess CLI Interface (Isolated Process)

The benchmark and processing utilities can also be invoked as standalone subprograms by the backend runner, returning execution metrics as structured JSON stdout without risking server stability.

