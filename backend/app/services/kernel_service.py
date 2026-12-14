"""
Kernel and backend metadata service for PixelForge.

Defines the six image-processing kernels and three compute backends
that PixelForge will support.  All items are currently stubs — actual
compute logic will be added in Phase 2+.
"""

from app.schemas.schemas import KernelInfo, KernelsResponse, BackendInfo, BackendsResponse
from app.services.opencl_engine import get_opencl_engine

# ── Kernel definitions ───────────────────────────────────────────────────────

_KERNELS: list[KernelInfo] = [
    KernelInfo(
        id="color_conversion",
        name="Color Conversion",
        category="Color Space",
        description="Convert RGB image to Grayscale luminance (ITU-R BT.601)",
        status="native_implemented",
        native_cpu_status="implemented_tested",
        api_integration_status="pending",
        ui_status="pending",
        opencl_status="pending",
        cuda_status="pending",
        parameters=["source_space", "target_space"],
    ),
    KernelInfo(
        id="gamma_correction",
        name="Gamma Correction",
        category="Color Space",
        description="Apply power-law gamma correction with configurable exponent",
        status="native_implemented",
        native_cpu_status="implemented_tested",
        api_integration_status="pending",
        ui_status="pending",
        opencl_status="pending",
        cuda_status="pending",
        parameters=["gamma"],
    ),
    KernelInfo(
        id="convolution",
        name="Convolution",
        category="Filtering",
        description="Separable 2D Gaussian blur and 3x3 image sharpening",
        status="native_implemented",
        native_cpu_status="implemented_tested",
        api_integration_status="pending",
        ui_status="pending",
        opencl_status="pending",
        cuda_status="pending",
        parameters=["filter_type", "kernel_size", "sigma"],
    ),
    KernelInfo(
        id="bilateral_filter",
        name="Bilateral Filtering",
        category="Filtering",
        description="Edge-preserving bilateral noise reduction combining spatial and radiometric Gaussian weights",
        status="native_implemented",
        native_cpu_status="implemented_tested",
        api_integration_status="pending",
        ui_status="pending",
        opencl_status="pending",
        cuda_status="pending",
        parameters=["kernel_size", "sigma_spatial", "sigma_range"],
    ),
    KernelInfo(
        id="ciede2000",
        name="CIEDE2000",
        category="Color Analysis",
        description="Perceptual color difference metric (CIEDE2000 / Delta E 2000)",
        status="planned",
        native_cpu_status="planned",
        api_integration_status="planned",
        ui_status="planned",
        opencl_status="planned",
        cuda_status="planned",
        parameters=["reference_image"],
    ),
    KernelInfo(
        id="gamut_mapping",
        name="Gamut Mapping",
        category="Color Analysis",
        description="Map colors between different gamut boundaries",
        status="planned",
        native_cpu_status="planned",
        api_integration_status="planned",
        ui_status="planned",
        opencl_status="planned",
        cuda_status="planned",
        parameters=["source_gamut", "target_gamut"],
    ),
]

# ── Backend definitions ──────────────────────────────────────────────────────

_BACKENDS: list[BackendInfo] = [
    BackendInfo(
        id="cpu",
        name="CPU (C++/OpenMP/AVX2)",
        type="cpu",
        status="standby",
        description="Multi-core CPU engine (AVX2 SIMD active; OpenMP currently disabled awaiting 64-bit MSYS2 UCRT64 GCC toolchain)",
        capabilities=[
            "AVX2 (Implemented)",
            "Scalar Reference (Active)",
            "OpenMP (Disabled - awaiting 64-bit toolchain)",
        ],
    ),
    BackendInfo(
        id="opencl",
        name="Intel GPU (OpenCL)",
        type="gpu",
        status="not_connected",
        description="Intel integrated GPU via OpenCL compute (planned)",
        capabilities=["OpenCL 3.0 (Planned)", "Shared Memory", "Work Groups"],
    ),
    BackendInfo(
        id="cuda",
        name="NVIDIA GPU (CUDA)",
        type="gpu",
        status="not_connected",
        description="NVIDIA discrete GPU via CUDA toolkit (planned via Kaggle Runner)",
        capabilities=["CUDA Cores (Planned)", "Tensor Cores", "Warp Scheduling"],
    ),
]


# ── Public helpers ───────────────────────────────────────────────────────────


def get_kernels() -> KernelsResponse:
    """Return all registered kernels with dynamic OpenCL integration status."""
    cl_engine = get_opencl_engine()
    opencl_active = cl_engine.is_available

    kernels = []
    for k in _KERNELS:
        k_dict = k.model_dump()
        if opencl_active:
            k_dict["opencl_status"] = "implemented_tested"
        kernels.append(KernelInfo(**k_dict))

    return KernelsResponse(kernels=kernels, total=len(kernels))


def get_backends() -> BackendsResponse:
    """Return all registered compute backends with live dynamic detection."""
    cl_engine = get_opencl_engine()
    backends = []

    for b in _BACKENDS:
        if b.id == "opencl":
            if cl_engine.is_available and cl_engine.device_info:
                dev = cl_engine.device_info
                mem_mb = dev.global_mem_size_bytes // (1024 * 1024)
                opencl_info = BackendInfo(
                    id="opencl",
                    name=f"{dev.device_name} (OpenCL)",
                    type="gpu",
                    status="active",
                    description=(
                        f"{dev.platform_name} | {dev.device_name} ({dev.max_compute_units} EUs, "
                        f"{mem_mb} MB unified memory, Driver {dev.driver_version})"
                    ),
                    capabilities=[
                        f"{dev.platform_version} (Active)",
                        f"{dev.max_compute_units} Compute Units",
                        "Hardware GPU Acceleration",
                        "Unified Shared Memory Architecture",
                        "High-Resolution Event Profiling",
                    ],
                )
                backends.append(opencl_info)
            else:
                reason = cl_engine.unavailable_reason or "No compatible OpenCL GPU found."
                backends.append(
                    BackendInfo(
                        id="opencl",
                        name="GPU (OpenCL)",
                        type="gpu",
                        status="not_connected",
                        description=f"OpenCL hardware unavailable: {reason}",
                        capabilities=["OpenCL (Unavailable)", "Hardware Not Detected"],
                    )
                )
        else:
            backends.append(b)

    return BackendsResponse(backends=backends)
