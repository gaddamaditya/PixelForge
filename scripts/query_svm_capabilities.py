import json
import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

try:
    import pyopencl as cl
    _PYOPENCL_AVAILABLE = True
except ImportError:
    cl = None
    _PYOPENCL_AVAILABLE = False

from app.services.opencl_engine import get_opencl_engine

def query_svm_capabilities():
    if not _PYOPENCL_AVAILABLE:
        return {"error": "PyOpenCL not available"}

    engine = get_opencl_engine()
    if not engine.is_available:
        return {"error": f"OpenCL engine unavailable: {engine.unavailable_reason}"}

    ctx = engine.context
    dev = ctx.devices[0]
    platform = dev.platform

    # Platform info
    platform_info = {
        "name": str(platform.name).strip(),
        "vendor": str(platform.vendor).strip(),
        "version": str(platform.version).strip(),
        "profile": str(platform.profile).strip(),
        "extensions": [e.strip() for e in str(platform.extensions).split() if e.strip()],
    }

    # Device basic info
    device_info = {
        "name": str(dev.name).strip(),
        "vendor": str(dev.vendor).strip(),
        "version": str(dev.version).strip(),
        "driver_version": str(dev.driver_version).strip(),
        "opencl_c_version": str(dev.opencl_c_version).strip(),
        "type": cl.device_type.to_string(dev.type),
        "host_unified_memory": bool(getattr(dev, "host_unified_memory", False)),
        "global_mem_size_bytes": int(dev.global_mem_size),
        "global_mem_size_mb": round(dev.global_mem_size / (1024 * 1024), 2),
        "max_mem_alloc_size_bytes": int(dev.max_mem_alloc_size),
        "max_mem_alloc_size_mb": round(dev.max_mem_alloc_size / (1024 * 1024), 2),
        "mem_base_addr_align_bits": int(dev.mem_base_addr_align),
        "mem_base_addr_align_bytes": int(dev.mem_base_addr_align // 8),
        "extensions": [e.strip() for e in str(dev.extensions).split() if e.strip()],
    }

    # Query SVM capabilities via PyOpenCL / OpenCL device info
    svm_caps_dict = {}
    raw_svm_caps = None
    query_method = "cl.device_info.SVM_CAPABILITIES"

    # In OpenCL 2.0+, CL_DEVICE_SVM_CAPABILITIES is a bitfield
    # Check if pyopencl has device_info.SVM_CAPABILITIES
    svm_cap_constants = {
        "COARSE_GRAIN_BUFFER": getattr(cl.device_svm_capabilities, "COARSE_GRAIN_BUFFER", 1 << 0),
        "FINE_GRAIN_BUFFER": getattr(cl.device_svm_capabilities, "FINE_GRAIN_BUFFER", 1 << 1),
        "FINE_GRAIN_SYSTEM": getattr(cl.device_svm_capabilities, "FINE_GRAIN_SYSTEM", 1 << 2),
        "ATOMICS": getattr(cl.device_svm_capabilities, "ATOMICS", 1 << 3),
    }

    try:
        if hasattr(cl.device_info, "SVM_CAPABILITIES"):
            raw_svm_caps = dev.get_info(cl.device_info.SVM_CAPABILITIES)
            svm_caps_dict["raw_bitfield_integer"] = int(raw_svm_caps)
            for cap_name, bit_val in svm_cap_constants.items():
                is_supported = bool(raw_svm_caps & bit_val)
                svm_caps_dict[cap_name] = {
                    "bit_mask": hex(bit_val),
                    "supported": is_supported,
                }
        else:
            svm_caps_dict["status"] = "device_info.SVM_CAPABILITIES not present in this PyOpenCL build"
            query_method = "attribute_lookup"
    except Exception as exc:
        svm_caps_dict["query_exception"] = str(exc)

    # Check for SVM functions available in PyOpenCL
    pyopencl_svm_features = {
        "has_svm_allocation": hasattr(cl, "SVMAllocation") or hasattr(cl, "svm_empty"),
        "has_svm_empty": hasattr(cl, "svm_empty"),
        "has_svm_empty_like": hasattr(cl, "svm_empty_like"),
        "has_svm_mem_flags": hasattr(cl, "svm_mem_flags"),
        "has_enqueue_svm_map": hasattr(cl, "enqueue_svm_map"),
        "has_enqueue_svm_unmap": hasattr(cl, "enqueue_svm_unmap"),
        "has_enqueue_svm_memcpy": hasattr(cl, "enqueue_svm_memcpy"),
        "has_enqueue_svm_memfill": hasattr(cl, "enqueue_svm_memfill"),
    }

    snapshot = {
        "query_timestamp_utc": "2026-11-22T16:25:00Z",
        "platform": platform_info,
        "device": device_info,
        "svm_query_method": query_method,
        "device_svm_capabilities": svm_caps_dict,
        "pyopencl_svm_api_support": pyopencl_svm_features,
    }

    return snapshot

if __name__ == "__main__":
    snapshot = query_svm_capabilities()
    out_path = Path("docs/phase_5b_3_svm_capability_snapshot.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    print(f"Snapshot written to {out_path}")
    print(json.dumps(snapshot, indent=2))
