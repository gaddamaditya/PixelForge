import json
import hashlib
from pathlib import Path
import pytest

EXPECTED_DB_SHA256 = "57cfe99f028a06a01a1b7ce552c1c88e9e1bffb9b75d2063fc3887f3cc0a5ef4"
EXPECTED_DB_SIZE = 311296

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = BASE_DIR / "backend" / "pixelforge.db"
HIST_DIR = BASE_DIR / "backend" / "benchmarks" / "historical_results"
DOCS_DIR = BASE_DIR / "docs"

AUDIT_MD_PATH = HIST_DIR / "PHASE_5A_MEMORY_ARCHITECTURE_AUDIT.md" if (HIST_DIR / "PHASE_5A_MEMORY_ARCHITECTURE_AUDIT.md").exists() else DOCS_DIR / "PHASE_5A_MEMORY_ARCHITECTURE_AUDIT.md"
CAPABILITIES_JSON_PATH = HIST_DIR / "phase_5a_device_capabilities.json" if (HIST_DIR / "phase_5a_device_capabilities.json").exists() else DOCS_DIR / "phase_5a_device_capabilities.json"
STRATEGY_MATRIX_JSON_PATH = HIST_DIR / "phase_5a_memory_strategy_matrix.json" if (HIST_DIR / "phase_5a_memory_strategy_matrix.json").exists() else DOCS_DIR / "phase_5a_memory_strategy_matrix.json"
DESIGN_MD_PATH = HIST_DIR / "PHASE_5A_EXPERIMENT_DESIGN.md" if (HIST_DIR / "PHASE_5A_EXPERIMENT_DESIGN.md").exists() else DOCS_DIR / "PHASE_5A_EXPERIMENT_DESIGN.md"


def test_database_immutability():
    """Verify that pixelforge.db remains 100% immutable."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    data = DB_PATH.read_bytes()
    assert len(data) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(data)}"
    actual_hash = hashlib.sha256(data).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB SHA-256 mismatch: {actual_hash}"


def test_deliverable_artifacts_exist():
    """Verify all Phase 5A deliverables are present on disk."""
    assert AUDIT_MD_PATH.exists() and AUDIT_MD_PATH.stat().st_size > 500
    assert CAPABILITIES_JSON_PATH.exists() and CAPABILITIES_JSON_PATH.stat().st_size > 200
    assert STRATEGY_MATRIX_JSON_PATH.exists() and STRATEGY_MATRIX_JSON_PATH.stat().st_size > 200
    assert DESIGN_MD_PATH.exists() and DESIGN_MD_PATH.stat().st_size > 500


def test_device_capabilities_structure_and_values():
    """Verify that phase_5a_device_capabilities.json accurately captures hardware queries."""
    caps = json.loads(CAPABILITIES_JSON_PATH.read_text(encoding="utf-8"))
    
    opencl = caps["opencl_device_capabilities"]
    assert "Intel" in opencl["device_name"] or "Graphics" in opencl["device_name"]
    assert opencl["host_unified_memory"] is True
    assert opencl["mem_base_addr_align_bytes"] == 128
    assert opencl["queue_profiling_supported"] is True
    
    svm = caps["svm_capabilities"]
    assert svm["raw_bitmask"] == 1
    assert svm["coarse_grain_buffer"]["supported"] is True
    assert svm["fine_grain_buffer"]["supported"] is False
    assert svm["fine_grain_system"]["supported"] is False
    assert svm["svm_atomics"]["supported"] is False


def test_strategy_matrix_structure():
    """Verify that all five memory strategies are documented with correct characteristics."""
    matrix = json.loads(STRATEGY_MATRIX_JSON_PATH.read_text(encoding="utf-8"))
    strategies = {s["id"]: s for s in matrix["strategies"]}
    
    assert "strategy_a_conventional" in strategies
    assert "strategy_b_alloc_host_ptr" in strategies
    assert "strategy_c_use_host_ptr" in strategies
    assert "strategy_d_svm_coarse" in strategies
    assert "strategy_e_buffer_reuse" in strategies
    
    # Crucial semantic checks
    # Buffer reuse must NOT be claimed as physical zero-copy
    assert strategies["strategy_e_buffer_reuse"]["physical_zero_copy"] is False
    assert strategies["strategy_e_buffer_reuse"]["buffer_reused"] is True
    
    # Strategy C must require alignment
    assert "128" in strategies["strategy_c_use_host_ptr"]["alignment_requirements"]
    
    # Strategy D must reflect partial support
    assert "Coarse-Grain" in strategies["strategy_d_svm_coarse"]["hardware_compatibility"]


def test_experiment_design_hypotheses_and_targets():
    """Verify that PHASE_5A_EXPERIMENT_DESIGN.md contains the 5 formal hypotheses and 7 targets."""
    text = DESIGN_MD_PATH.read_text(encoding="utf-8")
    assert "Hypothesis 1" in text
    assert "Hypothesis 2" in text
    assert "Hypothesis 3" in text
    assert "Hypothesis 4" in text
    assert "Hypothesis 5" in text
    
    assert "kodim01" in text
    assert "kodim02" in text
    assert "kodim03" in text
    assert "0806" in text
    assert "0834" in text
    assert "0887" in text
    assert "Synthetic" in text


def test_live_pyopencl_hardware_smoke_test():
    """Non-performance smoke test to verify OpenCL device initialization matches audited capabilities."""
    try:
        import pyopencl as cl
        platforms = cl.get_platforms()
        assert len(platforms) > 0
        gpus = platforms[0].get_devices(device_type=cl.device_type.GPU)
        assert len(gpus) > 0
        gpu = gpus[0]
        assert bool(gpu.host_unified_memory) is True
        assert (gpu.mem_base_addr_align // 8) == 128
    except ImportError:
        pytest.skip("PyOpenCL not installed in current test environment")
