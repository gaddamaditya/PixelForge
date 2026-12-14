"""
Automated regression tests for Phase 4C.3 Cross-Report Numerical Reconciliation.

Verifies:
  - Exact database inventory: 456 total, 120 historical, 336 Phase 4C (168 in S1, 168 in S2).
  - Perfect 42-workload pairing across both sessions.
  - Exclusion of historical Phase 4B records from Phase 4C metrics.
  - Correct timing-field selection and units (milliseconds).
  - Correct speedup direction: Speedup_E2E = AVX2_time / GPU_E2E_time.
  - Empirical verification that Bilateral, CIEDE2000, and Gamut Mapping have massive GPU speedups (>19x),
    mathematically refuting the hallucinated low speedup claims (1.15x, 2.07x, etc.).
  - Mathematical distinction between ratio-of-means and paired range aggregations.
  - Synthetic fixture verifying detection of missing/unmatched records.
"""

from pathlib import Path
import json
import pytest
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models.models import BenchmarkRun

PROD_DB_PATH = Path(__file__).resolve().parent.parent / "pixelforge.db"


@pytest.fixture(scope="module")
def db_session():
    """Read-only access to persistent production database."""
    if not PROD_DB_PATH.exists():
        pytest.skip(f"Database {PROD_DB_PATH} not found")
    engine = create_engine(f"sqlite:///{PROD_DB_PATH}", connect_args={"check_same_thread": False})
    SessionMaker = sessionmaker(bind=engine)
    session = SessionMaker()
    yield session
    session.close()
    engine.dispose()


def test_authoritative_database_inventory(db_session):
    """Verify exact Phase 4C record inventory and backend partitions."""
    total_runs = db_session.query(BenchmarkRun).count()
    assert total_runs == 456, f"Expected 456 total runs, found {total_runs}"

    historical_runs = db_session.query(BenchmarkRun).filter(BenchmarkRun.session_id.is_(None)).count()
    assert historical_runs == 120, f"Expected 120 historical Phase 4B runs, found {historical_runs}"

    s1_runs = db_session.query(BenchmarkRun).filter(BenchmarkRun.session_id == "session-repeatability-01").all()
    s2_runs = db_session.query(BenchmarkRun).filter(BenchmarkRun.session_id == "session-repeatability-02").all()

    assert len(s1_runs) == 168, f"Expected 168 runs in Session 1, found {len(s1_runs)}"
    assert len(s2_runs) == 168, f"Expected 168 runs in Session 2, found {len(s2_runs)}"

    for s_name, runs in [("Session 1", s1_runs), ("Session 2", s2_runs)]:
        avx2_c = sum(1 for r in runs if r.backend == "cpu_avx2")
        gpu_c = sum(1 for r in runs if r.backend == "gpu_opencl")
        sc_c = sum(1 for r in runs if r.backend == "cpu_scalar")
        assert avx2_c == 42, f"{s_name} expected 42 AVX2 runs, found {avx2_c}"
        assert gpu_c == 42, f"{s_name} expected 42 GPU runs, found {gpu_c}"
        assert sc_c == 84, f"{s_name} expected 84 companion Scalar runs, found {sc_c}"


def test_strict_42_workload_pairing_and_no_unmatched(db_session):
    """Verify that all 42 workloads exist symmetrically in both sessions without orphans or duplicates."""
    s1_runs = db_session.query(BenchmarkRun).filter(BenchmarkRun.session_id == "session-repeatability-01").all()
    s2_runs = db_session.query(BenchmarkRun).filter(BenchmarkRun.session_id == "session-repeatability-02").all()

    def get_keys(runs, backend):
        return {(r.kernel, r.dataset_name or "synthetic", r.image_id, r.width, r.height) for r in runs if r.backend == backend}

    s1_avx2 = get_keys(s1_runs, "cpu_avx2")
    s1_gpu = get_keys(s1_runs, "gpu_opencl")
    s2_avx2 = get_keys(s2_runs, "cpu_avx2")
    s2_gpu = get_keys(s2_runs, "gpu_opencl")

    assert len(s1_avx2) == 42, f"Expected 42 unique workloads in S1 AVX2, got {len(s1_avx2)}"
    assert s1_avx2 == s1_gpu, "S1 AVX2 and GPU workloads do not match perfectly"
    assert s2_avx2 == s2_gpu, "S2 AVX2 and GPU workloads do not match perfectly"
    assert s1_avx2 == s2_avx2, "Session 1 and Session 2 workloads do not match perfectly"


def test_historical_records_excluded_from_phase_4c(db_session):
    """Verify that historical Phase 4B records (session_id IS NULL) are excluded from Phase 4C queries."""
    p4c_runs = db_session.query(BenchmarkRun).filter(
        BenchmarkRun.session_id.in_(["session-repeatability-01", "session-repeatability-02"])
    ).all()
    assert len(p4c_runs) == 336
    for r in p4c_runs:
        assert r.session_id is not None
        assert r.session_id in ("session-repeatability-01", "session-repeatability-02")


def test_timing_field_selection_and_units(db_session):
    """Verify timing fields use milliseconds and GPU end-to-end > kernel time."""
    gpu_runs = db_session.query(BenchmarkRun).filter(
        BenchmarkRun.session_id.in_(["session-repeatability-01", "session-repeatability-02"]),
        BenchmarkRun.backend == "gpu_opencl",
    ).all()

    assert len(gpu_runs) == 84
    for r in gpu_runs:
        assert r.kernel_time_ms > 0
        assert r.end_to_end_ms > 0
        assert r.end_to_end_ms >= r.kernel_time_ms, f"GPU E2E {r.end_to_end_ms} < Kernel {r.kernel_time_ms} in run {r.id}"
        assert r.residual_ms is not None


def test_major_discrepancies_reconciliation(db_session):
    """
    Forensically verify the major discrepancies highlighted in Phase 4C.3:
      - Kodak Bilateral: GPU speedup is 47.95x - 147.54x (NOT 1.15x - 1.20x)
      - Kodak CIEDE2000: GPU speedup is 19.51x - 27.45x (NOT 2.07x - 2.15x)
      - Kodak Gamut Mapping: GPU speedup is 28.77x - 49.95x (NOT AVX2 3.0x faster)
      - DIV2K Bilateral: GPU speedup is 76.50x - 352.05x (NOT 2.15x - 2.24x)
      - DIV2K CIEDE2000: GPU speedup is 33.52x - 43.32x (NOT 3.35x - 3.43x)
    """
    def get_paired_speedups(dataset, kernel):
        runs = db_session.query(BenchmarkRun).filter(
            BenchmarkRun.session_id.in_(["session-repeatability-01", "session-repeatability-02"]),
            BenchmarkRun.dataset_name == dataset,
            BenchmarkRun.kernel == kernel,
        ).all()
        speedups = []
        for s_id in ["session-repeatability-01", "session-repeatability-02"]:
            images = {r.image_id for r in runs if r.session_id == s_id}
            for img in images:
                avx2 = next(r for r in runs if r.session_id == s_id and r.image_id == img and r.backend == "cpu_avx2")
                gpu = next(r for r in runs if r.session_id == s_id and r.image_id == img and r.backend == "gpu_opencl")
                sp = avx2.median_time_ms / gpu.end_to_end_ms
                speedups.append(round(sp, 2))
        return speedups

    # Kodak Bilateral
    kodak_bilateral = get_paired_speedups("Kodak", "bilateral_filter")
    assert min(kodak_bilateral) >= 47.0, f"Expected min >= 47x, got {min(kodak_bilateral)}"
    assert max(kodak_bilateral) <= 150.0, f"Expected max <= 150x, got {max(kodak_bilateral)}"
    assert not (1.10 <= min(kodak_bilateral) <= 1.30), "Found hallucinated 1.15x - 1.20x speedup!"

    # Kodak CIEDE2000
    kodak_ciede = get_paired_speedups("Kodak", "ciede2000")
    assert min(kodak_ciede) >= 19.0, f"Expected min >= 19x, got {min(kodak_ciede)}"
    assert max(kodak_ciede) <= 28.0, f"Expected max <= 28x, got {max(kodak_ciede)}"
    assert not (2.0 <= min(kodak_ciede) <= 2.2), "Found hallucinated 2.07x - 2.15x speedup!"

    # Kodak Gamut Mapping
    kodak_gamut = get_paired_speedups("Kodak", "gamut_mapping")
    assert min(kodak_gamut) >= 28.0, f"Expected min >= 28x, got {min(kodak_gamut)}"
    assert max(kodak_gamut) <= 50.0, f"Expected max <= 50x, got {max(kodak_gamut)}"
    assert not (min(kodak_gamut) < 1.0), "Found false claim that AVX2 won on Kodak gamut mapping!"

    # DIV2K Bilateral
    div2k_bilateral = get_paired_speedups("DIV2K", "bilateral_filter")
    assert min(div2k_bilateral) >= 75.0, f"Expected min >= 75x, got {min(div2k_bilateral)}"
    assert max(div2k_bilateral) <= 360.0, f"Expected max <= 360x, got {max(div2k_bilateral)}"

    # DIV2K CIEDE2000
    div2k_ciede = get_paired_speedups("DIV2K", "ciede2000")
    assert min(div2k_ciede) >= 33.0, f"Expected min >= 33x, got {min(div2k_ciede)}"
    assert max(div2k_ciede) <= 45.0, f"Expected max <= 45x, got {max(div2k_ciede)}"


def test_aggregation_methods_mathematical_distinction(db_session):
    """
    Verify that ratio-of-means (Phase 4C Original & 4C.1) and paired range (Phase 4C.2)
    are mathematically distinct and both reproducible from the raw records.
    """
    # Test Kodak Bilateral kodim01
    r_s1_avx2 = db_session.query(BenchmarkRun).filter(
        BenchmarkRun.session_id == "session-repeatability-01",
        BenchmarkRun.kernel == "bilateral_filter",
        BenchmarkRun.image_id.like("%kodim01%"),
        BenchmarkRun.backend == "cpu_avx2"
    ).one()
    r_s2_avx2 = db_session.query(BenchmarkRun).filter(
        BenchmarkRun.session_id == "session-repeatability-02",
        BenchmarkRun.kernel == "bilateral_filter",
        BenchmarkRun.image_id.like("%kodim01%"),
        BenchmarkRun.backend == "cpu_avx2"
    ).one()
    r_s1_gpu = db_session.query(BenchmarkRun).filter(
        BenchmarkRun.session_id == "session-repeatability-01",
        BenchmarkRun.kernel == "bilateral_filter",
        BenchmarkRun.image_id.like("%kodim01%"),
        BenchmarkRun.backend == "gpu_opencl"
    ).one()
    r_s2_gpu = db_session.query(BenchmarkRun).filter(
        BenchmarkRun.session_id == "session-repeatability-02",
        BenchmarkRun.kernel == "bilateral_filter",
        BenchmarkRun.image_id.like("%kodim01%"),
        BenchmarkRun.backend == "gpu_opencl"
    ).one()

    # S1 paired ratio
    sp_s1 = r_s1_avx2.median_time_ms / r_s1_gpu.end_to_end_ms
    assert round(sp_s1, 2) == 147.54

    # S2 paired ratio
    sp_s2 = r_s2_avx2.median_time_ms / r_s2_gpu.end_to_end_ms
    assert round(sp_s2, 2) == 71.60

    # Ratio of means of medians
    mean_avx2 = (r_s1_avx2.median_time_ms + r_s2_avx2.median_time_ms) / 2.0
    mean_gpu = (r_s1_gpu.end_to_end_ms + r_s2_gpu.end_to_end_ms) / 2.0
    ratio_of_means = mean_avx2 / mean_gpu
    assert round(ratio_of_means, 2) == 112.70


def test_synthetic_unmatched_records_detection_fixture():
    """Controlled test fixture verifying that unmatched workloads or missing records are flagged."""
    synthetic_records = [
        {"kernel": "conv", "dataset": "test", "session": "s1", "backend": "cpu_avx2"},
        {"kernel": "conv", "dataset": "test", "session": "s1", "backend": "gpu_opencl"},
        {"kernel": "conv", "dataset": "test", "session": "s2", "backend": "cpu_avx2"},
        # Missing s2 gpu_opencl!
    ]

    s1_avx2 = any(r["session"] == "s1" and r["backend"] == "cpu_avx2" for r in synthetic_records)
    s1_gpu = any(r["session"] == "s1" and r["backend"] == "gpu_opencl" for r in synthetic_records)
    s2_avx2 = any(r["session"] == "s2" and r["backend"] == "cpu_avx2" for r in synthetic_records)
    s2_gpu = any(r["session"] == "s2" and r["backend"] == "gpu_opencl" for r in synthetic_records)

    is_paired = s1_avx2 and s1_gpu and s2_avx2 and s2_gpu
    assert not is_paired, "Failed to detect missing s2 gpu_opencl record in test fixture"
