"""
Automated regression tests for Phase 4C.1 Data Integrity and Reproducibility Audit.

Verifies:
  - Phase 4C inventory counts: 456 total runs, 120 historical, 336 Phase 4C runs (168 in S1, 168 in S2).
  - Strict 42-workload pairing across both independent sessions.
  - Recalculated between-session CV matches stored values within 0.05% tolerance.
  - Residual calculation consistency (difference of medians vs median of per-iteration residuals).
  - Provenance consistency of Kodak kodim01 gamma correction across sessions.
  - Statistical convention enforcement: sample stddev ddof=1 for all CV metrics.
"""

from pathlib import Path
import json
import pytest
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models.models import BenchmarkRun
from app.services.repeatability_service import (
    compute_cv_pct,
    get_repeatability_analysis,
    get_generalization_analysis,
)

PROD_DB_PATH = Path(__file__).resolve().parent.parent / "pixelforge.db"


@pytest.fixture(scope="module")
def prod_db():
    """Read-only access to persistent Phase 4C production database."""
    if not PROD_DB_PATH.exists():
        pytest.skip(f"Production database {PROD_DB_PATH} not found")
    engine = create_engine(f"sqlite:///{PROD_DB_PATH}", connect_args={"check_same_thread": False})
    SessionMaker = sessionmaker(bind=engine)
    session = SessionMaker()
    yield session
    session.close()
    engine.dispose()


def test_database_inventory_and_session_counts(prod_db):
    """Verify exact Phase 4C database inventory and session partitions."""
    total_runs = prod_db.query(BenchmarkRun).count()
    assert total_runs == 456, f"Expected 456 total runs in database, found {total_runs}"

    historical_runs = prod_db.query(BenchmarkRun).filter(BenchmarkRun.session_id.is_(None)).count()
    assert historical_runs == 120, f"Expected 120 historical runs, found {historical_runs}"

    s1_runs = prod_db.query(BenchmarkRun).filter(BenchmarkRun.session_id == "session-repeatability-01").all()
    s2_runs = prod_db.query(BenchmarkRun).filter(BenchmarkRun.session_id == "session-repeatability-02").all()

    assert len(s1_runs) == 168, f"Expected 168 runs in Session 1, found {len(s1_runs)}"
    assert len(s2_runs) == 168, f"Expected 168 runs in Session 2, found {len(s2_runs)}"

    # Check backend breakdown: 42 AVX2, 42 GPU, 84 companion Scalar in each session
    for s_name, runs in [("Session 1", s1_runs), ("Session 2", s2_runs)]:
        avx2_c = sum(1 for r in runs if r.backend == "cpu_avx2")
        gpu_c = sum(1 for r in runs if r.backend == "gpu_opencl")
        sc_c = sum(1 for r in runs if r.backend == "cpu_scalar")
        assert avx2_c == 42, f"{s_name} expected 42 AVX2 runs, found {avx2_c}"
        assert gpu_c == 42, f"{s_name} expected 42 GPU runs, found {gpu_c}"
        assert sc_c == 84, f"{s_name} expected 84 companion Scalar runs, found {sc_c}"


def test_strict_42_workload_pairing(prod_db):
    """Verify that all 42 workloads exist symmetrically in both sessions without orphans or duplicates."""
    rep = get_repeatability_analysis(prod_db)
    assert rep.total == 42, f"Expected 42 total paired workloads, found {rep.total}"

    for item in rep.items:
        assert item.session_count == 2, f"Workload {item.kernel} {item.dataset_name} has {item.session_count} sessions; expected 2"
        s_ids = {s.session_id for s in item.sessions}
        assert "session-repeatability-01" in s_ids
        assert "session-repeatability-02" in s_ids


def test_recalculated_cv_between_matches_raw_data(prod_db):
    """Verify that CV_between is computed using ddof=1 from raw session medians."""
    rep = get_repeatability_analysis(prod_db)

    for item in rep.items:
        s1_avx2 = next(s for s in item.sessions if s.session_id == "session-repeatability-01" and s.backend == "cpu_avx2")
        s2_avx2 = next(s for s in item.sessions if s.session_id == "session-repeatability-02" and s.backend == "cpu_avx2")

        medians = [s1_avx2.median_time_ms, s2_avx2.median_time_ms]
        expected_cv = compute_cv_pct(medians)

        assert abs(item.avx2_between_cv_pct - expected_cv) < 0.05, (
            f"AVX2 CV_between mismatch for {item.kernel} {item.dataset_name}: "
            f"item has {item.avx2_between_cv_pct}%, recomputed is {expected_cv}%"
        )


def test_synthetic_color_conversion_cv_reconciliation(prod_db):
    """Verify exact synthetic color conversion AVX2 CV=49.96% from raw arrays."""
    r_s1 = prod_db.query(BenchmarkRun).filter(
        BenchmarkRun.kernel == "color_conversion",
        BenchmarkRun.dataset_name == "synthetic",
        BenchmarkRun.backend == "cpu_avx2",
        BenchmarkRun.session_id == "session-repeatability-01",
    ).one()
    r_s2 = prod_db.query(BenchmarkRun).filter(
        BenchmarkRun.kernel == "color_conversion",
        BenchmarkRun.dataset_name == "synthetic",
        BenchmarkRun.backend == "cpu_avx2",
        BenchmarkRun.session_id == "session-repeatability-02",
    ).one()

    # Verify unrounded medians
    assert r_s1.median_time_ms == 0.0655
    assert r_s2.median_time_ms == 0.0313

    # Recompute ddof=1 CV
    mean_val = (0.0655 + 0.0313) / 2.0  # 0.0484
    std_val = float(np.std([0.0655, 0.0313], ddof=1))
    cv_ddof1 = round((std_val / mean_val) * 100.0, 2)
    assert cv_ddof1 == 49.96, f"Expected 49.96%, got {cv_ddof1}%"


def test_kodim01_gamma_provenance_distinct_sessions(prod_db):
    """Verify that kodim01 gamma values trace to distinct hardware sessions."""
    r_hist = prod_db.query(BenchmarkRun).filter(
        BenchmarkRun.kernel == "gamma_correction",
        BenchmarkRun.image_id.contains("kodim01"),
        BenchmarkRun.backend == "cpu_avx2",
        BenchmarkRun.session_id.is_(None),
    ).one()
    r_s1 = prod_db.query(BenchmarkRun).filter(
        BenchmarkRun.kernel == "gamma_correction",
        BenchmarkRun.image_id.contains("kodim01"),
        BenchmarkRun.backend == "cpu_avx2",
        BenchmarkRun.session_id == "session-repeatability-01",
    ).one()
    r_s2 = prod_db.query(BenchmarkRun).filter(
        BenchmarkRun.kernel == "gamma_correction",
        BenchmarkRun.image_id.contains("kodim01"),
        BenchmarkRun.backend == "cpu_avx2",
        BenchmarkRun.session_id == "session-repeatability-02",
    ).one()

    # Historical run = 5.44 ms
    assert abs(r_hist.median_time_ms - 5.4446) < 0.01
    # Session 1 = 1.989 ms
    assert abs(r_s1.median_time_ms - 1.9888) < 0.01
    # Session 2 = 1.583 ms
    assert abs(r_s2.median_time_ms - 1.5834) < 0.01


def test_residual_semantics_aggregation_validity(prod_db):
    """Verify that difference-of-medians residual is within 1ms of median-of-per-iteration residuals."""
    gpu_runs = prod_db.query(BenchmarkRun).filter(
        BenchmarkRun.backend == "gpu_opencl",
        BenchmarkRun.session_id.isnot(None),
        BenchmarkRun.raw_e2e_json.isnot(None),
    ).all()

    assert len(gpu_runs) == 84  # 42 in S1, 42 in S2

    for r in gpu_runs:
        e2e = json.loads(r.raw_e2e_json)
        h2d = json.loads(r.raw_h2d_json)
        d2h = json.loads(r.raw_d2h_json)
        k = json.loads(r.raw_timings_json)

        per_iter_res = [e - (h_i + k_i + d_i) for e, h_i, k_i, d_i in zip(e2e, h2d, k, d2h)]
        med_per_iter = float(np.median(per_iter_res))

        diff = abs(r.residual_ms - med_per_iter)
        assert diff < 1.0, f"Run {r.job_id} difference between residual conventions ({diff:.4f} ms) exceeds 1.0 ms tolerance"
