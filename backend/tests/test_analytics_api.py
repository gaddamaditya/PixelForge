"""
Unit and integration tests for the PixelForge Architecture Analytics API and Service.

Covers:
  - Analytics summary metrics & best speedup calculation
  - Kernel comparison grouping Scalar vs AVX2
  - Speedup calculation (Scalar / AVX2) with 1.0x baseline threshold
  - Strict pair matching (no fabricated speedups for unpaired runs)
  - Throughput (MP/s) aggregation
  - Resolution scaling curve generation & filtering
  - Empty database graceful handling
  - End-to-end HTTP API endpoints
"""

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.models.models import BenchmarkRun
from app.services.analytics_service import (
    get_analytics_summary,
    get_crossover_analysis,
    get_kernel_comparisons,
    get_resolution_scaling_analysis,
    get_speedup_analysis,
    get_throughput_analysis,
)


@pytest.fixture
def analytics_seed_runs():
    """Sample benchmark records for analytics verification."""
    return [
        # Color Conversion (Matched pair: 256x256)
        BenchmarkRun(
            job_id="job-cc-scalar",
            kernel="color_conversion",
            backend="cpu_scalar",
            width=256,
            height=256,
            repetitions=30,
            kernel_time_ms=0.060,
            throughput_mpps=1092.3,
            correctness_status="PASS",
        ),
        BenchmarkRun(
            job_id="job-cc-avx2",
            kernel="color_conversion",
            backend="cpu_avx2",
            width=256,
            height=256,
            repetitions=30,
            kernel_time_ms=0.030,
            throughput_mpps=2184.5,
            correctness_status="PASS",
        ),
        # Gamma Correction (Matched pair: 256x256, speedup 4.0x)
        BenchmarkRun(
            job_id="job-gamma-scalar",
            kernel="gamma_correction",
            backend="cpu_scalar",
            width=256,
            height=256,
            repetitions=30,
            kernel_time_ms=2.000,
            throughput_mpps=32.8,
            correctness_status="PASS",
        ),
        BenchmarkRun(
            job_id="job-gamma-avx2",
            kernel="gamma_correction",
            backend="cpu_avx2",
            width=256,
            height=256,
            repetitions=30,
            kernel_time_ms=0.500,
            throughput_mpps=131.1,
            correctness_status="PASS",
        ),
        # Convolution (Only Scalar run - unpaired)
        BenchmarkRun(
            job_id="job-conv-scalar",
            kernel="convolution",
            backend="cpu_scalar",
            width=256,
            height=256,
            repetitions=10,
            kernel_time_ms=8.000,
            throughput_mpps=8.19,
            correctness_status="PASS",
        ),
        # Gamma Correction at 512x512 (for resolution scaling test)
        BenchmarkRun(
            job_id="job-gamma-512-scalar",
            kernel="gamma_correction",
            backend="cpu_scalar",
            width=512,
            height=512,
            repetitions=20,
            kernel_time_ms=8.000,
            throughput_mpps=32.8,
            correctness_status="PASS",
        ),
    ]


@pytest.fixture
def populated_analytics_db(TestingSessionLocal, analytics_seed_runs):
    """Seed test database with benchmark runs and clean up after each test."""
    session = TestingSessionLocal()
    # Clean any leftover runs
    session.query(BenchmarkRun).delete()
    for r in analytics_seed_runs:
        session.add(r)
    session.commit()
    yield session
    # Cleanup
    session.query(BenchmarkRun).delete()
    session.commit()
    session.close()


@pytest.fixture
def empty_analytics_db(TestingSessionLocal):
    """Ensure database has no benchmark runs."""
    session = TestingSessionLocal()
    session.query(BenchmarkRun).delete()
    session.commit()
    yield session
    session.close()


# ── Analytics Service Tests ──────────────────────────────────────────────────


def test_analytics_summary_empty_database(empty_analytics_db):
    """Verify summary returns zeros and None when no benchmarks exist."""
    summary = get_analytics_summary(empty_analytics_db)
    assert summary.total_runs == 0
    assert summary.distinct_kernels == 0
    assert summary.available_backends == []
    assert summary.avg_execution_time_ms is None
    assert summary.best_avx2_speedup is None
    assert summary.best_speedup_kernel is None


def test_analytics_summary_with_data(populated_analytics_db):
    """Verify aggregate summary metrics computed correctly."""
    summary = get_analytics_summary(populated_analytics_db)
    assert summary.total_runs == 6
    assert summary.distinct_kernels == 3  # color_conversion, gamma_correction, convolution
    assert set(summary.available_backends) == {"cpu_scalar", "cpu_avx2"}
    assert summary.avg_execution_time_ms is not None
    assert summary.avg_execution_time_ms > 0
    # Expected speedup: gamma (2.0 / 0.5 = 4.0), cc (0.06 / 0.03 = 2.0). Best = 4.0
    assert summary.best_avx2_speedup == 4.0
    assert summary.best_speedup_kernel == "Gamma Correction"
    assert summary.latest_benchmark_time is not None


def test_kernel_comparisons_and_unpaired_behavior(populated_analytics_db):
    """Verify comparisons group by kernel and leave speedup None if unpaired."""
    res = get_kernel_comparisons(populated_analytics_db)
    assert res.total == 3

    by_kernel = {c.kernel: c for c in res.comparisons}

    # Color Conversion: both exist
    cc = by_kernel["color_conversion"]
    assert cc.scalar_median_ms == 0.060
    assert cc.avx2_median_ms == 0.030
    assert cc.speedup == 2.0
    assert cc.has_matching_pair is True

    # Gamma Correction: both exist
    gamma = by_kernel["gamma_correction"]
    assert gamma.scalar_median_ms == 2.000
    assert gamma.avx2_median_ms == 0.500
    assert gamma.speedup == 4.0
    assert gamma.has_matching_pair is True

    # Convolution: only scalar exists -> speedup MUST be None (no fabrication!)
    conv = by_kernel["convolution"]
    assert conv.scalar_median_ms == 8.000
    assert conv.avx2_median_ms is None
    assert conv.speedup is None
    assert conv.has_matching_pair is False


def test_speedup_analysis_does_not_fabricate(populated_analytics_db):
    """Verify speedup endpoint only reports kernels with real comparable AVX2 and Scalar runs."""
    speedup_res = get_speedup_analysis(populated_analytics_db)
    kernels_with_speedup = [s.kernel for s in speedup_res.speedups]

    assert "color_conversion" in kernels_with_speedup
    assert "gamma_correction" in kernels_with_speedup
    assert "convolution" not in kernels_with_speedup  # No AVX2 run recorded!

    for s in speedup_res.speedups:
        assert s.speedup > 0
        assert s.scalar_median_ms > 0
        assert s.avx2_median_ms > 0
        assert s.speedup == round(s.scalar_median_ms / s.avx2_median_ms, 2)


def test_throughput_analysis_grouping(populated_analytics_db):
    """Verify throughput items include correct units and backend labels."""
    tput = get_throughput_analysis(populated_analytics_db)
    assert tput.total == 5  # cc scalar+avx2, gamma scalar+avx2, conv scalar
    for item in tput.items:
        assert item.throughput_mpps > 0
        assert item.backend in ("cpu_scalar", "cpu_avx2")
        assert item.kernel in ("color_conversion", "gamma_correction", "convolution")


def test_resolution_scaling_sorting_and_filtering(populated_analytics_db):
    """Verify resolution scaling sorts ascending by pixel count and filters properly."""
    # Unfiltered
    res = get_resolution_scaling_analysis(populated_analytics_db)
    pixel_counts = [p.pixel_count for p in res.points]
    assert pixel_counts == sorted(pixel_counts)

    # Filtered by kernel
    gamma_res = get_resolution_scaling_analysis(populated_analytics_db, kernel="gamma_correction")
    assert all(p.kernel == "gamma_correction" for p in gamma_res.points)
    # 256x256 (65536 px) and 512x512 (262144 px)
    assert len(gamma_res.points) >= 2


# ── Analytics API Endpoints Tests ────────────────────────────────────────────


def test_api_analytics_summary(client: TestClient, populated_analytics_db):
    """Verify GET /api/analytics/summary returns 200 and schema compliant payload."""
    resp = client.get("/api/analytics/summary")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["total_runs"] == 6
    assert data["best_avx2_speedup"] == 4.0


def test_api_analytics_kernel_comparison(client: TestClient, populated_analytics_db):
    """Verify GET /api/analytics/kernel-comparison returns 200 and comparisons array."""
    resp = client.get("/api/analytics/kernel-comparison")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "comparisons" in data
    assert data["total"] > 0


def test_api_analytics_speedup(client: TestClient, populated_analytics_db):
    """Verify GET /api/analytics/speedup returns valid speedup entries."""
    resp = client.get("/api/analytics/speedup")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "speedups" in data
    assert any(s["kernel"] == "gamma_correction" and s["speedup"] == 4.0 for s in data["speedups"])


def test_api_analytics_throughput(client: TestClient, populated_analytics_db):
    """Verify GET /api/analytics/throughput returns throughput items."""
    resp = client.get("/api/analytics/throughput")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "items" in data
    assert data["total"] > 0


def test_api_analytics_resolution_scaling(client: TestClient, populated_analytics_db):
    """Verify GET /api/analytics/resolution-scaling supports filtering."""
    resp = client.get("/api/analytics/resolution-scaling?kernel=gamma_correction")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "points" in data
    assert all(p["kernel"] == "gamma_correction" for p in data["points"])


def test_crossover_analysis_service(populated_analytics_db):
    """Verify crossover analysis correctly matches workloads and calculates speedups."""
    # Add a GPU OpenCL run to the populated session
    gpu_run = BenchmarkRun(
        job_id="job-gamma-gpu-test",
        kernel="gamma_correction",
        backend="gpu_opencl",
        width=256,
        height=256,
        repetitions=30,
        kernel_time_ms=0.100,
        h2d_time_ms=0.150,
        d2h_time_ms=0.150,
        end_to_end_ms=0.450,
        throughput_mpps=655.3,
        correctness_status="PASS",
    )
    populated_analytics_db.add(gpu_run)
    populated_analytics_db.commit()

    resp = get_crossover_analysis(populated_analytics_db, kernel="gamma_correction")
    assert resp.total >= 1
    item = resp.items[0]
    assert item.kernel == "gamma_correction"
    assert item.width == 256
    assert item.height == 256
    assert item.scalar_time_ms == 2.0
    assert item.avx2_time_ms == 0.5
    assert item.gpu_kernel_time_ms == 0.1
    assert item.gpu_e2e_ms == 0.45
    # Kernel vs AVX2: 0.5 / 0.1 = 5.0x
    assert item.speedup_kernel_vs_avx2 == 5.0
    # E2E vs AVX2: 0.5 / 0.45 = 1.11x
    assert round(item.speedup_e2e_vs_avx2, 2) == 1.11
    assert "GPU Outperforms AVX2 End-to-End" in item.crossover_status


def test_api_analytics_crossover_endpoint(client: TestClient, populated_analytics_db):
    """Verify GET /api/analytics/crossover returns 200 and schema compliant items."""
    gpu_run = BenchmarkRun(
        job_id="job-gamma-gpu-api-test",
        kernel="gamma_correction",
        backend="gpu_opencl",
        width=256,
        height=256,
        repetitions=30,
        kernel_time_ms=0.100,
        h2d_time_ms=0.150,
        d2h_time_ms=0.150,
        end_to_end_ms=0.450,
        throughput_mpps=655.3,
        correctness_status="PASS",
    )
    populated_analytics_db.add(gpu_run)
    populated_analytics_db.commit()

    resp = client.get("/api/analytics/crossover?kernel=gamma_correction")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "items" in data
    assert data["total"] >= 1
    assert data["items"][0]["kernel"] == "gamma_correction"

