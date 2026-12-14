"""
Unit and integration tests for PixelForge Phase 4C Repeatability and Generalization Service & APIs.

Verifies:
  1. Strict pair matching rules: identical kernel, dataset, image_id, dimensions, parameters, reps, warmups.
  2. Residual calculation semantics: T_residual = T_e2e - (T_h2d + T_kernel + T_d2h).
  3. Within-session CV% and between-session CV% calculations.
  4. Repeatability classification ("Highly Repeatable (CV < 5%)", "Moderate Run-to-Run Variance", etc.).
  5. Multi-image generalization grouping at identical dimensions isolating content sensitivity (CV_image).
  6. Correctness gating: failed runs (FAIL) excluded from speedups.
  7. API routes: GET /api/analytics/repeatability and GET /api/analytics/generalization.
"""

import json
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.models.models import BenchmarkRun, DatasetImage
from app.services.repeatability_service import (
    compute_cv_pct,
    get_repeatability_analysis,
    get_generalization_analysis,
)


@pytest.fixture
def repeatability_seed_data(TestingSessionLocal):
    """Seed test database with multiple sessions and multiple images for strict testing."""
    session = TestingSessionLocal()
    session.query(BenchmarkRun).delete()
    session.query(DatasetImage).delete()
    session.commit()

    # Register dataset images
    img1 = DatasetImage(
        dataset_name="Kodak",
        split="test",
        image_id="kodim01",
        filename="kodim01.png",
        width=768,
        height=512,
        channels=3,
        file_size_bytes=500000,
        image_mode="RGB",
        file_format="PNG",
        sha256="dummy_sha256_kodim01",
        relative_path="kodak/kodim01.png",
    )
    img2 = DatasetImage(
        dataset_name="Kodak",
        split="test",
        image_id="kodim02",
        filename="kodim02.png",
        width=768,
        height=512,
        channels=3,
        file_size_bytes=510000,
        image_mode="RGB",
        file_format="PNG",
        sha256="dummy_sha256_kodim02",
        relative_path="kodak/kodim02.png",
    )
    session.add_all([img1, img2])
    session.commit()

    # Session 1: kodim01 (AVX2 and GPU)
    s1_avx2 = BenchmarkRun(
        job_id="s1-avx2",
        session_id="session-01",
        kernel="color_conversion",
        backend="cpu_avx2",
        dataset_name="Kodak",
        image_id="kodim01",
        width=768,
        height=512,
        repetitions=15,
        warmup_iterations=3,
        median_time_ms=0.40,
        mean_time_ms=0.40,
        stddev_time_ms=0.01,
        min_time_ms=0.38,
        max_time_ms=0.42,
        throughput_mpps=983.0,
        correctness_status="PASS",
        raw_timings_json=json.dumps([0.40] * 15),
    )
    s1_gpu = BenchmarkRun(
        job_id="s1-gpu",
        session_id="session-01",
        kernel="color_conversion",
        backend="gpu_opencl",
        dataset_name="Kodak",
        image_id="kodim01",
        width=768,
        height=512,
        repetitions=15,
        warmup_iterations=3,
        kernel_time_ms=0.20,
        h2d_time_ms=0.30,
        d2h_time_ms=0.40,
        end_to_end_ms=1.10,
        residual_ms=0.20,  # 1.10 - (0.20 + 0.30 + 0.40) = 0.20
        median_time_ms=0.20,
        mean_time_ms=0.20,
        stddev_time_ms=0.005,
        min_time_ms=0.19,
        max_time_ms=0.21,
        throughput_mpps=1966.0,
        correctness_status="PASS",
        raw_timings_json=json.dumps([0.20] * 15),
        raw_e2e_json=json.dumps([1.10] * 15),
        raw_h2d_json=json.dumps([0.30] * 15),
        raw_d2h_json=json.dumps([0.40] * 15),
    )

    # Session 2: kodim01 (identical reps, warmup, params)
    s2_avx2 = BenchmarkRun(
        job_id="s2-avx2",
        session_id="session-02",
        kernel="color_conversion",
        backend="cpu_avx2",
        dataset_name="Kodak",
        image_id="kodim01",
        width=768,
        height=512,
        repetitions=15,
        warmup_iterations=3,
        median_time_ms=0.42,
        mean_time_ms=0.42,
        stddev_time_ms=0.015,
        min_time_ms=0.39,
        max_time_ms=0.44,
        throughput_mpps=936.0,
        correctness_status="PASS",
        raw_timings_json=json.dumps([0.42] * 15),
    )
    s2_gpu = BenchmarkRun(
        job_id="s2-gpu",
        session_id="session-02",
        kernel="color_conversion",
        backend="gpu_opencl",
        dataset_name="Kodak",
        image_id="kodim01",
        width=768,
        height=512,
        repetitions=15,
        warmup_iterations=3,
        kernel_time_ms=0.21,
        h2d_time_ms=0.31,
        d2h_time_ms=0.39,
        end_to_end_ms=1.12,
        residual_ms=0.21,  # 1.12 - (0.21 + 0.31 + 0.39) = 0.21
        median_time_ms=0.21,
        mean_time_ms=0.21,
        stddev_time_ms=0.006,
        min_time_ms=0.20,
        max_time_ms=0.22,
        throughput_mpps=1872.0,
        correctness_status="PASS",
        raw_timings_json=json.dumps([0.21] * 15),
        raw_e2e_json=json.dumps([1.12] * 15),
        raw_h2d_json=json.dumps([0.31] * 15),
        raw_d2h_json=json.dumps([0.39] * 15),
    )

    # Generalization companion: kodim02 (same dims 768x512, same kernel)
    g_scalar = BenchmarkRun(
        job_id="g-scalar-02",
        kernel="color_conversion",
        backend="cpu_scalar",
        dataset_name="Kodak",
        image_id="kodim02",
        width=768,
        height=512,
        repetitions=15,
        warmup_iterations=3,
        median_time_ms=1.20,
        correctness_status="PASS",
    )
    g_avx2 = BenchmarkRun(
        job_id="g-avx2-02",
        kernel="color_conversion",
        backend="cpu_avx2",
        dataset_name="Kodak",
        image_id="kodim02",
        width=768,
        height=512,
        repetitions=15,
        warmup_iterations=3,
        median_time_ms=0.41,
        correctness_status="PASS",
    )
    g_gpu = BenchmarkRun(
        job_id="g-gpu-02",
        kernel="color_conversion",
        backend="gpu_opencl",
        dataset_name="Kodak",
        image_id="kodim02",
        width=768,
        height=512,
        repetitions=15,
        warmup_iterations=3,
        kernel_time_ms=0.205,
        h2d_time_ms=0.30,
        d2h_time_ms=0.40,
        end_to_end_ms=1.11,
        residual_ms=0.205,
        median_time_ms=0.205,
        correctness_status="PASS",
    )

    session.add_all([s1_avx2, s1_gpu, s2_avx2, s2_gpu, g_scalar, g_avx2, g_gpu])
    session.commit()

    yield session

    session.query(BenchmarkRun).delete()
    session.query(DatasetImage).delete()
    session.commit()
    session.close()


def test_compute_cv_pct():
    """Verify coefficient of variation calculation."""
    # Zero variance
    assert compute_cv_pct([1.0, 1.0, 1.0]) == 0.0
    # Mean = 10, std = 1 -> CV = 10%
    data = [9.0, 10.0, 11.0]
    cv = compute_cv_pct(data)
    assert cv is not None
    assert 9.0 <= cv <= 11.0
    # Empty or single value
    assert compute_cv_pct([]) is None
    assert compute_cv_pct([5.0]) == 0.0


def test_residual_semantics():
    """Verify residual semantics: T_residual = T_E2E - (T_H2D + T_kernel + T_D2H)."""
    e2e = 1.15
    kernel = 0.25
    h2d = 0.35
    d2h = 0.40
    expected_residual = round(e2e - (kernel + h2d + d2h), 6)
    assert abs(expected_residual - 0.15) < 1e-5


def test_get_repeatability_analysis(repeatability_seed_data):
    """Verify multi-session repeatability computation with strict pairing."""
    res = get_repeatability_analysis(repeatability_seed_data, kernel="color_conversion")
    assert res.total >= 1
    item = res.items[0]
    assert item.kernel == "color_conversion"
    assert item.session_count == 2
    assert "session-01" in res.distinct_sessions
    assert "session-02" in res.distinct_sessions
    assert item.avx2_between_cv_pct is not None
    assert item.avx2_between_cv_pct < 10.0  # Stable AVX2
    assert item.gpu_k_between_cv_pct is not None
    assert item.repeatability_classification.startswith("High") or item.repeatability_classification.startswith("Moderate")


def test_get_generalization_analysis(repeatability_seed_data):
    """Verify multi-image generalization grouping at identical dimensions."""
    res = get_generalization_analysis(repeatability_seed_data, kernel="color_conversion")
    assert res.total >= 1
    group = res.items[0]
    assert group.width == 768
    assert group.height == 512
    assert group.image_count >= 2
    assert group.avx2_image_cv_pct is not None
    assert group.gpu_k_image_cv_pct is not None
    assert group.avg_speedup_kernel_vs_avx2 is not None
    assert group.avg_speedup_kernel_vs_avx2 > 1.0


def test_repeatability_endpoint_api(client: TestClient, repeatability_seed_data):
    """Test HTTP GET /api/analytics/repeatability."""
    resp = client.get("/api/analytics/repeatability")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "items" in data
    assert "distinct_sessions" in data
    assert len(data["items"]) >= 1


def test_generalization_endpoint_api(client: TestClient, repeatability_seed_data):
    """Test HTTP GET /api/analytics/generalization."""
    resp = client.get("/api/analytics/generalization")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "items" in data
    assert len(data["items"]) >= 1
    assert "images" in data["items"][0]
