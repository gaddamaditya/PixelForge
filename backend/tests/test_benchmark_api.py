"""
Unit and integration tests for the PixelForge CPU Benchmark Runner and API endpoints.

Covers:
  - Six research kernel benchmark dispatch (Scalar & AVX2)
  - Warmup and repetition harness execution
  - High-precision statistical calculations (min, max, mean, median, stddev)
  - Megapixel throughput (MP/s) and speedup formulas
  - Strict input and parameter validation
  - Database persistence into SQLite benchmark_runs table
  - History querying and individual job ID lookup
"""

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.benchmark.runner import BenchmarkRunner, generate_synthetic_benchmark_image
from app.main import app
from app.models.models import BenchmarkRun
from app.schemas.schemas import BenchmarkRequest


# ── BenchmarkRunner Engine Tests ─────────────────────────────────────────────


def test_synthetic_image_generation_properties():
    """Verify synthetic image generator produces reproducible 3-channel RGB arrays."""
    img1 = generate_synthetic_benchmark_image(64, 48, seed=42)
    img2 = generate_synthetic_benchmark_image(64, 48, seed=42)

    assert img1.shape == (48, 64, 3)
    assert img1.dtype.name == "uint8"
    assert (img1 == img2).all()  # Deterministic repeatability
    assert img1.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize(
    "kernel",
    [
        "color_conversion",
        "gamma_correction",
        "convolution",
        "bilateral_filter",
        "ciede2000",
        "gamut_mapping",
    ],
)
def test_benchmark_runner_all_six_kernels_scalar(kernel: str):
    """Verify all six kernels execute cleanly in cpu_scalar mode."""
    runner = BenchmarkRunner()
    req = BenchmarkRequest(
        kernel=kernel,
        backend="cpu_scalar",
        width=64,
        height=64,
        warmup=1,
        repetitions=2,
        parameters={"kernel_size": 3, "sigma": 1.0, "gamma": 1.8, "method": "clip"},
        compare_scalar=False,
    )
    res = runner.run_benchmark(req)

    assert res.status == "success"
    assert res.primary_run.kernel == kernel
    assert res.primary_run.backend == "cpu_scalar"
    assert res.primary_run.median_time_ms > 0.0
    assert res.primary_run.throughput_mpps > 0.0
    assert "PASS" in res.primary_run.correctness_status
    assert len(res.primary_run.raw_timings_ms) == 2


def test_benchmark_runner_avx2_parity_and_speedup():
    """Verify AVX2 run executes scalar comparison, computes speedup, and validates parity."""
    runner = BenchmarkRunner()
    req = BenchmarkRequest(
        kernel="gamma_correction",
        backend="cpu_avx2",
        width=64,
        height=64,
        warmup=1,
        repetitions=3,
        parameters={"gamma": 2.2},
        compare_scalar=True,
    )
    res = runner.run_benchmark(req)

    assert res.status == "success"
    assert res.primary_run.backend == "cpu_avx2"
    assert res.scalar_baseline is not None
    assert res.scalar_baseline.backend == "cpu_scalar"
    assert res.speedup is not None
    assert res.speedup > 0.0
    assert "PASS" in res.primary_run.correctness_status
    assert res.primary_run.metadata.get("max_pixel_diff") == 0


def test_benchmark_runner_statistics_and_throughput_formula():
    """Verify statistical formulas: min <= median <= max, mean, stddev, and throughput MP/s."""
    runner = BenchmarkRunner()
    width = 100
    height = 80
    req = BenchmarkRequest(
        kernel="color_conversion",
        backend="cpu_scalar",
        width=width,
        height=height,
        warmup=1,
        repetitions=5,
    )
    res = runner.run_benchmark(req)
    r = res.primary_run

    assert r.min_time_ms <= r.median_time_ms <= r.max_time_ms
    assert r.min_time_ms <= r.mean_time_ms <= r.max_time_ms
    assert r.stddev_time_ms >= 0.0

    # Verify throughput formula: (width * height) / (median_sec * 1,000,000)
    expected_throughput = round((width * height) / ((r.median_time_ms / 1000.0) * 1_000_000.0), 2)
    assert abs(r.throughput_mpps - expected_throughput) <= 0.05


@pytest.mark.parametrize(
    "invalid_kwargs,error_substr",
    [
        ({"width": 10}, "dimensions must be at least 16x16"),
        ({"height": 8}, "dimensions must be at least 16x16"),
        ({"width": 10000}, "exceed maximum benchmark limit"),
        ({"repetitions": 0}, "Repetitions must be between 1 and 500"),
        ({"repetitions": 1000}, "Repetitions must be between 1 and 500"),
        ({"warmup": -1}, "Warmup iterations must be between 0 and 100"),
        ({"backend": "dsp_hexagon"}, "Unsupported backend"),
        ({"kernel": "unknown_super_resolution"}, "Unknown kernel"),
        ({"kernel": "gamma_correction", "parameters": {"gamma": -1.0}}, "Gamma exponent must be positive"),
        ({"kernel": "convolution", "parameters": {"kernel_size": 4}}, "kernel_size must be positive odd integer"),
        ({"kernel": "bilateral_filter", "parameters": {"sigma_spatial": -2.0}}, "Bilateral sigmas must be positive"),
        ({"kernel": "gamut_mapping", "parameters": {"method": "invalid_mode"}}, "Gamut mapping method must be"),
    ],
)
def test_benchmark_runner_validation_errors(invalid_kwargs: dict, error_substr: str):
    """Verify invalid configurations are rejected with clear descriptive errors."""
    runner = BenchmarkRunner()
    default_args = {
        "kernel": "color_conversion",
        "backend": "cpu_scalar",
        "width": 64,
        "height": 64,
        "warmup": 1,
        "repetitions": 2,
    }
    default_args.update(invalid_kwargs)
    req = BenchmarkRequest(**default_args)

    with pytest.raises(ValueError) as exc_info:
        runner.run_benchmark(req)

    assert error_substr in str(exc_info.value)


# ── Benchmark API Integration Tests ──────────────────────────────────────────


@pytest.fixture
def client():
    return TestClient(app)


def test_api_benchmark_run_persists_to_database(client: TestClient):
    """Verify POST /api/benchmark/run executes real benchmark and saves records in SQLite."""
    payload = {
        "kernel": "gamma_correction",
        "backend": "cpu_avx2",
        "width": 64,
        "height": 64,
        "parameters": {"gamma": 2.2},
        "warmup": 1,
        "repetitions": 3,
        "compare_scalar": True,
    }

    response = client.post("/api/benchmark/run", json=payload)
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert data["status"] == "success"
    assert "primary_run" in data
    assert data["primary_run"]["kernel"] == "gamma_correction"
    assert data["primary_run"]["backend"] == "cpu_avx2"
    assert data["primary_run"]["throughput_mpps"] > 0
    assert data["speedup"] is not None

    job_id = data["primary_run"]["job_id"]

    # Verify single job lookup by job ID
    job_resp = client.get(f"/api/benchmark/{job_id}")
    assert job_resp.status_code == status.HTTP_200_OK
    job_data = job_resp.json()
    assert job_data["job_id"] == job_id
    assert job_data["kernel"] == "gamma_correction"
    assert job_data["backend"] == "cpu_avx2"
    assert job_data["median_time_ms"] > 0


def test_api_benchmark_history_endpoint(client: TestClient):
    """Verify GET /api/benchmark/history returns list of persisted benchmarks with filtering."""
    # Ensure at least one run exists
    client.post(
        "/api/benchmark/run",
        json={
            "kernel": "color_conversion",
            "backend": "cpu_scalar",
            "width": 64,
            "height": 64,
            "warmup": 1,
            "repetitions": 2,
        },
    )

    response = client.get("/api/benchmark/history?limit=10")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "runs" in data
    assert "total" in data
    assert len(data["runs"]) > 0

    # Filter by kernel
    filtered_resp = client.get("/api/benchmark/history?kernel=color_conversion")
    assert filtered_resp.status_code == status.HTTP_200_OK
    filtered_data = filtered_resp.json()
    assert all(r["kernel"] == "color_conversion" for r in filtered_data["runs"])


def test_api_benchmark_job_not_found(client: TestClient):
    """Verify GET /api/benchmark/{job_id} returns 404 for unknown job ID."""
    response = client.get("/api/benchmark/non_existent_job_12345")
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert "not found" in response.json()["detail"]


def test_api_benchmark_run_validation_rejections(client: TestClient):
    """Verify POST /api/benchmark/run rejects invalid dimensions and backends with HTTP 400."""
    # Invalid backend
    resp1 = client.post(
        "/api/benchmark/run",
        json={"kernel": "color_conversion", "backend": "tpu_v5", "width": 64, "height": 64},
    )
    assert resp1.status_code == status.HTTP_400_BAD_REQUEST
    assert "Unsupported backend" in resp1.json()["detail"]

    # Invalid dimension (< 16)
    resp2 = client.post(
        "/api/benchmark/run",
        json={"kernel": "color_conversion", "backend": "cpu_scalar", "width": 8, "height": 64},
    )
    assert resp2.status_code == status.HTTP_400_BAD_REQUEST
    assert "at least 16x16" in resp2.json()["detail"]
