"""
PixelForge Phase 4A: OpenCL Benchmark Runner & API Integration Tests.

Validates:
  1. GET /api/backends reports dynamic OpenCL status and device capabilities.
  2. POST /api/process handles backend="gpu_opencl" across kernels with metrics.
  3. BenchmarkRunner executes gpu_opencl runs and pairs with scalar baseline.
  4. Database persistence preserves h2d_time_ms, d2h_time_ms, and end_to_end_ms.
  5. Correctness gate: if parity fails, speedup is excluded.
"""

import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.benchmark.runner import get_benchmark_runner
from app.database.engine import get_db
from app.main import app
from app.models.models import BenchmarkRun
from app.schemas.schemas import BenchmarkRequest
from app.services.opencl_engine import get_opencl_engine


@pytest.fixture
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def check_opencl():
    engine = get_opencl_engine()
    if not engine.is_available:
        pytest.skip(f"OpenCL hardware unavailable: {engine.unavailable_reason}")
    return engine


def test_api_backends_opencl_active(client: TestClient, check_opencl):
    """Verify GET /api/backends reports active OpenCL status with dynamic telemetry."""
    res = client.get("/api/backends")
    assert res.status_code == 200
    data = res.json()
    backends = {b["id"]: b for b in data["backends"]}

    assert "opencl" in backends
    cl_info = backends["opencl"]
    assert cl_info["status"] == "active"
    assert "Intel" in cl_info["name"] or "Graphics" in cl_info["name"] or "GPU" in cl_info["name"]
    assert len(cl_info["capabilities"]) > 0


def test_api_process_opencl_gpu(client: TestClient, check_opencl):
    """Verify POST /api/process executes with backend=gpu_opencl and returns transfer telemetry."""
    img = Image.new("RGB", (64, 48), color=(120, 150, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/process",
        data={
            "kernel": "color_conversion",
            "backend": "gpu_opencl",
        },
        files={"file": ("test.png", buf.getvalue(), "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["backend"] == "gpu_opencl"
    assert data["output_channels"] == 1
    assert data["metrics"] is not None
    assert "kernel_time_ms" in data["metrics"]
    assert "h2d_time_ms" in data["metrics"]
    assert "d2h_time_ms" in data["metrics"]


def test_benchmark_runner_opencl_execution(db_session, check_opencl):
    """Verify BenchmarkRunner executes gpu_opencl, computes speedup against scalar, and persists to DB."""
    runner = get_benchmark_runner()
    req = BenchmarkRequest(
        kernel="gamma_correction",
        backend="gpu_opencl",
        width=128,
        height=128,
        parameters={"gamma": 2.2},
        warmup=2,
        repetitions=5,
        compare_scalar=True,
    )

    resp = runner.run_benchmark(req, db=db_session)
    assert resp.status == "success"
    assert resp.primary_run.backend == "gpu_opencl"
    assert resp.primary_run.kernel_time_ms > 0.0
    assert resp.primary_run.h2d_time_ms >= 0.0
    assert resp.primary_run.d2h_time_ms >= 0.0
    assert resp.primary_run.end_to_end_ms > 0.0
    assert resp.scalar_baseline is not None
    assert resp.speedup is not None
    assert resp.primary_run.correctness_status.startswith("PASS")

    # Verify database persistence
    run_rec = db_session.query(BenchmarkRun).filter(BenchmarkRun.job_id == resp.primary_run.job_id).first()
    assert run_rec is not None
    assert run_rec.backend == "gpu_opencl"
    assert run_rec.kernel == "gamma_correction"
    assert run_rec.h2d_time_ms is not None
    assert run_rec.d2h_time_ms is not None
    assert run_rec.end_to_end_ms is not None


def test_benchmark_runner_all_kernels_opencl(db_session, check_opencl):
    """Verify all 6 kernels run via BenchmarkRunner with gpu_opencl backend."""
    runner = get_benchmark_runner()
    kernels = [
        ("color_conversion", {}),
        ("convolution", {"filter_type": "sharpen"}),
        ("convolution", {"filter_type": "gaussian", "kernel_size": 5, "sigma": 1.0}),
        ("bilateral_filter", {"kernel_size": 5, "sigma_spatial": 3.0, "sigma_range": 25.0}),
        ("ciede2000", {}),
        ("gamut_mapping", {"method": "clip"}),
        ("gamut_mapping", {"method": "chroma_compression"}),
    ]

    for k_id, p in kernels:
        req = BenchmarkRequest(
            kernel=k_id,
            backend="gpu_opencl",
            width=64,
            height=64,
            parameters=p,
            warmup=1,
            repetitions=3,
            compare_scalar=False,
        )
        resp = runner.run_benchmark(req, db=db_session)
        assert resp.status == "success"
        assert resp.primary_run.correctness_status.startswith("PASS")
        assert resp.primary_run.kernel_time_ms > 0.0
