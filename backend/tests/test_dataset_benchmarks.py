"""
Comprehensive tests for Dataset-Driven Benchmarking in PixelForge.
Validates single real image benchmarking, batch dataset benchmarking,
speedup calculation, telemetry persistence, and dataset analytics filtering.
"""

from pathlib import Path
from PIL import Image
import pytest

from app.models.models import DatasetImage, BenchmarkRun
from app.services.dataset_service import scan_dataset_directories


def create_test_image(path: Path, width: int = 64, height: int = 48, color: tuple = (100, 150, 200), fmt: str = "PNG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=color)
    img.save(path, format=fmt)
    return path


def test_single_image_benchmark(client, tmp_path, monkeypatch):
    """Test running a single real dataset image through CPU benchmark engine."""
    fake_datasets = tmp_path / "datasets"
    img_path = create_test_image(fake_datasets / "original" / "kodak" / "kodim01.png", 64, 48)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    # Trigger scan
    client.post("/api/datasets/scan")

    # Fetch image ID
    img_res = client.get("/api/datasets/images?dataset_name=Kodak")
    items = img_res.json()["items"]
    assert len(items) >= 1
    image_id = items[-1]["image_id"]

    # Run benchmark with real image
    req_body = {
        "kernel": "gamma_correction",
        "backend": "cpu_avx2",
        "dataset_name": "Kodak",
        "image_id": image_id,
        "gamma": 1.8,
        "iterations": 2,
        "warmup_runs": 1,
        "verify_parity": True,
    }
    bench_res = client.post("/api/benchmark/run", json=req_body)
    assert bench_res.status_code == 200
    res_json = bench_res.json()
    assert res_json["status"] == "success"
    data = res_json["primary_run"]

    assert data["kernel"] == "gamma_correction"
    assert data["backend"] == "cpu_avx2"
    assert data["width"] == 64
    assert data["height"] == 48
    assert data["dataset_name"] == "Kodak"
    assert data["image_id"] == image_id
    assert res_json["speedup"] is not None
    assert "PASS" in data["correctness_status"]
    assert data["median_time_ms"] > 0


def test_batch_dataset_benchmark(client, tmp_path, monkeypatch):
    """Test batch benchmarking across multiple images in a dataset."""
    fake_datasets = tmp_path / "datasets"
    create_test_image(fake_datasets / "synthetic" / "patterns" / "pat1.png", 32, 32)
    create_test_image(fake_datasets / "synthetic" / "patterns" / "pat2.png", 48, 48)
    create_test_image(fake_datasets / "synthetic" / "patterns" / "pat3.png", 64, 64)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    # Scan synthetic images
    client.post("/api/datasets/scan")

    # Run batch benchmark with limit = 2
    batch_req = {
        "dataset_name": "synthetic",
        "kernel": "color_conversion",
        "backend": "cpu_avx2",
        "source_space": "rgb",
        "target_space": "lab",
        "iterations": 2,
        "warmup_runs": 1,
        "limit": 2,
    }
    batch_res = client.post("/api/benchmark/batch", json=batch_req)
    assert batch_res.status_code == 200
    bdata = batch_res.json()

    assert bdata["dataset_name"] == "synthetic"
    assert bdata["kernel"] == "color_conversion"
    assert bdata["total_images"] == 2
    assert bdata["successful_images"] == 2
    assert len(bdata["results"]) == 2
    assert bdata["mean_speedup"] is not None
    assert bdata["median_speedup"] is not None
    assert bdata["aggregate_throughput_mpps"] is not None
    assert bdata["batch_job_id"].startswith("batch-")

    # Check individual results
    for r in bdata["results"]:
        assert "PASS" in r["correctness_status"]
        assert r["speedup"] is not None
        assert r["avx2_time_ms"] is not None
        assert r["scalar_time_ms"] is not None


def test_batch_benchmark_empty_dataset(client, tmp_path, monkeypatch):
    """Test batch benchmark on an empty dataset returns a 400 error."""
    fake_datasets = tmp_path / "datasets"
    fake_datasets.mkdir(parents=True, exist_ok=True)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    batch_req = {
        "dataset_name": "DIV2K",
        "kernel": "gamma_correction",
        "backend": "cpu_avx2",
    }
    res = client.post("/api/benchmark/batch", json=batch_req)
    assert res.status_code == 400
    assert "No matching images found in dataset" in res.json()["detail"]


def test_analytics_dataset_filtering(client, tmp_path, monkeypatch):
    """Test analytics endpoints filter correctly when dataset parameter is provided."""
    fake_datasets = tmp_path / "datasets"
    img_path = create_test_image(fake_datasets / "original" / "kodak" / "kodim02.png", 64, 48)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    client.post("/api/datasets/scan")
    img_res = client.get("/api/datasets/images?dataset_name=Kodak")
    image_id = img_res.json()["items"][0]["image_id"]

    # Run one Kodak benchmark and one synthetic benchmark
    client.post(
        "/api/benchmark/run",
        json={
            "kernel": "gamma_correction",
            "backend": "cpu_avx2",
            "dataset_name": "Kodak",
            "image_id": image_id,
            "gamma": 2.2,
            "iterations": 1,
            "warmup_runs": 0,
        },
    )

    client.post(
        "/api/benchmark/run",
        json={
            "kernel": "gamma_correction",
            "backend": "cpu_avx2",
            "width": 64,
            "height": 48,
            "gamma": 2.2,
            "iterations": 1,
            "warmup_runs": 0,
        },
    )

    # Test analytics datasets endpoint
    ds_res = client.get("/api/analytics/datasets")
    assert ds_res.status_code == 200
    ds_list = ds_res.json()["datasets"]
    assert any(d["dataset_name"] == "Kodak" for d in ds_list)

    # Test analytics summary with dataset filter
    sum_all = client.get("/api/analytics/summary")
    sum_kodak = client.get("/api/analytics/summary?dataset=Kodak")
    assert sum_all.status_code == 200
    assert sum_kodak.status_code == 200
    assert sum_kodak.json()["total_runs"] >= 1
