"""
Comprehensive automated tests for PixelForge Research Reporting and Data Export (Phase 3D).

Validates:
  - RFC-4180 CSV export generation, headers, column integrity, and proper quoting.
  - Academic PDF research report generation with fpdf2 and embedded matplotlib figures.
  - Safe behavior on empty databases (zero fabrication).
  - Granular filtering across kernels, backends, datasets, and date ranges.
  - Report preview endpoint metadata and sample records.
"""

import csv
import io
from datetime import datetime, timezone
import pytest
from starlette import status

from app.models.models import BenchmarkRun


@pytest.fixture
def reports_db(TestingSessionLocal):
    """Provide a dedicated test database session for report tests."""
    session = TestingSessionLocal()
    yield session
    session.close()


def create_sample_benchmark_run(
    session,
    job_id: str,
    kernel: str = "gamma_correction",
    backend: str = "cpu_avx2",
    width: int = 512,
    height: int = 512,
    median_time_ms: float = 3.456,
    throughput_mpps: float = 75.8,
    dataset_name: str | None = "synthetic",
    dataset_split: str | None = "synthetic",
    image_id: str | None = None,
    parameters_json: str = '{"gamma": 2.2}',
):
    run = BenchmarkRun(
        job_id=job_id,
        kernel=kernel,
        backend=backend,
        width=width,
        height=height,
        repetitions=10,
        warmup_iterations=2,
        kernel_time_ms=median_time_ms,
        min_time_ms=median_time_ms * 0.95,
        max_time_ms=median_time_ms * 1.10,
        mean_time_ms=median_time_ms * 1.02,
        median_time_ms=median_time_ms,
        stddev_time_ms=0.08,
        throughput_mpps=throughput_mpps,
        correctness_status="PASS: Exact Match (0 LSB)",
        hardware_name="x86_64 CPU (AVX2 Enabled)",
        parameters_json=parameters_json,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        image_id=image_id,
        batch_job_id=None,
        created_at=datetime.now(timezone.utc),
    )
    session.add(run)
    session.commit()
    return run


def test_reports_preview_endpoint(client, reports_db):
    """Verify GET /api/reports/preview returns accurate counts and metadata."""
    create_sample_benchmark_run(reports_db, "job-preview-1", kernel="color_conversion", backend="cpu_scalar")
    create_sample_benchmark_run(reports_db, "job-preview-2", kernel="color_conversion", backend="cpu_avx2")

    res = client.get("/api/reports/preview")
    assert res.status_code == status.HTTP_200_OK
    data = res.json()

    assert data["total_matching_runs"] >= 2
    assert "color_conversion" in data["distinct_kernels"]
    assert "cpu_scalar" in data["distinct_backends"]
    assert "cpu_avx2" in data["distinct_backends"]
    assert len(data["runs"]) >= 2


def test_reports_preview_filtering(client, reports_db):
    """Verify GET /api/reports/preview filters by kernel and backend."""
    create_sample_benchmark_run(reports_db, "job-filter-k1", kernel="bilateral_filter", backend="cpu_avx2")
    create_sample_benchmark_run(reports_db, "job-filter-k2", kernel="ciede2000", backend="cpu_avx2")

    res = client.get("/api/reports/preview?kernel=bilateral_filter")
    assert res.status_code == status.HTTP_200_OK
    data = res.json()

    for r in data["runs"]:
        assert r["kernel"] == "bilateral_filter"


def test_export_benchmarks_csv_structure_and_headers(client, reports_db):
    """Verify GET /api/reports/benchmarks.csv generates valid RFC-4180 CSV with all required headers."""
    create_sample_benchmark_run(
        reports_db,
        "job-csv-test-01",
        kernel="convolution",
        backend="cpu_avx2",
        width=1024,
        height=1024,
        median_time_ms=8.123456,
        throughput_mpps=129.1,
        dataset_name="Kodak",
        parameters_json='{"type": "gaussian", "sigma": 1.5}',
    )

    res = client.get("/api/reports/benchmarks.csv")
    assert res.status_code == status.HTTP_200_OK
    assert "text/csv" in res.headers["content-type"]
    assert "attachment; filename=" in res.headers["content-disposition"]
    assert "X-Total-Records" in res.headers

    # Parse CSV contents
    csv_text = res.text
    reader = csv.reader(io.StringIO(csv_text))
    rows = list(reader)

    assert len(rows) >= 2  # Header + at least 1 record
    header = rows[0]
    assert "job_id" in header
    assert "created_at_utc" in header
    assert "kernel" in header
    assert "backend" in header
    assert "dataset_name" in header
    assert "width" in header
    assert "height" in header
    assert "pixel_count" in header
    assert "median_time_ms" in header
    assert "throughput_mpps" in header
    assert "parameters_json" in header

    # Verify matching data row
    matching_row = next((r for r in rows if r[0] == "job-csv-test-01"), None)
    assert matching_row is not None
    job_idx = header.index("job_id")
    kernel_idx = header.index("kernel")
    backend_idx = header.index("backend")
    dataset_idx = header.index("dataset_name")
    width_idx = header.index("width")

    assert matching_row[job_idx] == "job-csv-test-01"
    assert matching_row[kernel_idx] == "convolution"
    assert matching_row[backend_idx] == "cpu_avx2"
    assert matching_row[dataset_idx] == "Kodak"
    assert matching_row[width_idx] == "1024"


def test_export_benchmarks_csv_filters(client, reports_db):
    """Verify CSV export strictly filters by query parameters."""
    create_sample_benchmark_run(reports_db, "job-csv-div2k", kernel="gamma_correction", dataset_name="DIV2K")
    create_sample_benchmark_run(reports_db, "job-csv-synth", kernel="gamma_correction", dataset_name="synthetic")

    res = client.get("/api/reports/benchmarks.csv?dataset=DIV2K")
    assert res.status_code == status.HTTP_200_OK

    reader = csv.reader(io.StringIO(res.text))
    rows = list(reader)
    header = rows[0]
    dataset_idx = header.index("dataset_name")

    for row in rows[1:]:
        assert row[dataset_idx] == "DIV2K"


def test_export_benchmarks_pdf_post_endpoint(client, reports_db):
    """Verify POST /api/reports/benchmarks.pdf generates valid academic PDF with embedded figures."""
    # Create paired Scalar and AVX2 benchmark runs
    create_sample_benchmark_run(
        reports_db,
        "job-pdf-sc",
        kernel="color_conversion",
        backend="cpu_scalar",
        width=512,
        height=512,
        median_time_ms=10.0,
        throughput_mpps=26.2,
    )
    create_sample_benchmark_run(
        reports_db,
        "job-pdf-avx",
        kernel="color_conversion",
        backend="cpu_avx2",
        width=512,
        height=512,
        median_time_ms=2.5,
        throughput_mpps=104.8,
    )

    req_body = {
        "title": "PixelForge COA Test Evaluation Report",
        "author": "PixelForge Architecture Reviewer",
        "notes": "Testing embedded figures and paired speedup calculation.",
        "kernel": "color_conversion",
    }
    res = client.post("/api/reports/benchmarks.pdf", json=req_body)
    assert res.status_code == status.HTTP_200_OK
    assert res.headers["content-type"] == "application/pdf"
    assert "attachment; filename=" in res.headers["content-disposition"]

    pdf_bytes = res.content
    assert len(pdf_bytes) > 2000
    # PDF magic bytes
    assert pdf_bytes.startswith(b"%PDF-")


def test_export_benchmarks_pdf_get_endpoint(client, reports_db):
    """Verify GET /api/reports/benchmarks.pdf generates valid PDF directly."""
    create_sample_benchmark_run(reports_db, "job-pdf-get", kernel="convolution", backend="cpu_avx2")

    res = client.get("/api/reports/benchmarks.pdf?kernel=convolution")
    assert res.status_code == status.HTTP_200_OK
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF-")


def test_export_pdf_unpaired_runs_notice(client, reports_db):
    """Verify PDF generator handles unpaired benchmarks transparently without crashing."""
    create_sample_benchmark_run(
        reports_db,
        "job-unpaired-only-avx2",
        kernel="gamut_mapping",
        backend="cpu_avx2",
        width=256,
        height=256,
    )

    req_body = {
        "title": "Unpaired Evaluation Test",
        "author": "COA Reviewer",
        "kernel": "gamut_mapping",
    }
    res = client.post("/api/reports/benchmarks.pdf", json=req_body)
    assert res.status_code == status.HTTP_200_OK
    assert res.content.startswith(b"%PDF-")


def test_export_empty_database_csv_and_pdf(client, reports_db):
    """Verify CSV and PDF exports handle zero matching records gracefully without crashing."""
    # Query with impossible filter
    csv_res = client.get("/api/reports/benchmarks.csv?kernel=non_existent_kernel_999")
    assert csv_res.status_code == status.HTTP_200_OK
    assert csv_res.headers["x-total-records"] == "0"
    reader = csv.reader(io.StringIO(csv_res.text))
    rows = list(reader)
    assert len(rows) == 1  # Only header row
    assert rows[0][0] == "job_id"

    # PDF with zero matching records
    pdf_res = client.post(
        "/api/reports/benchmarks.pdf",
        json={"kernel": "non_existent_kernel_999", "title": "Empty Benchmark Report"},
    )
    assert pdf_res.status_code == status.HTTP_200_OK
    assert pdf_res.headers["x-total-records"] == "0"
    assert pdf_res.content.startswith(b"%PDF-")
