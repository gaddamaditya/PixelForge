"""
Database tests for SQLAlchemy models, table schema, and CRUD persistence
using the isolated test SQLite database.
"""

from datetime import datetime

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.models import ImageRecord, BenchmarkRun
from app.schemas.schemas import ImageRecordSchema, BenchmarkRunSchema


def test_tables_created_in_test_database(test_engine):
    """Verify ImageRecord and BenchmarkRun tables exist in the database."""
    inspector = inspect(test_engine)
    tables = inspector.get_table_names()

    assert "image_records" in tables
    assert "benchmark_runs" in tables


def test_image_record_crud_lifecycle(db_session: Session):
    """Verify complete Create, Read, Update, Delete persistence for ImageRecord."""
    # 1. Create
    img = ImageRecord(
        filename="benchmark_input_001.png",
        file_path="/datasets/div2k/benchmark_input_001.png",
        width=1920,
        height=1080,
        channels=3,
        source_dataset="DIV2K",
    )
    db_session.add(img)
    db_session.flush()

    assert img.id is not None
    record_id = img.id

    # 2. Read
    fetched = db_session.query(ImageRecord).filter(ImageRecord.id == record_id).first()
    assert fetched is not None
    assert fetched.filename == "benchmark_input_001.png"
    assert fetched.width == 1920
    assert fetched.height == 1080
    assert fetched.channels == 3
    assert fetched.source_dataset == "DIV2K"
    assert isinstance(fetched.created_at, datetime)

    # Validate against Pydantic schema
    schema = ImageRecordSchema.model_validate(fetched)
    assert schema.id == record_id
    assert schema.filename == "benchmark_input_001.png"

    # 3. Update
    fetched.source_dataset = "DIV2K_VALIDATION"
    fetched.channels = 1
    db_session.flush()

    updated = db_session.query(ImageRecord).filter(ImageRecord.id == record_id).first()
    assert updated.source_dataset == "DIV2K_VALIDATION"
    assert updated.channels == 1

    # 4. Delete
    db_session.delete(updated)
    db_session.flush()

    deleted = db_session.query(ImageRecord).filter(ImageRecord.id == record_id).first()
    assert deleted is None


def test_benchmark_run_crud_lifecycle(db_session: Session):
    """Verify complete Create, Read, Update, Delete persistence for BenchmarkRun."""
    # 1. Create
    run = BenchmarkRun(
        job_id="run-conv-avx2-1080p-001",
        kernel="convolution",
        backend="cpu",
        width=1920,
        height=1080,
        repetitions=30,
        kernel_time_ms=1.45,
        h2d_time_ms=0.0,
        d2h_time_ms=0.0,
        end_to_end_ms=1.45,
        throughput_mpps=1430.2,
        correctness_status="PASS",
        hardware_name="Intel Core i3-1215U",
    )
    db_session.add(run)
    db_session.flush()

    assert run.id is not None
    record_id = run.id

    # 2. Read
    fetched = db_session.query(BenchmarkRun).filter(BenchmarkRun.id == record_id).first()
    assert fetched is not None
    assert fetched.job_id == "run-conv-avx2-1080p-001"
    assert fetched.kernel == "convolution"
    assert fetched.backend == "cpu"
    assert fetched.repetitions == 30
    assert fetched.kernel_time_ms == pytest.approx(1.45)
    assert fetched.throughput_mpps == pytest.approx(1430.2)
    assert fetched.correctness_status == "PASS"

    # Validate against Pydantic schema
    schema = BenchmarkRunSchema.model_validate(fetched)
    assert schema.id == record_id
    assert schema.job_id == "run-conv-avx2-1080p-001"
    assert schema.kernel == "convolution"

    # 3. Update
    fetched.throughput_mpps = 1450.0
    fetched.correctness_status = "VERIFIED"
    db_session.flush()

    updated = db_session.query(BenchmarkRun).filter(BenchmarkRun.id == record_id).first()
    assert updated.throughput_mpps == pytest.approx(1450.0)
    assert updated.correctness_status == "VERIFIED"

    # 4. Delete
    db_session.delete(updated)
    db_session.flush()

    deleted = db_session.query(BenchmarkRun).filter(BenchmarkRun.id == record_id).first()
    assert deleted is None


def test_benchmark_run_unique_job_id_constraint(db_session: Session):
    """Verify that duplicate job_id inserts raise an IntegrityError."""
    run1 = BenchmarkRun(
        job_id="unique-job-id-001",
        kernel="color_conversion",
        backend="cpu",
    )
    db_session.add(run1)
    db_session.flush()

    run2 = BenchmarkRun(
        job_id="unique-job-id-001",
        kernel="gamma_correction",
        backend="cpu",
    )
    db_session.add(run2)

    with pytest.raises(IntegrityError):
        db_session.flush()

    db_session.rollback()


def test_nullable_fields_allowed(db_session: Session):
    """Verify that optional/nullable columns can safely hold None values."""
    img = ImageRecord(
        filename="minimal.png",
        file_path="/tmp/minimal.png",
        width=None,
        height=None,
        channels=None,
        source_dataset=None,
    )
    db_session.add(img)
    db_session.flush()
    assert img.id is not None
    assert img.width is None
    assert img.source_dataset is None

    run = BenchmarkRun(
        job_id="minimal-benchmark-run",
        kernel="convolution",
        backend="opencl",
        width=None,
        height=None,
        kernel_time_ms=None,
        throughput_mpps=None,
        correctness_status=None,
    )
    db_session.add(run)
    db_session.flush()
    assert run.id is not None
    assert run.kernel_time_ms is None

