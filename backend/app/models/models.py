"""
SQLAlchemy ORM models for PixelForge.
"""

from datetime import datetime

from sqlalchemy import Column, Integer, String, Float, DateTime

from app.database.engine import Base


class ImageRecord(Base):
    """Stores metadata about uploaded or referenced images."""

    __tablename__ = "image_records"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    filename: str = Column(String, nullable=False)
    file_path: str = Column(String, nullable=False)
    width: int | None = Column(Integer, nullable=True)
    height: int | None = Column(Integer, nullable=True)
    channels: int | None = Column(Integer, nullable=True)
    source_dataset: str | None = Column(String, nullable=True)
    created_at: datetime = Column(DateTime, default=datetime.utcnow)


class DatasetImage(Base):
    """Stores metadata for discovered or imported real-world dataset images."""

    __tablename__ = "dataset_images"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    image_id: str = Column(String, unique=True, index=True, nullable=False)
    dataset_name: str = Column(String, index=True, nullable=False)  # DIV2K, Kodak, synthetic, imported
    split: str | None = Column(String, index=True, nullable=True)   # train, valid, test, etc.
    filename: str = Column(String, nullable=False)
    relative_path: str = Column(String, nullable=False)            # Relative to datasets/ directory
    width: int = Column(Integer, nullable=False)
    height: int = Column(Integer, nullable=False)
    channels: int = Column(Integer, nullable=False)
    image_mode: str = Column(String, nullable=False)               # RGB, RGBA, L, etc.
    file_format: str = Column(String, nullable=False)              # PNG, JPEG, BMP, etc.
    file_size_bytes: int = Column(Integer, nullable=False)
    sha256: str = Column(String, index=True, nullable=False)
    is_corrupted: int = Column(Integer, default=0)                 # 0 = valid, 1 = corrupted
    imported_at: datetime = Column(DateTime, default=datetime.utcnow)


class BenchmarkRun(Base):
    """Records timing and correctness data for a single benchmark execution."""

    __tablename__ = "benchmark_runs"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    job_id: str = Column(String, nullable=False, unique=True)
    kernel: str = Column(String, nullable=False)
    backend: str = Column(String, nullable=False)
    width: int | None = Column(Integer, nullable=True)
    height: int | None = Column(Integer, nullable=True)
    repetitions: int | None = Column(Integer, nullable=True)
    warmup_iterations: int | None = Column(Integer, nullable=True)
    kernel_time_ms: float | None = Column(Float, nullable=True)
    min_time_ms: float | None = Column(Float, nullable=True)
    max_time_ms: float | None = Column(Float, nullable=True)
    mean_time_ms: float | None = Column(Float, nullable=True)
    median_time_ms: float | None = Column(Float, nullable=True)
    stddev_time_ms: float | None = Column(Float, nullable=True)
    h2d_time_ms: float | None = Column(Float, nullable=True)
    d2h_time_ms: float | None = Column(Float, nullable=True)
    end_to_end_ms: float | None = Column(Float, nullable=True)
    throughput_mpps: float | None = Column(Float, nullable=True)
    correctness_status: str | None = Column(String, nullable=True)
    hardware_name: str | None = Column(String, nullable=True)
    parameters_json: str | None = Column(String, nullable=True)
    raw_timings_json: str | None = Column(String, nullable=True)
    raw_e2e_json: str | None = Column(String, nullable=True)
    raw_h2d_json: str | None = Column(String, nullable=True)
    raw_d2h_json: str | None = Column(String, nullable=True)
    residual_ms: float | None = Column(Float, nullable=True)
    error_metric_value: float | None = Column(Float, nullable=True)
    error_metric_mae: float | None = Column(Float, nullable=True)
    session_id: str | None = Column(String, index=True, nullable=True)
    # Phase 3C Dataset & Batch Benchmark Metadata
    dataset_name: str | None = Column(String, index=True, nullable=True)
    dataset_split: str | None = Column(String, index=True, nullable=True)
    image_id: str | None = Column(String, index=True, nullable=True)
    batch_job_id: str | None = Column(String, index=True, nullable=True)
    created_at: datetime = Column(DateTime, default=datetime.utcnow)
