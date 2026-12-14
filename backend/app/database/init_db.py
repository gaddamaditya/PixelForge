"""
Database initialization — creates all tables on startup.
"""

from sqlalchemy import inspect, text
from app.database.engine import engine, Base
from app.models.models import ImageRecord, BenchmarkRun, DatasetImage  # noqa: F401


def init_database() -> None:
    """Create all database tables and apply backward-compatible column migrations."""
    Base.metadata.create_all(bind=engine)

    # Safely migrate new columns into benchmark_runs if upgrading existing database
    with engine.connect() as conn:
        inspector = inspect(conn)
        existing_cols = {col["name"] for col in inspector.get_columns("benchmark_runs")}
        new_cols = [
            ("warmup_iterations", "INTEGER"),
            ("kernel_time_ms", "FLOAT"),
            ("min_time_ms", "FLOAT"),
            ("max_time_ms", "FLOAT"),
            ("mean_time_ms", "FLOAT"),
            ("median_time_ms", "FLOAT"),
            ("stddev_time_ms", "FLOAT"),
            ("h2d_time_ms", "FLOAT"),
            ("d2h_time_ms", "FLOAT"),
            ("end_to_end_ms", "FLOAT"),
            ("parameters_json", "TEXT"),
            ("raw_timings_json", "TEXT"),
            # Phase 4C columns
            ("raw_e2e_json", "TEXT"),
            ("raw_h2d_json", "TEXT"),
            ("raw_d2h_json", "TEXT"),
            ("residual_ms", "FLOAT"),
            ("error_metric_value", "FLOAT"),
            ("error_metric_mae", "FLOAT"),
            ("session_id", "VARCHAR"),
            # Phase 3C columns
            ("dataset_name", "VARCHAR"),
            ("dataset_split", "VARCHAR"),
            ("image_id", "VARCHAR"),
            ("batch_job_id", "VARCHAR"),
        ]
        for col_name, col_type in new_cols:
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE benchmark_runs ADD COLUMN {col_name} {col_type}"))
        conn.commit()
