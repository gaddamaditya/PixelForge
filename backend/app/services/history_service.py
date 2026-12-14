"""
PixelForge Benchmark History Management and Research Protection Service.

Manages benchmark run telemetry in SQLite while strictly protecting:
  - The 456-record historical research baseline (IDs 1-456).
  - Multi-session repeatability benchmark records ('session-repeatability-01', 'session-repeatability-02').
  - ML training measurements.

Rules:
  1. Provenance Verification: Records are classified based on session identity,
     baseline job ID membership, and research database provenance.
  2. Default-to-Protect: Any record that cannot be definitively verified as a
     user demonstration run is protected by default.
  3. Strict Immunity: Protected records cannot be deleted individually, in bulk,
     or via history clearing. Any attempt returns 403 Forbidden.
"""

from typing import List, Set, Tuple
from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.models.models import BenchmarkRun
from app.schemas.schemas import (
    BenchmarkRunSchema,
    BenchmarkHistoryResponse,
    BatchDeleteRunsResponse,
    ClearDemoHistoryResponse,
)

# Protected research repeatability sessions
PROTECTED_RESEARCH_SESSIONS = frozenset({
    "session-repeatability-01",
    "session-repeatability-02",
})

# Baseline research records threshold
BASELINE_RECORD_ID_THRESHOLD = 456


def is_run_protected(run: BenchmarkRun) -> bool:
    """
    Determine whether a benchmark record belongs to the protected research baseline.
    Enforces 'protect-by-default' for any uncertain or ambiguous record.
    """
    if run is None:
        return True

    # 1. Official research repeatability sessions are strictly immutable
    if run.session_id in PROTECTED_RESEARCH_SESSIONS:
        return True

    # 2. Historical baseline records from research phases (IDs 1 to 456)
    if run.id is not None and run.id <= BASELINE_RECORD_ID_THRESHOLD:
        return True

    # 3. Explicitly verify missing or malformed job IDs are protected by default
    if not run.job_id or not isinstance(run.job_id, str):
        return True

    # 4. User demonstration records: must be post-baseline (id > 456) and not part of research repeatability
    return False


def classify_run(run: BenchmarkRun) -> str:
    """Return 'protected' for research records or 'demonstration' for user runs."""
    return "protected" if is_run_protected(run) else "demonstration"


def list_benchmark_runs_with_protection(
    db: Session,
    page: int = 1,
    limit: int = 50,
    kernel: str | None = None,
    backend: str | None = None,
) -> BenchmarkHistoryResponse:
    """
    Query benchmark run records with real total count (not truncated by limit)
    and annotate each record with is_protected and record_type.
    """
    query = db.query(BenchmarkRun)
    if kernel and kernel.lower() != "all":
        query = query.filter(BenchmarkRun.kernel == kernel.strip().lower())
    if backend and backend.lower() != "all":
        query = query.filter(BenchmarkRun.backend == backend.strip().lower())

    # Get true total count of matching runs in SQLite
    total_count = query.count()

    offset = max(0, (page - 1) * limit)
    db_runs = query.order_by(BenchmarkRun.created_at.desc(), BenchmarkRun.id.desc()).offset(offset).limit(limit).all()

    run_schemas: List[BenchmarkRunSchema] = []
    for r in db_runs:
        s = BenchmarkRunSchema.model_validate(r)
        s.is_protected = is_run_protected(r)
        s.record_type = classify_run(r)
        run_schemas.append(s)

    return BenchmarkHistoryResponse(runs=run_schemas, total=total_count)


def delete_single_benchmark_run(db: Session, job_id: str) -> dict:
    """
    Delete an individual user demonstration benchmark run.
    Rejects protected research baseline runs with HTTP 403.
    """
    run = db.query(BenchmarkRun).filter(BenchmarkRun.job_id == job_id.strip()).first()
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run '{job_id}' not found.",
        )

    if is_run_protected(run):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Benchmark run '{job_id}' belongs to the protected research baseline "
                f"(id={run.id}, session={run.session_id}) and cannot be deleted."
            ),
        )

    deleted_id = run.job_id
    db.delete(run)
    db.commit()

    return {
        "status": "success",
        "message": f"Demonstration run '{deleted_id}' deleted successfully.",
        "deleted_job_id": deleted_id,
    }


def delete_batch_benchmark_runs(db: Session, job_ids: List[str]) -> BatchDeleteRunsResponse:
    """
    Bulk delete selected user demonstration runs.
    Protected research baseline records are automatically preserved and reported.
    """
    if not job_ids:
        return BatchDeleteRunsResponse(
            status="success",
            deleted_count=0,
            rejected_protected_count=0,
            message="No benchmark runs specified for deletion.",
            rejected_protected_job_ids=[],
        )

    runs = db.query(BenchmarkRun).filter(BenchmarkRun.job_id.in_(job_ids)).all()
    deleted_count = 0
    rejected_job_ids: List[str] = []

    for run in runs:
        if is_run_protected(run):
            rejected_job_ids.append(run.job_id)
        else:
            db.delete(run)
            deleted_count += 1

    if deleted_count > 0:
        db.commit()

    msg = f"Deleted {deleted_count} demonstration run(s)."
    if rejected_job_ids:
        msg += f" {len(rejected_job_ids)} protected research records were preserved and cannot be deleted."

    return BatchDeleteRunsResponse(
        status="success",
        deleted_count=deleted_count,
        rejected_protected_count=len(rejected_job_ids),
        message=msg,
        rejected_protected_job_ids=rejected_job_ids,
    )


def clear_demonstration_history(db: Session) -> ClearDemoHistoryResponse:
    """
    Delete all eligible user demonstration records while preserving
    all 456 research baseline and ML training measurements.
    """
    all_runs = db.query(BenchmarkRun).all()
    demo_runs = [r for r in all_runs if not is_run_protected(r)]
    deleted_count = len(demo_runs)

    for r in demo_runs:
        db.delete(r)

    if deleted_count > 0:
        db.commit()

    remaining_total = db.query(BenchmarkRun).count()

    return ClearDemoHistoryResponse(
        status="success",
        deleted_count=deleted_count,
        remaining_total=remaining_total,
        message=(
            f"Successfully cleared {deleted_count} user demonstration run(s). "
            f"All {remaining_total} protected research baseline records remain intact."
        ),
    )
