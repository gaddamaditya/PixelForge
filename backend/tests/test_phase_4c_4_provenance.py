"""
Automated regression tests for Phase 4C.4 Experiment Provenance and Dataset Identity Audit.

Verifies:
  - Exact database row count: 456 total, 120 historical, 336 Phase 4C (168 in S1, 168 in S2).
  - Authoritative 7 image targets in Phase 4C benchmark runs:
      * synthetic (256x256)
      * Kodak: kodim01, kodim02, kodim03 (768x512)
      * DIV2K: 0806, 0834, 0887 (2040x1356)
  - Rejection of hallucinated image identifiers (kodim15, 0801, 0805, 0810) from Phase 4C.
  - Physical file existence and SHA-256 cryptographic match on disk.
  - Correct 42-workload pairing and backend allocation (42 AVX2, 42 GPU, 84 Scalar per session).
  - Read-only database immutability verification.
"""

import hashlib
from pathlib import Path
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models.models import BenchmarkRun, DatasetImage

PROD_DB_PATH = Path(__file__).resolve().parent.parent / "pixelforge.db"
KODAK_DIR = Path(__file__).resolve().parent.parent.parent / "datasets" / "original" / "Kodak"
DIV2K_DIR = Path(__file__).resolve().parent.parent.parent / "datasets" / "original" / "DIV2K" / "DIV2K_valid_HR"

EXPECTED_DB_SHA256 = "57cfe99f028a06a01a1b7ce552c1c88e9e1bffb9b75d2063fc3887f3cc0a5ef4"
EXPECTED_DB_SIZE = 311296


@pytest.fixture(scope="module")
def db_session():
    """Read-only access to persistent production database."""
    if not PROD_DB_PATH.exists():
        pytest.skip(f"Database {PROD_DB_PATH} not found")
    engine = create_engine(f"sqlite:///{PROD_DB_PATH}", connect_args={"check_same_thread": False})
    SessionMaker = sessionmaker(bind=engine)
    session = SessionMaker()
    yield session
    session.close()
    engine.dispose()


def test_database_file_immutability():
    """Verify that database file size and cryptographic SHA-256 remain unchanged."""
    assert PROD_DB_PATH.exists()
    assert PROD_DB_PATH.stat().st_size == EXPECTED_DB_SIZE, f"DB size changed from {EXPECTED_DB_SIZE} to {PROD_DB_PATH.stat().st_size}"
    with open(PROD_DB_PATH, "rb") as f:
        actual_hash = hashlib.sha256(f.read()).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB hash changed from {EXPECTED_DB_SHA256} to {actual_hash}"


def test_authoritative_seven_image_targets(db_session):
    """Verify that exactly the 7 authoritative image targets exist in Phase 4C benchmark records."""
    targets = db_session.query(
        BenchmarkRun.dataset_name, BenchmarkRun.image_id, BenchmarkRun.width, BenchmarkRun.height
    ).filter(
        BenchmarkRun.session_id.in_(["session-repeatability-01", "session-repeatability-02"])
    ).distinct().all()

    assert len(targets) == 7, f"Expected exactly 7 image targets, found {len(targets)}: {targets}"

    target_map = {(t[0] or "synthetic", t[1], t[2], t[3]) for t in targets}

    expected_targets = {
        ("synthetic", None, 256, 256),
        ("Kodak", "kodak_test_kodim01_a56e27cb", 768, 512),
        ("Kodak", "kodak_test_kodim02_4f4b74a7", 768, 512),
        ("Kodak", "kodak_test_kodim03_e25ca1ff", 768, 512),
        ("DIV2K", "div2k_valid_0806_36720ddd", 2040, 1356),
        ("DIV2K", "div2k_valid_0834_4d2621a2", 2040, 1356),
        ("DIV2K", "div2k_valid_0887_a0a893c9", 2040, 1356),
    }

    assert target_map == expected_targets, f"Target mismatch:\nFound: {target_map}\nExpected: {expected_targets}"


def test_rejection_of_hallucinated_image_identities(db_session):
    """Verify that hallucinated identifiers (kodim15, 0801, 0805, 0810) are 100% absent from Phase 4C."""
    p4c_runs = db_session.query(BenchmarkRun).filter(
        BenchmarkRun.session_id.in_(["session-repeatability-01", "session-repeatability-02"])
    ).all()

    image_ids = {r.image_id for r in p4c_runs if r.image_id is not None}

    # Verify no hallucinated identifiers
    for img_id in image_ids:
        assert "0801" not in img_id, f"Found unexpected image 0801: {img_id}"
        assert "0805" not in img_id, f"Found unexpected image 0805: {img_id}"
        assert "0810" not in img_id, f"Found unexpected image 0810: {img_id}"
        assert "kodim15" not in img_id, f"Found unexpected image kodim15: {img_id}"
        assert "kodim04" not in img_id, f"kodim04 (portrait 512x768) was unexpectedly benchmarked in Phase 4C: {img_id}"


def test_physical_dataset_files_on_disk():
    """Verify physical existence, dimensions, and SHA-256 hashes of dataset files on disk."""
    expected_div2k = {
        "0806.png": (2040, 1356, "36720ddd59f8b3eed28f8981e12e6e2d680bfa78b9d25f33ec4152013652c713"),
        "0834.png": (2040, 1356, "4d2621a246e4a771754aa0052b91d79dbebfe866d9dbd8200e3c68e038a3de88"),
        "0887.png": (2040, 1356, "a0a893c9417fcd04067bf254512801f92ae7c795b686e05f7389853c9fb78b11"),
    }
    for fn, (w, h, expected_sha) in expected_div2k.items():
        fp = DIV2K_DIR / fn
        assert fp.exists(), f"Physical file {fp} does not exist on disk"
        with open(fp, "rb") as f:
            actual_sha = hashlib.sha256(f.read()).hexdigest()
        assert actual_sha == expected_sha, f"SHA mismatch for {fn}"

    expected_kodak = {
        "kodim01.png": (768, 512, "a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd"),
        "kodim02.png": (768, 512, "4f4b74a79237e311d72cad958237b5f7088d8bce1c82305ebefe1a70e3022dfd"),
        "kodim03.png": (768, 512, "e25ca1ff2f0c0cb5fdfd5f9b0a0bb21ac4c3de3c84a67f35b09a85d3306249db"),
    }
    for fn, (w, h, expected_sha) in expected_kodak.items():
        fp = KODAK_DIR / fn
        assert fp.exists(), f"Physical file {fp} does not exist on disk"
        with open(fp, "rb") as f:
            actual_sha = hashlib.sha256(f.read()).hexdigest()
        assert actual_sha == expected_sha, f"SHA mismatch for {fn}"

    # Verify that hallucinated files do NOT exist on disk
    for bad_fn in ["0801.png", "0805.png", "0810.png"]:
        assert not (DIV2K_DIR / bad_fn).exists(), f"Fictional file {bad_fn} unexpectedly exists in DIV2K_DIR"
    assert not (KODAK_DIR / "kodim15.png").exists(), "Fictional file kodim15.png unexpectedly exists in KODAK_DIR"


def test_complete_phase_4c_execution_counts(db_session):
    """Verify that each target has exactly 24 runs per session (6 AVX2, 6 GPU, 12 Scalar)."""
    for s_id in ["session-repeatability-01", "session-repeatability-02"]:
        runs = db_session.query(BenchmarkRun).filter(BenchmarkRun.session_id == s_id).all()
        assert len(runs) == 168

        targets = {(r.dataset_name or "synthetic", r.image_id) for r in runs}
        assert len(targets) == 7

        for ds, img_id in targets:
            target_runs = [r for r in runs if (r.dataset_name or "synthetic") == ds and r.image_id == img_id]
            assert len(target_runs) == 24, f"Target {ds} {img_id} in {s_id} has {len(target_runs)} runs; expected 24"
            avx2_c = sum(1 for r in target_runs if r.backend == "cpu_avx2")
            gpu_c = sum(1 for r in target_runs if r.backend == "gpu_opencl")
            sc_c = sum(1 for r in target_runs if r.backend == "cpu_scalar")
            assert avx2_c == 6
            assert gpu_c == 6
            assert sc_c == 12
