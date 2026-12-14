import json
import sqlite3
import hashlib
from pathlib import Path
import pytest

# Target DB constants
EXPECTED_DB_SHA256 = "57cfe99f028a06a01a1b7ce552c1c88e9e1bffb9b75d2063fc3887f3cc0a5ef4"
EXPECTED_DB_SIZE = 311296
EXPECTED_QUALIFICATION = (
    "Phase 4C has an audited and provenance-documented experimental baseline. "
    "Full independent reproduction remains subject to the availability of the missing "
    "environment and execution metadata."
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = BASE_DIR / "backend" / "pixelforge.db"
HIST_DIR = BASE_DIR / "backend" / "benchmarks" / "historical_results"
DOCS_DIR = BASE_DIR / "docs"

SIGNOFF_JSON_PATH = HIST_DIR / "phase_4c_5_signoff.json" if (HIST_DIR / "phase_4c_5_signoff.json").exists() else DOCS_DIR / "phase_4c_5_signoff.json"
SIGNOFF_MD_PATH = HIST_DIR / "PHASE_4C_5_FINAL_BASELINE_SIGNOFF.md" if (HIST_DIR / "PHASE_4C_5_FINAL_BASELINE_SIGNOFF.md").exists() else DOCS_DIR / "PHASE_4C_5_FINAL_BASELINE_SIGNOFF.md"
ADDENDUM_MD_PATH = HIST_DIR / "PHASE_4C_4_ADDENDUM.md" if (HIST_DIR / "PHASE_4C_4_ADDENDUM.md").exists() else DOCS_DIR / "PHASE_4C_4_ADDENDUM.md"


def test_database_immutability():
    """Verify that pixelforge.db has not been altered."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    data = DB_PATH.read_bytes()
    assert len(data) == EXPECTED_DB_SIZE, f"DB size mismatch: expected {EXPECTED_DB_SIZE}, got {len(data)}"
    actual_hash = hashlib.sha256(data).hexdigest()
    assert actual_hash == EXPECTED_DB_SHA256, f"DB SHA-256 mismatch: {actual_hash}"


def test_authoritative_database_inventory_counts():
    """Verify record counts, session partitioning, and authoritative targets."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Total records
    c.execute("SELECT count(*) FROM benchmark_runs")
    total = c.fetchone()[0]
    assert total == 456

    # Historical runs
    c.execute("SELECT count(*) FROM benchmark_runs WHERE session_id IS NULL")
    hist = c.fetchone()[0]
    assert hist == 120

    # Phase 4C runs
    c.execute("SELECT count(*) FROM benchmark_runs WHERE session_id IS NOT NULL")
    p4c = c.fetchone()[0]
    assert p4c == 336

    # Session 1 and Session 2
    c.execute("SELECT count(*) FROM benchmark_runs WHERE session_id = 'session-repeatability-01'")
    s1 = c.fetchone()[0]
    assert s1 == 168

    c.execute("SELECT count(*) FROM benchmark_runs WHERE session_id = 'session-repeatability-02'")
    s2 = c.fetchone()[0]
    assert s2 == 168

    # Target counts (each must have exactly 48 executions across Phase 4C)
    targets = [
        ("Synthetic", None),
        ("Kodak", "kodak_test_kodim01_a56e27cb"),
        ("Kodak", "kodak_test_kodim02_4f4b74a7"),
        ("Kodak", "kodak_test_kodim03_e25ca1ff"),
        ("DIV2K", "div2k_valid_0806_36720ddd"),
        ("DIV2K", "div2k_valid_0834_4d2621a2"),
        ("DIV2K", "div2k_valid_0887_a0a893c9"),
    ]

    for cat, img_id in targets:
        if img_id is None:
            c.execute("SELECT count(*) FROM benchmark_runs WHERE session_id IS NOT NULL AND image_id IS NULL")
        else:
            c.execute("SELECT count(*) FROM benchmark_runs WHERE session_id IS NOT NULL AND image_id = ?", (img_id,))
        count = c.fetchone()[0]
        assert count == 48, f"Target {img_id} has {count} runs, expected 48"

    conn.close()


def test_rejection_of_conflicting_identifiers_in_database():
    """Verify that conflicting identifiers (kodim15, 0801, 0805, 0810) do not exist in the database."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    conflicting = ["kodim15", "0801", "0805", "0810"]
    for ident in conflicting:
        c.execute("SELECT count(*) FROM benchmark_runs WHERE image_id LIKE ?", (f"%{ident}%",))
        assert c.fetchone()[0] == 0, f"Found {ident} in benchmark_runs!"

        c.execute("SELECT count(*) FROM dataset_images WHERE image_id LIKE ? OR filename LIKE ?", (f"%{ident}%", f"%{ident}%"))
        assert c.fetchone()[0] == 0, f"Found {ident} in dataset_images!"

    conn.close()


def test_signoff_json_structure_and_qualification():
    """Verify that phase_4c_5_signoff.json contains all required schema fields and the mandatory qualification statement."""
    assert SIGNOFF_JSON_PATH.exists(), f"Missing {SIGNOFF_JSON_PATH}"
    data = json.loads(SIGNOFF_JSON_PATH.read_text(encoding="utf-8"))

    # Assessment qualification
    assessment = data["reproducibility_metadata_assessment"]
    assert assessment["mandatory_qualification_statement"] == EXPECTED_QUALIFICATION

    # Check criteria statuses
    criteria = assessment["criteria"]
    assert criteria["source_code_commit"]["status"] == "UNVERIFIED"
    assert criteria["compiler_version_and_flags"]["status"] == "PARTIALLY VERIFIED"
    assert criteria["opencl_device_and_driver_info"]["status"] == "PARTIALLY VERIFIED"
    assert criteria["dataset_image_sha256"]["status"] == "VERIFIED"
    assert criteria["benchmark_parameters"]["status"] == "VERIFIED"
    assert criteria["timing_boundaries"]["status"] == "VERIFIED"
    assert criteria["cpu_threading_configuration"]["status"] == "PARTIALLY VERIFIED"
    assert criteria["runtime_environment"]["status"] == "PARTIALLY VERIFIED"

    # Baseline approval
    assert data["baseline_suitability_decision"]["suitable_for_phase_5"] is True


def test_attribution_correction_artifacts():
    """Verify that PHASE_4C_4_ADDENDUM.md and PHASE_4C_5_FINAL_BASELINE_SIGNOFF.md properly document the correction."""
    assert ADDENDUM_MD_PATH.exists(), f"Missing {ADDENDUM_MD_PATH}"
    addendum_text = ADDENDUM_MD_PATH.read_text(encoding="utf-8")
    assert "Conversational Hallucination" in addendum_text or "conversational artifact" in addendum_text
    assert "user-supplied Phase 4C.1" in addendum_text or "user-supplied" in addendum_text
    assert "UNVERIFIED" in addendum_text

    assert SIGNOFF_MD_PATH.exists(), f"Missing {SIGNOFF_MD_PATH}"
    signoff_text = SIGNOFF_MD_PATH.read_text(encoding="utf-8")
    assert EXPECTED_QUALIFICATION in signoff_text
    assert "APPROVED" in signoff_text
