"""
Comprehensive tests for dataset management, recursive scanning, metadata extraction,
and archive import in PixelForge.
"""

import io
import zipfile
from pathlib import Path
from PIL import Image
import pytest

from app.models.models import DatasetImage
from app.services.dataset_service import (
    scan_dataset_directories,
    get_supported_datasets,
    get_dataset_images,
    get_dataset_image_by_id,
    load_dataset_image_as_rgb_array,
    import_dataset_archive_or_file,
)


def create_test_image(path: Path, width: int = 64, height: int = 48, color: tuple = (120, 60, 200), fmt: str = "PNG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=color)
    img.save(path, format=fmt)
    return path


def test_supported_datasets_provenance_and_empty_counts(db_session):
    """Verify get_supported_datasets returns scientific metadata and 0 counts when DB is empty."""
    datasets = get_supported_datasets(db_session)
    assert len(datasets) >= 4
    ids = [d.id for d in datasets]
    assert "DIV2K" in ids
    assert "Kodak" in ids
    assert "synthetic" in ids
    assert "imported" in ids

    div2k = next(d for d in datasets if d.id == "DIV2K")
    assert "DIV2K" in div2k.name
    assert div2k.total_images == 0


def test_dataset_scan_and_metadata_extraction(tmp_path, db_session, monkeypatch):
    """Test recursive directory scan, image metadata extraction (dimensions, format, sha256)."""
    # Create temporary dataset directory structure
    fake_datasets = tmp_path / "datasets"
    img1_path = create_test_image(fake_datasets / "original" / "DIV2K" / "DIV2K_valid_HR" / "0801.png", 100, 80)
    img2_path = create_test_image(fake_datasets / "original" / "kodak" / "kodim01.png", 64, 64)
    img3_path = create_test_image(fake_datasets / "synthetic" / "patterns" / "checkerboard.png", 32, 32)

    # Monkeypatch DATASETS_DIR
    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    summary = scan_dataset_directories(db_session, fake_datasets)
    assert summary.scanned_files == 3
    assert summary.corrupted_files == 0

    # Verify database persistence of scanned images
    div2k_img = db_session.query(DatasetImage).filter(DatasetImage.filename == "0801.png").first()
    assert div2k_img is not None
    assert div2k_img.dataset_name == "DIV2K"
    assert div2k_img.filename == "0801.png"
    assert div2k_img.width == 100
    assert div2k_img.height == 80
    assert div2k_img.channels == 3
    assert div2k_img.split == "valid"
    assert len(div2k_img.sha256) == 64

    # Verify duplicate rescan updates without error
    rescan_summary = scan_dataset_directories(db_session, fake_datasets)
    assert rescan_summary.scanned_files == 3
    assert rescan_summary.updated_images == 3


def test_corrupted_image_handling(tmp_path, db_session, monkeypatch):
    """Verify that corrupt or invalid image files are safely identified and skipped without crashing."""
    fake_datasets = tmp_path / "datasets"
    corrupt_file = fake_datasets / "imported" / "corrupt_image.png"
    corrupt_file.parent.mkdir(parents=True, exist_ok=True)
    corrupt_file.write_bytes(b"NOT_A_VALID_PNG_OR_IMAGE_DATA_AT_ALL")

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    summary = scan_dataset_directories(db_session, fake_datasets)
    assert summary.scanned_files == 1
    assert summary.corrupted_files == 1

    # Corrupted image should safely be excluded from dataset images table
    corrupt_rec = db_session.query(DatasetImage).filter(DatasetImage.filename == "corrupt_image.png").first()
    assert corrupt_rec is None


def test_zip_slip_rejection(tmp_path, db_session, monkeypatch):
    """Verify that malicious ZIP archives attempting path traversal (Zip Slip) are rejected."""
    fake_datasets = tmp_path / "datasets"
    fake_datasets.mkdir(parents=True, exist_ok=True)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    # Create a malicious zip in memory with ../../evil.txt
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        zf.writestr("../../evil_escape.png", b"EVIL")
    zip_bytes = zip_buffer.getvalue()

    with pytest.raises(ValueError, match="Zip Slip"):
        import_dataset_archive_or_file(db_session, "malicious.zip", zip_bytes, custom_datasets_dir=fake_datasets)


def test_safe_zip_archive_import(tmp_path, db_session, monkeypatch):
    """Verify valid zip archive extraction into imported dataset."""
    fake_datasets = tmp_path / "datasets"
    fake_datasets.mkdir(parents=True, exist_ok=True)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    # Create valid zip containing two PNGs
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        img_io1 = io.BytesIO()
        Image.new("RGB", (40, 40), color="blue").save(img_io1, "PNG")
        zf.writestr("test1.png", img_io1.getvalue())

        img_io2 = io.BytesIO()
        Image.new("RGB", (50, 50), color="red").save(img_io2, "PNG")
        zf.writestr("subfolder/test2.png", img_io2.getvalue())

    result = import_dataset_archive_or_file(
        db_session, "valid_bundle.zip", zip_buffer.getvalue(), custom_datasets_dir=fake_datasets
    )
    assert result.imported_count == 2

    # Images should be scanned into the database
    imported_imgs = db_session.query(DatasetImage).filter(DatasetImage.dataset_name == "imported").all()
    assert len(imported_imgs) == 2


def test_dataset_images_query_and_filtering(tmp_path, db_session, monkeypatch):
    """Test get_dataset_images with filtering by dataset, format, and dimension."""
    fake_datasets = tmp_path / "datasets"
    create_test_image(fake_datasets / "original" / "DIV2K" / "DIV2K_train_HR" / "train1.png", 200, 150)
    create_test_image(fake_datasets / "original" / "DIV2K" / "DIV2K_train_HR" / "train2.png", 300, 200)
    create_test_image(fake_datasets / "original" / "DIV2K" / "DIV2K_valid_HR" / "val1.png", 100, 100)
    create_test_image(fake_datasets / "original" / "kodak" / "kodim01.png", 50, 50)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)
    scan_dataset_directories(db_session, fake_datasets)

    # Filter by dataset
    div_imgs, total_div = get_dataset_images(db_session, dataset_name="DIV2K")
    assert total_div == 3

    # Filter by split
    train_imgs, total_train = get_dataset_images(db_session, dataset_name="DIV2K", split="train")
    assert total_train == 2

    # Filter by min width
    large_imgs, total_large = get_dataset_images(db_session, min_width=150)
    assert total_large == 2


def test_load_dataset_image_as_rgb_array(tmp_path, db_session, monkeypatch):
    """Test loading real dataset image converts correctly to contiguous uint8 numpy array."""
    fake_datasets = tmp_path / "datasets"
    img_path = create_test_image(fake_datasets / "original" / "kodak" / "kodim05.png", 80, 60, color=(255, 128, 0))

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)
    scan_dataset_directories(db_session, fake_datasets)

    db_img = db_session.query(DatasetImage).filter(DatasetImage.filename == "kodim05.png").first()
    assert db_img is not None

    arr = load_dataset_image_as_rgb_array(db_img)
    assert arr.shape == (60, 80, 3)
    assert arr.dtype.name == "uint8"
    assert arr.flags.c_contiguous
    assert (arr[0, 0] == [255, 128, 0]).all()


def test_dataset_api_endpoints(client, tmp_path, monkeypatch):
    """Test REST endpoints: GET /api/datasets, GET /api/datasets/images, POST /api/datasets/scan."""
    fake_datasets = tmp_path / "datasets"
    create_test_image(fake_datasets / "original" / "kodak" / "kodim99_unique.png", 768, 512)

    import app.services.dataset_service as ds
    monkeypatch.setattr(ds, "DATASETS_DIR", fake_datasets)

    # Scan endpoint
    scan_res = client.post("/api/datasets/scan")
    assert scan_res.status_code == 200
    scan_data = scan_res.json()
    assert scan_data["scanned_files"] >= 1

    # Catalog endpoint
    cat_res = client.get("/api/datasets")
    assert cat_res.status_code == 200
    datasets = cat_res.json()["datasets"]
    kodak = next(d for d in datasets if d["id"] == "Kodak")
    assert kodak["total_images"] >= 1

    # Images list endpoint
    img_res = client.get("/api/datasets/images?dataset_name=Kodak")
    assert img_res.status_code == 200
    items = img_res.json()["items"]
    assert len(items) >= 1
    kodim = next(it for it in items if it["filename"] == "kodim99_unique.png")
    img_id = kodim["image_id"]

    # Single image endpoint
    single_res = client.get(f"/api/datasets/images/{img_id}")
    assert single_res.status_code == 200
    assert single_res.json()["width"] == 768
