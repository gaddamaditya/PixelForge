"""
PixelForge Dataset Management and Scanning Service.

Handles:
  - Discovery and recursive scanning of dataset directories (DIV2K, Kodak, synthetic, imported).
  - Robust metadata extraction (resolution, channels, format, file size, SHA-256).
  - Validation of actual image decoding via Pillow.
  - Graceful handling and isolation of corrupted files.
  - Safe import and archive extraction with Zip-Slip path traversal prevention.
  - Accurate, un-fabricated dataset provenance and image statistics.
"""

import hashlib
import io
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import func
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from app.core.config import settings
from app.models.models import DatasetImage
from app.schemas.schemas import (
    DatasetImageSchema,
    DatasetImportResponse,
    DatasetInfo,
    DatasetScanResponse,
    DatasetSplitInfo,
)

# Root datasets directory (configurable / monkeypatchable in tests)
DATASETS_DIR: Path = settings.DATASETS_DIR

# Supported image file extensions
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Dataset Catalogs & Research Provenance
DATASET_METADATA_CATALOG: dict[str, dict[str, Any]] = {
    "DIV2K": {
        "id": "DIV2K",
        "name": "DIV2K — Diverse 2K Resolution Dataset",
        "description": "800 Training, 100 Validation, and 100 Test high-resolution 2K natural RGB images for image processing and super-resolution research.",
        "provenance": "CVL ETH Zurich (Agustsson & Timofte, NTIRE 2017). Diverse real-world scenes with varied spatial frequencies.",
        "source_url": "https://data.vision.ee.ethz.ch/cvl/DIV2K/",
        "license": "Non-commercial educational/research use",
        "expected_subdirs": ["DIV2K_train_HR", "DIV2K_valid_HR", "DIV2K_test_HR"],
    },
    "Kodak": {
        "id": "Kodak",
        "name": "Kodak Lossless True Color Image Suite",
        "description": "Standard benchmark suite of 24 uncompressed true-color 768x512 images widely used in image processing evaluation.",
        "provenance": "Eastman Kodak Company (1991). High dynamic range photographic scans.",
        "source_url": "http://r0k.us/graphics/kodak/",
        "license": "Public Domain / Research Benchmark Standard",
        "expected_subdirs": [],
    },
    "synthetic": {
        "id": "synthetic",
        "name": "Synthetic Test Patterns",
        "description": "Algorithmically generated trigonometric and luminance wave patterns for reproducible SIMD vectorization benchmarking.",
        "provenance": "Generated deterministically via PixelForge synthetic image engine (seed=42).",
        "source_url": None,
        "license": "PixelForge Builtin (MIT)",
        "expected_subdirs": [],
    },
    "imported": {
        "id": "imported",
        "name": "User Imported Images",
        "description": "Locally uploaded images and custom evaluation archives.",
        "provenance": "Custom user-provided image data.",
        "source_url": None,
        "license": "User Defined",
        "expected_subdirs": [],
    },
}


def get_datasets_root(custom_dir: Path | None = None) -> Path:
    """Return the resolved root directory for datasets."""
    root = (custom_dir or DATASETS_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def calculate_file_sha256(file_path: Path) -> str:
    """Calculate SHA-256 checksum of a file in chunks to minimize memory usage."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def derive_dataset_and_split(rel_path: Path) -> tuple[str, str | None]:
    """
    Derive dataset name and split from directory hierarchy.
    Examples:
      original/DIV2K/DIV2K_train_HR/0001.png -> ('DIV2K', 'train')
      original/DIV2K/DIV2K_valid_HR/0801.png -> ('DIV2K', 'valid')
      original/DIV2K/DIV2K_test_HR/0901.png  -> ('DIV2K', 'test')
      original/Kodak/kodim01.png             -> ('Kodak', 'test')
      synthetic/test_512.png                 -> ('synthetic', 'synthetic')
      imported/custom_photo.jpg              -> ('imported', 'imported')
    """
    dir_parts = [p.lower() for p in rel_path.parent.parts]
    str_dir = str(rel_path.parent).lower().replace("\\", "/")

    if "imported" in dir_parts or "imported" in str_dir:
        return "imported", "imported"

    if "div2k" in dir_parts or "div2k" in str_dir:
        dataset = "DIV2K"
        if "train" in str_dir:
            split = "train"
        elif "valid" in str_dir:
            split = "valid"
        elif "test" in str_dir:
            split = "test"
        else:
            split = "train"
        return dataset, split

    if "kodak" in dir_parts or "kodak" in str_dir:
        return "Kodak", "test"

    if "synthetic" in dir_parts or "synthetic" in str_dir:
        return "synthetic", "synthetic"

    return "imported", "imported"


def generate_stable_image_id(dataset: str, split: str | None, filename: str, sha256_hash: str) -> str:
    """Generate a stable, human-readable identifier for an image."""
    stem = Path(filename).stem
    # Clean stem of special characters
    clean_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in stem)
    split_tag = f"_{split}" if split else ""
    return f"{dataset.lower()}{split_tag}_{clean_stem}_{sha256_hash[:8]}"


def scan_dataset_directories(
    db: Session, custom_datasets_dir: Path | None = None
) -> DatasetScanResponse:
    """
    Recursively scan datasets directory, validate decodability, extract metadata,
    and persist into the SQLite database.
    """
    start_time = time.perf_counter()
    datasets_root = get_datasets_root(custom_datasets_dir)

    scanned_files = 0
    new_images = 0
    updated_images = 0
    corrupted_files = 0
    skipped_files = 0

    # Ensure required subdirectories exist
    for sub in [
        datasets_root / "original" / "DIV2K" / "DIV2K_train_HR",
        datasets_root / "original" / "DIV2K" / "DIV2K_valid_HR",
        datasets_root / "original" / "DIV2K" / "DIV2K_test_HR",
        datasets_root / "original" / "Kodak",
        datasets_root / "imported",
        datasets_root / "synthetic",
        datasets_root / "metadata",
    ]:
        sub.mkdir(parents=True, exist_ok=True)

    # Recursive scan
    for root_dir, _, filenames in os.walk(datasets_root):
        for fname in filenames:
            file_path = Path(root_dir) / fname
            # Skip hidden files and gitkeep
            if fname.startswith(".") or fname == ".gitkeep":
                continue

            ext = file_path.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                skipped_files += 1
                continue

            scanned_files += 1
            rel_path = file_path.relative_to(datasets_root)
            norm_rel_path = str(rel_path).replace("\\", "/")

            # Calculate SHA256 and validate decodability
            try:
                file_size = file_path.stat().st_size
                sha256_val = calculate_file_sha256(file_path)

                # Open with PIL to extract exact dimensions, channels, mode, format
                with Image.open(file_path) as img:
                    img.verify()  # Verify integrity without decoding entire raster yet

                # Re-open after verify() to inspect mode and size safely
                with Image.open(file_path) as img:
                    width, height = img.size
                    mode = img.mode or "RGB"
                    img_format = (img.format or ext.lstrip(".").upper())
                    channels = len(img.getbands()) if hasattr(img, "getbands") else 3

                dataset_name, split = derive_dataset_and_split(rel_path)
                stable_id = generate_stable_image_id(dataset_name, split, fname, sha256_val)

                # Check if existing record exists by sha256 or relative_path
                existing = (
                    db.query(DatasetImage)
                    .filter((DatasetImage.sha256 == sha256_val) | (DatasetImage.relative_path == norm_rel_path))
                    .first()
                )

                if existing:
                    existing.filename = fname
                    existing.relative_path = norm_rel_path
                    existing.width = width
                    existing.height = height
                    existing.channels = channels
                    existing.image_mode = mode
                    existing.file_format = img_format
                    existing.file_size_bytes = file_size
                    existing.is_corrupted = 0
                    updated_images += 1
                else:
                    new_record = DatasetImage(
                        image_id=stable_id,
                        dataset_name=dataset_name,
                        split=split,
                        filename=fname,
                        relative_path=norm_rel_path,
                        width=width,
                        height=height,
                        channels=channels,
                        image_mode=mode,
                        file_format=img_format,
                        file_size_bytes=file_size,
                        sha256=sha256_val,
                        is_corrupted=0,
                        imported_at=datetime.utcnow(),
                    )
                    db.add(new_record)
                    new_images += 1

            except Exception:
                # Corrupted or unreadable image file
                corrupted_files += 1
                continue

    db.commit()
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return DatasetScanResponse(
        status="success",
        scanned_files=scanned_files,
        new_images=new_images,
        updated_images=updated_images,
        corrupted_files=corrupted_files,
        skipped_files=skipped_files,
        duration_ms=round(elapsed_ms, 2),
        message=f"Scanned {scanned_files} files: {new_images} new, {updated_images} updated, {corrupted_files} corrupted.",
    )


def get_supported_datasets(db: Session) -> list[DatasetInfo]:
    """Retrieve summary of all supported datasets with real database-backed image counts."""
    # Group image counts and size by dataset_name and split
    stats = (
        db.query(
            DatasetImage.dataset_name,
            DatasetImage.split,
            func.count(DatasetImage.id).label("count"),
            func.sum(DatasetImage.file_size_bytes).label("total_size"),
        )
        .filter(DatasetImage.is_corrupted == 0)
        .group_by(DatasetImage.dataset_name, DatasetImage.split)
        .all()
    )

    dataset_map: dict[str, dict[str, Any]] = {}
    for d_name, d_meta in DATASET_METADATA_CATALOG.items():
        dataset_map[d_name] = {
            "id": d_meta["id"],
            "name": d_meta["name"],
            "description": d_meta["description"],
            "provenance": d_meta["provenance"],
            "source_url": d_meta["source_url"],
            "license": d_meta["license"],
            "total_images": 0,
            "splits": {},
            "total_size": 0,
            "formats": set(),
        }

    # Query distinct formats per dataset
    formats_query = (
        db.query(DatasetImage.dataset_name, DatasetImage.file_format)
        .filter(DatasetImage.is_corrupted == 0)
        .distinct()
        .all()
    )
    for d_name, fmt in formats_query:
        if d_name in dataset_map and fmt:
            dataset_map[d_name]["formats"].add(fmt.upper())

    # Populate stats
    for d_name, split, cnt, size_bytes in stats:
        if d_name not in dataset_map:
            dataset_map[d_name] = {
                "id": d_name,
                "name": d_name.title(),
                "description": f"Imported dataset: {d_name}",
                "provenance": "User imported",
                "source_url": None,
                "license": "Custom",
                "total_images": 0,
                "splits": {},
                "total_size": 0,
                "formats": set(),
            }
        dataset_map[d_name]["total_images"] += cnt or 0
        dataset_map[d_name]["total_size"] += size_bytes or 0
        if split:
            dataset_map[d_name]["splits"][split] = cnt or 0

    results: list[DatasetInfo] = []
    for d_name, data in dataset_map.items():
        total_img = data["total_images"]
        if total_img == 0:
            status_label = "Empty"
        elif d_name == "DIV2K" and total_img < 800:
            status_label = "Partially Imported"
        else:
            status_label = "Available"

        split_list = [
            DatasetSplitInfo(split=s, count=c) for s, c in sorted(data["splits"].items())
        ]

        results.append(
            DatasetInfo(
                id=data["id"],
                name=data["name"],
                description=data["description"],
                provenance=data["provenance"],
                source_url=data["source_url"],
                license=data["license"],
                total_images=total_img,
                splits=split_list,
                total_size_bytes=data["total_size"],
                formats=sorted(data["formats"]),
                status=status_label,
            )
        )

    return results


def get_dataset_images(
    db: Session,
    dataset_name: str | None = None,
    split: str | None = None,
    min_width: int | None = None,
    max_width: int | None = None,
    min_height: int | None = None,
    max_height: int | None = None,
    file_format: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[DatasetImage], int]:
    """Retrieve paginated and filtered dataset image records."""
    query = db.query(DatasetImage).filter(DatasetImage.is_corrupted == 0)

    if dataset_name:
        query = query.filter(DatasetImage.dataset_name.ilike(dataset_name))
    if split:
        query = query.filter(DatasetImage.split.ilike(split))
    if min_width is not None:
        query = query.filter(DatasetImage.width >= min_width)
    if max_width is not None:
        query = query.filter(DatasetImage.width <= max_width)
    if min_height is not None:
        query = query.filter(DatasetImage.height >= min_height)
    if max_height is not None:
        query = query.filter(DatasetImage.height <= max_height)
    if file_format:
        query = query.filter(DatasetImage.file_format.ilike(file_format))

    total = query.count()
    items = (
        query.order_by(DatasetImage.dataset_name.asc(), DatasetImage.id.asc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return items, total


def get_dataset_image_by_id(db: Session, image_id: str) -> DatasetImage | None:
    """Retrieve a single image metadata record by stable image_id."""
    return db.query(DatasetImage).filter(DatasetImage.image_id == image_id).first()


def load_dataset_image_as_rgb_array(
    image_record: DatasetImage, custom_datasets_dir: Path | None = None
) -> np.ndarray:
    """
    Load an image from disk using Pillow, convert strictly to standard 24-bit sRGB,
    and return as a contiguous C-layout NumPy array (H, W, 3).
    """
    datasets_root = get_datasets_root(custom_datasets_dir)
    full_path = (datasets_root / image_record.relative_path).resolve()

    # Safety check: ensure file path remains inside datasets root
    if not str(full_path).startswith(str(datasets_root)):
        raise ValueError(f"Security error: path traversal detected for {image_record.relative_path}")

    if not full_path.exists() or not full_path.is_file():
        raise FileNotFoundError(f"Dataset image file not found: {image_record.relative_path}")

    with Image.open(full_path) as pil_img:
        # Convert to standard 3-channel RGB
        rgb_img = pil_img.convert("RGB")
        arr = np.ascontiguousarray(np.array(rgb_img, dtype=np.uint8))
        return arr


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent directory traversal and remove unsafe characters."""
    base_name = Path(filename).name
    safe_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
    cleaned = "".join(c if c in safe_chars else "_" for c in base_name).lstrip(".")
    ext = Path(filename).suffix.lower()
    if not cleaned:
        cleaned = f"imported_img_{int(time.time())}{ext}"
    elif not cleaned.lower().endswith(ext):
        cleaned = f"{cleaned}{ext}"
    return cleaned


def validate_image_bytes(file_bytes: bytes, filename: str) -> tuple[int, int, int, str]:
    """Validate that the bytes represent a valid decodable image and return (width, height, channels, format)."""
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            width, height = img.size
            channels = len(img.getbands()) if hasattr(img, "getbands") else 3
            fmt = img.format or Path(filename).suffix.lstrip(".").upper()
            return width, height, channels, fmt
    except Exception as e:
        raise ValueError(f"Corrupted or non-decodable image file '{filename}': {e}")


def import_multiple_dataset_files(
    db: Session,
    file_items: list[tuple[str, bytes]],
    target_dataset: str = "imported",
    target_split: str | None = None,
    custom_datasets_dir: Path | None = None,
) -> DatasetImportResponse:
    """
    Safely import multiple image files or archives with decodability validation,
    Zip-Slip prevention, duplicate detection, and filename sanitization.
    """
    datasets_root = get_datasets_root(custom_datasets_dir)
    dest_dir = datasets_root / ("imported" if target_dataset == "imported" else f"original/{target_dataset}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    imported_count = 0
    skipped_count = 0
    duplicate_count = 0
    corrupted_count = 0
    imported_schemas: list[DatasetImageSchema] = []

    for orig_filename, file_bytes in file_items:
        if not file_bytes:
            skipped_count += 1
            continue

        ext = Path(orig_filename).suffix.lower()

        if ext == ".zip":
            try:
                with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        # Prevent Zip-Slip traversal
                        target_path = (dest_dir / member.filename).resolve()
                        if not str(target_path).startswith(str(dest_dir.resolve())):
                            raise ValueError(f"Unsafe archive member '{member.filename}' violates path boundaries.")

                        m_ext = Path(member.filename).suffix.lower()
                        if m_ext not in SUPPORTED_EXTENSIONS:
                            skipped_count += 1
                            continue

                        member_bytes = zf.read(member)
                        m_sha = hashlib.sha256(member_bytes).hexdigest()
                        existing = db.query(DatasetImage).filter(DatasetImage.sha256 == m_sha).first()
                        if existing:
                            duplicate_count += 1
                            imported_schemas.append(DatasetImageSchema.model_validate(existing))
                            continue

                        try:
                            validate_image_bytes(member_bytes, member.filename)
                        except Exception:
                            corrupted_count += 1
                            continue

                        target_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(target_path, "wb") as f:
                            f.write(member_bytes)
                        imported_count += 1
            except zipfile.BadZipFile:
                corrupted_count += 1
        elif ext in SUPPORTED_EXTENSIONS:
            # Single image file
            file_sha = hashlib.sha256(file_bytes).hexdigest()
            existing = db.query(DatasetImage).filter(DatasetImage.sha256 == file_sha).first()
            if existing:
                duplicate_count += 1
                imported_schemas.append(DatasetImageSchema.model_validate(existing))
                continue

            try:
                validate_image_bytes(file_bytes, orig_filename)
            except Exception:
                corrupted_count += 1
                continue

            safe_name = sanitize_filename(orig_filename)
            target_path = dest_dir / safe_name
            if target_path.exists():
                stem = target_path.stem
                target_path = dest_dir / f"{stem}_{int(time.time())}{ext}"

            with open(target_path, "wb") as f:
                f.write(file_bytes)
            imported_count += 1
        else:
            skipped_count += 1

    # Ingest newly written files into SQLite
    if imported_count > 0:
        scan_dataset_directories(db, custom_datasets_dir=datasets_root)

        # Retrieve freshly scanned records
        new_items = (
            db.query(DatasetImage)
            .order_by(DatasetImage.imported_at.desc())
            .limit(imported_count)
            .all()
        )
        for item in reversed(new_items):
            imported_schemas.append(DatasetImageSchema.model_validate(item))

    msg_parts = []
    if imported_count > 0:
        msg_parts.append(f"Successfully imported {imported_count} image(s).")
    if duplicate_count > 0:
        msg_parts.append(f"{duplicate_count} duplicate image(s) recognized.")
    if skipped_count > 0:
        msg_parts.append(f"{skipped_count} unsupported file(s) skipped.")
    if corrupted_count > 0:
        msg_parts.append(f"{corrupted_count} corrupted file(s) rejected.")

    message = " ".join(msg_parts) if msg_parts else "No valid images processed."
    status_str = "success" if imported_count > 0 or duplicate_count > 0 else "error"

    return DatasetImportResponse(
        status=status_str,
        imported_count=imported_count,
        skipped_count=skipped_count,
        corrupted_count=corrupted_count,
        duplicate_count=duplicate_count,
        imported_images=imported_schemas,
        message=message,
    )


def import_dataset_archive_or_file(
    db: Session,
    upload_filename: str,
    file_bytes: bytes,
    target_dataset: str = "imported",
    target_split: str | None = None,
    custom_datasets_dir: Path | None = None,
) -> DatasetImportResponse:
    """Wrapper calling import_multiple_dataset_files for backward compatibility."""
    return import_multiple_dataset_files(
        db=db,
        file_items=[(upload_filename, file_bytes)],
        target_dataset=target_dataset,
        target_split=target_split,
        custom_datasets_dir=custom_datasets_dir,
    )


def delete_user_imported_image(
    db: Session,
    image_id: str,
    custom_datasets_dir: Path | None = None,
) -> dict:
    """
    Safely delete a user-imported image from SQLite and disk.
    Protected research datasets (DIV2K, Kodak, synthetic) are strictly prohibited from deletion.
    """
    img = db.query(DatasetImage).filter(DatasetImage.image_id == image_id).first()
    if not img:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset image '{image_id}' not found.",
        )

    # Strictly protect original research datasets
    if img.dataset_name in ("DIV2K", "Kodak", "synthetic") or img.dataset_name != "imported":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Protected research image '{img.filename}' ({img.dataset_name}) cannot be deleted. Only user-imported images can be removed.",
        )

    datasets_root = get_datasets_root(custom_datasets_dir)
    file_path = (datasets_root / img.relative_path).resolve()

    # Boundary check: ensure the file is strictly within datasets/imported
    imported_dir = (datasets_root / "imported").resolve()
    if str(file_path).startswith(str(imported_dir)) and file_path.exists():
        try:
            file_path.unlink()
        except OSError:
            pass

    deleted_filename = img.filename
    db.delete(img)
    db.commit()

    return {
        "status": "success",
        "message": f"User-imported image '{deleted_filename}' successfully removed.",
        "deleted_image_id": image_id,
    }

