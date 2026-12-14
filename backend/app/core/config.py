"""
PixelForge application configuration.
"""


import os
from pathlib import Path


class Settings:
    """Project settings for PixelForge."""

    PROJECT_NAME: str = "PixelForge"
    VERSION: str = "0.1.0"

    # Directory Paths
    PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
    BACKEND_DIR: Path = Path(__file__).resolve().parents[2]
    DATABASE_PATH: Path = BACKEND_DIR / "pixelforge.db"
    DATABASE_URL: str = (
        os.environ.get("DATABASE_URL")
        or f"sqlite:///{DATABASE_PATH.as_posix()}"
    )
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]

    # Native CPU Engine Shared Library Path
    NATIVE_LIBRARY_PATH: Path = (
        Path(os.environ["PIXELFORGE_NATIVE_LIB"]).resolve()
        if "PIXELFORGE_NATIVE_LIB" in os.environ
        else (PROJECT_ROOT / "compute" / "cpu" / "build" / "libpixelforge_cpu.dll")
    )
    DATASETS_DIR: Path = (
        Path(os.environ["PIXELFORGE_DATASETS_DIR"]).resolve()
        if "PIXELFORGE_DATASETS_DIR" in os.environ
        else (PROJECT_ROOT / "datasets")
    )


settings = Settings()
