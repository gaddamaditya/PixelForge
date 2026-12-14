"""
Integration tests for the POST /api/process endpoint.

Tests:
  1. Image processing dispatch for all 6 kernels:
     - color_conversion
     - gamma_correction
     - convolution (gaussian and sharpen)
     - bilateral_filter
     - ciede2000 (single image and two-image comparison)
     - gamut_mapping (clip and chroma_compression)
  2. Backend selection: cpu_scalar and cpu_avx2.
  3. Proper metadata serialization and base64 PNG data URL generation.
  4. Robust HTTP 400/422 error handling for invalid kernels, parameters, and payloads.
"""

import io
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image


def _create_test_image_bytes(width: int = 32, height: int = 32, color=(128, 64, 200)) -> bytes:
    """Helper to generate in-memory PNG bytes for testing."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── 1. Kernel Dispatch Tests ─────────────────────────────────────────────────


def test_process_color_conversion(client: TestClient):
    """POST /api/process converts RGB to 1-channel Grayscale."""
    img_bytes = _create_test_image_bytes(40, 30)

    response = client.post(
        "/api/process",
        data={"kernel": "color_conversion", "backend": "cpu_scalar"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["kernel"] == "color_conversion"
    assert data["backend"] == "cpu_scalar"
    assert data["input_width"] == 40
    assert data["input_height"] == 30
    assert data["output_channels"] == 1
    assert data["processing_time_ms"] >= 0.0
    assert data["image_data"].startswith("data:image/png;base64,")


def test_process_color_conversion_avx2(client: TestClient):
    """POST /api/process executes with cpu_avx2 backend."""
    img_bytes = _create_test_image_bytes(64, 64)

    response = client.post(
        "/api/process",
        data={"kernel": "color_conversion", "backend": "cpu_avx2"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["backend"] == "cpu_avx2"
    assert data["output_width"] == 64
    assert data["output_height"] == 64


def test_process_gamma_correction(client: TestClient):
    """POST /api/process applies gamma correction with configurable exponent."""
    img_bytes = _create_test_image_bytes(32, 32)

    response = client.post(
        "/api/process",
        data={"kernel": "gamma_correction", "backend": "cpu_scalar", "gamma": "1.8"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["kernel"] == "gamma_correction"
    assert data["output_channels"] == 3


def test_process_convolution_gaussian_and_sharpen(client: TestClient):
    """POST /api/process applies Gaussian blur and unsharp masking."""
    img_bytes = _create_test_image_bytes(32, 32)

    # Gaussian blur
    res_gauss = client.post(
        "/api/process",
        data={
            "kernel": "convolution",
            "backend": "cpu_scalar",
            "filter_type": "gaussian",
            "kernel_size": "5",
            "sigma": "1.5",
        },
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert res_gauss.status_code == 200
    assert res_gauss.json()["output_channels"] == 3

    # Sharpen
    res_sharp = client.post(
        "/api/process",
        data={
            "kernel": "convolution",
            "backend": "cpu_scalar",
            "filter_type": "sharpen",
        },
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert res_sharp.status_code == 200
    assert res_sharp.json()["output_channels"] == 3


def test_process_bilateral_filter(client: TestClient):
    """POST /api/process applies bilateral filtering."""
    img_bytes = _create_test_image_bytes(24, 24)

    response = client.post(
        "/api/process",
        data={
            "kernel": "bilateral_filter",
            "backend": "cpu_scalar",
            "kernel_size": "5",
            "sigma_spatial": "2.5",
            "sigma_range": "0.15",
        },
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["kernel"] == "bilateral_filter"
    assert data["output_width"] == 24


def test_process_ciede2000_single_and_two_images(client: TestClient):
    """POST /api/process evaluates CIEDE2000 perceptual difference and heat map."""
    img1_bytes = _create_test_image_bytes(32, 32, color=(200, 50, 50))
    img2_bytes = _create_test_image_bytes(32, 32, color=(50, 200, 50))

    # Two-image comparison
    res_two = client.post(
        "/api/process",
        data={"kernel": "ciede2000", "backend": "cpu_scalar"},
        files={
            "file": ("test1.png", img1_bytes, "image/png"),
            "reference_file": ("test2.png", img2_bytes, "image/png"),
        },
    )
    assert res_two.status_code == 200
    data = res_two.json()
    assert data["kernel"] == "ciede2000"
    assert "mean_delta_e" in data["metrics"]
    assert data["metrics"]["mean_delta_e"] > 0.0

    # Single-image auto comparison
    res_single = client.post(
        "/api/process",
        data={"kernel": "ciede2000", "backend": "cpu_scalar"},
        files={"file": ("test1.png", img1_bytes, "image/png")},
    )
    assert res_single.status_code == 200
    assert "mean_delta_e" in res_single.json()["metrics"]


def test_process_gamut_mapping(client: TestClient):
    """POST /api/process applies sRGB gamut mapping."""
    img_bytes = _create_test_image_bytes(32, 32)

    # Method: clip
    res_clip = client.post(
        "/api/process",
        data={"kernel": "gamut_mapping", "backend": "cpu_scalar", "method": "clip"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert res_clip.status_code == 200

    # Method: chroma_compression
    res_comp = client.post(
        "/api/process",
        data={"kernel": "gamut_mapping", "backend": "cpu_scalar", "method": "chroma_compression"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert res_comp.status_code == 200


# ── 2. Error Handling & Validation Tests ─────────────────────────────────────


def test_process_invalid_kernel_id(client: TestClient):
    """Unknown kernel identifier returns HTTP 400 Bad Request."""
    img_bytes = _create_test_image_bytes(16, 16)

    response = client.post(
        "/api/process",
        data={"kernel": "quantum_teleportation", "backend": "cpu_scalar"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert response.status_code == 400
    assert "Unknown kernel" in response.json()["detail"]


def test_process_invalid_backend(client: TestClient):
    """Unsupported backend returns HTTP 400 Bad Request."""
    img_bytes = _create_test_image_bytes(16, 16)

    response = client.post(
        "/api/process",
        data={"kernel": "color_conversion", "backend": "tpu_v4"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert response.status_code == 400
    assert "Unsupported backend mode" in response.json()["detail"]


def test_process_invalid_parameters(client: TestClient):
    """Invalid parameter values (even kernel size, negative gamma) return HTTP 400."""
    img_bytes = _create_test_image_bytes(16, 16)

    # Negative gamma
    res_gamma = client.post(
        "/api/process",
        data={"kernel": "gamma_correction", "backend": "cpu_scalar", "gamma": "-2.0"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert res_gamma.status_code == 400

    # Even kernel size
    res_even = client.post(
        "/api/process",
        data={"kernel": "convolution", "backend": "cpu_scalar", "kernel_size": "4"},
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert res_even.status_code == 400


def test_process_corrupted_image(client: TestClient):
    """Corrupted / unreadable image bytes return HTTP 400 Bad Request."""
    garbage_bytes = b"NOT_A_VALID_IMAGE_DATA_12345"

    response = client.post(
        "/api/process",
        data={"kernel": "color_conversion", "backend": "cpu_scalar"},
        files={"file": ("corrupt.png", garbage_bytes, "image/png")},
    )
    assert response.status_code == 400
    assert "Failed to decode input image" in response.json()["detail"]


def test_process_missing_file_payload(client: TestClient):
    """Missing file payload returns HTTP 422 Unprocessable Entity."""
    response = client.post(
        "/api/process",
        data={"kernel": "color_conversion", "backend": "cpu_scalar"},
    )
    assert response.status_code == 422
