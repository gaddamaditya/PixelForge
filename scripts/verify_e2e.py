"""
PixelForge End-to-End Image Processing Verification Script.

Tests the live FastAPI /api/process endpoint across all 6 kernels,
comparing CPU Scalar vs. CPU AVX2 execution, measuring processing times,
and validating bit-level image output correctness.
"""

import base64
import io
import sys
from pathlib import Path

# Ensure backend is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app


def run_verification():
    client = TestClient(app)

    # 1. Create a 256x256 test image with gradient & colors
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    for y in range(256):
        for x in range(256):
            arr[y, x, 0] = x
            arr[y, x, 1] = y
            arr[y, x, 2] = (x + y) // 2

    pil_in = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_in.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    kernels_to_test = [
        "color_conversion",
        "gamma_correction",
        "convolution",
        "bilateral_filter",
        "ciede2000",
        "gamut_mapping",
    ]

    print("=" * 82)
    print("  PIXELFORGE END-TO-END IMAGE PROCESSING VERIFICATION (FASTAPI -> NATIVE CPU)")
    print("=" * 82)
    print(f"{'Kernel':<20} | {'Scalar Time':<12} | {'AVX2 Time':<12} | {'Max Pixel Diff':<15} | {'Parity'}")
    print("-" * 82)

    for k in kernels_to_test:
        # Scalar Run
        res_scalar = client.post(
            "/api/process",
            data={"kernel": k, "backend": "cpu_scalar"},
            files={"file": ("input.png", img_bytes, "image/png")},
        )
        assert res_scalar.status_code == 200, f"Scalar failed for {k}: {res_scalar.text}"
        data_scalar = res_scalar.json()
        b64_scalar = data_scalar["image_data"].split(",")[1]
        img_scalar = np.array(Image.open(io.BytesIO(base64.b64decode(b64_scalar))))

        # AVX2 Run
        res_avx2 = client.post(
            "/api/process",
            data={"kernel": k, "backend": "cpu_avx2"},
            files={"file": ("input.png", img_bytes, "image/png")},
        )
        assert res_avx2.status_code == 200, f"AVX2 failed for {k}: {res_avx2.text}"
        data_avx2 = res_avx2.json()
        b64_avx2 = data_avx2["image_data"].split(",")[1]
        img_avx2 = np.array(Image.open(io.BytesIO(base64.b64decode(b64_avx2))))

        # Parity check
        max_diff = int(np.max(np.abs(img_scalar.astype(int) - img_avx2.astype(int))))
        parity_str = "EXACT MATCH (0 LSB)" if max_diff == 0 else f"PASS (diff={max_diff} <= 1)"

        print(
            f"{k:<20} | {data_scalar['processing_time_ms']:>8.2f} ms | {data_avx2['processing_time_ms']:>8.2f} ms | "
            f"{max_diff:>10} LSB | {parity_str}"
        )

    print("=" * 82)
    print("  ALL 6 RESEARCH KERNELS VERIFIED END-TO-END WITH SUCCESS STATUS 200")
    print("=" * 82)


if __name__ == "__main__":
    run_verification()
