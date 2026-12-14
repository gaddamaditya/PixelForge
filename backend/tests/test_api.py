"""
API integration tests for PixelForge backend endpoints.
"""

from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient):
    """GET /api/health returns healthy status and active database connectivity."""
    response = client.get("/api/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["database"] == "connected"
    assert "version" in data
    assert isinstance(data["version"], str)


def test_project_endpoint(client: TestClient):
    """GET /api/project returns project metadata and architecture specifications."""
    response = client.get("/api/project")
    assert response.status_code == 200

    data = response.json()
    assert data["name"] == "PixelForge"
    assert "version" in data
    assert "description" in data
    assert isinstance(data["description"], str)
    assert len(data["description"]) > 0
    assert "phase" in data

    backends = data["architecture_backends"]
    assert "CPU (C++/OpenMP/AVX2)" in backends
    assert "Intel GPU (OpenCL)" in backends
    assert "NVIDIA GPU (CUDA)" in backends


def test_kernels_catalogue_endpoint(client: TestClient):
    """
    GET /api/kernels returns the six standardized image-processing kernels
    with truthful descriptions and granular per-layer implementation statuses.
    """
    response = client.get("/api/kernels")
    assert response.status_code == 200

    data = response.json()
    assert data["total"] == 6
    kernels = {k["id"]: k for k in data["kernels"]}
    assert len(kernels) == 6

    expected_ids = {
        "color_conversion",
        "gamma_correction",
        "convolution",
        "bilateral_filter",
        "ciede2000",
        "gamut_mapping",
    }
    assert set(kernels.keys()) == expected_ids

    # 1. Native CPU implemented and tested kernels
    for k_id in ["color_conversion", "gamma_correction", "convolution", "bilateral_filter"]:
        k = kernels[k_id]
        assert k["native_cpu_status"] == "implemented_tested"
        assert k["api_integration_status"] == "pending"
        assert k["ui_status"] == "pending"
        assert k["opencl_status"] in ("pending", "implemented_tested")
        assert k["cuda_status"] == "pending"

    # 2. Planned kernels (all layers marked planned unless OpenCL active)
    for k_id in ["ciede2000", "gamut_mapping"]:
        k = kernels[k_id]
        assert k["native_cpu_status"] == "planned"
        assert k["api_integration_status"] == "planned"
        assert k["ui_status"] == "planned"
        assert k["opencl_status"] in ("planned", "implemented_tested")
        assert k["cuda_status"] == "planned"

    # 3. Truthful Kernel Descriptions
    cc_desc = kernels["color_conversion"]["description"]
    assert "Grayscale" in cc_desc and "RGB" in cc_desc
    assert "HSV" not in cc_desc
    assert "LAB" not in cc_desc
    assert "YCbCr" not in cc_desc

    conv_desc = kernels["convolution"]["description"]
    assert "Gaussian blur" in conv_desc and "sharpening" in conv_desc
    assert "Sobel" not in conv_desc
    assert "Laplacian" not in conv_desc

    # 4. CIEDE2000 Clean ASCII Description
    ciede_desc = kernels["ciede2000"]["description"]
    assert ciede_desc == "Perceptual color difference metric (CIEDE2000 / Delta E 2000)"
    assert ciede_desc.isascii() is True


def test_backends_endpoint(client: TestClient):
    """
    GET /api/backends returns the three heterogeneous compute backends
    and explicitly marks OpenMP as disabled/unavailable awaiting 64-bit toolchain.
    """
    response = client.get("/api/backends")
    assert response.status_code == 200

    data = response.json()
    backends = {b["id"]: b for b in data["backends"]}
    assert set(backends.keys()) == {"cpu", "opencl", "cuda"}

    # CPU backend status
    cpu = backends["cpu"]
    assert cpu["type"] == "cpu"
    assert cpu["status"] == "standby"
    assert any("OpenMP (Disabled" in cap for cap in cpu["capabilities"])
    assert any("AVX2" in cap for cap in cpu["capabilities"])
    assert "OpenMP currently disabled" in cpu["description"]

    # GPU backends status
    opencl = backends["opencl"]
    assert opencl["type"] == "gpu"
    assert opencl["status"] in ("not_connected", "active")

    cuda = backends["cuda"]
    assert cuda["type"] == "gpu"
    assert cuda["status"] == "not_connected"


def test_invalid_routes_return_404(client: TestClient):
    """Accessing non-existent API endpoints returns HTTP 404."""
    response = client.get("/api/nonexistent_route")
    assert response.status_code == 404

    response_v2 = client.get("/api/kernels/unknown_action")
    assert response_v2.status_code == 404


def test_disallowed_methods_return_405(client: TestClient):
    """Sending POST/PUT/DELETE to read-only endpoints returns HTTP 405."""
    assert client.post("/api/health").status_code == 405
    assert client.put("/api/project").status_code == 405
    assert client.delete("/api/kernels").status_code == 405
    assert client.post("/api/backends").status_code == 405

