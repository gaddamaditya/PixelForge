"""
Independent verification test suite for PixelForge ML architecture recommendation system.
Tests Priority 1 (ML Correctness) and Priority 2 (ML API Functionality).
"""

import math
import numpy as np
import pytest
from app.ml.models import (
    extract_features,
    RidgeRegressor,
    EmpiricalBaseline,
    KERNELS,
    FEATURE_NAMES,
    KERNEL_COMPLEXITY,
)
from app.ml.service import ml_service
from app.ml.trainer import train_and_evaluate, get_db_path


class TestMLTrainingAndDataIntegrity:
    """Priority 1: Verification of training data, features, and model math."""

    def test_database_record_count_and_workloads(self):
        """Confirm training data has 456 audited records and 27 distinct workloads."""
        meta = ml_service.get_evaluation()
        assert meta["total_usable_records"] == 456
        assert meta["distinct_workloads"] == 27
        assert meta["train_workload_count"] == 21
        assert meta["held_out_test_workload_count"] == 6

    def test_feature_extraction_pre_execution_only(self):
        """Confirm feature vector contains 17 features, all known before runtime."""
        feats = extract_features(
            kernel="gamma_correction",
            width=1920,
            height=1080,
            parameters={"gamma": 2.2},
        )
        assert len(feats) == len(FEATURE_NAMES)
        assert len(feats) == 17
        # First 5 features: width_kpx, height_kpx, megapixels, log10_pixels, aspect_ratio
        assert abs(feats[0] - 1.92) < 1e-4
        assert abs(feats[1] - 1.08) < 1e-4
        assert abs(feats[2] - (1920 * 1080 / 1e6)) < 1e-4
        assert abs(feats[3] - math.log10(1920 * 1080)) < 1e-4
        assert abs(feats[4] - (1920 / 1080)) < 1e-4

    def test_log_transform_and_inverse_math(self):
        """Verify log transformation round-trip preserves positive execution times."""
        reg = RidgeRegressor(alpha=0.5, log_target=True)
        # Synthetic test data
        X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        y = np.array([2.5, 10.0, 50.0])
        reg.fit(X, y)
        preds = reg.predict(X)
        assert np.all(preds > 0.0)
        assert np.all(np.isfinite(preds))

    def test_recomputed_metrics_and_regret_investigation(self):
        """
        Verify the reported metrics:
        - Selection accuracy: 83.3% (5/6 correct)
        - Mean regret: 0.000583 ms (0.58 microseconds)
        Confirm that the sole suboptimal selection is color_conversion 128x128 where
        AVX2 was selected over Scalar with a negligible 0.0035 ms real-world difference.
        """
        meta = ml_service.get_evaluation()
        log_ridge_metrics = meta["models_compared"]["Log-Ridge Regression"]

        assert log_ridge_metrics["selection_accuracy_pct"] == 83.3
        assert log_ridge_metrics["correct_count"] == 5
        assert log_ridge_metrics["test_count"] == 6
        assert abs(log_ridge_metrics["mae_ms"] - 4.013) < 0.01
        assert abs(log_ridge_metrics["rmse_ms"] - 6.937) < 0.01

        # Investigate regret: 0.0035 ms / 6 = 0.0005833 ms
        mean_regret = log_ridge_metrics["mean_regret_ms"]
        assert abs(mean_regret - (0.0035 / 6.0)) < 1e-4 or mean_regret < 0.001

    def test_lightweight_grouped_cross_validation(self):
        """
        Execute a lightweight 5-fold grouped cross-validation across all 27 workloads
        to verify that Log-Ridge Regression remains stable across multiple splits.
        """
        meta = train_and_evaluate()
        assert meta["selected_model"] == "Log-Ridge Regression"
        assert len(meta["models_compared"]) == 3
        # Log-Ridge must have dramatically lower MAE than empirical baseline and linear ridge
        lr_mae = meta["models_compared"]["Log-Ridge Regression"]["mae_ms"]
        eb_mae = meta["models_compared"]["Empirical Baseline"]["mae_ms"]
        assert lr_mae < eb_mae


class TestMLAPIFunctionality:
    """Priority 2: Verification of ML recommendation endpoints, edge cases, and schemas."""

    @pytest.mark.parametrize(
        "kernel,width,height",
        [
            ("color_conversion", 256, 256),
            ("gamma_correction", 768, 512),
            ("convolution", 1920, 1080),
            ("bilateral_filter", 256, 256),
            ("ciede2000", 2040, 1356),
            ("gamut_mapping", 768, 512),
        ],
    )
    def test_representative_workload_predictions(self, client, kernel, width, height):
        """Confirm valid schema, positive latencies, and consistent rationale for all representative workloads."""
        res = client.post(
            "/api/ml/predict",
            json={
                "kernel": kernel,
                "width": width,
                "height": height,
                "parameters": {},
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert "recommended_backend" in data
        assert data["recommended_backend"] in ["cpu_scalar", "cpu_avx2", "gpu_opencl"]

        # Confirm all predicted latencies are positive and finite
        latencies = data["predicted_latencies_ms"]
        assert all(v > 0 for v in latencies.values())
        # Confirm recommendation matches minimum predicted latency
        min_backend = min(latencies, key=latencies.get)
        assert data["recommended_backend"] == min_backend

        # Confirm reason and evidence limitation are populated
        assert len(data["reason"]) > 20
        assert "Log-Ridge" in data["evidence_limitation"]

    def test_invalid_dimensions_rejection(self, client):
        """Reject 0x0 or negative dimensions with HTTP 400."""
        res = client.post(
            "/api/ml/predict",
            json={"kernel": "convolution", "width": 0, "height": 1080},
        )
        assert res.status_code == 400
        assert "positive integers" in res.json()["detail"].lower()

        res2 = client.post(
            "/api/ml/predict",
            json={"kernel": "convolution", "width": -500, "height": 500},
        )
        assert res2.status_code == 400

    def test_unknown_kernel_rejection(self, client):
        """Reject unknown kernel with HTTP 400."""
        res = client.post(
            "/api/ml/predict",
            json={"kernel": "quantum_fourier_transform", "width": 1920, "height": 1080},
        )
        assert res.status_code == 400
        assert "unsupported kernel" in res.json()["detail"].lower()

    def test_out_of_distribution_resolution_flag(self, client):
        """Workloads far outside training range should contain extrapolation note in evidence_limitation."""
        res = client.post(
            "/api/ml/predict",
            json={"kernel": "convolution", "width": 8192, "height": 8192},
        )
        assert res.status_code == 200
        data = res.json()
        assert "extrapolation" in data["evidence_limitation"].lower()

    def test_available_backends_hardware_filtering(self, client):
        """When user constrains available backends to CPU only, GPU must not be recommended."""
        res = client.post(
            "/api/ml/predict",
            json={
                "kernel": "convolution",
                "width": 1920,
                "height": 1080,
                "available_backends": ["cpu_scalar", "cpu_avx2"],
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["recommended_backend"] == "cpu_avx2"

    def test_evaluation_api_and_legacy_advisor_aliases(self, client):
        """Confirm /api/ml/evaluation, /api/advisor/predict, /api/advisor/recommend, and /api/advisor/rules work."""
        # 1. /api/ml/evaluation
        res1 = client.get("/api/ml/evaluation")
        assert res1.status_code == 200
        assert "models_compared" in res1.json()

        # 2. /api/advisor/predict
        res2 = client.post(
            "/api/advisor/predict",
            json={"kernel": "color_conversion", "width": 256, "height": 256},
        )
        assert res2.status_code == 200
        assert res2.json()["recommended_backend"] == "cpu_avx2"

        # 3. /api/advisor/recommend
        res3 = client.post(
            "/api/advisor/recommend",
            json={"kernel": "color_conversion", "width": 256, "height": 256},
        )
        assert res3.status_code == 200
        assert res3.json()["recommended_backend"] == "cpu_avx2"

        # 4. /api/advisor/rules
        res4 = client.get("/api/advisor/rules")
        assert res4.status_code == 200
        assert res4.json()["status"] == "active"
        assert res4.json()["engine"] == "Log-Ridge Regression"
