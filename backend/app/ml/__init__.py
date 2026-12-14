"""
PixelForge Machine Learning Architecture Recommendation Module.
Provides lightweight, pure NumPy implementations of:
- Log-target Ridge Regression
- Log-target Random Forest Regressor
- Empirical Nearest-Neighbor Baseline
Used for predicting heterogeneous execution latency and recommending the optimal compute backend.
"""

from app.ml.service import ml_service

__all__ = ["ml_service"]
