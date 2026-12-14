"""
PixelForge Advanced Machine Learning Models for Architecture Selection & Latency Prediction.

Implements lightweight, pure NumPy & SciPy regressors:
  1. Log-Ridge Regression (regularized linear model with non-collinear features)
  2. Empirical Nearest-Neighbor Regressor (non-parametric scaling baseline)
  3. Random Forest Regressor (bootstrap ensemble of decision trees)
  4. Gradient Boosting Regressor (stage-wise additive regression trees)

Includes physics-based memory and execution time lower-bounding to prevent
extrapolation collapse on high-resolution images (> 4K / 34.5 MP).
"""

import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

KERNELS = [
    'color_conversion',
    'gamma_correction',
    'convolution',
    'bilateral_filter',
    'ciede2000',
    'gamut_mapping'
]

# Estimated FLOPs per pixel for each kernel operation
KERNEL_COMPLEXITY_FLOPS = {
    'color_conversion': 5.0,        # 3 mults + 2 adds
    'gamma_correction': 2.0,        # LUT indexing
    'convolution_gaussian': 14.0,   # 2 separable passes (kernel_size=5)
    'convolution_sharpen': 17.0,    # 3x3 Laplacian stencil (9 mults + 8 adds)
    'bilateral_filter': 150.0,      # K^2 * (spatial + range + 2 exp + mult + add)
    'ciede2000': 180.0,             # RGB->Lab + transcendental delta E 2000
    'gamut_chroma': 220.0,          # 20 binary search iterations in Lab/LCh
    'gamut_clip': 6.0               # Clamp 3 channels to [0, 255]
}
KERNEL_COMPLEXITY = KERNEL_COMPLEXITY_FLOPS  # Backward compatibility alias

FEATURE_NAMES = [
    'log10_pixels',                 # Logarithmic scaling of total pixel count
    'aspect_ratio',                 # Width / Height
    'channel_count',                # Channels (e.g. 3)
    'log10_flops',                  # Log10 of total estimated computation
    'log10_memory_bytes',           # Log10 of total memory footprint (inputs + outputs + intermediate)
    'arithmetic_intensity',         # FLOPs / memory byte
    'kernel_size',                  # Filter radius / kernel dimension
    'sigma_spatial',                # Spatial sigma
    'sigma_range',                  # Range sigma (bilateral)
    'gamma',                        # Gamma exponent
    'is_blur',                      # Gaussian blur flag
    'is_sharpen',                   # 3x3 sharpen flag
    'is_chroma_compression',        # Gamut chroma compression flag
    'is_clip',                      # Gamut clip flag
    'has_gpu',                      # OpenCL GPU available
    'k_color_conversion',           # One-hot kernel indicators
    'k_gamma_correction',
    'k_convolution',
    'k_bilateral_filter',
    'k_ciede2000',
    'k_gamut_mapping'
]


def compute_physical_bounds(
    width: int,
    height: int,
    kernel: str,
    parameters: Optional[dict] = None,
    backend: str = "cpu_avx2"
) -> Tuple[float, float, str]:
    """
    Computes theoretical physical lower and upper execution bounds based on
    memory bus bandwidth, peak core throughput, and driver dispatch overhead.
    Guarantees that high-resolution images (> 4K / 34.5 MP) cannot predict
    unrealistic sub-millisecond latencies.
    Returns: (min_phys_ms, max_phys_ms, constraint_reason)
    """
    pixels = max(1, width * height)
    p = parameters or {}

    # Memory bytes accessed per pixel
    if kernel == 'color_conversion':
        bytes_transferred = pixels * 4  # 3 in (RGB) + 1 out (Gray)
    elif kernel == 'convolution':
        is_sh = ('sharpen' in str(p.get('type', '')).lower() or 'sharpen' in str(p.get('filter_type', '')).lower())
        bytes_transferred = pixels * 6 if is_sh else pixels * 18 # float intermediate buffer
    elif kernel == 'bilateral_filter':
        bytes_transferred = pixels * 6
    elif kernel == 'ciede2000':
        bytes_transferred = pixels * 10 # 3 in + 3 ref + 4 float map
    elif kernel == 'gamut_mapping':
        bytes_transferred = pixels * 6
    else:
        bytes_transferred = pixels * 6

    # Memory bus bandwidth constraints:
    # CPU backends execute directly in host RAM: Dual-Channel DDR4 ~25 GB/s = 25,000,000 bytes/ms
    # OpenCL GPU requires Host-to-Device buffer upload + Device-to-Host readback across PCIe / integrated bus: ~3.5 GB/s = 3,500,000 bytes/ms
    if backend in ('gpu_opencl', 'opencl', 'gpu'):
        transfer_bandwidth_bytes_per_ms = 3_500_000.0
        dispatch_overhead_ms = 0.85
        bus_name = "3.5 GB/s GPU staging bus"
    elif backend in ('cpu_avx2', 'avx2'):
        transfer_bandwidth_bytes_per_ms = 25_000_000.0
        dispatch_overhead_ms = 0.04
        bus_name = "25 GB/s DDR4 bus"
    else:
        transfer_bandwidth_bytes_per_ms = 25_000_000.0
        dispatch_overhead_ms = 0.08
        bus_name = "25 GB/s DDR4 bus"

    transfer_time_min_ms = bytes_transferred / transfer_bandwidth_bytes_per_ms
    min_phys_ms = round(dispatch_overhead_ms + transfer_time_min_ms, 3)
    max_phys_ms = round(max(50.0, min_phys_ms * 350.0), 3)
    reason = f"Memory bandwidth constraint ({bytes_transferred / 1e6:.1f} MB @ {bus_name}) + {dispatch_overhead_ms}ms dispatch floor"
    return min_phys_ms, max_phys_ms, reason


def extract_features(
    kernel: str,
    width: int,
    height: int,
    parameters: Optional[dict] = None,
    has_gpu: bool = True
) -> np.ndarray:
    """Extract standard decoupled numerical features for architecture latency modeling."""
    p = parameters or {}
    pixels = max(1, width * height)
    log_px = math.log10(pixels)
    aspect = float(width) / max(1.0, float(height))
    channels = 3.0

    # Kernel-specific flags and complexity
    is_blur = 1.0 if ('blur' in str(p.get('type', '')).lower() or 'gaussian' in str(p.get('filter_type', '')).lower() or (kernel == 'convolution' and 'sharpen' not in str(p.get('filter_type', '')).lower() and 'sharpen' not in str(p.get('type', '')).lower())) else 0.0
    is_sharpen = 1.0 if ('sharpen' in str(p.get('type', '')).lower() or 'sharpen' in str(p.get('filter_type', '')).lower()) else 0.0

    gamut_method = str(p.get('method', p.get('gamut_method', 'chroma_compression'))).lower()
    is_chroma = 1.0 if gamut_method in ('chroma', 'chroma_compression', 'compression', '1') else 0.0
    is_clip = 1.0 if gamut_method in ('clip', 'clipping', '0') else 0.0

    k_size = float(p.get('kernel_size', 5 if (kernel in ('convolution', 'bilateral_filter') and not is_sharpen) else 1))
    sigma_spatial = float(p.get('sigma_spatial', p.get('sigma', 1.0 if kernel == 'convolution' else (3.0 if kernel == 'bilateral_filter' else 0.0))))
    sigma_range = float(p.get('sigma_range', 0.1 if kernel == 'bilateral_filter' else 0.0))
    gamma = float(p.get('gamma', 2.2 if kernel == 'gamma_correction' else 0.0))

    if kernel == 'color_conversion':
        flops_per_px = KERNEL_COMPLEXITY_FLOPS['color_conversion']
        mem_per_px = 4.0
    elif kernel == 'gamma_correction':
        flops_per_px = KERNEL_COMPLEXITY_FLOPS['gamma_correction']
        mem_per_px = 6.0
    elif kernel == 'convolution':
        flops_per_px = KERNEL_COMPLEXITY_FLOPS['convolution_sharpen'] if is_sharpen else (2.0 * k_size + 4.0)
        mem_per_px = 6.0 if is_sharpen else 18.0
    elif kernel == 'bilateral_filter':
        flops_per_px = (k_size * k_size) * 6.0 + 10.0
        mem_per_px = 6.0
    elif kernel == 'ciede2000':
        flops_per_px = KERNEL_COMPLEXITY_FLOPS['ciede2000']
        mem_per_px = 10.0
    elif kernel == 'gamut_mapping':
        flops_per_px = KERNEL_COMPLEXITY_FLOPS['gamut_clip'] if is_clip else KERNEL_COMPLEXITY_FLOPS['gamut_chroma']
        mem_per_px = 6.0
    else:
        flops_per_px = 5.0
        mem_per_px = 6.0

    total_flops = max(1.0, pixels * flops_per_px)
    log_flops = math.log10(total_flops)

    total_mem = max(1.0, pixels * mem_per_px)
    log_mem = math.log10(total_mem)

    arithmetic_intensity = flops_per_px / mem_per_px
    k_vec = [1.0 if kernel == k else 0.0 for k in KERNELS]

    feats = [
        log_px,
        aspect,
        channels,
        log_flops,
        log_mem,
        arithmetic_intensity,
        k_size,
        sigma_spatial,
        sigma_range,
        gamma,
        is_blur,
        is_sharpen,
        is_chroma,
        is_clip,
        1.0 if has_gpu else 0.0
    ] + k_vec

    return np.array(feats, dtype=np.float64)


# ── Model 1: Log-Ridge Regression ─────────────────────────────────────────────

class LogRidgeRegressor:
    """Regularized linear model in log-target space with non-collinear features."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = float(alpha)
        self.w = None
        self.b = 0.0
        self.mean_x = None
        self.std_x = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        target = np.log(np.maximum(1e-4, y))

        self.mean_x = np.mean(X, axis=0)
        self.std_x = np.std(X, axis=0)
        self.std_x[self.std_x == 0.0] = 1.0

        X_norm = (X - self.mean_x) / self.std_x
        mean_y = np.mean(target)
        y_cent = target - mean_y

        n_features = X.shape[1]
        I = np.eye(n_features)
        I[0, 0] = 0.0  # Do not penalize primary log_pixels scale

        A = X_norm.T @ X_norm + self.alpha * I
        self.w = np.linalg.solve(A, X_norm.T @ y_cent) / self.std_x
        self.b = float(mean_y - np.sum(self.w * self.mean_x))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        raw = X @ self.w + self.b
        return np.maximum(0.001, np.exp(raw))

    def to_dict(self) -> dict:
        return {
            'type': 'LogRidgeRegressor',
            'alpha': self.alpha,
            'w': self.w.tolist() if self.w is not None else None,
            'b': self.b,
            'mean_x': self.mean_x.tolist() if self.mean_x is not None else None,
            'std_x': self.std_x.tolist() if self.std_x is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict):
        obj = cls(alpha=d.get('alpha', 0.5))
        obj.w = np.array(d['w'], dtype=np.float64) if d['w'] is not None else None
        obj.b = float(d['b'])
        obj.mean_x = np.array(d['mean_x'], dtype=np.float64) if d.get('mean_x') is not None else None
        obj.std_x = np.array(d['std_x'], dtype=np.float64) if d.get('std_x') is not None else None
        return obj


# ── Model 2: Empirical Nearest-Neighbor ────────────────────────────────────────

class EmpiricalNearestNeighbor:
    """Historical nearest-neighbor empirical baseline with log-proportional scaling."""

    def __init__(self):
        self.X = None
        self.y = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        preds = []
        for x in X:
            # Weighted distance: high penalty on kernel mismatch, moderate on parameters, low on resolution
            # Features 15-20 are one-hot kernel indicators
            kernel_dist = np.sum(np.abs(self.X[:, 15:21] - x[15:21]), axis=1) * 20.0
            param_dist = np.abs(self.X[:, 6] - x[6]) * 2.0 + np.abs(self.X[:, 9] - x[9]) * 2.0
            log_px_dist = np.abs(self.X[:, 0] - x[0])

            total_dist = kernel_dist + param_dist + log_px_dist
            best_idx = int(np.argmin(total_dist))

            nn_y = self.y[best_idx]
            # Scale proportionally with pixel count ratio: (10^x[0]) / (10^self.X[best_idx, 0])
            px_ratio = 10.0 ** (x[0] - self.X[best_idx, 0])
            pred_val = nn_y * px_ratio
            preds.append(max(0.001, pred_val))
        return np.array(preds, dtype=np.float64)

    def to_dict(self) -> dict:
        return {
            'type': 'EmpiricalNearestNeighbor',
            'X': self.X.tolist() if self.X is not None else None,
            'y': self.y.tolist() if self.y is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict):
        obj = cls()
        obj.X = np.array(d['X'], dtype=np.float64) if d.get('X') is not None else None
        obj.y = np.array(d['y'], dtype=np.float64) if d.get('y') is not None else None
        return obj


# ── Model 3: Decision Tree & Random Forest ────────────────────────────────────

class DecisionTreeNode:
    def __init__(
        self,
        feature_idx: int = -1,
        threshold: float = 0.0,
        left: Optional['DecisionTreeNode'] = None,
        right: Optional['DecisionTreeNode'] = None,
        value: float = 0.0,
        is_leaf: bool = False
    ):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.is_leaf = is_leaf

    def to_dict(self) -> dict:
        if self.is_leaf:
            return {'is_leaf': True, 'value': self.value}
        return {
            'is_leaf': False,
            'feature_idx': self.feature_idx,
            'threshold': self.threshold,
            'left': self.left.to_dict() if self.left else None,
            'right': self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(cls, d: dict):
        if d['is_leaf']:
            return cls(value=d['value'], is_leaf=True)
        return cls(
            feature_idx=d['feature_idx'],
            threshold=d['threshold'],
            left=cls.from_dict(d['left']) if d.get('left') else None,
            right=cls.from_dict(d['right']) if d.get('right') else None,
            is_leaf=False
        )


class DecisionTreeRegressor:
    """Fast, robust regression tree in pure NumPy operating on log-target space."""

    def __init__(self, max_depth: int = 6, min_samples_split: int = 3, max_features: Optional[int] = None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.root: Optional[DecisionTreeNode] = None

    def fit(self, X: np.ndarray, y: np.ndarray, feature_indices: Optional[np.ndarray] = None):
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> DecisionTreeNode:
        n_samples, n_feats = X.shape

        if depth >= self.max_depth or n_samples < self.min_samples_split or np.std(y) < 1e-6:
            return DecisionTreeNode(value=float(np.mean(y)), is_leaf=True)

        feat_subset = np.arange(n_feats)
        if self.max_features and self.max_features < n_feats:
            feat_subset = np.random.choice(n_feats, self.max_features, replace=False)

        best_feat = -1
        best_thresh = 0.0
        best_mse = float('inf')
        best_left_idx = None
        best_right_idx = None

        curr_mse = float(np.var(y)) * n_samples

        for f in feat_subset:
            vals = np.unique(X[:, f])
            if len(vals) <= 1:
                continue
            thresholds = (vals[:-1] + vals[1:]) / 2.0
            if len(thresholds) > 15:
                thresholds = np.quantile(vals, np.linspace(0.05, 0.95, 15))

            for t in thresholds:
                left_mask = X[:, f] <= t
                right_mask = ~left_mask
                n_l, n_r = int(np.sum(left_mask)), int(np.sum(right_mask))
                if n_l < 1 or n_r < 1:
                    continue

                mse = np.var(y[left_mask]) * n_l + np.var(y[right_mask]) * n_r
                if mse < best_mse:
                    best_mse = mse
                    best_feat = f
                    best_thresh = t
                    best_left_idx = left_mask
                    best_right_idx = right_mask

        if best_feat == -1 or (curr_mse - best_mse) < 1e-5:
            return DecisionTreeNode(value=float(np.mean(y)), is_leaf=True)

        left_child = self._build_tree(X[best_left_idx], y[best_left_idx], depth + 1)
        right_child = self._build_tree(X[best_right_idx], y[best_right_idx], depth + 1)

        return DecisionTreeNode(
            feature_idx=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
            is_leaf=False
        )

    def _predict_sample(self, x: np.ndarray, node: DecisionTreeNode) -> float:
        if node.is_leaf:
            return node.value
        if x[node.feature_idx] <= node.threshold:
            return self._predict_sample(x, node.left)
        return self._predict_sample(x, node.right)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_sample(x, self.root) for x in X], dtype=np.float64)


class RandomForestRegressor:
    """Ensemble of bootstrap decision trees with log-target transformation."""

    def __init__(self, n_estimators: int = 20, max_depth: int = 6, min_samples_split: int = 3, max_features: Optional[int] = None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees: List[DecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        log_y = np.log(np.maximum(1e-4, y))

        n_samples, n_feats = X.shape
        max_f = self.max_features or max(1, int(np.sqrt(n_feats)) + 3)

        self.trees = []
        for _ in range(self.n_estimators):
            boot_idx = np.random.choice(n_samples, n_samples, replace=True)
            X_b, y_b = X[boot_idx], log_y[boot_idx]
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_f
            )
            tree.fit(X_b, y_b)
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        mean_log = np.mean(tree_preds, axis=0)
        return np.maximum(0.001, np.exp(mean_log))

    def to_dict(self) -> dict:
        return {
            'type': 'RandomForestRegressor',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'trees': [t.root.to_dict() for t in self.trees]
        }

    @classmethod
    def from_dict(cls, d: dict):
        obj = cls(n_estimators=d.get('n_estimators', 20), max_depth=d.get('max_depth', 6))
        obj.trees = []
        for td in d.get('trees', []):
            t = DecisionTreeRegressor(max_depth=obj.max_depth)
            t.root = DecisionTreeNode.from_dict(td)
            obj.trees.append(t)
        return obj


# ── Model 4: Gradient Boosting Regressor ──────────────────────────────────────

class GradientBoostingRegressor:
    """Stage-wise additive decision tree boosting in log-target latency space."""

    def __init__(self, n_estimators: int = 30, learning_rate: float = 0.08, max_depth: int = 4):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.initial_val = 0.0
        self.trees: List[DecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        log_y = np.log(np.maximum(1e-4, y))

        self.initial_val = float(np.mean(log_y))
        curr_pred = np.full_like(log_y, self.initial_val)

        self.trees = []
        for _ in range(self.n_estimators):
            residuals = log_y - curr_pred
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=3)
            tree.fit(X, residuals)
            curr_pred += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        pred = np.full(X.shape[0], self.initial_val)
        for tree in self.trees:
            pred += self.learning_rate * tree.predict(X)
        return np.maximum(0.001, np.exp(pred))

    def to_dict(self) -> dict:
        return {
            'type': 'GradientBoostingRegressor',
            'n_estimators': self.n_estimators,
            'learning_rate': self.learning_rate,
            'initial_val': self.initial_val,
            'trees': [t.root.to_dict() for t in self.trees]
        }

    @classmethod
    def from_dict(cls, d: dict):
        obj = cls(
            n_estimators=d.get('n_estimators', 30),
            learning_rate=d.get('learning_rate', 0.08)
        )
        obj.initial_val = float(d.get('initial_val', 0.0))
        obj.trees = []
        for td in d.get('trees', []):
            t = DecisionTreeRegressor()
            t.root = DecisionTreeNode.from_dict(td)
            obj.trees.append(t)
        return obj


def load_model_from_dict(d: dict):
    m_type = d.get('type')
    if m_type in ('LogRidgeRegressor', 'RidgeRegressor'):
        return LogRidgeRegressor.from_dict(d)
    elif m_type in ('EmpiricalNearestNeighbor', 'EmpiricalBaseline'):
        return EmpiricalNearestNeighbor.from_dict(d)
    elif m_type == 'RandomForestRegressor':
        return RandomForestRegressor.from_dict(d)
    elif m_type == 'GradientBoostingRegressor':
        return GradientBoostingRegressor.from_dict(d)
    else:
        return LogRidgeRegressor.from_dict(d)


# Aliases for backwards compatibility
RidgeRegressor = LogRidgeRegressor
EmpiricalBaseline = EmpiricalNearestNeighbor
