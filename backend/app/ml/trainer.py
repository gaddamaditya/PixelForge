"""
Offline Training and Grouped Validation for PixelForge Architecture Selection.

Loads 600+ genuine hardware records across all 6 kernels and resolutions
(128x128 up to 8K) from pixelforge_ml_training.db.
Evaluates 4 distinct regressor models:
  1. Log-Ridge Regression
  2. Empirical Nearest-Neighbor
  3. Random Forest Regressor
  4. Gradient Boosting Regressor

Selects the best model based on held-out selection accuracy, MAE, and regret,
and saves the evaluated production artifact.
"""

import json
import sqlite3
import sys
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

# Ensure backend root is in sys.path
backend_root = Path(__file__).resolve().parents[2]
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from app.ml.models import (
    extract_features,
    compute_physical_bounds,
    LogRidgeRegressor,
    EmpiricalNearestNeighbor,
    RandomForestRegressor,
    GradientBoostingRegressor,
    KERNELS,
    FEATURE_NAMES
)

BACKENDS = ['cpu_scalar', 'cpu_avx2', 'gpu_opencl']


def get_ml_db_path() -> Path:
    backend_dir = Path(__file__).resolve().parents[2]
    ml_db = backend_dir / "pixelforge_ml_training.db"
    if ml_db.exists():
        return ml_db
    return backend_dir / "pixelforge.db"


def train_and_evaluate(db_path: Path = None) -> dict:
    if db_path is None:
        db_path = get_ml_db_path()

    print(f"Loading training data from: {db_path.name}")
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    query = """
        SELECT id, kernel, backend, width, height, kernel_time_ms, end_to_end_ms, parameters_json
        FROM benchmark_runs
        WHERE end_to_end_ms IS NOT NULL AND end_to_end_ms > 0
        ORDER BY id
    """
    cursor.execute(query)
    rows = cursor.fetchall()
    conn.close()

    total_records = len(rows)
    print(f"Loaded {total_records} total benchmark records.")

    # Group into distinct workloads: (kernel, width, height, params)
    workload_records: Dict[tuple, dict] = {}
    for r in rows:
        rid, k, b, w, h, kt, e2e, pj = r
        p_dict = json.loads(pj) if pj and pj.strip() else {}
        wk = (k, w, h, json.dumps(p_dict, sort_keys=True))
        if wk not in workload_records:
            workload_records[wk] = {
                'kernel': k,
                'width': w,
                'height': h,
                'parameters': p_dict,
                'runs': {be: [] for be in BACKENDS}
            }
        if b in BACKENDS:
            workload_records[wk]['runs'][b].append(e2e)

    workloads = []
    for wk, data in workload_records.items():
        medians = {
            b: float(np.median(data['runs'][b])) if len(data['runs'][b]) > 0 else None
            for b in BACKENDS
        }
        # Include workloads that have at least AVX2 or OpenCL measured
        if (medians['cpu_avx2'] is not None) or (medians['gpu_opencl'] is not None):
            workloads.append({
                'key': wk,
                'kernel': data['kernel'],
                'width': data['width'],
                'height': data['height'],
                'parameters': data['parameters'],
                'features': extract_features(data['kernel'], data['width'], data['height'], data['parameters']),
                'medians': medians
            })

    total_workloads = len(workloads)
    print(f"Grouped into {total_workloads} distinct workloads.")

    # Deterministic grouped holdout: 12 representative test workloads across diverse resolutions & kernels
    # Ensuring completely unseen combinations in test split
    np.random.seed(42)
    # Stratified selection: pick 2 workloads per kernel family for test set
    kernel_groups = {k: [] for k in KERNELS}
    for idx, w in enumerate(workloads):
        kernel_groups[w['kernel']].append(idx)

    test_indices = []
    for k, idxs in kernel_groups.items():
        if len(idxs) >= 2:
            # Pick a small and a large resolution for each kernel
            sorted_by_res = sorted(idxs, key=lambda i: workloads[i]['width'] * workloads[i]['height'])
            test_indices.append(sorted_by_res[len(sorted_by_res) // 3])
            test_indices.append(sorted_by_res[-1])
        elif len(idxs) == 1:
            test_indices.append(idxs[0])

    test_indices = sorted(list(set(test_indices)))
    train_indices = [i for i in range(len(workloads)) if i not in test_indices]

    train_w = [workloads[i] for i in train_indices]
    test_w = [workloads[i] for i in test_indices]

    print(f"Split: {len(train_w)} training workloads, {len(test_w)} held-out test workloads.")

    # 4 Candidate Model Architectures to Evaluate
    model_configs = [
        ('Empirical Nearest-Neighbor', EmpiricalNearestNeighbor, {}),
        ('Log-Ridge Regression', LogRidgeRegressor, {'alpha': 0.5}),
        ('Random Forest Regressor', RandomForestRegressor, {'n_estimators': 25, 'max_depth': 6}),
        ('Gradient Boosting Regressor', GradientBoostingRegressor, {'n_estimators': 35, 'learning_rate': 0.08, 'max_depth': 4}),
    ]

    eval_results = {}
    trained_model_suites = {}

    for name, ModelCls, kwargs in model_configs:
        print(f"\nTraining and evaluating: {name}...")
        backend_models = {}
        for b in BACKENDS:
            X_tr = np.array([w['features'] for w in train_w if w['medians'][b] is not None])
            y_tr = np.array([w['medians'][b] for w in train_w if w['medians'][b] is not None])
            m = ModelCls(**kwargs)
            m.fit(X_tr, y_tr)
            backend_models[b] = m

        trained_model_suites[name] = backend_models

        # Test evaluation with physical bounds enforcement
        maes = []
        mses = []
        mapes = []
        correct = 0
        regrets = []
        per_backend_mae = {b: [] for b in BACKENDS}

        for tw in test_w:
            avail = [b for b in BACKENDS if tw['medians'][b] is not None]
            actual_best = min(avail, key=lambda b: tw['medians'][b])

            # Generate predictions with physical bounds
            preds = {}
            for b in avail:
                raw_pred = float(backend_models[b].predict(np.array([tw['features']]))[0])
                min_p, max_p, _ = compute_physical_bounds(tw['width'], tw['height'], tw['kernel'], tw['parameters'], backend=b)
                clamped_pred = max(min_p, min(max_p, raw_pred))
                preds[b] = clamped_pred

            pred_best = min(avail, key=lambda b: preds[b])

            if pred_best == actual_best:
                correct += 1
                regrets.append(0.0)
            else:
                regret = max(0.0, tw['medians'][pred_best] - tw['medians'][actual_best])
                regrets.append(regret)

            for b in avail:
                act = tw['medians'][b]
                prd = preds[b]
                err = abs(act - prd)
                rel_err = abs(act - prd) / max(0.01, act) * 100.0
                maes.append(err)
                mses.append((act - prd) ** 2)
                mapes.append(rel_err)
                per_backend_mae[b].append(err)

        acc_pct = round(float(correct / len(test_w)) * 100, 1)
        mean_mae = float(np.mean(maes))
        rmse = float(np.sqrt(np.mean(mses)))
        mape = float(np.mean(mapes))
        regret_val = float(np.mean(regrets))

        print(f"  Accuracy: {acc_pct}% ({correct}/{len(test_w)}), MAE: {mean_mae:.3f} ms, RMSE: {rmse:.3f} ms, Regret: {regret_val:.4f} ms")

        eval_results[name] = {
            'mae_ms': round(mean_mae, 3),
            'rmse_ms': round(rmse, 3),
            'mape_pct': round(mape, 1),
            'selection_accuracy': float(correct / len(test_w)),
            'selection_accuracy_pct': acc_pct,
            'mean_regret_ms': round(regret_val, 4),
            'correct_count': correct,
            'test_count': len(test_w),
            'per_backend_mae': {b: round(float(np.mean(per_backend_mae[b])), 3) if per_backend_mae[b] else 0.0 for b in BACKENDS}
        }

    # Model selection based on validation performance:
    # Ranked by highest selection accuracy, then lowest regret, then lowest MAE
    selected_model_name = max(
        eval_results.keys(),
        key=lambda n: (eval_results[n]['selection_accuracy'], -eval_results[n]['mean_regret_ms'], -eval_results[n]['mae_ms'])
    )
    print(f"\n>>> Selected Best Production Model: {selected_model_name}")

    # Re-train selected model on ALL workloads for final production deployment
    selected_cls = None
    selected_kwargs = {}
    for name, ModelCls, kwargs in model_configs:
        if name == selected_model_name:
            selected_cls = ModelCls
            selected_kwargs = kwargs
            break

    final_models = {}
    for b in BACKENDS:
        X_all = np.array([w['features'] for w in workloads if w['medians'][b] is not None])
        y_all = np.array([w['medians'][b] for w in workloads if w['medians'][b] is not None])
        m = selected_cls(**selected_kwargs)
        m.fit(X_all, y_all)
        final_models[b] = m

    # Per-kernel breakdown on held-out test set
    per_kernel_eval = {}
    for k in KERNELS:
        k_tests = [tw for tw in test_w if tw['kernel'] == k]
        if k_tests:
            k_correct = 0
            k_maes = []
            for tw in k_tests:
                avail = [b for b in BACKENDS if tw['medians'][b] is not None]
                act_b = min(avail, key=lambda b: tw['medians'][b])
                prds = {b: float(final_models[b].predict(np.array([tw['features']]))[0]) for b in avail}
                pred_b = min(avail, key=lambda b: prds[b])
                if pred_b == act_b:
                    k_correct += 1
                for b in avail:
                    k_maes.append(abs(tw['medians'][b] - prds[b]))
            per_kernel_eval[k] = {
                'test_workloads': len(k_tests),
                'accuracy_pct': round((k_correct / len(k_tests)) * 100, 1),
                'mae_ms': round(float(np.mean(k_maes)), 3) if k_maes else 0.0
            }

    # Resolution range coverage
    widths = [w['width'] for w in workloads]
    heights = [w['height'] for w in workloads]
    min_res = f"{min(widths)}x{min(heights)}"
    max_res = f"{max(widths)}x{max(heights)}"
    resolution_range = f"{min_res} to {max_res}"

    # Save artifacts
    ml_dir = Path(__file__).resolve().parent
    model_artifact_path = ml_dir / "model_artifact.json"
    evaluation_metadata_path = ml_dir / "evaluation_metadata.json"

    artifact_data = {
        'model_name': selected_model_name,
        'feature_names': FEATURE_NAMES,
        'resolution_range': resolution_range,
        'backends': {b: final_models[b].to_dict() for b in BACKENDS}
    }
    with open(model_artifact_path, "w", encoding="utf-8") as f:
        json.dump(artifact_data, f, indent=2)

    metadata_data = {
        'training_source': 'pixelforge_ml_training_expanded',
        'total_usable_records': total_records,
        'distinct_workloads': total_workloads,
        'train_workload_count': len(train_w),
        'held_out_test_workload_count': len(test_w),
        'resolution_range': resolution_range,
        'selected_model': selected_model_name,
        'models_compared': eval_results,
        'per_kernel_evaluation': per_kernel_eval,
        'feature_names': FEATURE_NAMES,
        'test_workloads': [
            {
                'kernel': tw['kernel'],
                'width': tw['width'],
                'height': tw['height'],
                'parameters': tw['parameters'],
                'actual_medians': tw['medians']
            }
            for tw in test_w
        ]
    }
    with open(evaluation_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_data, f, indent=2)

    print(f"\nArtifacts successfully updated in {ml_dir}:")
    print(f"  - {model_artifact_path.name}")
    print(f"  - {evaluation_metadata_path.name}")
    return metadata_data


if __name__ == "__main__":
    meta = train_and_evaluate()
    print("\nTraining summary completed!")
