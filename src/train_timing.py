"""Stage 4: Multi-class goal timing distribution across 6 match intervals.

Intervals:
  0: 0-15'
  1: 16-30'
  2: 31-45'+
  3: 46-60'
  4: 61-75'
  5: 76-90'+

Supports regularized multinomial Logistic Regression (``--backend logreg``, default for
well-calibrated probabilities on small/medium goal-event counts) and regularized shallow
LightGBM with early stopping (``--backend lightgbm``), plus validation temperature scaling.
"""

from __future__ import annotations

import argparse
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.config import (
    METRICS_TIMING_PATH,
    RANDOM_SEED,
    STAGE4_MODEL_PATH,
    STAGE4_PREDS_PATH,
    TIME_BIN_TO_IDX,
    TIME_BINS,
    TIMING_FEATURES_PATH,
    ensure_dirs,
    print_df_summary,
    save_json,
)
from src.evaluate import evaluate_multiclass, multiclass_log_loss
from src.features import chronological_split


def _predict_full_6class_proba(model: Any, X: pd.DataFrame, n_classes: int = 6) -> np.ndarray:
    """Ensure predicted probability array always has shape ``(N, 6)`` even if tiny debug splits miss a class."""
    raw = np.asarray(model.predict_proba(X), dtype=float)
    if raw.shape[1] == n_classes:
        return raw
    full = np.full((len(X), n_classes), 1e-6, dtype=float)
    for col_idx, cls_label in enumerate(model.classes_):
        full[:, int(cls_label)] = raw[:, col_idx]
    full /= full.sum(axis=1, keepdims=True)
    return full


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling to probability distributions."""
    t = max(float(temperature), 0.1)
    log_p = np.log(np.clip(probs, 1e-12, 1.0)) / t
    log_p -= log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def _fit_temperature(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Find scalar temperature T >= 0.5 minimizing validation multi-class log-loss."""
    if len(y_val) < 10:
        return 1.0

    def _obj(temp: float) -> float:
        return multiclass_log_loss(y_val, _apply_temperature(val_probs, temp))

    res = minimize_scalar(_obj, bounds=(0.5, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _build_timing_model(backend: str, n_estimators: int, seed: int) -> Any:
    if backend == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.15, max_iter=500, random_state=seed),
        )

    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        objective="multiclass",
        num_class=len(TIME_BINS),
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=7,
        max_depth=3,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=25,
        reg_alpha=1.0,
        reg_lambda=10.0,
        random_state=seed,
        verbosity=-1,
    )


def train_stage4_timing(
    backend: str = "logreg",
    n_estimators: int = 200,
    sample: bool = False,
) -> dict[str, Any]:
    """Train Stage 4 6-class goal timing classifier with validation temperature scaling."""
    ensure_dirs()
    df = pd.read_parquet(TIMING_FEATURES_PATH)
    df["target_bin"] = df["time_bin"].map(TIME_BIN_TO_IDX)
    df = df.dropna(subset=["target_bin"]).copy()
    df["target_bin"] = df["target_bin"].astype(int)

    feature_cols = [
        *[f"att_bin_{i}" for i in range(len(TIME_BINS))],
        *[f"def_bin_{i}" for i in range(len(TIME_BINS))],
        "is_home",
    ]

    train_df, val_df, test_df = chronological_split(df, date_col="date", season_col="season")

    n_trees = min(n_estimators, 60) if sample else n_estimators
    model = _build_timing_model(backend=backend, n_estimators=n_trees, seed=RANDOM_SEED)

    if backend == "lightgbm" and not val_df.empty and val_df["target_bin"].nunique() == len(TIME_BINS):
        import lightgbm as lgb

        model.fit(
            train_df[feature_cols],
            train_df["target_bin"],
            eval_set=[(val_df[feature_cols], val_df["target_bin"])],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
    else:
        model.fit(train_df[feature_cols], train_df["target_bin"])

    # Post-hoc temperature scaling fitted strictly on validation split
    temperature = 1.0
    if not val_df.empty:
        val_raw = _predict_full_6class_proba(model, val_df[feature_cols], n_classes=len(TIME_BINS))
        temperature = _fit_temperature(val_df["target_bin"].to_numpy(dtype=int), val_raw)

    joblib.dump(
        {
            "model": model,
            "feature_cols": feature_cols,
            "time_bins": TIME_BINS,
            "backend": backend,
            "temperature": temperature,
        },
        STAGE4_MODEL_PATH,
    )

    prob_cols = [f"p_bin_{b}" for b in TIME_BINS]
    split_frames: list[pd.DataFrame] = []
    for split_name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if part.empty:
            continue
        raw_probs = _predict_full_6class_proba(model, part[feature_cols], n_classes=len(TIME_BINS))
        probs = _apply_temperature(raw_probs, temperature)
        out = part[["event_id", "match_id", "date", "team", "opponent", "minute", "time_bin", "target_bin"]].copy()
        out["split"] = split_name
        for idx, col_name in enumerate(prob_cols):
            out[col_name] = np.round(probs[:, idx], 5)
        split_frames.append(out)

    preds_df = pd.concat(split_frames, ignore_index=True)
    preds_df.to_parquet(STAGE4_PREDS_PATH, index=False)

    def _eval_part(part: pd.DataFrame) -> dict[str, Any]:
        if part.empty:
            return {}
        return evaluate_multiclass(
            part["target_bin"].to_numpy(dtype=int),
            part[prob_cols].to_numpy(dtype=float),
        )

    val_metrics = _eval_part(preds_df[preds_df["split"] == "val"])
    test_metrics = _eval_part(preds_df[preds_df["split"] == "test"])

    metrics = {
        "stage": "stage4_timing",
        "backend": backend,
        "temperature": round(temperature, 4),
        "classes": TIME_BINS,
        "n_features": len(feature_cols),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(metrics, METRICS_TIMING_PATH)

    print_df_summary("stage4_predictions", preds_df[["match_id", "team", "time_bin", *prob_cols[:3]]])
    print(
        f"[stage4_timing:{backend}] T={temperature:.2f} test rps={test_metrics.get('rps')} "
        f"log_loss={test_metrics.get('log_loss')} ece={test_metrics.get('calibration', {}).get('ece')}"
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: Train 6-interval goal timing classifier.")
    parser.add_argument("--backend", choices=["logreg", "lightgbm"], default="logreg")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--sample", action="store_true", help="Use lightweight tree count for quick CPU check.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_stage4_timing(backend=args.backend, n_estimators=args.n_estimators, sample=args.sample)
