"""Football-specific evaluation metrics and compact JSON summary aggregator.

Implemented metrics:
  - Ranked Probability Score (RPS)
  - Multi-class & Binary Log-Loss
  - Multi-class & Binary Brier Score
  - Calibration Curve data & Expected Calibration Error (ECE)
  - MAE & RMSE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    METRICS_PLAYERS_PATH,
    METRICS_SCORE_PATH,
    METRICS_STATS_PATH,
    METRICS_SUMMARY_PATH,
    METRICS_TIMING_PATH,
    save_json,
)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def _normalize_probs(y_prob: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    probs = np.asarray(y_prob, dtype=float)
    probs = np.clip(probs, eps, 1.0 - eps)
    if probs.ndim == 2:
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
        probs = probs / row_sums
    return probs


def multiclass_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    """Multi-class negative log-likelihood for integer labels ``0..K-1``."""
    yt = np.asarray(y_true, dtype=int).ravel()
    probs = _normalize_probs(y_prob, eps=eps)
    n = len(yt)
    if n == 0:
        return float("nan")
    picked = np.clip(probs[np.arange(n), yt], eps, 1.0)
    return float(-np.mean(np.log(picked)))


def binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    """Binary cross-entropy / log-loss."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=float).ravel(), eps, 1.0 - eps)
    if len(yt) == 0:
        return float("nan")
    return float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier Score supporting both binary (1D) and multi-class (2D) probability arrays."""
    probs = np.asarray(y_prob, dtype=float)
    if probs.ndim == 1:
        yt = np.asarray(y_true, dtype=float).ravel()
        return float(np.mean((probs - yt) ** 2))

    yt_int = np.asarray(y_true, dtype=int).ravel()
    n, k = probs.shape
    if n == 0:
        return float("nan")
    one_hot = np.zeros((n, k), dtype=float)
    one_hot[np.arange(n), yt_int] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def ranked_probability_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Constantinou & Fenton Ranked Probability Score (RPS) for ordered classes.

    Suitable for 3-way match results (Home/Draw/Away) and ordered goal-timing bins.
    """
    probs = _normalize_probs(y_prob)
    yt_int = np.asarray(y_true, dtype=int).ravel()
    n, k = probs.shape
    if n == 0 or k < 2:
        return float("nan")

    one_hot = np.zeros((n, k), dtype=float)
    one_hot[np.arange(n), yt_int] = 1.0

    cum_pred = np.cumsum(probs, axis=1)[:, :-1]
    cum_true = np.cumsum(one_hot, axis=1)[:, :-1]
    rps_per_sample = np.sum((cum_pred - cum_true) ** 2, axis=1) / float(k - 1)
    return float(np.mean(rps_per_sample))


def calibration_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute binned calibration curve data and Expected Calibration Error (ECE).

    For multi-class ``y_prob`` (shape ``(N, K)``), evaluates one-vs-rest pooled calibration.
    """
    probs = np.asarray(y_prob, dtype=float)
    if probs.ndim == 2:
        yt_int = np.asarray(y_true, dtype=int).ravel()
        n, k = probs.shape
        one_hot = np.zeros((n, k), dtype=float)
        one_hot[np.arange(n), yt_int] = 1.0
        p_flat = probs.ravel()
        y_flat = one_hot.ravel()
    else:
        p_flat = probs.ravel()
        y_flat = np.asarray(y_true, dtype=float).ravel()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred: list[float | None] = []
    empirical: list[float | None] = []
    counts: list[int] = []

    total = len(p_flat)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p_flat >= lo) & (p_flat <= hi)
        else:
            mask = (p_flat >= lo) & (p_flat < hi)
        cnt = int(np.sum(mask))
        counts.append(cnt)
        if cnt == 0:
            mean_pred.append(None)
            empirical.append(None)
        else:
            mp = float(np.mean(p_flat[mask]))
            emp = float(np.mean(y_flat[mask]))
            mean_pred.append(round(mp, 4))
            empirical.append(round(emp, 4))
            ece += (cnt / max(total, 1)) * abs(mp - emp)

    return {
        "n_bins": n_bins,
        "ece": round(float(ece), 5),
        "bin_edges": [round(float(e), 3) for e in edges],
        "mean_predicted_prob": mean_pred,
        "empirical_prob": empirical,
        "bin_counts": counts,
    }


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return MAE and RMSE for regression targets."""
    return {
        "mae": round(mae(y_true, y_pred), 5),
        "rmse": round(rmse(y_true, y_pred), 5),
    }


def evaluate_multiclass(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Return RPS, Multi-class Log-Loss, Brier Score, Accuracy, and Calibration data."""
    yt = np.asarray(y_true, dtype=int).ravel()
    probs = _normalize_probs(y_prob)
    acc = float(np.mean(np.argmax(probs, axis=1) == yt)) if len(yt) > 0 else float("nan")
    return {
        "rps": round(ranked_probability_score(yt, probs), 5),
        "log_loss": round(multiclass_log_loss(yt, probs), 5),
        "brier_score": round(brier_score(yt, probs), 5),
        "accuracy": round(acc, 5),
        "calibration": calibration_curve_data(yt, probs, n_bins=n_bins),
    }


def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Return Binary Log-Loss, Brier Score, and Calibration data."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=float).ravel(), 1e-15, 1.0 - 1e-15)
    return {
        "log_loss": round(binary_log_loss(yt, yp), 5),
        "brier_score": round(brier_score(yt, yp), 5),
        "calibration": calibration_curve_data(yt, yp, n_bins=n_bins),
    }


def aggregate_metrics() -> dict[str, Any]:
    """Read all stage JSON metric files, write ``metrics_summary.json``, and print compact overview."""
    stage_files: dict[str, Path] = {
        "stage1_stats": METRICS_STATS_PATH,
        "stage2_score": METRICS_SCORE_PATH,
        "stage3_players": METRICS_PLAYERS_PATH,
        "stage4_timing": METRICS_TIMING_PATH,
    }

    summary: dict[str, Any] = {}
    for stage_name, path in stage_files.items():
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                summary[stage_name] = json.load(fh)
        else:
            summary[stage_name] = {"status": "missing", "expected_path": str(path)}

    save_json(summary, METRICS_SUMMARY_PATH)

    print("=== Football ML Pipeline Metrics Summary ===")
    for stage_name, payload in summary.items():
        if payload.get("status") == "missing":
            print(f"- {stage_name}: MISSING ({payload['expected_path']})")
            continue
        test_block = payload.get("test", payload.get("overall_test", {}))
        compact = {
            k: v
            for k, v in test_block.items()
            if isinstance(v, (int, float, str))
        }
        if "calibration" in test_block and isinstance(test_block["calibration"], dict):
            compact["ece"] = test_block["calibration"].get("ece")
        print(f"- {stage_name}: {compact}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate and print concise football pipeline metrics.")
    parser.parse_args()
    aggregate_metrics()
