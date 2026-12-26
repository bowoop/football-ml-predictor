"""Stage 2: Dixon-Coles / Bivariate Poisson exact score (0-5) & Win/Draw/Loss model.

Consumes Stage 1 expected goals (``pred_xg_home``, ``pred_xg_away``), calibrates goal
intensities (lambda_home, lambda_away) and low-score correlation parameter (rho or lambda_3)
via Maximum Likelihood Estimation, outputs a 6x6 score matrix (0..5 goals per side) and
W/D/L probabilities, and saves metrics to ``metrics_score.json``.
"""

from __future__ import annotations

import argparse
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

from src.config import (
    MAX_GOALS_GRID,
    METRICS_SCORE_PATH,
    STAGE1_PREDS_PATH,
    STAGE2_MODEL_PATH,
    STAGE2_PREDS_PATH,
    ensure_dirs,
    print_df_summary,
    save_json,
)
from src.evaluate import evaluate_multiclass


def _dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float) -> float:
    """Dixon-Coles (1997) low-score dependence correction factor tau(x, y)."""
    if x == 0 and y == 0:
        return 1.0 - lam_h * lam_a * rho
    if x == 0 and y == 1:
        return 1.0 + lam_h * rho
    if x == 1 and y == 0:
        return 1.0 + lam_a * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def _bivariate_poisson_pmf(x: int, y: int, lam1: float, lam2: float, lam3: float) -> float:
    """Exact Bivariate Poisson joint PMF P(X=x, Y=y) with covariance parameter lambda_3."""
    if lam3 <= 1e-12:
        return float(poisson.pmf(x, lam1) * poisson.pmf(y, lam2))
    lam1 = max(lam1, 1e-9)
    lam2 = max(lam2, 1e-9)
    total = 0.0
    max_k = min(x, y)
    for k in range(max_k + 1):
        log_term = (
            -(lam1 + lam2 + lam3)
            + (x - k) * np.log(lam1)
            + (y - k) * np.log(lam2)
            + k * np.log(lam3)
            - gammaln(x - k + 1)
            - gammaln(y - k + 1)
            - gammaln(k + 1)
        )
        total += float(np.exp(log_term))
    return total


class ScoreDistributionModel:
    """Calibrated Dixon-Coles or Bivariate Poisson scoreline probability model."""

    def __init__(self, model_type: str = "dixon_coles", max_goals: int = MAX_GOALS_GRID) -> None:
        if model_type not in ("dixon_coles", "bivariate_poisson"):
            raise ValueError("model_type must be 'dixon_coles' or 'bivariate_poisson'.")
        self.model_type = model_type
        self.max_goals = max_goals
        # Log-linear calibration: log(lambda) = a + b * log(pred_xg)
        self.a_home: float = 0.0
        self.b_home: float = 1.0
        self.a_away: float = 0.0
        self.b_away: float = 1.0
        self.rho: float = 0.0  # Dixon-Coles correlation
        self.lambda3: float = 0.05  # Bivariate Poisson shared component

    def calibrate_lambdas(self, xg_home: np.ndarray, xg_away: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        log_xh = np.log(np.clip(xg_home, 0.05, 8.0))
        log_xa = np.log(np.clip(xg_away, 0.05, 8.0))
        lam_h = np.exp(np.clip(self.a_home + self.b_home * log_xh, -3.0, 2.2))
        lam_a = np.exp(np.clip(self.a_away + self.b_away * log_xa, -3.0, 2.2))
        return lam_h, lam_a

    def fit(
        self,
        pred_xg_home: np.ndarray,
        pred_xg_away: np.ndarray,
        goals_home: np.ndarray,
        goals_away: np.ndarray,
    ) -> "ScoreDistributionModel":
        """Fit intensity calibration and dependence parameter via MLE."""
        xh = np.asarray(pred_xg_home, dtype=float)
        xa = np.asarray(pred_xg_away, dtype=float)
        gh = np.asarray(goals_home, dtype=int)
        ga = np.asarray(goals_away, dtype=int)
        log_xh = np.log(np.clip(xh, 0.05, 8.0))
        log_xa = np.log(np.clip(xa, 0.05, 8.0))

        def _nll(params: np.ndarray) -> float:
            a_h, b_h, a_a, b_a, dep = params
            lam_h = np.exp(np.clip(a_h + b_h * log_xh, -3.0, 2.2))
            lam_a = np.exp(np.clip(a_a + b_a * log_xa, -3.0, 2.2))

            if self.model_type == "dixon_coles":
                base_ll = poisson.logpmf(gh, lam_h) + poisson.logpmf(ga, lam_a)
                taus = np.array(
                    [_dixon_coles_tau(int(x), int(y), float(lh), float(la), float(dep)) for x, y, lh, la in zip(gh, ga, lam_h, lam_a)]
                )
                if np.any(taus <= 1e-6):
                    return 1e9
                ll = base_ll + np.log(taus)
                # Stronger L2 regularization toward neutral calibration (a=0, b=1, rho=0)
                # prevents over-amplifying Stage 1 variance on small validation splits.
                reg = 0.25 * (a_h**2 + (b_h - 1.0) ** 2 + a_a**2 + (b_a - 1.0) ** 2 + 2.0 * dep**2)
                return float(-np.mean(ll) + reg)

            # Bivariate Poisson NLL
            lam3 = max(float(dep), 0.0)
            probs = np.array(
                [
                    _bivariate_poisson_pmf(
                        int(x),
                        int(y),
                        max(float(lh) - lam3, 0.02),
                        max(float(la) - lam3, 0.02),
                        lam3,
                    )
                    for x, y, lh, la in zip(gh, ga, lam_h, lam_a)
                ]
            )
            probs = np.clip(probs, 1e-12, 1.0)
            reg = 0.25 * (a_h**2 + (b_h - 1.0) ** 2 + a_a**2 + (b_a - 1.0) ** 2 + 2.0 * lam3**2)
            return float(-np.mean(np.log(probs)) + reg)

        if self.model_type == "dixon_coles":
            init = np.array([0.0, 0.85, 0.0, 0.85, -0.04], dtype=float)
            bounds = [(-0.6, 0.6), (0.3, 1.25), (-0.6, 0.6), (0.3, 1.25), (-0.15, 0.15)]
        else:
            init = np.array([0.0, 0.85, 0.0, 0.85, 0.05], dtype=float)
            bounds = [(-0.6, 0.6), (0.3, 1.25), (-0.6, 0.6), (0.3, 1.25), (0.0, 0.35)]

        res = minimize(_nll, init, method="L-BFGS-B", bounds=bounds)
        self.a_home, self.b_home, self.a_away, self.b_away, dep_val = [float(v) for v in res.x]
        if self.model_type == "dixon_coles":
            self.rho = dep_val
        else:
            self.lambda3 = dep_val
        return self

    def predict_score_matrix(self, lam_h: float, lam_a: float) -> np.ndarray:
        """Return normalized ``(max_goals+1, max_goals+1)`` score probability matrix for 0..5 goals."""
        size = self.max_goals + 1
        mat = np.zeros((size, size), dtype=float)

        if self.model_type == "dixon_coles":
            p_h = poisson.pmf(np.arange(size), lam_h)
            p_a = poisson.pmf(np.arange(size), lam_a)
            mat = np.outer(p_h, p_a)
            for x in (0, 1):
                for y in (0, 1):
                    mat[x, y] *= max(_dixon_coles_tau(x, y, lam_h, lam_a, self.rho), 1e-6)
        else:
            lam1 = max(lam_h - self.lambda3, 0.02)
            lam2 = max(lam_a - self.lambda3, 0.02)
            for x in range(size):
                for y in range(size):
                    mat[x, y] = _bivariate_poisson_pmf(x, y, lam1, lam2, self.lambda3)

        total = float(mat.sum())
        if total > 0:
            mat /= total
        return mat

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict calibrated lambdas, W/D/L probabilities, and top exact scoreline (0-5)."""
        home_col = "pred_expected_goals_home" if "pred_expected_goals_home" in df.columns else "pred_xg_home"
        away_col = "pred_expected_goals_away" if "pred_expected_goals_away" in df.columns else "pred_xg_away"
        lam_h_arr, lam_a_arr = self.calibrate_lambdas(
            df[home_col].to_numpy(dtype=float),
            df[away_col].to_numpy(dtype=float),
        )

        rows: list[dict[str, Any]] = []
        for lam_h, lam_a in zip(lam_h_arr, lam_a_arr):
            mat = self.predict_score_matrix(float(lam_h), float(lam_a))
            p_home = float(np.tril(mat, k=-1).sum())
            p_draw = float(np.trace(mat))
            p_away = float(np.triu(mat, k=1).sum())

            best_idx = int(np.argmax(mat))
            best_h, best_a = divmod(best_idx, mat.shape[1])

            row: dict[str, Any] = {
                "lambda_home": round(float(lam_h), 5),
                "lambda_away": round(float(lam_a), 5),
                "p_home": round(p_home, 5),
                "p_draw": round(p_draw, 5),
                "p_away": round(p_away, 5),
                "most_likely_score": f"{best_h}-{best_a}",
                "most_likely_score_prob": round(float(mat[best_h, best_a]), 5),
            }
            rows.append(row)

        return pd.DataFrame(rows, index=df.index)


def _match_outcome_label(goals_home: np.ndarray, goals_away: np.ndarray) -> np.ndarray:
    """Encode ordered 3-way match outcome: 0=Home Win, 1=Draw, 2=Away Win."""
    return np.where(goals_home > goals_away, 0, np.where(goals_home == goals_away, 1, 2))


def train_stage2_score(model_type: str = "dixon_coles") -> dict[str, Any]:
    """Calibrate Stage 2 score model on validation split and evaluate on test split."""
    ensure_dirs()
    df = pd.read_parquet(STAGE1_PREDS_PATH)

    # Fit on validation split (out-of-sample Stage 1 predictions); fall back to train if val is small
    fit_df = df[df["split"] == "val"]
    if len(fit_df) < 10:
        fit_df = df[df["split"].isin(["train", "val"])]
    test_df = df[df["split"] == "test"]

    home_col = "pred_expected_goals_home" if "pred_expected_goals_home" in fit_df.columns else "pred_xg_home"
    away_col = "pred_expected_goals_away" if "pred_expected_goals_away" in fit_df.columns else "pred_xg_away"
    model = ScoreDistributionModel(model_type=model_type, max_goals=MAX_GOALS_GRID)
    model.fit(
        fit_df[home_col].to_numpy(),
        fit_df[away_col].to_numpy(),
        fit_df["goals_home"].to_numpy(),
        fit_df["goals_away"].to_numpy(),
    )
    joblib.dump(model, STAGE2_MODEL_PATH)

    pred_block = model.predict_batch(df)
    market_cols = [c for c in ("market_p_home", "market_p_draw", "market_p_away") if c in df.columns]
    full_preds = pd.concat(
        [
            df[["match_id", "date", "season", "home_team", "away_team", "goals_home", "goals_away", "split", *market_cols]].reset_index(drop=True),
            pred_block.reset_index(drop=True),
        ],
        axis=1,
    )
    full_preds.to_parquet(STAGE2_PREDS_PATH, index=False)

    val_part = full_preds[full_preds["split"] == "val"]
    test_part = full_preds[full_preds["split"] == "test"]

    def _eval_part(part: pd.DataFrame) -> dict[str, Any]:
        if part.empty:
            return {}
        y_true = _match_outcome_label(part["goals_home"].to_numpy(), part["goals_away"].to_numpy())
        y_prob = part[["p_home", "p_draw", "p_away"]].to_numpy(dtype=float)
        return evaluate_multiclass(y_true, y_prob)

    market_benchmark: dict[str, Any] = {}
    if len(market_cols) == 3 and not test_part.empty:
        valid_mkt = test_part.dropna(subset=market_cols)
        if not valid_mkt.empty:
            y_true_m = _match_outcome_label(valid_mkt["goals_home"].to_numpy(), valid_mkt["goals_away"].to_numpy())
            y_prob_m = valid_mkt[market_cols].to_numpy(dtype=float)
            market_benchmark = evaluate_multiclass(y_true_m, y_prob_m)

    metrics = {
        "stage": "stage2_score",
        "model_type": model_type,
        "max_goals_grid": MAX_GOALS_GRID,
        "params": {
            "a_home": round(model.a_home, 5),
            "b_home": round(model.b_home, 5),
            "a_away": round(model.a_away, 5),
            "b_away": round(model.b_away, 5),
            "rho": round(model.rho, 5),
            "lambda3": round(model.lambda3, 5),
        },
        "val": _eval_part(val_part),
        "test": _eval_part(test_part),
        "market_benchmark_test": market_benchmark,
    }
    save_json(metrics, METRICS_SCORE_PATH)

    print_df_summary(
        "stage2_predictions",
        full_preds[["match_id", "split", "lambda_home", "lambda_away", "p_home", "p_draw", "p_away", "most_likely_score"]],
    )
    print(f"[stage2_score] test rps={metrics['test'].get('rps')} log_loss={metrics['test'].get('log_loss')}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Fit Dixon-Coles / Bivariate Poisson score model.")
    parser.add_argument(
        "--model-type",
        choices=["dixon_coles", "bivariate_poisson"],
        default="dixon_coles",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_stage2_score(model_type=args.model_type)
