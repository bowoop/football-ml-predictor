"""Stage 1: Multi-output match stats prediction (LightGBM / CatBoost).

Predicts match-level stats for both teams:
  - ``xg_home``, ``xg_away``
  - ``shots_home``, ``shots_away``
  - ``shots_on_target_home``, ``shots_on_target_away``
  - ``possession_home``, ``possession_away``

Persists model to ``stage1_stats_model.joblib``, predictions to ``stage1_predictions.parquet``,
and MAE/RMSE metrics to ``metrics_stats.json``.
"""

from __future__ import annotations

import argparse
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MATCH_FEATURES_PATH,
    METRICS_STATS_PATH,
    RANDOM_SEED,
    STAGE1_MODEL_PATH,
    STAGE1_PREDS_PATH,
    STAGE1_TARGETS,
    ensure_dirs,
    print_df_summary,
    save_json,
)
from src.evaluate import evaluate_regression
from src.features import chronological_split, get_match_feature_columns


STAGE1_GOAL_TARGETS: list[str] = ["goals_home", "goals_away"]


class MultiOutputStatsModel:
    """Per-target LightGBM, CatBoost, or Ridge wrapper with football domain post-processing.

    Trains Poisson-objective regressors directly on actual ``goals_home`` / ``goals_away``
    alongside match stats targets so high-scoring clinical teams (e.g. Barcelona, Bayern)
    are not artificially compressed by shot-only xG proxies.
    """

    def __init__(
        self,
        targets: list[str] = STAGE1_TARGETS,
        backend: str = "lightgbm",
        seed: int = RANDOM_SEED,
        n_estimators: int = 300,
    ) -> None:
        self.targets = list(dict.fromkeys([*targets, *STAGE1_GOAL_TARGETS]))
        self.backend = backend
        self.seed = seed
        self.n_estimators = n_estimators
        self.feature_cols: list[str] = []
        self.estimators: dict[str, Any] = {}

    def _build_estimator(self, n_train: int = 0, target: str = "") -> Any:
        is_goal_target = target in STAGE1_GOAL_TARGETS
        if self.backend == "ridge":
            from sklearn.linear_model import RidgeCV
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 25)))
        if self.backend == "catboost":
            from catboost import CatBoostRegressor

            return CatBoostRegressor(
                loss_function="Poisson" if is_goal_target else "RMSE",
                iterations=self.n_estimators,
                learning_rate=0.03,
                depth=5 if n_train >= 2000 else 4,
                l2_leaf_reg=5.0 if n_train >= 2000 else 10.0,
                random_seed=self.seed,
                verbose=0,
            )
        from lightgbm import LGBMRegressor

        # Adaptive capacity: larger 10k-match datasets need deeper trees so strong vs weak teams
        # are not over-compressed toward the league average (~1.5 vs 1.2).
        is_large = n_train >= 2000
        return LGBMRegressor(
            objective="poisson" if is_goal_target else "regression",
            n_estimators=self.n_estimators,
            learning_rate=0.03,
            num_leaves=15 if is_large else 7,
            max_depth=5 if is_large else 3,
            subsample=0.8 if is_large else 0.75,
            subsample_freq=1,
            colsample_bytree=0.7 if is_large else 0.6,
            min_child_samples=25 if is_large else 20,
            reg_alpha=0.5 if is_large else 1.0,
            reg_lambda=2.0 if is_large else 5.0,
            random_state=self.seed,
            verbosity=-1,
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        val_df: pd.DataFrame | None = None,
    ) -> "MultiOutputStatsModel":
        self.feature_cols = list(feature_cols)
        X_train = train_df[self.feature_cols]
        n_train = len(X_train)
        has_val = val_df is not None and not val_df.empty

        for target in self.targets:
            y_train = train_df[target].astype(float)
            est = self._build_estimator(n_train=n_train, target=target)
            if has_val and self.backend == "catboost":
                est.fit(
                    X_train,
                    y_train,
                    eval_set=(val_df[self.feature_cols], val_df[target].astype(float)),
                    early_stopping_rounds=30,
                    verbose=False,
                )
            elif has_val and self.backend == "lightgbm":
                import lightgbm as lgb

                est.fit(
                    X_train,
                    y_train,
                    eval_set=[(val_df[self.feature_cols], val_df[target].astype(float))],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                est.fit(X_train, y_train)
            self.estimators[target] = est
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols]
        preds = pd.DataFrame(index=df.index)
        for target in self.targets:
            raw_pred = np.asarray(self.estimators[target].predict(X), dtype=float)
            preds[f"pred_{target}"] = raw_pred

        # Enforce physical football constraints
        for side in ("home", "away"):
            if f"pred_goals_{side}" in preds:
                preds[f"pred_goals_{side}"] = preds[f"pred_goals_{side}"].clip(lower=0.05)
            if f"pred_xg_{side}" in preds:
                preds[f"pred_xg_{side}"] = preds[f"pred_xg_{side}"].clip(lower=0.05)
            if f"pred_goals_{side}" in preds and f"pred_xg_{side}" in preds:
                # Blend actual Poisson goal rate (70%) + shot-based xG (30%) for Stage 2 input
                preds[f"pred_expected_goals_{side}"] = (
                    0.70 * preds[f"pred_goals_{side}"] + 0.30 * preds[f"pred_xg_{side}"]
                ).clip(lower=0.05)
            if f"pred_shots_{side}" in preds:
                preds[f"pred_shots_{side}"] = preds[f"pred_shots_{side}"].clip(lower=0.5)
            if f"pred_shots_on_target_{side}" in preds and f"pred_shots_{side}" in preds:
                preds[f"pred_shots_on_target_{side}"] = np.minimum(
                    preds[f"pred_shots_on_target_{side}"].clip(lower=0.0),
                    preds[f"pred_shots_{side}"],
                )

        if "pred_possession_home" in preds and "pred_possession_away" in preds:
            total_poss = (preds["pred_possession_home"] + preds["pred_possession_away"]).clip(lower=1.0)
            preds["pred_possession_home"] = (preds["pred_possession_home"] / total_poss) * 100.0
            preds["pred_possession_away"] = 100.0 - preds["pred_possession_home"]

        return preds


def _evaluate_split(df: pd.DataFrame, preds: pd.DataFrame, targets: list[str]) -> dict[str, Any]:
    per_target: dict[str, dict[str, float]] = {}
    maes: list[float] = []
    rmses: list[float] = []
    for target in targets:
        res = evaluate_regression(df[target].to_numpy(), preds[f"pred_{target}"].to_numpy())
        per_target[target] = res
        maes.append(res["mae"])
        rmses.append(res["rmse"])
    return {
        "macro_mae": round(float(np.mean(maes)), 5),
        "macro_rmse": round(float(np.mean(rmses)), 5),
        "xg_home_mae": per_target["xg_home"]["mae"],
        "xg_away_mae": per_target["xg_away"]["mae"],
        "per_target": per_target,
    }


def train_stage1_stats(
    backend: str = "lightgbm",
    n_estimators: int = 300,
    sample: bool = False,
) -> dict[str, Any]:
    """Train Stage 1 match stats model using strict chronological splitting."""
    ensure_dirs()
    df = pd.read_parquet(MATCH_FEATURES_PATH)
    feature_cols = get_match_feature_columns(df)
    if not feature_cols:
        raise ValueError("No Stage 1 feature columns found. Run src/features.py first.")

    train_df, val_df, test_df = chronological_split(df, date_col="date", season_col="season")

    n_trees = min(n_estimators, 60) if sample else n_estimators
    model = MultiOutputStatsModel(
        targets=STAGE1_TARGETS,
        backend=backend,
        seed=RANDOM_SEED,
        n_estimators=n_trees,
    )
    model.fit(train_df, feature_cols=feature_cols, val_df=val_df)

    # Save model artifact
    joblib.dump(model, STAGE1_MODEL_PATH)

    # Generate predictions across splits so Stage 2 can calibrate on val and test on test
    market_cols = [c for c in ("market_p_home", "market_p_draw", "market_p_away") if c in df.columns]
    split_frames: list[pd.DataFrame] = []
    for split_name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if part.empty:
            continue
        p_df = model.predict(part)
        combined = pd.concat(
            [
                part[["match_id", "date", "season", "home_team", "away_team", "goals_home", "goals_away", *STAGE1_TARGETS, *market_cols]].reset_index(drop=True),
                p_df.reset_index(drop=True),
            ],
            axis=1,
        )
        combined["split"] = split_name
        split_frames.append(combined)

    all_preds = pd.concat(split_frames, ignore_index=True)
    all_preds.to_parquet(STAGE1_PREDS_PATH, index=False)

    val_metrics = _evaluate_split(val_df, model.predict(val_df), STAGE1_TARGETS) if not val_df.empty else {}
    test_metrics = _evaluate_split(test_df, model.predict(test_df), STAGE1_TARGETS) if not test_df.empty else {}

    metrics = {
        "stage": "stage1_stats",
        "backend": backend,
        "n_features": len(feature_cols),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(metrics, METRICS_STATS_PATH)

    print_df_summary("stage1_predictions", all_preds[["match_id", "split", "xg_home", "pred_xg_home", "xg_away", "pred_xg_away"]])
    print(f"[stage1_stats] test macro_mae={test_metrics.get('macro_mae')} macro_rmse={test_metrics.get('macro_rmse')}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: Train multi-output match stats model.")
    parser.add_argument("--backend", choices=["lightgbm", "catboost", "ridge"], default="lightgbm")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--sample", action="store_true", help="Use lightweight tree count for quick CPU check.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_stage1_stats(backend=args.backend, n_estimators=args.n_estimators, sample=args.sample)
