"""Stage 3: Player Anytime Goalscorer model (LightGBM / XGBoost) with team-lambda normalization.

Predicts individual player expected goals ``lambda_player`` from ``xg_per_90``,
``shots_per_90``, ``is_starter``, ``is_penalty_taker``, and rolling form, normalizes
per-team player lambdas so ``sum(lambda_player) == lambda_team`` (from Stage 2), and
computes Anytime Goalscorer probability:
    P(goals >= 1) = 1 - exp(-lambda_player)
"""

from __future__ import annotations

import argparse
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    METRICS_PLAYERS_PATH,
    PLAYER_FEATURE_COLS,
    PLAYER_FEATURES_PATH,
    RANDOM_SEED,
    STAGE2_PREDS_PATH,
    STAGE3_MODEL_PATH,
    STAGE3_PREDS_PATH,
    ensure_dirs,
    print_df_summary,
    save_json,
)
from src.evaluate import evaluate_binary, evaluate_regression
from src.features import chronological_split


def normalize_player_lambdas(
    df: pd.DataFrame,
    raw_lambda_col: str = "raw_lambda_player",
    team_lambda_col: str = "team_lambda",
    group_cols: tuple[str, str] = ("match_id", "team"),
) -> pd.Series:
    """Normalize player expected goals per (match_id, team) to match Stage 2 ``team_lambda``.

    Ensures ``sum_{i in team} lambda_player_i == team_lambda`` while safely handling
    degenerate zero-sum groups via equal weighting.
    """
    raw = df[raw_lambda_col].astype(float).clip(lower=1e-6)
    team_lam = df[team_lambda_col].astype(float).clip(lower=0.0)

    group_sum = raw.groupby([df[group_cols[0]], df[group_cols[1]]]).transform("sum")
    group_cnt = raw.groupby([df[group_cols[0]], df[group_cols[1]]]).transform("count").clip(lower=1)

    normalized = np.where(
        group_sum > 1e-9,
        raw * (team_lam / group_sum),
        team_lam / group_cnt,
    )
    return pd.Series(normalized, index=df.index, dtype=float)


def anytime_goalscorer_prob(lambda_player: np.ndarray | pd.Series) -> np.ndarray:
    """Convert Poisson player expected goals to Anytime Goalscorer probability: 1 - exp(-lambda)."""
    lam = np.clip(np.asarray(lambda_player, dtype=float), 0.0, 20.0)
    return 1.0 - np.exp(-lam)


def _attach_stage2_team_lambda(player_df: pd.DataFrame) -> pd.DataFrame:
    """Merge Stage 2 calibrated ``lambda_home`` / ``lambda_away`` onto player rows."""
    df = player_df.copy()
    if STAGE2_PREDS_PATH.exists():
        s2 = pd.read_parquet(STAGE2_PREDS_PATH)
        home_lam = s2[["match_id", "home_team", "lambda_home"]].rename(
            columns={"home_team": "team", "lambda_home": "team_lambda"}
        )
        away_lam = s2[["match_id", "away_team", "lambda_away"]].rename(
            columns={"away_team": "team", "lambda_away": "team_lambda"}
        )
        team_lams = pd.concat([home_lam, away_lam], ignore_index=True).drop_duplicates(subset=["match_id", "team"])
        df = df.merge(team_lams, on=["match_id", "team"], how="left")

    if "team_lambda" not in df.columns or df["team_lambda"].isna().any():
        fallback = df.groupby(["match_id", "team"])["rolling_player_xg_5"].transform("sum").clip(lower=0.2)
        if "team_lambda" not in df.columns:
            df["team_lambda"] = fallback
        else:
            df["team_lambda"] = df["team_lambda"].fillna(fallback)
    return df


def _build_player_model(backend: str, n_estimators: int, seed: int) -> Any:
    if backend == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="count:poisson",
            n_estimators=n_estimators,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbosity=0,
        )

    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        objective="poisson",
        n_estimators=n_estimators,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=15,
        random_state=seed,
        verbosity=-1,
    )


def train_stage3_players(
    backend: str = "lightgbm",
    n_estimators: int = 250,
    sample: bool = False,
) -> dict[str, Any]:
    """Train Stage 3 player Poisson model, normalize to team_lambda, and compute Anytime Goalscorer probs."""
    ensure_dirs()
    df = pd.read_parquet(PLAYER_FEATURES_PATH)
    df = _attach_stage2_team_lambda(df)

    feature_cols = [c for c in PLAYER_FEATURE_COLS if c in df.columns]
    train_df, val_df, test_df = chronological_split(df, date_col="date", season_col="season")

    n_trees = min(n_estimators, 60) if sample else n_estimators
    model = _build_player_model(backend=backend, n_estimators=n_trees, seed=RANDOM_SEED)
    model.fit(train_df[feature_cols], train_df["goals"].astype(float))

    joblib.dump({"model": model, "feature_cols": feature_cols, "backend": backend}, STAGE3_MODEL_PATH)

    split_outputs: list[pd.DataFrame] = []
    for split_name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if part.empty:
            continue
        out = part[["match_id", "date", "season", "team", "player_id", "player_name", "is_starter", "is_penalty_taker", "goals", "team_lambda"]].copy()
        out["split"] = split_name
        out["raw_lambda_player"] = np.clip(model.predict(part[feature_cols]), 1e-4, 5.0)
        out["lambda_player"] = normalize_player_lambdas(out, "raw_lambda_player", "team_lambda")
        out["p_anytime_goalscorer"] = anytime_goalscorer_prob(out["lambda_player"])
        split_outputs.append(out)

    preds_df = pd.concat(split_outputs, ignore_index=True)
    preds_df.to_parquet(STAGE3_PREDS_PATH, index=False)

    # Sanity check: verify sum(lambda_player) matches team_lambda per (match_id, team)
    team_check = preds_df.groupby(["match_id", "team"], as_index=False).agg(
        sum_lambda=("lambda_player", "sum"),
        team_lambda=("team_lambda", "first"),
    )
    max_norm_diff = float(np.max(np.abs(team_check["sum_lambda"] - team_check["team_lambda"]))) if not team_check.empty else 0.0

    def _eval_split(part: pd.DataFrame) -> dict[str, Any]:
        if part.empty:
            return {}
        y_anytime = (part["goals"].to_numpy() >= 1).astype(int)
        bin_metrics = evaluate_binary(y_anytime, part["p_anytime_goalscorer"].to_numpy())
        reg_metrics = evaluate_regression(part["goals"].to_numpy(), part["lambda_player"].to_numpy())
        return {**bin_metrics, "goals_mae": reg_metrics["mae"], "goals_rmse": reg_metrics["rmse"]}

    val_metrics = _eval_split(preds_df[preds_df["split"] == "val"])
    test_metrics = _eval_split(preds_df[preds_df["split"] == "test"])

    metrics = {
        "stage": "stage3_players",
        "backend": backend,
        "n_features": len(feature_cols),
        "max_team_lambda_alignment_error": round(max_norm_diff, 8),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(metrics, METRICS_PLAYERS_PATH)

    print_df_summary(
        "stage3_predictions",
        preds_df[["match_id", "team", "player_name", "team_lambda", "lambda_player", "p_anytime_goalscorer"]],
    )
    print(
        f"[stage3_players] test brier={test_metrics.get('brier_score')} "
        f"log_loss={test_metrics.get('log_loss')} max_align_err={max_norm_diff:.2e}"
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: Train player Anytime Goalscorer model.")
    parser.add_argument("--backend", choices=["lightgbm", "xgboost"], default="lightgbm")
    parser.add_argument("--n-estimators", type=int, default=250)
    parser.add_argument("--sample", action="store_true", help="Use lightweight tree count for quick CPU check.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_stage3_players(backend=args.backend, n_estimators=args.n_estimators, sample=args.sample)
