"""End-to-end match prediction CLI combining Stage 1, 2, 3, and 4 models.

Usage:
    python -m src.predict --home "Arsenal" --away "Chelsea"
    python -m src.predict --list-teams
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MATCH_FEATURES_PATH,
    PLAYER_FEATURES_PATH,
    STAGE1_MODEL_PATH,
    STAGE2_MODEL_PATH,
    STAGE3_MODEL_PATH,
    STAGE4_MODEL_PATH,
    TIME_BINS,
    TIMING_FEATURES_PATH,
)
from src.train_players import anytime_goalscorer_prob
from src.train_score import ScoreDistributionModel  # noqa: F401 (needed when unpickling __main__ artifacts)
from src.train_stats import MultiOutputStatsModel  # noqa: F401 (needed when unpickling __main__ artifacts)
from src.train_timing import _apply_temperature, _predict_full_6class_proba


def _latest_team_row(
    match_feats: pd.DataFrame,
    team: str,
    side: str,
    feature_cols: list[str],
) -> dict[str, float]:
    """Extract the most recent rolling form values for ``team`` to build a pre-match row."""
    as_home = match_feats[match_feats["home_team"] == team]
    as_away = match_feats[match_feats["away_team"] == team]

    if as_home.empty and as_away.empty:
        available = sorted(set(match_feats["home_team"]).union(set(match_feats["away_team"])))
        raise ValueError(f"Team '{team}' not found. Available teams ({len(available)}): {available[:15]}")

    last_home = as_home.sort_values("date").iloc[-1] if not as_home.empty else None
    last_away = as_away.sort_values("date").iloc[-1] if not as_away.empty else None

    if last_home is not None and (last_away is None or last_home["date"] >= last_away["date"]):
        latest_any = last_home
        any_prefix = "home_"
    else:
        latest_any = last_away
        any_prefix = "away_"

    venue_row = last_home if side == "home" else last_away
    venue_prefix = f"{side}_"

    values: dict[str, float] = {}
    for col in feature_cols:
        if not col.startswith(f"{side}_"):
            continue
        suffix = col[len(side) + 1 :]
        if "_venue_" in suffix and venue_row is not None and f"{venue_prefix}{suffix}" in venue_row.index:
            values[col] = float(venue_row[f"{venue_prefix}{suffix}"])
        elif f"{any_prefix}{suffix}" in latest_any.index:
            values[col] = float(latest_any[f"{any_prefix}{suffix}"])
        elif col in match_feats.columns:
            values[col] = float(match_feats[col].median())

    values[f"{side}_rest_days"] = 7.0
    return values


def _build_fixture_feature_row(
    match_feats: pd.DataFrame,
    home_team: str,
    away_team: str,
    feature_cols: list[str],
) -> pd.DataFrame:
    row: dict[str, float] = {}
    row.update(_latest_team_row(match_feats, home_team, side="home", feature_cols=feature_cols))
    row.update(_latest_team_row(match_feats, away_team, side="away", feature_cols=feature_cols))
    row["rest_days_diff"] = row.get("home_rest_days", 7.0) - row.get("away_rest_days", 7.0)

    league_avg_xg = float(((match_feats["xg_home"] + match_feats["xg_away"]) / 2.0).mean())
    league_avg_xg = max(league_avg_xg, 0.5)
    row["home_opponent_adjusted_xg"] = row.get("home_roll_xg_all_5", 1.35) * (
        row.get("away_roll_xg_conceded_all_5", 1.35) / league_avg_xg
    )
    row["away_opponent_adjusted_xg"] = row.get("away_roll_xg_all_5", 1.35) * (
        row.get("home_roll_xg_conceded_all_5", 1.35) / league_avg_xg
    )

    ordered = {c: row.get(c, float(match_feats[c].median()) if c in match_feats.columns else 0.0) for c in feature_cols}
    return pd.DataFrame([ordered])


def _predict_team_scorers(
    team: str,
    is_home: int,
    team_lambda: float,
    player_feats: pd.DataFrame,
    stage3_bundle: dict[str, Any],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    sub = player_feats[player_feats["team"] == team].sort_values("date")
    if sub.empty:
        return []
    latest_players = sub.groupby("player_id", as_index=False).last().copy()
    latest_players["is_home"] = is_home
    feature_cols = stage3_bundle["feature_cols"]
    model = stage3_bundle["model"]

    raw_lam = np.clip(np.asarray(model.predict(latest_players[feature_cols]), dtype=float), 1e-4, 5.0)
    raw_sum = float(raw_lam.sum())
    norm_lam = raw_lam * (team_lambda / raw_sum) if raw_sum > 1e-9 else np.full_like(raw_lam, team_lambda / len(raw_lam))
    probs = anytime_goalscorer_prob(norm_lam)

    latest_players["lambda_player"] = norm_lam
    latest_players["p_anytime_goalscorer"] = probs
    top = latest_players.sort_values("p_anytime_goalscorer", ascending=False).head(top_k)
    return [
        {
            "player": str(r["player_name"]),
            "lambda_player": round(float(r["lambda_player"]), 3),
            "p_anytime_goalscorer": round(float(r["p_anytime_goalscorer"]), 4),
        }
        for _, r in top.iterrows()
    ]


def _predict_goal_timing(
    team: str,
    opponent: str,
    is_home: int,
    timing_feats: pd.DataFrame,
    stage4_bundle: dict[str, Any],
) -> dict[str, float]:
    att_cols = [f"att_bin_{i}" for i in range(len(TIME_BINS))]
    def_cols = [f"def_bin_{i}" for i in range(len(TIME_BINS))]

    att_sub = timing_feats[timing_feats["team"] == team].sort_values("date")
    def_sub = timing_feats[timing_feats["opponent"] == opponent].sort_values("date")

    row: dict[str, float] = {"is_home": float(is_home)}
    for c in att_cols:
        row[c] = float(att_sub[c].iloc[-1]) if not att_sub.empty else 1.0 / len(TIME_BINS)
    for c in def_cols:
        row[c] = float(def_sub[c].iloc[-1]) if not def_sub.empty else 1.0 / len(TIME_BINS)

    X = pd.DataFrame([[row[c] for c in stage4_bundle["feature_cols"]]], columns=stage4_bundle["feature_cols"])
    raw = _predict_full_6class_proba(stage4_bundle["model"], X, n_classes=len(TIME_BINS))
    probs = _apply_temperature(raw, stage4_bundle.get("temperature", 1.0))[0]
    return {label: round(float(p), 4) for label, p in zip(TIME_BINS, probs)}


def predict_match(home_team: str, away_team: str, top_k_scores: int = 5, top_k_players: int = 5) -> dict[str, Any]:
    """Run all 4 stages for a single upcoming fixture and return a structured prediction dict."""
    match_feats = pd.read_parquet(MATCH_FEATURES_PATH)
    stage1_model = joblib.load(STAGE1_MODEL_PATH)
    stage2_model = joblib.load(STAGE2_MODEL_PATH)

    X_match = _build_fixture_feature_row(match_feats, home_team, away_team, stage1_model.feature_cols)
    s1_pred = stage1_model.predict(X_match).iloc[0]

    s2_in_h = float(s1_pred.get("pred_expected_goals_home", s1_pred["pred_xg_home"]))
    s2_in_a = float(s1_pred.get("pred_expected_goals_away", s1_pred["pred_xg_away"]))
    lam_h_arr, lam_a_arr = stage2_model.calibrate_lambdas(
        np.array([s2_in_h]),
        np.array([s2_in_a]),
    )
    lam_h, lam_a = float(lam_h_arr[0]), float(lam_a_arr[0])
    mat = stage2_model.predict_score_matrix(lam_h, lam_a)

    p_home = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, k=1).sum())

    flat_indices = np.argsort(mat.ravel())[::-1][:top_k_scores]
    top_scores = []
    for idx in flat_indices:
        h_g, a_g = divmod(int(idx), mat.shape[1])
        top_scores.append({"score": f"{h_g}-{a_g}", "prob": round(float(mat[h_g, a_g]), 4)})

    result: dict[str, Any] = {
        "fixture": f"{home_team} vs {away_team}",
        "stage1_stats": {
            "xg": {"home": round(float(s1_pred["pred_xg_home"]), 3), "away": round(float(s1_pred["pred_xg_away"]), 3)},
            "shots": {"home": round(float(s1_pred["pred_shots_home"]), 1), "away": round(float(s1_pred["pred_shots_away"]), 1)},
            "shots_on_target": {
                "home": round(float(s1_pred["pred_shots_on_target_home"]), 1),
                "away": round(float(s1_pred["pred_shots_on_target_away"]), 1),
            },
            "possession_pct": {
                "home": round(float(s1_pred["pred_possession_home"]), 1),
                "away": round(float(s1_pred["pred_possession_away"]), 1),
            },
        },
        "stage2_score": {
            "lambda_home": round(lam_h, 3),
            "lambda_away": round(lam_a, 3),
            "wdl_prob": {"home_win": round(p_home, 4), "draw": round(p_draw, 4), "away_win": round(p_away, 4)},
            "top_scores": top_scores,
        },
    }

    if STAGE3_MODEL_PATH.exists() and PLAYER_FEATURES_PATH.exists():
        player_feats = pd.read_parquet(PLAYER_FEATURES_PATH)
        stage3_bundle = joblib.load(STAGE3_MODEL_PATH)
        result["stage3_anytime_goalscorers"] = {
            "home": _predict_team_scorers(home_team, 1, lam_h, player_feats, stage3_bundle, top_k=top_k_players),
            "away": _predict_team_scorers(away_team, 0, lam_a, player_feats, stage3_bundle, top_k=top_k_players),
        }

    if STAGE4_MODEL_PATH.exists() and TIMING_FEATURES_PATH.exists():
        timing_feats = pd.read_parquet(TIMING_FEATURES_PATH)
        stage4_bundle = joblib.load(STAGE4_MODEL_PATH)
        result["stage4_goal_timing"] = {
            "home": _predict_goal_timing(home_team, away_team, 1, timing_feats, stage4_bundle),
            "away": _predict_goal_timing(away_team, home_team, 0, timing_feats, stage4_bundle),
        }

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a football match across Stages 1-4.")
    parser.add_argument("--home", type=str, help="Home team name (exact match in dataset).")
    parser.add_argument("--away", type=str, help="Away team name (exact match in dataset).")
    parser.add_argument("--list-teams", action="store_true", help="List available team names in match_features.parquet.")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list_teams:
        df = pd.read_parquet(MATCH_FEATURES_PATH)
        teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
        print(f"Available teams ({len(teams)}):")
        print(", ".join(teams))
    else:
        if not args.home or not args.away:
            raise SystemExit("Please provide both --home and --away (or use --list-teams).")
        prediction = predict_match(args.home, args.away)
        print(json.dumps(prediction, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(prediction, indent=2), encoding="utf-8")
