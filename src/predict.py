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


def _team_history_long(match_feats: pd.DataFrame, team: str) -> pd.DataFrame:
    """Build chronological played-match history for a single team (INCLUDING its latest match)."""
    as_home = match_feats[match_feats["home_team"] == team]
    as_away = match_feats[match_feats["away_team"] == team]
    if as_home.empty and as_away.empty:
        available = sorted(set(match_feats["home_team"]).union(set(match_feats["away_team"])))
        raise ValueError(f"Team '{team}' not found. Available teams ({len(available)}): {available[:15]}")

    frames: list[pd.DataFrame] = []
    if not as_home.empty:
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(as_home["date"]),
                    "is_home": 1,
                    "xg": as_home["xg_home"].astype(float),
                    "xg_conceded": as_home["xg_away"].astype(float),
                    "shots": as_home["shots_home"].astype(float),
                    "shots_conceded": as_home["shots_away"].astype(float),
                    "shots_on_target": as_home["shots_on_target_home"].astype(float),
                    "shots_on_target_conceded": as_home["shots_on_target_away"].astype(float),
                    "possession": as_home["possession_home"].astype(float),
                    "goals": as_home["goals_home"].astype(float),
                    "goals_conceded": as_home["goals_away"].astype(float),
                    "market_win_prob": as_home["market_p_home"].astype(float) if "market_p_home" in as_home.columns else np.nan,
                }
            )
        )
    if not as_away.empty:
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(as_away["date"]),
                    "is_home": 0,
                    "xg": as_away["xg_away"].astype(float),
                    "xg_conceded": as_away["xg_home"].astype(float),
                    "shots": as_away["shots_away"].astype(float),
                    "shots_conceded": as_away["shots_home"].astype(float),
                    "shots_on_target": as_away["shots_on_target_away"].astype(float),
                    "shots_on_target_conceded": as_away["shots_on_target_home"].astype(float),
                    "possession": as_away["possession_away"].astype(float),
                    "goals": as_away["goals_away"].astype(float),
                    "goals_conceded": as_away["goals_home"].astype(float),
                    "market_win_prob": as_away["market_p_away"].astype(float) if "market_p_away" in as_away.columns else np.nan,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)


def _latest_team_row(
    match_feats: pd.DataFrame,
    team: str,
    side: str,
    feature_cols: list[str],
    kickoff_date: pd.Timestamp | None = None,
) -> dict[str, float]:
    """Compute true up-to-date rolling 5 & 10 features INCLUDING the team's latest played match."""
    hist = _team_history_long(match_feats, team)
    is_home_val = 1 if side == "home" else 0
    venue_hist = hist[hist["is_home"] == is_home_val]

    # Real rest days since the team's most recent played match
    last_date = hist["date"].iloc[-1]
    if kickoff_date is not None and pd.notna(last_date):
        target_naive = kickoff_date.tz_localize(None) if kickoff_date.tzinfo is not None else kickoff_date
        rest_days = float(np.clip((target_naive - last_date).days, 1, 30))
    else:
        rest_days = 7.0

    values: dict[str, float] = {f"{side}_rest_days": rest_days}
    for col in feature_cols:
        if not col.startswith(f"{side}_roll_"):
            continue
        # Pattern: <side>_roll_<stat>_<all|venue>_<window>
        remainder = col[len(f"{side}_roll_") :]
        parts = remainder.rsplit("_", 2)
        if len(parts) != 3:
            continue
        stat_name, scope, win_str = parts
        try:
            win = int(win_str)
        except ValueError:
            continue
        if stat_name not in hist.columns:
            continue

        src_series = (venue_hist[stat_name] if scope == "venue" and not venue_hist.empty else hist[stat_name]).dropna()
        if not src_series.empty:
            values[col] = float(src_series.tail(win).mean())
        elif col in match_feats.columns:
            values[col] = float(match_feats[col].median())

    for starter_col in (f"{side}_is_starter_ratio",):
        if starter_col in feature_cols:
            values[starter_col] = 1.0
    return values


def _build_fixture_feature_row(
    match_feats: pd.DataFrame,
    home_team: str,
    away_team: str,
    feature_cols: list[str],
    kickoff_utc_iso: str | None = None,
) -> pd.DataFrame:
    kickoff_dt = pd.to_datetime(kickoff_utc_iso, errors="coerce") if kickoff_utc_iso else None
    row: dict[str, float] = {}
    row.update(_latest_team_row(match_feats, home_team, side="home", feature_cols=feature_cols, kickoff_date=kickoff_dt))
    row.update(_latest_team_row(match_feats, away_team, side="away", feature_cols=feature_cols, kickoff_date=kickoff_dt))
    row["rest_days_diff"] = row.get("home_rest_days", 7.0) - row.get("away_rest_days", 7.0)

    league_avg_xg = max(float(((match_feats["xg_home"] + match_feats["xg_away"]) / 2.0).mean()), 0.5)
    row["home_opponent_adjusted_xg"] = row.get("home_roll_xg_all_5", 1.35) * (
        row.get("away_roll_xg_conceded_all_5", 1.35) / league_avg_xg
    )
    row["away_opponent_adjusted_xg"] = row.get("away_roll_xg_all_5", 1.35) * (
        row.get("home_roll_xg_conceded_all_5", 1.35) / league_avg_xg
    )

    if "home_opponent_adjusted_shots" in feature_cols or "away_opponent_adjusted_shots" in feature_cols:
        league_avg_shots = max(float(((match_feats["shots_home"] + match_feats["shots_away"]) / 2.0).mean()), 4.0)
        row["home_opponent_adjusted_shots"] = row.get("home_roll_shots_all_5", 11.5) * (
            row.get("away_roll_shots_conceded_all_5", 11.5) / league_avg_shots
        )
        row["away_opponent_adjusted_shots"] = row.get("away_roll_shots_all_5", 11.5) * (
            row.get("home_roll_shots_conceded_all_5", 11.5) / league_avg_shots
        )

    if "home_opponent_adjusted_sot" in feature_cols or "away_opponent_adjusted_sot" in feature_cols:
        league_avg_sot = max(float(((match_feats["shots_on_target_home"] + match_feats["shots_on_target_away"]) / 2.0).mean()), 1.5)
        row["home_opponent_adjusted_sot"] = row.get("home_roll_shots_on_target_all_5", 4.0) * (
            row.get("away_roll_shots_on_target_conceded_all_5", 4.0) / league_avg_sot
        )
        row["away_opponent_adjusted_sot"] = row.get("away_roll_shots_on_target_all_5", 4.0) * (
            row.get("home_roll_shots_on_target_conceded_all_5", 4.0) / league_avg_sot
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
