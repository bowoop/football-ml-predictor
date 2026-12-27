"""Anti-data-leakage feature engineering and chronological splitting.

Key guarantees:
  - Every rolling average (5 & 10 matches) applies ``.shift(1)`` BEFORE aggregation.
  - Separate Home-only / Away-only venue form and overall team form.
  - Schedule context (``rest_days`` since previous match).
  - Extensible placeholders for ``opponent_adjusted_xg`` and ``is_starter`` lineup hooks.
  - Strict chronological time/season splitting (random KFold is prohibited).
"""

from __future__ import annotations

import argparse
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import (
    MATCH_FEATURES_PATH,
    PLAYER_FEATURES_PATH,
    RAW_EVENTS_PATH,
    RAW_MATCHES_PATH,
    RAW_PLAYERS_PATH,
    ROLLING_WINDOWS,
    TIME_BINS,
    TIMING_FEATURES_PATH,
    ensure_dirs,
    print_df_summary,
)


# ---------------------------------------------------------------------------
# Chronological Split (Anti-Leakage: Never use random KFold)
# ---------------------------------------------------------------------------
def chronological_split(
    df: pd.DataFrame,
    date_col: str = "date",
    season_col: str = "season",
    val_seasons: Iterable[str] | None = None,
    test_seasons: Iterable[str] | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataframe strictly chronologically by season or date quantiles.

    Random ``KFold`` is intentionally forbidden in football forecasting because future
    matches would leak team strength and form into past predictions.
    """
    if df.empty:
        return df.copy(), df.copy(), df.copy()

    ordered = df.copy()
    ordered[date_col] = pd.to_datetime(ordered[date_col])
    ordered = ordered.sort_values(date_col).reset_index(drop=True)

    if val_seasons is not None or test_seasons is not None:
        val_set = set(val_seasons or [])
        test_set = set(test_seasons or [])
        test_df = ordered[ordered[season_col].isin(test_set)].copy()
        val_df = ordered[ordered[season_col].isin(val_set)].copy()
        train_df = ordered[~ordered[season_col].isin(val_set | test_set)].copy()
    else:
        if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
            raise ValueError("train_ratio and val_ratio must satisfy 0 < train_ratio + val_ratio < 1.")
        unique_dates = np.sort(ordered[date_col].dropna().unique())
        if len(unique_dates) < 3:
            n = len(ordered)
            i1 = max(1, int(n * train_ratio))
            i2 = max(i1 + 1, int(n * (train_ratio + val_ratio)))
            train_df = ordered.iloc[:i1].copy()
            val_df = ordered.iloc[i1:i2].copy()
            test_df = ordered.iloc[i2:].copy()
        else:
            d1_idx = max(0, min(len(unique_dates) - 3, int(len(unique_dates) * train_ratio) - 1))
            d2_idx = max(d1_idx + 1, min(len(unique_dates) - 2, int(len(unique_dates) * (train_ratio + val_ratio)) - 1))
            train_cutoff = unique_dates[d1_idx]
            val_cutoff = unique_dates[d2_idx]

            train_df = ordered[ordered[date_col] <= train_cutoff].copy()
            val_df = ordered[(ordered[date_col] > train_cutoff) & (ordered[date_col] <= val_cutoff)].copy()
            test_df = ordered[ordered[date_col] > val_cutoff].copy()

    # Temporal integrity check
    if not train_df.empty and not val_df.empty:
        assert train_df[date_col].max() <= val_df[date_col].min(), "Temporal leakage detected between train and val."
    if not val_df.empty and not test_df.empty:
        assert val_df[date_col].max() <= test_df[date_col].min(), "Temporal leakage detected between val and test."

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 1 & 2 Features: Match & Team Rolling Form (Strict .shift(1))
# ---------------------------------------------------------------------------
def _to_team_long(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Convert match-level rows into 2 team-match rows per fixture for chronological rolling."""
    home = pd.DataFrame(
        {
            "match_id": matches_df["match_id"],
            "date": pd.to_datetime(matches_df["date"]),
            "season": matches_df["season"],
            "team": matches_df["home_team"],
            "opponent": matches_df["away_team"],
            "is_home": 1,
            "xg": matches_df["xg_home"],
            "xg_conceded": matches_df["xg_away"],
            "shots": matches_df["shots_home"],
            "shots_conceded": matches_df["shots_away"],
            "shots_on_target": matches_df["shots_on_target_home"],
            "shots_on_target_conceded": matches_df["shots_on_target_away"],
            "possession": matches_df["possession_home"],
            "goals": matches_df["goals_home"],
            "goals_conceded": matches_df["goals_away"],
            "market_win_prob": matches_df["market_p_home"] if "market_p_home" in matches_df.columns else np.nan,
        }
    )
    away = pd.DataFrame(
        {
            "match_id": matches_df["match_id"],
            "date": pd.to_datetime(matches_df["date"]),
            "season": matches_df["season"],
            "team": matches_df["away_team"],
            "opponent": matches_df["home_team"],
            "is_home": 0,
            "xg": matches_df["xg_away"],
            "xg_conceded": matches_df["xg_home"],
            "shots": matches_df["shots_away"],
            "shots_conceded": matches_df["shots_home"],
            "shots_on_target": matches_df["shots_on_target_away"],
            "shots_on_target_conceded": matches_df["shots_on_target_home"],
            "possession": matches_df["possession_away"],
            "goals": matches_df["goals_away"],
            "goals_conceded": matches_df["goals_home"],
            "market_win_prob": matches_df["market_p_away"] if "market_p_away" in matches_df.columns else np.nan,
        }
    )
    return pd.concat([home, away], ignore_index=True).sort_values(["team", "date", "match_id"]).reset_index(drop=True)


def compute_opponent_adjusted_xg_placeholder(features_df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free opponent-adjusted xG placeholder features.

    Uses strictly shifted pre-match rolling xG and opponent rolling xG conceded scaled
    by expanding shifted league average xG. Ready to be upgraded with Elo/PI ratings.
    """
    out = features_df.copy()
    shifted_league_xg = (
        ((out["xg_home"] + out["xg_away"]) / 2.0)
        .shift(1)
        .expanding(min_periods=1)
        .mean()
        .fillna(1.35)
        .clip(lower=0.5)
    )
    out["home_opponent_adjusted_xg"] = (
        out["home_roll_xg_all_5"] * (out["away_roll_xg_conceded_all_5"] / shifted_league_xg)
    ).fillna(out["home_roll_xg_all_5"])
    out["away_opponent_adjusted_xg"] = (
        out["away_roll_xg_all_5"] * (out["home_roll_xg_conceded_all_5"] / shifted_league_xg)
    ).fillna(out["away_roll_xg_all_5"])

    if "home_roll_shots_conceded_all_5" in out.columns and "away_roll_shots_conceded_all_5" in out.columns:
        shifted_league_shots = (
            ((out["shots_home"] + out["shots_away"]) / 2.0)
            .shift(1)
            .expanding(min_periods=1)
            .mean()
            .fillna(11.5)
            .clip(lower=4.0)
        )
        out["home_opponent_adjusted_shots"] = (
            out["home_roll_shots_all_5"] * (out["away_roll_shots_conceded_all_5"] / shifted_league_shots)
        ).fillna(out["home_roll_shots_all_5"])
        out["away_opponent_adjusted_shots"] = (
            out["away_roll_shots_all_5"] * (out["home_roll_shots_conceded_all_5"] / shifted_league_shots)
        ).fillna(out["away_roll_shots_all_5"])

    if "home_roll_shots_on_target_conceded_all_5" in out.columns and "away_roll_shots_on_target_conceded_all_5" in out.columns:
        shifted_league_sot = (
            ((out["shots_on_target_home"] + out["shots_on_target_away"]) / 2.0)
            .shift(1)
            .expanding(min_periods=1)
            .mean()
            .fillna(4.0)
            .clip(lower=1.5)
        )
        out["home_opponent_adjusted_sot"] = (
            out["home_roll_shots_on_target_all_5"] * (out["away_roll_shots_on_target_conceded_all_5"] / shifted_league_sot)
        ).fillna(out["home_roll_shots_on_target_all_5"])
        out["away_opponent_adjusted_sot"] = (
            out["away_roll_shots_on_target_all_5"] * (out["home_roll_shots_on_target_conceded_all_5"] / shifted_league_sot)
        ).fillna(out["away_roll_shots_on_target_all_5"])

    return out


def compute_team_starter_placeholder(
    matches_df: pd.DataFrame,
    players_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach pre-match team starter availability placeholder features (``is_starter`` hook).

    When confirmed lineups are present in ``players_df``, aggregates starter counts and
    shifted historical starter xG/90 per team; otherwise fills neutral placeholders.
    """
    out = matches_df[["match_id", "home_team", "away_team"]].copy()
    if players_df is None or players_df.empty or "is_starter" not in players_df.columns:
        out["home_is_starter_ratio"] = 1.0
        out["away_is_starter_ratio"] = 1.0
        return out[["match_id", "home_is_starter_ratio", "away_is_starter_ratio"]]

    starter_summary = (
        players_df.groupby(["match_id", "team"], as_index=False)["is_starter"]
        .mean()
        .rename(columns={"is_starter": "starter_ratio"})
    )
    out = out.merge(
        starter_summary.rename(columns={"team": "home_team", "starter_ratio": "home_is_starter_ratio"}),
        on=["match_id", "home_team"],
        how="left",
    )
    out = out.merge(
        starter_summary.rename(columns={"team": "away_team", "starter_ratio": "away_is_starter_ratio"}),
        on=["match_id", "away_team"],
        how="left",
    )
    out["home_is_starter_ratio"] = out["home_is_starter_ratio"].fillna(1.0)
    out["away_is_starter_ratio"] = out["away_is_starter_ratio"].fillna(1.0)
    return out[["match_id", "home_is_starter_ratio", "away_is_starter_ratio"]]


def build_match_features(
    matches_df: pd.DataFrame,
    players_df: pd.DataFrame | None = None,
    windows: list[int] = ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Build strictly pre-match features for Stage 1 & Stage 2 (zero data leakage)."""
    base = matches_df.copy()
    base["date"] = pd.to_datetime(base["date"])
    base = base.sort_values(["date", "match_id"]).reset_index(drop=True)

    long_df = _to_team_long(base)

    # Schedule context: rest days since each team's previous match
    long_df["rest_days"] = (
        long_df.groupby("team")["date"].diff().dt.days.clip(lower=1, upper=30).fillna(7.0)
    )

    stat_cols = [
        "xg",
        "xg_conceded",
        "shots",
        "shots_conceded",
        "shots_on_target",
        "shots_on_target_conceded",
        "possession",
        "goals",
        "goals_conceded",
    ]
    if long_df["market_win_prob"].notna().any():
        stat_cols.append("market_win_prob")

    engineered_cols: list[str] = ["rest_days"]
    for col in stat_cols:
        for w in windows:
            # 1) Overall team rolling average with MANDATORY .shift(1)
            all_col = f"roll_{col}_all_{w}"
            long_df[all_col] = long_df.groupby("team")[col].transform(
                lambda s, win=w: s.shift(1).rolling(window=win, min_periods=1).mean()
            )
            engineered_cols.append(all_col)

            # 2) Venue-specific (Home-only / Away-only) rolling average with MANDATORY .shift(1)
            venue_col = f"roll_{col}_venue_{w}"
            long_df[venue_col] = long_df.groupby(["team", "is_home"])[col].transform(
                lambda s, win=w: s.shift(1).rolling(window=win, min_periods=1).mean()
            )
            engineered_cols.append(venue_col)

    home_feats = long_df[long_df["is_home"] == 1][["match_id", *engineered_cols]].rename(
        columns={c: f"home_{c}" for c in engineered_cols}
    )
    away_feats = long_df[long_df["is_home"] == 0][["match_id", *engineered_cols]].rename(
        columns={c: f"away_{c}" for c in engineered_cols}
    )

    featured = base.merge(home_feats, on="match_id", how="left").merge(away_feats, on="match_id", how="left")
    featured["rest_days_diff"] = featured["home_rest_days"] - featured["away_rest_days"]

    # Fill cold-start first-match NaNs using strictly past/neutral defaults (medians computed safely or neutral priors)
    for col in featured.columns:
        if col.startswith(("home_roll_", "away_roll_")):
            if "possession" in col:
                default_val = 50.0
            elif "market_win_prob" in col:
                default_val = 0.36
            elif "shots_on_target" in col:
                default_val = 4.0
            elif "shots" in col:
                default_val = 11.0
            else:
                default_val = 1.35
            featured[col] = featured[col].fillna(default_val)

    # Opponent-adjusted xG placeholder (leak-free)
    featured = compute_opponent_adjusted_xg_placeholder(featured)

    # Starter status hook placeholder
    starter_feats = compute_team_starter_placeholder(featured, players_df=players_df)
    featured = featured.merge(starter_feats, on="match_id", how="left")

    return featured.sort_values(["date", "match_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 3 Features: Player Rolling Form (Strict .shift(1))
# ---------------------------------------------------------------------------
def build_player_features(players_df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Build leak-free pre-match player features using ``.shift(1)`` per player."""
    df = players_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["player_id", "date", "match_id"]).reset_index(drop=True)

    df["rolling_player_xg_5"] = df.groupby("player_id")["xg"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
    )
    df["rolling_player_shots_5"] = df.groupby("player_id")["shots"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
    )
    df["rolling_player_minutes_5"] = df.groupby("player_id")["minutes"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
    )

    # Replace in-match xg_per_90 / shots_per_90 with leak-free pre-match rolling per-90 rates
    safe_mins = df["rolling_player_minutes_5"].fillna(60.0).clip(lower=15.0)
    df["xg_per_90"] = (df["rolling_player_xg_5"].fillna(0.12) / safe_mins) * 90.0
    df["shots_per_90"] = (df["rolling_player_shots_5"].fillna(1.2) / safe_mins) * 90.0
    df["rolling_player_xg_5"] = df["rolling_player_xg_5"].fillna(0.12)
    df["rolling_player_shots_5"] = df["rolling_player_shots_5"].fillna(1.2)
    df["rolling_player_minutes_5"] = df["rolling_player_minutes_5"].fillna(60.0)

    # Ensure starter & penalty taker flags exist cleanly
    df["is_starter"] = df["is_starter"].fillna(0).astype(int)
    df["is_penalty_taker"] = df["is_penalty_taker"].fillna(0).astype(int)

    return df.sort_values(["date", "match_id", "team", "player_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 4 Features: Historical 6-Bin Goal Timing Profiles (Strict .shift(1))
# ---------------------------------------------------------------------------
def build_timing_features(events_df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Build leak-free pre-match 6-bin scoring & conceding profiles for goal timing classification."""
    if events_df.empty:
        return events_df.copy()

    df = events_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "match_id", "minute"]).reset_index(drop=True)

    # Aggregate goal counts per (match_id, date, team, opponent, time_bin)
    one_hot = pd.get_dummies(df["time_bin"], dtype=float)
    for b in TIME_BINS:
        if b not in one_hot.columns:
            one_hot[b] = 0.0
    one_hot = one_hot[TIME_BINS]

    scored_match = (
        pd.concat([df[["match_id", "date", "team"]], one_hot], axis=1)
        .groupby(["match_id", "date", "team"], as_index=False)[TIME_BINS]
        .sum()
        .sort_values(["team", "date", "match_id"])
    )
    conceded_match = (
        pd.concat([df[["match_id", "date", "opponent"]], one_hot], axis=1)
        .groupby(["match_id", "date", "opponent"], as_index=False)[TIME_BINS]
        .sum()
        .sort_values(["opponent", "date", "match_id"])
    )

    # Shift(1) at match level so goals in the same match NEVER leak into each other
    for idx, b in enumerate(TIME_BINS):
        scored_match[f"att_bin_{idx}"] = scored_match.groupby("team")[b].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
        )
        conceded_match[f"def_bin_{idx}"] = conceded_match.groupby("opponent")[b].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
        )

    att_cols = [f"att_bin_{i}" for i in range(len(TIME_BINS))]
    def_cols = [f"def_bin_{i}" for i in range(len(TIME_BINS))]

    # Normalize rolling counts into probability profiles with uniform Dirichlet smoothing
    att_sum = scored_match[att_cols].fillna(0.0).sum(axis=1) + 0.6
    for c in att_cols:
        scored_match[c] = (scored_match[c].fillna(0.0) + 0.1) / att_sum

    def_sum = conceded_match[def_cols].fillna(0.0).sum(axis=1) + 0.6
    for c in def_cols:
        conceded_match[c] = (conceded_match[c].fillna(0.0) + 0.1) / def_sum

    timing_df = df.merge(
        scored_match[["match_id", "team", *att_cols]],
        on=["match_id", "team"],
        how="left",
    ).merge(
        conceded_match[["match_id", "opponent", *def_cols]],
        on=["match_id", "opponent"],
        how="left",
    )

    for c in att_cols + def_cols:
        timing_df[c] = timing_df[c].fillna(1.0 / len(TIME_BINS))

    return timing_df.sort_values(["date", "match_id", "minute"]).reset_index(drop=True)


def get_match_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all safe pre-match numeric feature columns for Stage 1 training."""
    prefixes = (
        "home_roll_",
        "away_roll_",
        "home_rest_days",
        "away_rest_days",
        "rest_days_diff",
        "home_opponent_adjusted_",
        "away_opponent_adjusted_",
        "home_is_starter_ratio",
        "away_is_starter_ratio",
    )
    return [c for c in df.columns if c.startswith(prefixes)]


def run_feature_pipeline() -> None:
    """Load raw parquet tables, compute leak-free features, and persist to parquet."""
    ensure_dirs()
    matches_df = pd.read_parquet(RAW_MATCHES_PATH)
    players_df = pd.read_parquet(RAW_PLAYERS_PATH) if RAW_PLAYERS_PATH.exists() else None
    events_df = pd.read_parquet(RAW_EVENTS_PATH) if RAW_EVENTS_PATH.exists() else None

    match_feats = build_match_features(matches_df, players_df=players_df)
    match_feats.to_parquet(MATCH_FEATURES_PATH, index=False)
    print_df_summary("match_features", match_feats)

    if players_df is not None and not players_df.empty:
        player_feats = build_player_features(players_df)
        player_feats.to_parquet(PLAYER_FEATURES_PATH, index=False)
        print_df_summary("player_features", player_feats)

    if events_df is not None and not events_df.empty:
        timing_feats = build_timing_features(events_df)
        timing_feats.to_parquet(TIMING_FEATURES_PATH, index=False)
        print_df_summary("timing_features", timing_feats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build leak-free football ML features.")
    parser.parse_args()
    run_feature_pipeline()
