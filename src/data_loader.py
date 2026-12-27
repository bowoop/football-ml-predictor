"""Modular 3-level football data loader (match/team, player, event goal minutes).

Levels:
  1. Match & team stats via ``soccerdata`` (FBref).
  2. Player-level stats via ``soccerdata`` (FBref player match stats).
  3. Event-level goal minutes via ``statsbombpy``.

Saves normalized datasets as ``.parquet`` inside Google Drive (Colab) or local ``./artifacts/data/``.
Supports ``--sample`` (~5% subsample) and ``--source synthetic`` for lightweight CPU verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import (
    BIG5_CODES,
    BIG5_LEAGUES,
    DEFAULT_LEAGUES,
    DEFAULT_SEASONS,
    EUROPE_CODES,
    EUROPE_LEAGUES,
    EVENT_REQUIRED_COLS,
    MATCH_REQUIRED_COLS,
    PLAYER_REQUIRED_COLS,
    RANDOM_SEED,
    RAW_EVENTS_PATH,
    RAW_MATCHES_PATH,
    RAW_PLAYERS_PATH,
    SAMPLE_FRACTION,
    TIME_BINS,
    ensure_dirs,
    minute_to_time_bin,
    print_df_summary,
)


def _subsample_chronological(df: pd.DataFrame, frac: float, date_col: str = "date") -> pd.DataFrame:
    """Take a small chronological slice (most recent ``frac`` of matches/rows) for debug mode."""
    if df.empty or frac >= 1.0:
        return df
    df_sorted = df.sort_values(date_col) if date_col in df.columns else df.copy()
    n_keep = max(1, int(len(df_sorted) * frac))
    return df_sorted.tail(n_keep).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Level 1: Match & Team Stats (soccerdata)
# ---------------------------------------------------------------------------
def load_match_team_stats(
    leagues: Sequence[str] = DEFAULT_LEAGUES,
    seasons: Sequence[str] = DEFAULT_SEASONS,
    sample: bool = False,
    sample_frac: float = SAMPLE_FRACTION,
) -> pd.DataFrame:
    """Fetch match-level team stats via ``soccerdata.FBref`` and normalize columns."""
    import soccerdata as sd  # Lazy import so lightweight local tests don't require live scraping

    fbref = sd.FBref(leagues=list(leagues), seasons=list(seasons))
    schedule = fbref.read_schedule().reset_index()
    team_shooting = fbref.read_team_match_stats(stat_type="shooting").reset_index()
    team_possession = fbref.read_team_match_stats(stat_type="possession").reset_index()

    # Flatten multi-index columns if returned by soccerdata
    def _flatten_cols(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out.columns = [
            "_".join(str(c) for c in col if str(c)).strip("_").lower()
            if isinstance(col, tuple)
            else str(col).lower()
            for col in out.columns
        ]
        return out

    schedule = _flatten_cols(schedule)
    team_shooting = _flatten_cols(team_shooting)
    team_possession = _flatten_cols(team_possession)

    # Parse score string (e.g. "2–1" or "2-1") into goals_home, goals_away
    score_col = next((c for c in schedule.columns if "score" in c), None)
    if score_col is None:
        raise ValueError("Could not locate 'score' column in FBref schedule dataframe.")

    scores = schedule[score_col].astype(str).str.extract(r"(\d+)\D+(\d+)")
    schedule["goals_home"] = pd.to_numeric(scores[0], errors="coerce")
    schedule["goals_away"] = pd.to_numeric(scores[1], errors="coerce")
    schedule = schedule.dropna(subset=["goals_home", "goals_away"]).copy()

    # Identify core columns defensively across soccerdata versions
    date_col = next(c for c in schedule.columns if "date" in c)
    home_col = next(c for c in schedule.columns if "home_team" in c or c == "home")
    away_col = next(c for c in schedule.columns if "away_team" in c or c == "away")
    season_col = next((c for c in schedule.columns if "season" in c), None)
    league_col = next((c for c in schedule.columns if "league" in c), None)
    xg_home_col = next((c for c in schedule.columns if "home_xg" in c), None)
    xg_away_col = next((c for c in schedule.columns if "away_xg" in c), None)

    matches = pd.DataFrame(
        {
            "date": pd.to_datetime(schedule[date_col], errors="coerce"),
            "season": schedule[season_col].astype(str) if season_col else str(seasons[0]),
            "league": schedule[league_col].astype(str) if league_col else str(leagues[0]),
            "home_team": schedule[home_col].astype(str),
            "away_team": schedule[away_col].astype(str),
            "goals_home": schedule["goals_home"].astype(int),
            "goals_away": schedule["goals_away"].astype(int),
            "xg_home": pd.to_numeric(schedule[xg_home_col], errors="coerce") if xg_home_col else np.nan,
            "xg_away": pd.to_numeric(schedule[xg_away_col], errors="coerce") if xg_away_col else np.nan,
        }
    ).dropna(subset=["date"])

    matches["match_id"] = (
        matches["date"].dt.strftime("%Y%m%d")
        + "_"
        + matches["home_team"].str.replace(r"\W+", "", regex=True).str[:8]
        + "_"
        + matches["away_team"].str.replace(r"\W+", "", regex=True).str[:8]
    )

    # Extract team-match shooting & possession tables if columns are present
    def _merge_team_stat(
        base: pd.DataFrame,
        stat_df: pd.DataFrame,
        col_candidates: dict[str, list[str]],
    ) -> pd.DataFrame:
        t_date = next((c for c in stat_df.columns if "date" in c), None)
        t_team = next((c for c in stat_df.columns if c == "team" or c.endswith("_team")), None)
        if not t_date or not t_team:
            return base
        slim = pd.DataFrame(
            {
                "date": pd.to_datetime(stat_df[t_date], errors="coerce"),
                "team": stat_df[t_team].astype(str),
            }
        )
        for target_name, patterns in col_candidates.items():
            matched = next(
                (c for c in stat_df.columns if any(p in c for p in patterns)),
                None,
            )
            slim[target_name] = pd.to_numeric(stat_df[matched], errors="coerce") if matched else np.nan
        slim = slim.dropna(subset=["date"]).drop_duplicates(subset=["date", "team"])

        for side in ("home", "away"):
            rename_map = {k: f"{k}_{side}" for k in col_candidates}
            merged = base.merge(
                slim.rename(columns={"team": f"{side}_team", **rename_map}),
                on=["date", f"{side}_team"],
                how="left",
                suffixes=("", "_dup"),
            )
            for k in col_candidates:
                col_name = f"{k}_{side}"
                dup_name = f"{col_name}_dup"
                if dup_name in merged.columns:
                    merged[col_name] = merged[col_name].fillna(merged[dup_name])
                    merged = merged.drop(columns=[dup_name])
            base = merged
        return base

    matches = _merge_team_stat(
        matches,
        team_shooting,
        {
            "xg": ["expected_xg", "_xg", "xg"],
            "shots": ["standard_sh", "_sh", "shots"],
            "shots_on_target": ["standard_sot", "_sot", "shots_on_target"],
        },
    )
    matches = _merge_team_stat(
        matches,
        team_possession,
        {"possession": ["poss", "possession"]},
    )

    # Guarantee all required columns exist with sensible fallbacks
    for col in MATCH_REQUIRED_COLS:
        if col not in matches.columns:
            matches[col] = np.nan

    matches["possession_home"] = matches["possession_home"].fillna(50.0)
    matches["possession_away"] = matches["possession_away"].fillna(100.0 - matches["possession_home"])
    matches["xg_home"] = matches["xg_home"].fillna(matches["goals_home"].astype(float))
    matches["xg_away"] = matches["xg_away"].fillna(matches["goals_away"].astype(float))
    matches["shots_home"] = matches["shots_home"].fillna(10.0)
    matches["shots_away"] = matches["shots_away"].fillna(10.0)
    matches["shots_on_target_home"] = matches["shots_on_target_home"].fillna(4.0)
    matches["shots_on_target_away"] = matches["shots_on_target_away"].fillna(4.0)

    matches = matches[MATCH_REQUIRED_COLS].sort_values(["date", "match_id"]).reset_index(drop=True)
    if sample:
        matches = _subsample_chronological(matches, sample_frac, date_col="date")
    return matches


# ---------------------------------------------------------------------------
# Level 2: Player-Level Match Stats (soccerdata)
# ---------------------------------------------------------------------------
def load_player_stats(
    leagues: Sequence[str] = DEFAULT_LEAGUES,
    seasons: Sequence[str] = DEFAULT_SEASONS,
    matches_df: pd.DataFrame | None = None,
    sample: bool = False,
    sample_frac: float = SAMPLE_FRACTION,
) -> pd.DataFrame:
    """Fetch player-level match stats via ``soccerdata.FBref`` and normalize schema."""
    import soccerdata as sd

    fbref = sd.FBref(leagues=list(leagues), seasons=list(seasons))
    raw = fbref.read_player_match_stats(stat_type="summary").reset_index()
    raw.columns = [
        "_".join(str(c) for c in col if str(c)).strip("_").lower()
        if isinstance(col, tuple)
        else str(col).lower()
        for col in raw.columns
    ]

    def _pick(candidates: list[str], default: float | str = np.nan) -> pd.Series:
        col = next((c for c in raw.columns if any(p == c or p in c for p in candidates)), None)
        if col is None:
            return pd.Series([default] * len(raw), index=raw.index)
        return raw[col]

    minutes = pd.to_numeric(_pick(["min", "minutes"], 0.0), errors="coerce").fillna(0.0)
    goals = pd.to_numeric(_pick(["performance_gls", "gls", "goals"], 0.0), errors="coerce").fillna(0.0)
    xg = pd.to_numeric(_pick(["expected_xg", "_xg", "xg"], 0.0), errors="coerce").fillna(0.0)
    shots = pd.to_numeric(_pick(["performance_sh", "_sh", "shots"], 0.0), errors="coerce").fillna(0.0)
    pk_att = pd.to_numeric(_pick(["performance_pkatt", "pkatt"], 0.0), errors="coerce").fillna(0.0)

    player_name = _pick(["player"], "Unknown").astype(str)
    team = _pick(["team"], "Unknown").astype(str)
    season = _pick(["season"], str(seasons[0])).astype(str)
    date_series = pd.to_datetime(_pick(["date"], pd.NaT), errors="coerce")

    safe_min = minutes.clip(lower=1.0)
    players = pd.DataFrame(
        {
            "match_id": _pick(["game_id", "game"], "").astype(str),
            "date": date_series,
            "season": season,
            "team": team,
            "opponent": _pick(["opponent"], "Unknown").astype(str),
            "is_home": (_pick(["venue"], "Home").astype(str).str.lower() == "home").astype(int),
            "player_id": (team + "_" + player_name).str.replace(r"\W+", "_", regex=True),
            "player_name": player_name,
            "minutes": minutes,
            "goals": goals.astype(int),
            "xg": xg,
            "shots": shots,
            "xg_per_90": (xg / safe_min) * 90.0,
            "shots_per_90": (shots / safe_min) * 90.0,
            "is_starter": (minutes >= 60.0).astype(int),
            "is_penalty_taker": (pk_att > 0).astype(int),
        }
    )

    if matches_df is not None and not matches_df.empty and players["date"].isna().all():
        # Attempt join by team/season if raw schedule dates were absent
        players["date"] = matches_df["date"].iloc[0]

    players = players[PLAYER_REQUIRED_COLS].sort_values(["date", "match_id", "team"]).reset_index(drop=True)
    if sample:
        players = _subsample_chronological(players, sample_frac, date_col="date")
    return players


# ---------------------------------------------------------------------------
# Level 3: Event-Level Goal Minutes (statsbombpy)
# ---------------------------------------------------------------------------
def load_goal_events_statsbomb(
    competition_id: int | None = None,
    season_id: int | None = None,
    max_matches: int | None = None,
    sample: bool = False,
    sample_frac: float = SAMPLE_FRACTION,
) -> pd.DataFrame:
    """Fetch open-data goal events & minutes via ``statsbombpy`` and bin into 6 intervals."""
    from statsbombpy import sb

    competitions = sb.competitions()
    if competition_id is None or season_id is None:
        # Default to Premier League 2015/2016 or first available open-data season
        pl = competitions[competitions["competition_name"].str.contains("Premier League", case=False, na=False)]
        row = pl.iloc[0] if not pl.empty else competitions.iloc[0]
        competition_id = int(row["competition_id"])
        season_id = int(row["season_id"])
        season_label = str(row.get("season_name", f"{competition_id}_{season_id}"))
    else:
        season_label = f"{competition_id}_{season_id}"

    sb_matches = sb.matches(competition_id=competition_id, season_id=season_id)
    sb_matches = sb_matches.sort_values("match_date").reset_index(drop=True)
    if sample:
        n_keep = max(3, int(len(sb_matches) * sample_frac))
        sb_matches = sb_matches.tail(n_keep)
    elif max_matches is not None:
        sb_matches = sb_matches.head(max_matches)

    records: list[dict[str, object]] = []
    for _, m_row in sb_matches.iterrows():
        mid = int(m_row["match_id"])
        m_date = pd.to_datetime(m_row["match_date"])
        home_team = str(m_row["home_team"])
        away_team = str(m_row["away_team"])

        events = sb.events(match_id=mid)
        if events.empty or "shot_outcome" not in events.columns:
            continue

        goals = events[(events["type"] == "Shot") & (events["shot_outcome"] == "Goal")]
        for idx, g_row in goals.iterrows():
            minute = float(g_row.get("minute", 0.0))
            period = int(g_row.get("period", 1))
            if period == 1 and minute > 45:
                time_bin = "31-45+"
            elif period >= 2 and minute > 75:
                time_bin = "76-90+"
            else:
                time_bin = minute_to_time_bin(minute)

            scoring_team = str(g_row.get("team", home_team))
            is_home = int(scoring_team == home_team)
            opponent = away_team if is_home else home_team

            records.append(
                {
                    "event_id": str(g_row.get("id", f"{mid}_{idx}")),
                    "match_id": str(mid),
                    "date": m_date,
                    "season": season_label,
                    "team": scoring_team,
                    "opponent": opponent,
                    "is_home": is_home,
                    "minute": minute,
                    "time_bin": time_bin,
                }
            )

    events_df = pd.DataFrame(records, columns=EVENT_REQUIRED_COLS)
    if not events_df.empty:
        events_df = events_df.sort_values(["date", "match_id", "minute"]).reset_index(drop=True)
    return events_df


# ---------------------------------------------------------------------------
# All-in-One Open Data Loader (StatsBomb Open Data — No Browser / No FBref Block)
# ---------------------------------------------------------------------------
def load_statsbomb_full_dataset(
    competition_id: int | None = None,
    season_id: int | None = None,
    sample: bool = False,
    sample_frac: float = SAMPLE_FRACTION,
    max_matches: int | None = None,
    multi_season: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build all 3 tables (matches, players, goal_events) from StatsBomb Open Data.

    Completely browser-free and works reliably on Google Colab without FBref/Selenium blocks.
    When ``multi_season=True``, loads all 2015/2016 Big-5 European league seasons available
    in StatsBomb Open Data (~1,800+ matches).
    """
    from statsbombpy import sb

    competitions = sb.competitions()
    target_rows: list[tuple[int, int, str, str]] = []
    if competition_id is not None and season_id is not None:
        target_rows.append((int(competition_id), int(season_id), f"SB-{competition_id}", f"{competition_id}_{season_id}"))
    elif multi_season:
        # Select all 2015/2016 Big-5 European league seasons in StatsBomb Open Data
        big5_names = ["Premier League", "La Liga", "1. Bundesliga", "Serie A", "Ligue 1"]
        subset = competitions[
            competitions["competition_name"].isin(big5_names)
            & competitions["season_name"].astype(str).str.contains("2015/2016", na=False)
        ]
        if subset.empty:
            subset = competitions.head(3)
        for _, r in subset.iterrows():
            target_rows.append(
                (int(r["competition_id"]), int(r["season_id"]), str(r["competition_name"]), str(r["season_name"]))
            )
    else:
        # Default: Premier League 2015/2016 (380 matches)
        pl = competitions[
            competitions["competition_name"].str.contains("Premier League", case=False, na=False)
            & competitions["season_name"].astype(str).str.contains("2015/2016", na=False)
        ]
        if pl.empty:
            pl = competitions[competitions["competition_name"].str.contains("Premier League", case=False, na=False)]
        row = pl.iloc[0] if not pl.empty else competitions.iloc[0]
        target_rows.append(
            (
                int(row["competition_id"]),
                int(row["season_id"]),
                str(row.get("competition_name", f"SB-{row['competition_id']}")),
                str(row.get("season_name", f"{row['competition_id']}_{row['season_id']}")),
            )
        )

    match_frames: list[pd.DataFrame] = []
    for cid, sid, l_label, s_label in target_rows:
        m_df = sb.matches(competition_id=cid, season_id=sid)
        if m_df.empty:
            continue
        m_df = m_df.copy()
        m_df["_league_label"] = l_label
        m_df["_season_label"] = s_label
        match_frames.append(m_df)

    sb_matches = pd.concat(match_frames, ignore_index=True)
    sb_matches = sb_matches.sort_values("match_date").reset_index(drop=True)
    if sample:
        n_keep = max(12, int(len(sb_matches) * sample_frac))
        sb_matches = sb_matches.tail(n_keep).reset_index(drop=True)
    elif max_matches is not None:
        sb_matches = sb_matches.head(max_matches).reset_index(drop=True)

    print(f"[statsbomb] Fetching {len(sb_matches)} matches across {len(target_rows)} competition(s)...")

    match_rows: list[dict[str, object]] = []
    player_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []

    for _, m_row in sb_matches.iterrows():
        league_label = str(m_row["_league_label"])
        season_label = str(m_row["_season_label"])
        mid = int(m_row["match_id"])
        mid_str = str(mid)
        m_date = pd.to_datetime(m_row["match_date"])
        home_team = str(m_row["home_team"])
        away_team = str(m_row["away_team"])
        goals_h = int(m_row.get("home_score", 0))
        goals_a = int(m_row.get("away_score", 0))

        events = sb.events(match_id=mid)
        if events.empty:
            continue

        shots = events[events["type"] == "Shot"].copy() if "type" in events.columns else pd.DataFrame()
        passes = events[events["type"] == "Pass"].copy() if "type" in events.columns else pd.DataFrame()

        # Match-level shots, SoT, xG
        def _team_shot_stats(team_name: str) -> tuple[float, float, float]:
            if shots.empty or "team" not in shots.columns:
                return 0.0, 0.0, 0.0
            ts = shots[shots["team"] == team_name]
            n_shots = float(len(ts))
            n_sot = (
                float(ts["shot_outcome"].isin(["Goal", "Saved", "Saved to Post"]).sum())
                if "shot_outcome" in ts.columns
                else 0.0
            )
            xg_val = (
                float(pd.to_numeric(ts["shot_statsbomb_xg"], errors="coerce").fillna(0.0).sum())
                if "shot_statsbomb_xg" in ts.columns
                else 0.0
            )
            return xg_val, n_shots, n_sot

        xg_h, sh_h, sot_h = _team_shot_stats(home_team)
        xg_a, sh_a, sot_a = _team_shot_stats(away_team)

        # Approximate possession via pass share
        if not passes.empty and "team" in passes.columns:
            p_h = float((passes["team"] == home_team).sum())
            p_a = float((passes["team"] == away_team).sum())
            tot_p = p_h + p_a
            poss_h = (p_h / tot_p) * 100.0 if tot_p > 0 else 50.0
        else:
            poss_h = 50.0
        poss_a = 100.0 - poss_h

        match_rows.append(
            {
                "match_id": mid_str,
                "date": m_date,
                "season": season_label,
                "league": league_label,
                "home_team": home_team,
                "away_team": away_team,
                "goals_home": goals_h,
                "goals_away": goals_a,
                "xg_home": round(xg_h, 4),
                "xg_away": round(xg_a, 4),
                "shots_home": sh_h,
                "shots_away": sh_a,
                "shots_on_target_home": sot_h,
                "shots_on_target_away": sot_a,
                "possession_home": round(poss_h, 2),
                "possession_away": round(poss_a, 2),
            }
        )

        # Goal events for Stage 4
        if not shots.empty and "shot_outcome" in shots.columns:
            goal_df = shots[shots["shot_outcome"] == "Goal"]
            for idx, g_row in goal_df.iterrows():
                minute = float(g_row.get("minute", 0.0))
                period = int(g_row.get("period", 1))
                if period == 1 and minute > 45:
                    time_bin = "31-45+"
                elif period >= 2 and minute > 75:
                    time_bin = "76-90+"
                else:
                    time_bin = minute_to_time_bin(minute)
                scoring_team = str(g_row.get("team", home_team))
                is_home = int(scoring_team == home_team)
                opponent = away_team if is_home else home_team
                event_rows.append(
                    {
                        "event_id": str(g_row.get("id", f"{mid}_{idx}")),
                        "match_id": mid_str,
                        "date": m_date,
                        "season": season_label,
                        "team": scoring_team,
                        "opponent": opponent,
                        "is_home": is_home,
                        "minute": minute,
                        "time_bin": time_bin,
                    }
                )

        # Player-level stats from shots + starting lineups for Stage 3
        max_min = float(pd.to_numeric(events["minute"], errors="coerce").max()) if "minute" in events.columns else 90.0
        max_min = max(90.0, min(max_min, 105.0))
        starter_ids: set[str] = set()
        if "type" in events.columns and "tactics" in events.columns:
            xi_events = events[events["type"] == "Starting XI"]
            for _, xi_row in xi_events.iterrows():
                tac = xi_row.get("tactics")
                if isinstance(tac, dict):
                    for slot in tac.get("lineup", []):
                        pl_obj = slot.get("player", {})
                        if "id" in pl_obj:
                            starter_ids.add(str(pl_obj["id"]))

        if not shots.empty and "player" in shots.columns:
            has_xg = "shot_statsbomb_xg" in shots.columns
            has_type = "shot_type" in shots.columns
            grouped = shots.groupby(["team", "player"], dropna=True)
            for (team_name, player_name), p_grp in grouped:
                team_str = str(team_name)
                p_str = str(player_name)
                pid_raw = p_grp["player_id"].dropna().iloc[0] if "player_id" in p_grp.columns and not p_grp["player_id"].dropna().empty else f"{team_str}_{p_str}"
                pid_str = str(pid_raw).replace(".0", "")
                p_shots = float(len(p_grp))
                p_goals = int((p_grp["shot_outcome"] == "Goal").sum()) if "shot_outcome" in p_grp.columns else 0
                p_xg = float(pd.to_numeric(p_grp["shot_statsbomb_xg"], errors="coerce").fillna(0.0).sum()) if has_xg else 0.0
                is_pen = int((p_grp["shot_type"] == "Penalty").any()) if has_type else 0
                is_start = int(pid_str in starter_ids) if starter_ids else 1
                est_minutes = max_min * (0.9 if is_start else 0.35)
                is_home = int(team_str == home_team)
                opponent = away_team if is_home else home_team

                player_rows.append(
                    {
                        "match_id": mid_str,
                        "date": m_date,
                        "season": season_label,
                        "team": team_str,
                        "opponent": opponent,
                        "is_home": is_home,
                        "player_id": pid_str,
                        "player_name": p_str,
                        "minutes": round(est_minutes, 1),
                        "goals": p_goals,
                        "xg": round(p_xg, 4),
                        "shots": p_shots,
                        "xg_per_90": round((p_xg / max(est_minutes, 1.0)) * 90.0, 4),
                        "shots_per_90": round((p_shots / max(est_minutes, 1.0)) * 90.0, 4),
                        "is_starter": is_start,
                        "is_penalty_taker": is_pen,
                    }
                )

    matches_df = pd.DataFrame(match_rows, columns=MATCH_REQUIRED_COLS).sort_values(["date", "match_id"]).reset_index(drop=True)
    players_df = pd.DataFrame(player_rows, columns=PLAYER_REQUIRED_COLS).sort_values(["date", "match_id", "team"]).reset_index(drop=True)
    events_df = pd.DataFrame(event_rows, columns=EVENT_REQUIRED_COLS).sort_values(["date", "match_id", "minute"]).reset_index(drop=True)
    return matches_df, players_df, events_df


# ---------------------------------------------------------------------------
# Current-Season Big-5 European Leagues Loader (football-data.co.uk — No API Key)
# ---------------------------------------------------------------------------
BIG5_TEAM_NAME_MAP: dict[str, str] = {
    # Premier League (PL / E0)
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "AFC Bournemouth": "Bournemouth",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton",
    "Burnley FC": "Burnley",
    "Chelsea FC": "Chelsea",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Ipswich Town FC": "Ipswich",
    "Leeds United FC": "Leeds",
    "Leicester City FC": "Leicester",
    "Liverpool FC": "Liverpool",
    "Luton Town FC": "Luton",
    "Manchester City FC": "Man City",
    "Manchester United FC": "Man United",
    "Newcastle United FC": "Newcastle",
    "Nottingham Forest FC": "Nott'm Forest",
    "Sheffield United FC": "Sheffield United",
    "Southampton FC": "Southampton",
    "Sunderland AFC": "Sunderland",
    "Tottenham Hotspur FC": "Tottenham",
    "West Ham United FC": "West Ham",
    "Wolverhampton Wanderers FC": "Wolves",
    # La Liga (PD / SP1)
    "Athletic Club": "Ath Bilbao",
    "Club Atlético de Madrid": "Ath Madrid",
    "CA Osasuna": "Osasuna",
    "CD Leganés": "Leganes",
    "Deportivo Alavés": "Alaves",
    "Elche CF": "Elche",
    "FC Barcelona": "Barcelona",
    "Getafe CF": "Getafe",
    "Girona FC": "Girona",
    "Granada CF": "Granada",
    "Levante UD": "Levante",
    "Rayo Vallecano de Madrid": "Vallecano",
    "RC Celta de Vigo": "Celta",
    "RCD Espanyol de Barcelona": "Espanol",
    "RCD Mallorca": "Mallorca",
    "Real Betis Balompié": "Betis",
    "Real Madrid CF": "Real Madrid",
    "Real Oviedo": "Oviedo",
    "Real Sociedad de Fútbol": "Sociedad",
    "Real Valladolid CF": "Valladolid",
    "Sevilla FC": "Sevilla",
    "UD Almería": "Almeria",
    "UD Las Palmas": "Las Palmas",
    "Valencia CF": "Valencia",
    "Villarreal CF": "Villarreal",
    # Bundesliga (BL1 / D1)
    "1. FC Heidenheim 1846": "Heidenheim",
    "1. FC Köln": "FC Koln",
    "1. FC Union Berlin": "Union Berlin",
    "1. FSV Mainz 05": "Mainz",
    "Bayer 04 Leverkusen": "Leverkusen",
    "Borussia Dortmund": "Dortmund",
    "Borussia Mönchengladbach": "M'gladbach",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "FC Augsburg": "Augsburg",
    "FC Bayern München": "Bayern Munich",
    "FC St. Pauli 1910": "St Pauli",
    "Hamburger SV": "Hamburg",
    "Holstein Kiel": "Holstein Kiel",
    "RB Leipzig": "RB Leipzig",
    "SC Freiburg": "Freiburg",
    "SV Darmstadt 98": "Darmstadt",
    "SV Werder Bremen": "Werder Bremen",
    "TSG 1899 Hoffenheim": "Hoffenheim",
    "VfB Stuttgart": "Stuttgart",
    "VfL Bochum 1848": "Bochum",
    "VfL Wolfsburg": "Wolfsburg",
    # Serie A (SA / I1)
    "AC Milan": "Milan",
    "AC Monza": "Monza",
    "ACF Fiorentina": "Fiorentina",
    "AS Roma": "Roma",
    "Atalanta BC": "Atalanta",
    "Bologna FC 1909": "Bologna",
    "Cagliari Calcio": "Cagliari",
    "Como 1907": "Como",
    "Empoli FC": "Empoli",
    "FC Internazionale Milano": "Inter",
    "Frosinone Calcio": "Frosinone",
    "Genoa CFC": "Genoa",
    "Hellas Verona FC": "Verona",
    "Juventus FC": "Juventus",
    "Parma Calcio 1913": "Parma",
    "Pisa SC": "Pisa",
    "SS Lazio": "Lazio",
    "SSC Napoli": "Napoli",
    "Torino FC": "Torino",
    "UC Sampdoria": "Sampdoria",
    "Udinese Calcio": "Udinese",
    "US Cremonese": "Cremonese",
    "US Lecce": "Lecce",
    "US Salernitana 1919": "Salernitana",
    "US Sassuolo Calcio": "Sassuolo",
    "Venezia FC": "Venezia",
    # Ligue 1 (FL1 / F1)
    "AJ Auxerre": "Auxerre",
    "Angers SCO": "Angers",
    "AS Monaco FC": "Monaco",
    "AS Saint-Étienne": "St Etienne",
    "Clermont Foot 63": "Clermont",
    "FC Lorient": "Lorient",
    "FC Metz": "Metz",
    "FC Nantes": "Nantes",
    "Le Havre AC": "Le Havre",
    "Lille OSC": "Lille",
    "Montpellier HSC": "Montpellier",
    "OGC Nice": "Nice",
    "Olympique de Marseille": "Marseille",
    "Olympique Lyonnais": "Lyon",
    "Paris FC": "Paris FC",
    "Paris Saint-Germain FC": "Paris SG",
    "Racing Club de Lens": "Lens",
    "RC Strasbourg Alsace": "Strasbourg",
    "Stade Brestois 29": "Brest",
    "Stade de Reims": "Reims",
    "Stade Rennais FC 1901": "Rennes",
    "Toulouse FC": "Toulouse",
    # Eredivisie (DED / N1)
    "AFC Ajax": "Ajax",
    "AZ": "AZ Alkmaar",
    "Feyenoord Rotterdam": "Feyenoord",
    "PSV": "PSV Eindhoven",
    "FC Twente '65": "Twente",
    "FC Utrecht": "Utrecht",
    "SC Heerenveen": "Heerenveen",
    "Go Ahead Eagles": "Go Ahead Eagles",
    "NEC": "Nijmegen",
    "Sparta Rotterdam": "Sparta Rotterdam",
    "FC Groningen": "Groningen",
    "Fortuna Sittard": "For Sittard",
    "PEC Zwolle": "Zwolle",
    "Heracles Almelo": "Heracles",
    "NAC Breda": "NAC Breda",
    "Willem II Tilburg": "Willem II",
    "RKC Waalwijk": "Waalwijk",
    "Almere City FC": "Almere City",
    # Primeira Liga (PPL / P1)
    "Sporting Clube de Portugal": "Sp Lisbon",
    "Sport Lisboa e Benfica": "Benfica",
    "FC Porto": "Porto",
    "Sporting Clube de Braga": "Sp Braga",
    "Vitória SC": "Guimaraes",
    "FC Famalicão": "Famalicao",
    "Casa Pia AC": "Casa Pia",
    "Rio Ave FC": "Rio Ave",
    "Moreirense FC": "Moreirense",
    "CD Santa Clara": "Santa Clara",
    "GD Estoril Praia": "Estoril",
    "Gil Vicente FC": "Gil Vicente",
    "Boavista FC": "Boavista",
    "CF Estrela da Amadora": "Estrela",
    "FC Arouca": "Arouca",
    "CD Nacional": "Nacional",
    "SC Farense": "Farense",
    "AVS": "AVS",
    # Championship (ELC / E1)
    "Middlesbrough FC": "Middlesbrough",
    "West Bromwich Albion FC": "West Brom",
    "Norwich City FC": "Norwich",
    "Coventry City FC": "Coventry",
    "Bristol City FC": "Bristol City",
    "Watford FC": "Watford",
    "Blackburn Rovers FC": "Blackburn",
    "Sheffield Wednesday FC": "Sheffield Weds",
    "Queens Park Rangers FC": "QPR",
    "Millwall FC": "Millwall",
    "Swansea City AFC": "Swansea",
    "Stoke City FC": "Stoke",
    "Preston North End FC": "Preston",
    "Hull City AFC": "Hull",
    "Cardiff City FC": "Cardiff",
    "Derby County FC": "Derby",
    "Portsmouth FC": "Portsmouth",
    "Oxford United FC": "Oxford",
    "Plymouth Argyle FC": "Plymouth",
}
EPL_TEAM_NAME_MAP = BIG5_TEAM_NAME_MAP  # Backwards compatibility alias


def normalize_team_name(name: str, known_teams: Sequence[str] | None = None) -> str:
    """Normalize club names from football-data.org to football-data.co.uk canonical names."""
    import difflib

    cleaned = str(name).strip()
    if cleaned in BIG5_TEAM_NAME_MAP:
        return BIG5_TEAM_NAME_MAP[cleaned]

    stripped = cleaned
    for prefix in ("FC ", "AFC ", "CF ", "CD ", "RC ", "RCD ", "SC ", "SV ", "AC ", "AS ", "US ", "SS ", "SSC ", "UD ", "OGC "):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :].strip()
    for suffix in (" FC", " AFC", " CF", " SC", " BC", " OSC", " SCO", " 1909", " 1907", " 1913", " 1910", " 1899", " 04", " 05"):
        if stripped.endswith(suffix):
            stripped = stripped[: -len(suffix)].strip()

    if known_teams:
        if stripped in known_teams:
            return stripped
        matches = difflib.get_close_matches(stripped, list(known_teams), n=1, cutoff=0.72)
        if matches:
            return matches[0]
    return stripped


def normalize_epl_team_name(name: str) -> str:
    """Alias kept for backwards compatibility."""
    return normalize_team_name(name)


def _default_epl_season_codes(n_seasons: int = 3) -> list[str]:
    """Generate recent football-data.co.uk season codes (e.g. ['2324', '2425', '2526', '2627'])."""
    now = datetime.utcnow()
    current_start_year = now.year if now.month >= 8 else now.year - 1
    years = list(range(current_start_year - n_seasons, current_start_year + 1))
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in years]


def _extract_devigged_market_probs(raw: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Extract overround-removed (de-vigged) 1X2 implied probabilities from football-data.co.uk CSV."""
    n = len(raw)
    p_h = pd.Series(np.nan, index=raw.index, dtype=float)
    p_d = pd.Series(np.nan, index=raw.index, dtype=float)
    p_a = pd.Series(np.nan, index=raw.index, dtype=float)

    for h_col, d_col, a_col in (("AvgH", "AvgD", "AvgA"), ("PSH", "PSD", "PSA"), ("B365H", "B365D", "B365A")):
        if not ({h_col, d_col, a_col} <= set(raw.columns)):
            continue
        oh = pd.to_numeric(raw[h_col], errors="coerce")
        od = pd.to_numeric(raw[d_col], errors="coerce")
        oa = pd.to_numeric(raw[a_col], errors="coerce")
        valid = (oh > 1.0) & (od > 1.0) & (oa > 1.0) & p_h.isna()
        if valid.any():
            inv_h = 1.0 / oh[valid]
            inv_d = 1.0 / od[valid]
            inv_a = 1.0 / oa[valid]
            overround = inv_h + inv_d + inv_a
            p_h.loc[valid] = (inv_h / overround).round(5)
            p_d.loc[valid] = (inv_d / overround).round(5)
            p_a.loc[valid] = (inv_a / overround).round(5)
        if not p_h.isna().any() or n == 0:
            break
    return p_h, p_d, p_a


def load_big5_current_seasons(
    competitions: Sequence[str] = BIG5_CODES,
    season_codes: Sequence[str] | None = None,
    sample: bool = False,
    sample_frac: float = SAMPLE_FRACTION,
) -> pd.DataFrame:
    """Download recent & current seasons for European leagues from football-data.co.uk."""
    codes = list(season_codes) if season_codes else _default_epl_season_codes(n_seasons=3)
    frames: list[pd.DataFrame] = []

    for comp_code in competitions:
        if comp_code not in EUROPE_LEAGUES:
            print(f"[europe_current] Unknown competition code '{comp_code}', skipping.")
            continue
        meta = EUROPE_LEAGUES[comp_code]
        div_code = meta["fd_uk_div"]
        league_name = meta["name"]

        for code in codes:
            url = f"https://www.football-data.co.uk/mmz4281/{code}/{div_code}.csv"
            try:
                raw = pd.read_csv(url, encoding="latin1", on_bad_lines="skip")
            except Exception as exc:
                print(f"[big5_current] Skipping {league_name} {code} ({exc})")
                continue

            if raw.empty or "HomeTeam" not in raw.columns or "FTHG" not in raw.columns:
                continue

            raw = raw.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
            raw["date"] = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")
            raw = raw.dropna(subset=["date"]).copy()
            if raw.empty:
                continue

            season_label = f"20{code[:2]}-20{code[2:]}"
            sh_h = pd.to_numeric(raw.get("HS", 11.0), errors="coerce").fillna(11.0)
            sh_a = pd.to_numeric(raw.get("AS", 10.0), errors="coerce").fillna(10.0)
            sot_h = pd.to_numeric(raw.get("HST", 4.0), errors="coerce").fillna(4.0)
            sot_a = pd.to_numeric(raw.get("AST", 3.5), errors="coerce").fillna(3.5)
            cor_h = pd.to_numeric(raw.get("HC", 5.0), errors="coerce").fillna(5.0)
            cor_a = pd.to_numeric(raw.get("AC", 4.5), errors="coerce").fillna(4.5)

            xg_h = (0.30 * sot_h + 0.04 * (sh_h - sot_h).clip(lower=0.0)).clip(lower=0.1)
            xg_a = (0.30 * sot_a + 0.04 * (sh_a - sot_a).clip(lower=0.0)).clip(lower=0.1)

            dom_h = sh_h + 1.5 * cor_h
            dom_a = sh_a + 1.5 * cor_a
            tot_dom = (dom_h + dom_a).clip(lower=1.0)
            poss_h = (28.0 + 44.0 * (dom_h / tot_dom)).clip(28.0, 72.0)
            poss_a = 100.0 - poss_h

            home_clean = raw["HomeTeam"].astype(str).str.strip()
            away_clean = raw["AwayTeam"].astype(str).str.strip()
            mkt_h, mkt_d, mkt_a = _extract_devigged_market_probs(raw)
            match_id = (
                f"{comp_code}_"
                + raw["date"].dt.strftime("%Y%m%d")
                + "_"
                + home_clean.str.replace(r"\W+", "", regex=True).str[:8]
                + "_"
                + away_clean.str.replace(r"\W+", "", regex=True).str[:8]
            )

            df_s = pd.DataFrame(
                {
                    "match_id": match_id,
                    "date": raw["date"],
                    "season": season_label,
                    "league": league_name,
                    "home_team": home_clean,
                    "away_team": away_clean,
                    "goals_home": pd.to_numeric(raw["FTHG"], errors="coerce").astype(int),
                    "goals_away": pd.to_numeric(raw["FTAG"], errors="coerce").astype(int),
                    "xg_home": xg_h.round(3),
                    "xg_away": xg_a.round(3),
                    "shots_home": sh_h.round(1),
                    "shots_away": sh_a.round(1),
                    "shots_on_target_home": sot_h.round(1),
                    "shots_on_target_away": sot_a.round(1),
                    "possession_home": poss_h.round(2),
                    "possession_away": poss_a.round(2),
                    "market_p_home": mkt_h,
                    "market_p_draw": mkt_d,
                    "market_p_away": mkt_a,
                }
            )
            frames.append(df_s)
            print(f"[big5_current] Loaded {league_name} {season_label}: {len(df_s)} matches")

    if not frames:
        raise RuntimeError(f"Could not load any Big-5 seasons from football-data.co.uk (tried {codes}).")

    matches_df = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["match_id"])
        .sort_values(["date", "match_id"])
        .reset_index(drop=True)
    )
    if sample:
        matches_df = _subsample_chronological(matches_df, sample_frac, date_col="date")
    extra_cols = [c for c in ("market_p_home", "market_p_draw", "market_p_away") if c in matches_df.columns]
    return matches_df[[*MATCH_REQUIRED_COLS, *extra_cols]]


def load_epl_current_seasons(
    season_codes: Sequence[str] | None = None,
    sample: bool = False,
    sample_frac: float = SAMPLE_FRACTION,
) -> pd.DataFrame:
    """Download recent & current EPL seasons from football-data.co.uk."""
    return load_big5_current_seasons(
        competitions=["PL"],
        season_codes=season_codes,
        sample=sample,
        sample_frac=sample_frac,
    )


# ---------------------------------------------------------------------------
# Synthetic Debug Dataset Generator (Offline Local Smoke Testing)
# ---------------------------------------------------------------------------
def generate_synthetic_sample_data(
    n_matches: int = 160,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate realistic multi-season synthetic datasets matching all 3 schemas for fast CPU tests."""
    rng = np.random.default_rng(seed)
    teams = [
        "Arsenal",
        "Liverpool",
        "ManCity",
        "Chelsea",
        "Tottenham",
        "Newcastle",
        "AstonVilla",
        "Brighton",
    ]
    team_attack = {t: float(rng.uniform(0.95, 1.85)) for t in teams}
    team_defense = {t: float(rng.uniform(0.75, 1.35)) for t in teams}
    # Distinct team goal-timing profiles across the 6 intervals
    team_bin_weights = {t: rng.dirichlet(np.array([1.2, 1.5, 1.7, 1.6, 1.8, 2.2])) for t in teams}

    start_date = datetime(2022, 8, 6)
    match_rows: list[dict[str, object]] = []
    player_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []

    bin_midpoints = [8.0, 23.0, 39.0, 53.0, 68.0, 84.0]

    for i in range(n_matches):
        match_date = start_date + timedelta(days=int(i * 4 + rng.integers(0, 3)))
        season = "2022-2023" if i < n_matches // 2 else "2023-2024"
        home_team, away_team = rng.choice(teams, size=2, replace=False)
        match_id = f"SYN_{i:05d}"

        lam_h = float(np.clip(team_attack[home_team] * team_defense[away_team] * 1.12, 0.35, 3.8))
        lam_a = float(np.clip(team_attack[away_team] * team_defense[home_team] * 0.90, 0.25, 3.4))

        xg_h = float(np.clip(rng.normal(lam_h, 0.35), 0.1, 4.5))
        xg_a = float(np.clip(rng.normal(lam_a, 0.35), 0.1, 4.5))
        goals_h = int(rng.poisson(lam_h))
        goals_a = int(rng.poisson(lam_a))

        shots_h = float(np.clip(rng.normal(7.0 + 4.5 * xg_h, 2.5), 2.0, 30.0))
        shots_a = float(np.clip(rng.normal(6.5 + 4.5 * xg_a, 2.5), 2.0, 30.0))
        sot_h = float(np.clip(shots_h * rng.uniform(0.28, 0.48), 0.0, shots_h))
        sot_a = float(np.clip(shots_a * rng.uniform(0.28, 0.48), 0.0, shots_a))

        poss_h = float(np.clip(50.0 + (team_attack[home_team] - team_attack[away_team]) * 12.0 + rng.normal(0, 5.0), 28.0, 72.0))
        poss_a = 100.0 - poss_h

        match_rows.append(
            {
                "match_id": match_id,
                "date": pd.Timestamp(match_date),
                "season": season,
                "league": "SYN-Premier League",
                "home_team": home_team,
                "away_team": away_team,
                "goals_home": goals_h,
                "goals_away": goals_a,
                "xg_home": round(xg_h, 3),
                "xg_away": round(xg_a, 3),
                "shots_home": round(shots_h, 1),
                "shots_away": round(shots_a, 1),
                "shots_on_target_home": round(sot_h, 1),
                "shots_on_target_away": round(sot_a, 1),
                "possession_home": round(poss_h, 2),
                "possession_away": round(poss_a, 2),
            }
        )

        # Generate 6 attacking/midfield players per team per match
        for team, opp, is_home, team_xg, team_goals in (
            (home_team, away_team, 1, xg_h, goals_h),
            (away_team, home_team, 0, xg_a, goals_a),
        ):
            raw_shares = np.array([0.32, 0.24, 0.18, 0.12, 0.08, 0.06])
            noisy_shares = raw_shares * rng.uniform(0.8, 1.2, size=6)
            noisy_shares /= noisy_shares.sum()
            goal_alloc = rng.multinomial(team_goals, noisy_shares)

            for slot in range(6):
                pid = f"{team}_P{slot + 1}"
                is_starter = int(slot < 5 or rng.random() > 0.5)
                minutes = float(rng.integers(68, 91) if is_starter else rng.integers(12, 35))
                p_xg = float(team_xg * noisy_shares[slot])
                p_shots = float(max(0.0, rng.normal(p_xg * 5.2, 0.9)))
                player_rows.append(
                    {
                        "match_id": match_id,
                        "date": pd.Timestamp(match_date),
                        "season": season,
                        "team": team,
                        "opponent": opp,
                        "is_home": is_home,
                        "player_id": pid,
                        "player_name": f"{team} Player {slot + 1}",
                        "minutes": minutes,
                        "goals": int(goal_alloc[slot]),
                        "xg": round(p_xg, 4),
                        "shots": round(p_shots, 2),
                        "xg_per_90": round((p_xg / max(minutes, 1.0)) * 90.0, 4),
                        "shots_per_90": round((p_shots / max(minutes, 1.0)) * 90.0, 4),
                        "is_starter": is_starter,
                        "is_penalty_taker": int(slot == 0),
                    }
                )

            # Generate goal-minute events for each team goal
            probs = 0.65 * team_bin_weights[team] + 0.35 * team_bin_weights[opp]
            probs = probs / probs.sum()
            for g_idx in range(team_goals):
                bin_idx = int(rng.choice(len(TIME_BINS), p=probs))
                minute = float(np.clip(bin_midpoints[bin_idx] + rng.uniform(-6.0, 6.0), 1.0, 95.0))
                event_rows.append(
                    {
                        "event_id": f"{match_id}_{team}_{g_idx}",
                        "match_id": match_id,
                        "date": pd.Timestamp(match_date),
                        "season": season,
                        "team": team,
                        "opponent": opp,
                        "is_home": is_home,
                        "minute": round(minute, 1),
                        "time_bin": TIME_BINS[bin_idx],
                    }
                )

    matches_df = pd.DataFrame(match_rows, columns=MATCH_REQUIRED_COLS).sort_values(["date", "match_id"]).reset_index(drop=True)
    players_df = pd.DataFrame(player_rows, columns=PLAYER_REQUIRED_COLS).sort_values(["date", "match_id", "team"]).reset_index(drop=True)
    events_df = pd.DataFrame(event_rows, columns=EVENT_REQUIRED_COLS).sort_values(["date", "match_id", "minute"]).reset_index(drop=True)
    return matches_df, players_df, events_df


def save_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Save DataFrame to Parquet with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def run_data_loader(
    source: str = "statsbomb",
    leagues: Sequence[str] = DEFAULT_LEAGUES,
    seasons: Sequence[str] = DEFAULT_SEASONS,
    sample: bool = False,
    sample_frac: float = SAMPLE_FRACTION,
    multi_season: bool = False,
) -> dict[str, Path]:
    """Execute 3-level data ingestion and persist all parquet tables."""
    ensure_dirs()

    if source == "synthetic":
        n_matches = 80 if sample else 240
        matches_df, players_df, events_df = generate_synthetic_sample_data(n_matches=n_matches)
    elif source == "europe_current":
        matches_df = load_big5_current_seasons(competitions=EUROPE_CODES, sample=sample, sample_frac=sample_frac)
        players_df = pd.read_parquet(RAW_PLAYERS_PATH) if RAW_PLAYERS_PATH.exists() else pd.DataFrame(columns=PLAYER_REQUIRED_COLS)
        events_df = pd.read_parquet(RAW_EVENTS_PATH) if RAW_EVENTS_PATH.exists() else pd.DataFrame(columns=EVENT_REQUIRED_COLS)
    elif source == "big5_current":
        matches_df = load_big5_current_seasons(sample=sample, sample_frac=sample_frac)
        players_df = pd.read_parquet(RAW_PLAYERS_PATH) if RAW_PLAYERS_PATH.exists() else pd.DataFrame(columns=PLAYER_REQUIRED_COLS)
        events_df = pd.read_parquet(RAW_EVENTS_PATH) if RAW_EVENTS_PATH.exists() else pd.DataFrame(columns=EVENT_REQUIRED_COLS)
    elif source == "epl_current":
        matches_df = load_epl_current_seasons(sample=sample, sample_frac=sample_frac)
        # Preserve existing player/event parquet tables if already present (Stage 3/4),
        # otherwise create empty schema-valid tables so Stage 1 & 2 run cleanly.
        players_df = pd.read_parquet(RAW_PLAYERS_PATH) if RAW_PLAYERS_PATH.exists() else pd.DataFrame(columns=PLAYER_REQUIRED_COLS)
        events_df = pd.read_parquet(RAW_EVENTS_PATH) if RAW_EVENTS_PATH.exists() else pd.DataFrame(columns=EVENT_REQUIRED_COLS)
    elif source == "statsbomb":
        matches_df, players_df, events_df = load_statsbomb_full_dataset(
            sample=sample,
            sample_frac=sample_frac,
            multi_season=multi_season,
        )
    else:
        matches_df = load_match_team_stats(leagues=leagues, seasons=seasons, sample=sample, sample_frac=sample_frac)
        players_df = load_player_stats(
            leagues=leagues,
            seasons=seasons,
            matches_df=matches_df,
            sample=sample,
            sample_frac=sample_frac,
        )
        events_df = load_goal_events_statsbomb(sample=sample, sample_frac=sample_frac)

    paths = {
        "matches": save_parquet(matches_df, RAW_MATCHES_PATH),
        "players": save_parquet(players_df, RAW_PLAYERS_PATH),
        "events": save_parquet(events_df, RAW_EVENTS_PATH),
    }

    print_df_summary("matches", matches_df)
    print_df_summary("players", players_df)
    print_df_summary("goal_events", events_df)
    print(f"Saved parquet artifacts to: {RAW_MATCHES_PATH.parent}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load 3-level football datasets into Parquet.")
    parser.add_argument(
        "--source",
        choices=["europe_current", "big5_current", "epl_current", "statsbomb", "live", "synthetic"],
        default="europe_current",
        help="Use 'europe_current' (8 free European leagues for UCL+domestik), 'big5_current', 'epl_current', 'statsbomb', 'live', or 'synthetic'.",
    )
    parser.add_argument("--sample", action="store_true", help="Enable ~5% sample debug mode.")
    parser.add_argument("--sample-frac", type=float, default=SAMPLE_FRACTION, help="Subsample fraction when --sample is set.")
    parser.add_argument(
        "--multi-season",
        action="store_true",
        help="With --source statsbomb, load all 2015/2016 Big-5 European leagues (~1,800+ matches).",
    )
    parser.add_argument("--leagues", nargs="+", default=DEFAULT_LEAGUES, help="League identifiers for soccerdata.")
    parser.add_argument("--seasons", nargs="+", default=DEFAULT_SEASONS, help="Season identifiers for soccerdata.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_data_loader(
        source=args.source,
        leagues=args.leagues,
        seasons=args.seasons,
        sample=args.sample,
        sample_frac=args.sample_frac,
        multi_season=args.multi_season,
    )
