"""Central configuration for paths (Google Drive vs local fallback), seeds, and schemas."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Reproducibility & Debug Settings
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
SAMPLE_FRACTION: float = 0.05
MAX_GOALS_GRID: int = 5  # Score matrix covers 0..5 goals per team (6x6)

# ---------------------------------------------------------------------------
# Path Resolution: Google Drive (/content/drive/MyDrive/football_ml) vs Local
# ---------------------------------------------------------------------------
DRIVE_MOUNT_ROOT = Path("/content/drive/MyDrive")
DRIVE_ARTIFACT_ROOT = DRIVE_MOUNT_ROOT / "football_ml"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"


def resolve_artifact_root() -> Path:
    """Return Google Drive path when mounted (or env override), else local ./artifacts/."""
    env_override = os.environ.get("FOOTBALL_ML_ARTIFACT_DIR")
    if env_override:
        return Path(env_override)
    if DRIVE_MOUNT_ROOT.exists():
        return DRIVE_ARTIFACT_ROOT
    return LOCAL_ARTIFACT_ROOT


ARTIFACT_ROOT: Path = resolve_artifact_root()
DATA_DIR: Path = ARTIFACT_ROOT / "data"
MODELS_DIR: Path = ARTIFACT_ROOT / "models"
METRICS_DIR: Path = ARTIFACT_ROOT / "metrics"


def ensure_dirs() -> dict[str, Path]:
    """Create artifact subdirectories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    return {"root": ARTIFACT_ROOT, "data": DATA_DIR, "models": MODELS_DIR, "metrics": METRICS_DIR}


# ---------------------------------------------------------------------------
# Standard Artifact File Paths
# ---------------------------------------------------------------------------
RAW_MATCHES_PATH: Path = DATA_DIR / "matches.parquet"
RAW_PLAYERS_PATH: Path = DATA_DIR / "players.parquet"
RAW_EVENTS_PATH: Path = DATA_DIR / "goal_events.parquet"

MATCH_FEATURES_PATH: Path = DATA_DIR / "match_features.parquet"
PLAYER_FEATURES_PATH: Path = DATA_DIR / "player_features.parquet"
TIMING_FEATURES_PATH: Path = DATA_DIR / "timing_features.parquet"

STAGE1_PREDS_PATH: Path = DATA_DIR / "stage1_predictions.parquet"
STAGE2_PREDS_PATH: Path = DATA_DIR / "stage2_predictions.parquet"
STAGE3_PREDS_PATH: Path = DATA_DIR / "stage3_predictions.parquet"
STAGE4_PREDS_PATH: Path = DATA_DIR / "stage4_predictions.parquet"

STAGE1_MODEL_PATH: Path = MODELS_DIR / "stage1_stats_model.joblib"
STAGE2_MODEL_PATH: Path = MODELS_DIR / "stage2_score_model.joblib"
STAGE3_MODEL_PATH: Path = MODELS_DIR / "stage3_players_model.joblib"
STAGE4_MODEL_PATH: Path = MODELS_DIR / "stage4_timing_model.joblib"

METRICS_STATS_PATH: Path = METRICS_DIR / "metrics_stats.json"
METRICS_SCORE_PATH: Path = METRICS_DIR / "metrics_score.json"
METRICS_PLAYERS_PATH: Path = METRICS_DIR / "metrics_players.json"
METRICS_TIMING_PATH: Path = METRICS_DIR / "metrics_timing.json"
METRICS_SUMMARY_PATH: Path = METRICS_DIR / "metrics_summary.json"

# ---------------------------------------------------------------------------
# Schema & Column Definitions
# ---------------------------------------------------------------------------
ROLLING_WINDOWS: list[int] = [5, 10]

MATCH_ID_COLS: list[str] = ["match_id", "date", "season", "league", "home_team", "away_team"]

TEAM_STAT_BASES: list[str] = [
    "xg",
    "shots",
    "shots_on_target",
    "possession",
    "goals",
]

# Stage 1 multi-output prediction targets (both teams)
STAGE1_TARGETS: list[str] = [
    "xg_home",
    "xg_away",
    "shots_home",
    "shots_away",
    "shots_on_target_home",
    "shots_on_target_away",
    "possession_home",
    "possession_away",
]

MATCH_REQUIRED_COLS: list[str] = [
    "match_id",
    "date",
    "season",
    "league",
    "home_team",
    "away_team",
    "goals_home",
    "goals_away",
    *STAGE1_TARGETS,
]

PLAYER_REQUIRED_COLS: list[str] = [
    "match_id",
    "date",
    "season",
    "team",
    "opponent",
    "is_home",
    "player_id",
    "player_name",
    "minutes",
    "goals",
    "xg",
    "shots",
    "xg_per_90",
    "shots_per_90",
    "is_starter",
    "is_penalty_taker",
]

PLAYER_FEATURE_COLS: list[str] = [
    "xg_per_90",
    "shots_per_90",
    "is_starter",
    "is_penalty_taker",
    "is_home",
    "rolling_player_xg_5",
    "rolling_player_shots_5",
    "rolling_player_minutes_5",
]

# 6 match time intervals for Stage 4 goal timing classification
TIME_BINS: list[str] = [
    "0-15",
    "16-30",
    "31-45+",
    "46-60",
    "61-75",
    "76-90+",
]
TIME_BIN_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(TIME_BINS)}

EVENT_REQUIRED_COLS: list[str] = [
    "event_id",
    "match_id",
    "date",
    "season",
    "team",
    "opponent",
    "is_home",
    "minute",
    "time_bin",
]

# Default data source settings (used in full Colab runs)
DEFAULT_LEAGUES: list[str] = ["ENG-Premier League"]
DEFAULT_SEASONS: list[str] = ["2021-2022", "2022-2023", "2023-2024"]

# Big-5 European Leagues mapping between football-data.org (code) and football-data.co.uk (div)
BIG5_LEAGUES: dict[str, dict[str, str]] = {
    "PL": {"name": "Premier League", "fd_uk_div": "E0", "country": "ENG"},
    "PD": {"name": "La Liga", "fd_uk_div": "SP1", "country": "ESP"},
    "BL1": {"name": "Bundesliga", "fd_uk_div": "D1", "country": "GER"},
    "SA": {"name": "Serie A", "fd_uk_div": "I1", "country": "ITA"},
    "FL1": {"name": "Ligue 1", "fd_uk_div": "F1", "country": "FRA"},
}
BIG5_CODES: list[str] = list(BIG5_LEAGUES.keys())

# Extended 100% Free European Leagues (all available on both football-data.co.uk & football-data.org free tier)
EUROPE_LEAGUES: dict[str, dict[str, str]] = {
    **BIG5_LEAGUES,
    "DED": {"name": "Eredivisie", "fd_uk_div": "N1", "country": "NED"},
    "PPL": {"name": "Primeira Liga", "fd_uk_div": "P1", "country": "POR"},
    "ELC": {"name": "Championship", "fd_uk_div": "E1", "country": "ENG"},
}
EUROPE_CODES: list[str] = list(EUROPE_LEAGUES.keys())

# Free-tier live schedule competitions on football-data.org (9 total -> fits under 10 req/min free limit)
LIVE_COMPETITIONS: dict[str, dict[str, str]] = {
    "CL": {"name": "UEFA Champions League", "country": "EUR"},
    **{k: {"name": v["name"], "country": v["country"]} for k, v in EUROPE_LEAGUES.items()},
}
LIVE_COMPETITION_CODES: list[str] = list(LIVE_COMPETITIONS.keys())


def minute_to_time_bin(minute: float | int) -> str:
    """Map a match goal minute (including stoppage time) into one of 6 bins."""
    m = float(minute)
    if m <= 15:
        return "0-15"
    if m <= 30:
        return "16-30"
    if m <= 45:
        return "31-45+"
    if m <= 60:
        return "46-60"
    if m <= 75:
        return "61-75"
    return "76-90+"


def save_json(data: dict[str, Any], path: Path) -> None:
    """Persist a dictionary to a formatted JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)


def print_df_summary(name: str, df: Any, n_rows: int = 3) -> None:
    """Print concise DataFrame shape and head(3) only (token-saving rule)."""
    print(f"[{name}] shape={df.shape}")
    print(df.head(n_rows).to_string(index=False))
