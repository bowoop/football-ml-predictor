"""Live upcoming Big-5 European league fixture fetcher using football-data.org v4 API.

Reads ``FOOTBALL_DATA_API_KEY`` from environment variables or a local ``.env`` file.
Never hardcode API keys in source files.

Supported free-tier leagues:
  PL (Premier League), PD (La Liga), BL1 (Bundesliga), SA (Serie A), FL1 (Ligue 1).

Usage:
    python -m src.fixtures --days 7
    python -m src.fixtures --competitions PL PD BL1 SA FL1 --days 7 --predict
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests

from src.config import (
    DATA_DIR,
    LIVE_COMPETITION_CODES,
    LIVE_COMPETITIONS,
    PROJECT_ROOT,
    ensure_dirs,
    print_df_summary,
)
from src.data_loader import normalize_team_name

FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"
UPCOMING_FIXTURES_PATH: Path = DATA_DIR / "upcoming_fixtures.parquet"


def _load_api_key() -> str:
    """Resolve FOOTBALL_DATA_API_KEY from env or local .env file."""
    key = os.environ.get("FOOTBALL_DATA_API_KEY", "").strip()
    if key:
        return key

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "FOOTBALL_DATA_API_KEY":
                key = v.strip().strip('"').strip("'")
                if key:
                    os.environ["FOOTBALL_DATA_API_KEY"] = key
                    return key

    raise RuntimeError(
        "FOOTBALL_DATA_API_KEY tidak ditemukan. Set environment variable "
        "FOOTBALL_DATA_API_KEY (atau simpan di file .env lokal / Colab Secrets)."
    )


def fetch_upcoming_fixtures(
    competitions: Sequence[str] = LIVE_COMPETITION_CODES,
    days_ahead: int = 10,
    api_key: str | None = None,
    known_teams: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Fetch scheduled/timed upcoming matches across free-tier competitions (UCL + 8 leagues)."""
    token = api_key or _load_api_key()
    today = datetime.now(timezone.utc).date()
    date_to = today + timedelta(days=days_ahead)
    headers = {"X-Auth-Token": token}

    rows: list[dict[str, Any]] = []
    for comp in competitions:
        url = f"{FOOTBALL_DATA_BASE_URL}/competitions/{comp}/matches"
        params = {
            "status": "SCHEDULED,TIMED,IN_PLAY,PAUSED",
            "dateFrom": today.isoformat(),
            "dateTo": date_to.isoformat(),
        }
        resp = requests.get(url, headers=headers, params=params, timeout=20)
        if resp.status_code == 403:
            print(f"[fixtures] Skipping {comp}: API key tidak memiliki akses (403).")
            continue
        if resp.status_code == 429:
            print(f"[fixtures] Rate limit tercapai saat menarik {comp} (429); menghentikan sisanya.")
            break
        resp.raise_for_status()

        league_name = LIVE_COMPETITIONS.get(comp, {}).get("name", comp)
        for m in resp.json().get("matches", []):
            home_raw = m.get("homeTeam", {}).get("name", "")
            away_raw = m.get("awayTeam", {}).get("name", "")
            utc_date = pd.to_datetime(m.get("utcDate"), utc=True, errors="coerce")
            rows.append(
                {
                    "fixture_id": str(m.get("id", "")),
                    "competition_code": comp,
                    "league": league_name,
                    "utc_date": utc_date,
                    "matchday": m.get("matchday"),
                    "status": m.get("status", "SCHEDULED"),
                    "home_team_raw": home_raw,
                    "away_team_raw": away_raw,
                    "home_team": normalize_team_name(home_raw, known_teams=known_teams),
                    "away_team": normalize_team_name(away_raw, known_teams=known_teams),
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["utc_date", "league"]).reset_index(drop=True)
    return df


def run_fixtures(
    competitions: Sequence[str] = LIVE_COMPETITION_CODES,
    days_ahead: int = 10,
    predict: bool = False,
) -> pd.DataFrame:
    """Fetch, persist, and optionally run end-to-end match predictions on upcoming fixtures."""
    ensure_dirs()
    df = fetch_upcoming_fixtures(competitions=competitions, days_ahead=days_ahead)
    if df.empty:
        print(f"[fixtures] Tidak ada jadwal untuk {list(competitions)} dalam {days_ahead} hari ke depan.")
        return df

    df.to_parquet(UPCOMING_FIXTURES_PATH, index=False)
    print_df_summary("upcoming_fixtures", df[["utc_date", "league", "matchday", "home_team", "away_team"]], n_rows=10)

    if predict:
        from src.predict import predict_match

        print("\n=== Prediksi Upcoming Matches ===")
        for _, row in df.iterrows():
            h, a = str(row["home_team"]), str(row["away_team"])
            lg = str(row.get("league", ""))
            try:
                res = predict_match(h, a)
                wdl = res["stage2_score"]["wdl_prob"]
                top_s = res["stage2_score"]["top_scores"][0]
                xg = res["stage1_stats"]["xg"]
                print(
                    f"- [{lg}] {row['utc_date'].strftime('%Y-%m-%d %H:%M UTC')} | {h} vs {a} | "
                    f"xG: {xg['home']:.2f}-{xg['away']:.2f} | "
                    f"H/D/A: {wdl['home_win']*100:.1f}% / {wdl['draw']*100:.1f}% / {wdl['away_win']*100:.1f}% | "
                    f"Top Score: {top_s['score']} ({top_s['prob']*100:.1f}%)"
                )
            except Exception as exc:
                print(f"- [{lg}] {h} vs {a} | SKIP ({exc})")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch live upcoming Top-5 European league fixtures.")
    parser.add_argument(
        "--competitions",
        nargs="+",
        default=LIVE_COMPETITION_CODES,
        help="Competition codes (default: CL + 8 free European leagues).",
    )
    parser.add_argument("--days", type=int, default=10, help="Number of days ahead to fetch.")
    parser.add_argument("--predict", action="store_true", help="Run Stage 1-4 predictions on fetched fixtures.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_fixtures(competitions=args.competitions, days_ahead=args.days, predict=args.predict)
