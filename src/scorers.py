"""Live current-season Anytime Goalscorer & EPL Injury fetcher (100% free).

Sources:
  1. Official Fantasy Premier League (FPL) API (no API key required):
     - Full current-season EPL squads with expected_goals, goals_scored, minutes,
       penalties_order, and live injury / suspension news.
  2. football-data.org v4 ``/competitions/{code}/scorers`` (uses existing free API key):
     - Current-season top scorers across La Liga, Bundesliga, Serie A, Ligue 1,
       Eredivisie, Primeira Liga, Championship, and UEFA Champions League.

All player expected goals are aligned with Stage 2 ``lambda_team`` and converted to
Anytime Goalscorer probabilities via P(goals >= 1) = 1 - exp(-lambda_player).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import requests

from src.config import LIVE_COMPETITIONS
from src.data_loader import normalize_team_name
from src.fixtures import FOOTBALL_DATA_BASE_URL, _load_api_key
from src.train_players import anytime_goalscorer_prob

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"

FPL_TEAM_NAME_MAP: dict[str, str] = {
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "Bournemouth": "Bournemouth",
    "Brentford": "Brentford",
    "Brighton": "Brighton",
    "Burnley": "Burnley",
    "Chelsea": "Chelsea",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton",
    "Fulham": "Fulham",
    "Ipswich": "Ipswich",
    "Leeds": "Leeds",
    "Leicester": "Leicester",
    "Liverpool": "Liverpool",
    "Luton": "Luton",
    "Man City": "Man City",
    "Man Utd": "Man United",
    "Newcastle": "Newcastle",
    "Nott'm Forest": "Nott'm Forest",
    "Sheffield Utd": "Sheffield United",
    "Southampton": "Southampton",
    "Spurs": "Tottenham",
    "Sunderland": "Sunderland",
    "West Ham": "West Ham",
    "Wolves": "Wolves",
}


def fetch_fpl_squad_data() -> dict[str, dict[str, Any]]:
    """Fetch current-season EPL squads, xG, penalties, and live injuries from official FPL API."""
    resp = requests.get(FPL_BOOTSTRAP_URL, timeout=12)
    resp.raise_for_status()
    payload = resp.json()

    team_id_to_name: dict[int, str] = {}
    for t in payload.get("teams", []):
        raw_name = str(t.get("name", "")).strip()
        canonical = FPL_TEAM_NAME_MAP.get(raw_name, normalize_team_name(raw_name))
        team_id_to_name[int(t["id"])] = canonical

    by_team: dict[str, dict[str, Any]] = {name: {"players": [], "injuries": []} for name in team_id_to_name.values()}

    for el in payload.get("elements", []):
        tid = int(el.get("team", -1))
        team_name = team_id_to_name.get(tid)
        if not team_name:
            continue

        # Skip goalkeepers (element_type == 1) for goalscorer list
        pos_type = int(el.get("element_type", 0))
        player_name = f"{el.get('first_name', '')} {el.get('second_name', '')}".strip() or str(el.get("web_name", "Unknown"))
        web_name = str(el.get("web_name", player_name))
        minutes = float(el.get("minutes", 0) or 0)
        goals = int(el.get("goals_scored", 0) or 0)
        xg = float(el.get("expected_goals", 0.0) or 0.0)
        pen_order = el.get("penalties_order")
        is_pen = int(pen_order == 1)
        status = str(el.get("status", "a"))
        chance = el.get("chance_of_playing_next_round")
        if chance is None:
            chance_pct = 100.0 if status == "a" else 0.0
        else:
            chance_pct = float(chance)
        news = str(el.get("news", "") or "").strip()

        if status != "a" and news:
            by_team[team_name]["injuries"].append(
                {
                    "Pemain": web_name,
                    "Peluang Main (%)": int(chance_pct),
                    "Keterangan": news,
                }
            )

        if pos_type == 1 or minutes < 45 or chance_pct <= 0:
            continue

        # Leak-free season rate per 90 blended between xG/90 (65%) and actual G/90 (35%)
        eff_mins = max(minutes, 180.0)
        xg_per_90 = (xg / eff_mins) * 90.0
        g_per_90 = (goals / eff_mins) * 90.0
        play_prob = np.clip(chance_pct / 100.0, 0.0, 1.0)
        pen_boost = 1.12 if is_pen else 1.0
        raw_rate = max((0.65 * xg_per_90 + 0.35 * g_per_90) * play_prob * pen_boost, 0.01)

        by_team[team_name]["players"].append(
            {
                "player": web_name,
                "full_name": player_name,
                "minutes": int(minutes),
                "goals": goals,
                "xg": round(xg, 2),
                "is_penalty_taker": is_pen,
                "chance_pct": int(chance_pct),
                "raw_rate": float(raw_rate),
            }
        )

    return by_team


def predict_fpl_anytime_scorers(
    team: str,
    team_lambda: float,
    fpl_data: dict[str, dict[str, Any]],
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (top_k_scorers, injuries) for an EPL team normalized to Stage 2 ``team_lambda``."""
    entry = fpl_data.get(team)
    if not entry:
        return [], []

    players = entry["players"]
    injuries = sorted(entry["injuries"], key=lambda x: x["Peluang Main (%)"])
    if not players:
        return [], injuries

    # Take top 12 attacking/active outfield contributors so normalization matches a matchday XI
    ranked = sorted(players, key=lambda p: p["raw_rate"], reverse=True)[:12]
    raw_arr = np.array([p["raw_rate"] for p in ranked], dtype=float)
    raw_sum = float(raw_arr.sum())
    norm_lam = raw_arr * (max(team_lambda, 0.05) / raw_sum) if raw_sum > 1e-9 else np.full_like(raw_arr, team_lambda / len(ranked))
    probs = anytime_goalscorer_prob(norm_lam)

    out: list[dict[str, Any]] = []
    for p, lam, prob in zip(ranked[:top_k], norm_lam[:top_k], probs[:top_k]):
        out.append(
            {
                "player": p["player"] + (" (P)" if p["is_penalty_taker"] else ""),
                "goals_season": p["goals"],
                "xg_season": p["xg"],
                "lambda_player": round(float(lam), 3),
                "p_anytime_goalscorer": round(float(prob), 4),
            }
        )
    return out, injuries


def fetch_competition_scorers(
    competition_code: str,
    api_key: str | None = None,
    limit: int = 60,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch current-season top scorers for a league/UCL via football-data.org free tier."""
    try:
        token = api_key or _load_api_key()
    except Exception:
        return {}

    url = f"{FOOTBALL_DATA_BASE_URL}/competitions/{competition_code}/scorers"
    try:
        resp = requests.get(url, headers={"X-Auth-Token": token}, params={"limit": limit}, timeout=12)
        if resp.status_code != 200:
            return {}
        payload = resp.json()
    except Exception:
        return {}

    by_team: dict[str, list[dict[str, Any]]] = {}
    for item in payload.get("scorers", []):
        p_name = str(item.get("player", {}).get("name", "Unknown"))
        t_raw = str(item.get("team", {}).get("name", ""))
        team = normalize_team_name(t_raw)
        goals = int(item.get("goals", 0) or 0)
        penalties = int(item.get("penalties", 0) or 0)
        played = max(int(item.get("playedMatches", 0) or 0), 5)

        rate_per_match = max(goals / float(played), 0.06)
        by_team.setdefault(team, []).append(
            {
                "player": p_name + (" (P)" if penalties >= 2 else ""),
                "goals_season": goals,
                "played": played,
                "raw_rate": float(rate_per_match),
            }
        )
    return by_team


def predict_fdorg_anytime_scorers(
    team: str,
    team_lambda: float,
    comp_scorers: dict[str, list[dict[str, Any]]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Compute realistic Anytime Goalscorer probabilities from football-data.org top scorers.

    Adds a residual team-share baseline so teams with only 1-2 players in the league top-60
    do not get 100% of ``team_lambda`` assigned to a single player.
    """
    players = comp_scorers.get(team, [])
    if not players:
        return []

    ranked = sorted(players, key=lambda p: p["raw_rate"], reverse=True)[:top_k]
    raw_arr = np.array([p["raw_rate"] for p in ranked], dtype=float)
    # Estimate remaining squad expected goal rate so shares stay realistic
    residual_squad_rate = max(0.45, 1.35 - 0.15 * len(ranked))
    total_rate = float(raw_arr.sum()) + residual_squad_rate
    norm_lam = np.clip(raw_arr * (max(team_lambda, 0.05) / total_rate), 0.02, 2.2)
    probs = anytime_goalscorer_prob(norm_lam)

    out: list[dict[str, Any]] = []
    for p, lam, prob in zip(ranked, norm_lam, probs):
        out.append(
            {
                "player": p["player"],
                "goals_season": p["goals_season"],
                "lambda_player": round(float(lam), 3),
                "p_anytime_goalscorer": round(float(prob), 4),
            }
        )
    return out


def competition_code_from_league_name(league_name: str) -> str | None:
    """Resolve football-data.org competition code from canonical league name."""
    for code, meta in LIVE_COMPETITIONS.items():
        if meta["name"].lower() == str(league_name).strip().lower():
            return code
    return None
