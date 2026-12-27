"""Interactive Streamlit dashboard for the multi-stage Football ML Predictor.

Run locally:
    streamlit run app.py

Run in Google Colab (with tunnel):
    !streamlit run app.py --server.port 8501 --server.headless true
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ARTIFACT_ROOT,
    LIVE_COMPETITION_CODES,
    LIVE_COMPETITIONS,
    MATCH_FEATURES_PATH,
    METRICS_SUMMARY_PATH,
    PLAYER_FEATURES_PATH,
    STAGE1_MODEL_PATH,
    STAGE2_MODEL_PATH,
    STAGE3_MODEL_PATH,
    STAGE4_MODEL_PATH,
    TIME_BINS,
    TIMING_FEATURES_PATH,
)
from src.fixtures import UPCOMING_FIXTURES_PATH, fetch_upcoming_fixtures
from src.predict import (
    _build_fixture_feature_row,
    _predict_goal_timing,
    _predict_team_scorers,
)
from src.scorers import (
    competition_code_from_league_name,
    fetch_competition_scorers,
    fetch_fpl_squad_data,
    predict_fdorg_anytime_scorers,
    predict_fpl_anytime_scorers,
)
from src.train_score import ScoreDistributionModel  # noqa: F401
from src.train_stats import MultiOutputStatsModel  # noqa: F401
from src.weather import fetch_stadium_weather

st.set_page_config(
    page_title="Football ML Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models() -> dict[str, Any]:
    models: dict[str, Any] = {}
    if STAGE1_MODEL_PATH.exists():
        models["stage1"] = joblib.load(STAGE1_MODEL_PATH)
    if STAGE2_MODEL_PATH.exists():
        models["stage2"] = joblib.load(STAGE2_MODEL_PATH)
    if STAGE3_MODEL_PATH.exists():
        models["stage3"] = joblib.load(STAGE3_MODEL_PATH)
    if STAGE4_MODEL_PATH.exists():
        models["stage4"] = joblib.load(STAGE4_MODEL_PATH)
    return models


@st.cache_data(ttl=300, show_spinner=False)
def load_tables() -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    if MATCH_FEATURES_PATH.exists():
        tables["match_features"] = pd.read_parquet(MATCH_FEATURES_PATH)
    if PLAYER_FEATURES_PATH.exists():
        tables["player_features"] = pd.read_parquet(PLAYER_FEATURES_PATH)
    if TIMING_FEATURES_PATH.exists():
        tables["timing_features"] = pd.read_parquet(TIMING_FEATURES_PATH)
    if UPCOMING_FIXTURES_PATH.exists():
        tables["upcoming_fixtures"] = pd.read_parquet(UPCOMING_FIXTURES_PATH)
    return tables


@st.cache_data(ttl=300, show_spinner=False)
def load_metrics_summary() -> dict[str, Any]:
    if METRICS_SUMMARY_PATH.exists():
        return json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data(ttl=1800, show_spinner=False)
def load_live_weather(home_team: str, kickoff_utc_iso: str | None) -> dict[str, Any] | None:
    return fetch_stadium_weather(home_team, kickoff_utc_iso)


@st.cache_data(ttl=3600, show_spinner=False)
def load_fpl_data_cached() -> dict[str, dict[str, Any]]:
    try:
        return fetch_fpl_squad_data()
    except Exception:
        return {}


@st.cache_data(ttl=21600, show_spinner=False)
def load_comp_scorers_cached(comp_code: str, api_key: str | None) -> dict[str, list[dict[str, Any]]]:
    return fetch_competition_scorers(comp_code, api_key=api_key)


# Empirical European football 6-interval goal share prior (accounts for 45+ & 90+ stoppage time)
EMPIRICAL_TIMING_PRIOR: dict[str, float] = {
    "0-15": 0.132,
    "16-30": 0.148,
    "31-45+": 0.175,
    "46-60": 0.162,
    "61-75": 0.173,
    "76-90+": 0.210,
}

STATSBOMB_TIMING_ALIASES: dict[str, str] = {
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Tottenham": "Tottenham Hotspur",
    "Newcastle": "Newcastle United",
    "West Ham": "West Ham United",
    "Leicester": "Leicester City",
    "Norwich": "Norwich City",
    "Swansea": "Swansea City",
    "Stoke": "Stoke City",
    "West Brom": "West Bromwich Albion",
}


def compute_interval_goal_probs(
    home_team: str,
    away_team: str,
    lam_h: float,
    lam_a: float,
    raw_timing_home: dict[str, float],
    raw_timing_away: dict[str, float],
    timing_feats: pd.DataFrame | None,
) -> dict[str, dict[str, float]]:
    """Blend Stage 4 timing proportions with empirical European prior & Stage 2 lambdas.

    Returns exact probability of >= 1 goal occurring inside each 15-minute window:
        P(goal in bin k) = 1 - exp(-lambda_team * share_k)
    """
    known_sb = set(timing_feats["team"].unique()) if timing_feats is not None and not timing_feats.empty else set()
    has_h_hist = (home_team in known_sb) or (STATSBOMB_TIMING_ALIASES.get(home_team, "") in known_sb)
    has_a_hist = (away_team in known_sb) or (STATSBOMB_TIMING_ALIASES.get(away_team, "") in known_sb)

    shares_h: dict[str, float] = {}
    shares_a: dict[str, float] = {}
    for b in TIME_BINS:
        prior = EMPIRICAL_TIMING_PRIOR[b]
        mh = raw_timing_home.get(b, prior)
        ma = raw_timing_away.get(b, prior)
        # Blend 50/50 with empirical prior if club has historical event data, else lean on prior
        shares_h[b] = (0.50 * mh + 0.50 * prior) if has_h_hist else (0.20 * mh + 0.80 * prior)
        shares_a[b] = (0.50 * ma + 0.50 * prior) if has_a_hist else (0.20 * ma + 0.80 * prior)

    sum_h = sum(shares_h.values()) or 1.0
    sum_a = sum(shares_a.values()) or 1.0
    shares_h = {b: v / sum_h for b, v in shares_h.items()}
    shares_a = {b: v / sum_a for b, v in shares_a.items()}

    prob_h = {b: float(1.0 - np.exp(-lam_h * shares_h[b])) for b in TIME_BINS}
    prob_a = {b: float(1.0 - np.exp(-lam_a * shares_a[b])) for b in TIME_BINS}
    prob_any = {b: float(1.0 - np.exp(-(lam_h * shares_h[b] + lam_a * shares_a[b]))) for b in TIME_BINS}
    return {"home": prob_h, "away": prob_a, "any": prob_any}


# ---------------------------------------------------------------------------
# Match Context Multipliers (Human-in-the-Loop: Injuries, Weather, Travel)
# ---------------------------------------------------------------------------
WEATHER_MULTIPLIERS: dict[str, float] = {
    "Normal / Cerah": 1.00,
    "Hujan Ringan (-5% gol)": 0.95,
    "Hujan Deras / Angin Kencang (-12% gol)": 0.88,
    "Salju / Lapangan Berat (-16% gol)": 0.84,
}

AWAY_TRAVEL_MULTIPLIERS: dict[str, tuple[float, float]] = {
    # (home_mult, away_mult)
    "Normal": (1.00, 1.00),
    "Jadwal Padat / Perjalanan Jauh": (1.04, 0.94),
    "Insiden Perjalanan / Krisis Internal": (1.07, 0.88),
}


def compute_context_multipliers(
    home_missing_key: int = 0,
    away_missing_key: int = 0,
    weather_label: str = "Normal / Cerah",
    away_travel_label: str = "Normal",
) -> tuple[float, float, bool]:
    """Compute transparent (home_lambda_mult, away_lambda_mult, is_adjusted)."""
    weather_m = WEATHER_MULTIPLIERS.get(weather_label, 1.0)
    travel_h, travel_a = AWAY_TRAVEL_MULTIPLIERS.get(away_travel_label, (1.0, 1.0))

    # Each missing key player reduces own attack (-7%) and slightly boosts opponent (+4%)
    inj_h = max(0.75, 1.0 - 0.07 * home_missing_key) * (1.0 + 0.04 * away_missing_key)
    inj_a = max(0.75, 1.0 - 0.07 * away_missing_key) * (1.0 + 0.04 * home_missing_key)

    mult_h = float(np.clip(weather_m * travel_h * inj_h, 0.55, 1.35))
    mult_a = float(np.clip(weather_m * travel_a * inj_a, 0.55, 1.35))
    is_adjusted = (
        home_missing_key > 0
        or away_missing_key > 0
        or weather_label != "Normal / Cerah"
        or away_travel_label != "Normal"
    )
    return mult_h, mult_a, is_adjusted


# ---------------------------------------------------------------------------
# Prediction Engine (Reusing Loaded Cached Models)
# ---------------------------------------------------------------------------
def run_full_prediction(
    home_team: str,
    away_team: str,
    models: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    home_lambda_mult: float = 1.0,
    away_lambda_mult: float = 1.0,
    kickoff_utc_iso: str | None = None,
) -> dict[str, Any]:
    match_feats = tables["match_features"]
    s1_model = models["stage1"]
    s2_model = models["stage2"]

    X_match = _build_fixture_feature_row(
        match_feats,
        home_team,
        away_team,
        s1_model.feature_cols,
        kickoff_utc_iso=kickoff_utc_iso,
    )
    s1_pred = s1_model.predict(X_match).iloc[0]

    s2_in_home = float(s1_pred.get("pred_expected_goals_home", s1_pred["pred_xg_home"]))
    s2_in_away = float(s1_pred.get("pred_expected_goals_away", s1_pred["pred_xg_away"]))
    lam_h_arr, lam_a_arr = s2_model.calibrate_lambdas(
        np.array([s2_in_home]),
        np.array([s2_in_away]),
    )
    base_lam_h, base_lam_a = float(lam_h_arr[0]), float(lam_a_arr[0])
    lam_h = float(np.clip(base_lam_h * home_lambda_mult, 0.08, 6.0))
    lam_a = float(np.clip(base_lam_a * away_lambda_mult, 0.08, 6.0))
    mat = s2_model.predict_score_matrix(lam_h, lam_a)

    p_home = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, k=1).sum())

    # Derived markets from 6x6 exact score matrix
    grid_h, grid_a = np.indices(mat.shape)
    p_over_25 = float(mat[(grid_h + grid_a) >= 3].sum())
    p_btts = float(mat[(grid_h >= 1) & (grid_a >= 1)].sum())

    flat_idx = np.argsort(mat.ravel())[::-1][:6]
    top_scores = []
    for idx in flat_idx:
        hg, ag = divmod(int(idx), mat.shape[1])
        outcome_lbl = f"{home_team} Menang" if hg > ag else ("Seri" if hg == ag else f"{away_team} Menang")
        top_scores.append({"Skor": f"{hg} - {ag}", "Hasil": outcome_lbl, "Probabilitas": float(mat[hg, ag])})

    # Outcome-consistent predicted score:
    # - If Home and Away win probabilities are close (< 8% gap), pick the best Draw score (0-0 / 1-1 / 2-2).
    # - Otherwise pick the exact highest-probability scoreline inside the favored team's win region
    #   (naturally yielding 1-0, 2-0, 2-1, 3-0, 3-1, 0-1, 0-2, 1-2, etc. without forcing 2-1).
    if abs(p_home - p_away) < 0.08 and p_draw >= 0.24:
        outcome_mask = grid_h == grid_a
    elif p_home >= p_away:
        outcome_mask = grid_h > grid_a
    else:
        outcome_mask = grid_a > grid_h

    masked_probs = np.where(outcome_mask, mat, -1.0)
    best_flat = int(np.argmax(masked_probs))
    best_h, best_a = divmod(best_flat, mat.shape[1])
    predicted_score = {"Skor": f"{best_h} - {best_a}", "Probabilitas": float(mat[best_h, best_a])}

    out: dict[str, Any] = {
        "home": home_team,
        "away": away_team,
        "stats": {
            "xg_home": float(s1_pred["pred_xg_home"]),
            "xg_away": float(s1_pred["pred_xg_away"]),
            "shots_home": float(s1_pred["pred_shots_home"]),
            "shots_away": float(s1_pred["pred_shots_away"]),
            "sot_home": float(s1_pred["pred_shots_on_target_home"]),
            "sot_away": float(s1_pred["pred_shots_on_target_away"]),
            "poss_home": float(s1_pred["pred_possession_home"]),
            "poss_away": float(s1_pred["pred_possession_away"]),
        },
        "score": {
            "base_lambda_home": base_lam_h,
            "base_lambda_away": base_lam_a,
            "lambda_home": lam_h,
            "lambda_away": lam_a,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
            "p_over_25": p_over_25,
            "p_btts": p_btts,
            "matrix": mat,
            "predicted_score": predicted_score,
            "top_scores": top_scores,
        },
        "scorers": {"home": [], "away": []},
        "timing": {"home": {}, "away": {}},
    }

    if "stage3" in models and "player_features" in tables and not tables["player_features"].empty:
        pf = tables["player_features"]
        out["scorers"]["home"] = _predict_team_scorers(home_team, 1, lam_h, pf, models["stage3"], top_k=5)
        out["scorers"]["away"] = _predict_team_scorers(away_team, 0, lam_a, pf, models["stage3"], top_k=5)

    if "stage4" in models and "timing_features" in tables and not tables["timing_features"].empty:
        tf = tables["timing_features"]
        out["timing"]["home"] = _predict_goal_timing(home_team, away_team, 1, tf, models["stage4"])
        out["timing"]["away"] = _predict_goal_timing(away_team, home_team, 0, tf, models["stage4"])

    return out


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def build_wdl_bar(home: str, away: str, p_home: float, p_draw: float, p_away: float) -> go.Figure:
    fig = go.Figure()
    segments = [
        (f"{home} Menang", p_home * 100, "#10B981"),
        ("Seri", p_draw * 100, "#64748B"),
        (f"{away} Menang", p_away * 100, "#3B82F6"),
    ]
    for label, pct, color in segments:
        fig.add_trace(
            go.Bar(
                name=label,
                y=["Outcome"],
                x=[pct],
                orientation="h",
                marker_color=color,
                text=f"{pct:.1f}%",
                textposition="inside",
                insidetextanchor="middle",
                textfont={"color": "white", "size": 14},
                hovertemplate=f"{label}: {pct:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        height=95,
        margin={"l": 10, "r": 10, "t": 10, "b": 30},
        xaxis={"range": [0, 100], "showticklabels": False, "showgrid": False, "zeroline": False},
        yaxis={"showticklabels": False},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.55, "xanchor": "center", "x": 0.5},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_score_heatmap(mat: np.ndarray, home: str, away: str) -> go.Figure:
    pct_mat = mat * 100.0
    text_mat = [[f"{val:.1f}%" for val in row] for row in pct_mat]
    labels = [str(i) for i in range(mat.shape[0])]

    fig = go.Figure(
        data=go.Heatmap(
            z=pct_mat,
            x=labels,
            y=labels,
            text=text_mat,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorscale="Greens",
            showscale=True,
            colorbar={"title": "%"},
            hovertemplate=f"{home} %{{y}} - %{{x}} {away}: %{{z:.2f}}%<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": f"Matriks Probabilitas Skor 0–5 ({home} vs {away})", "x": 0.0},
        xaxis_title=f"Gol {away} (Away)",
        yaxis_title=f"Gol {home} (Home)",
        yaxis={"autorange": "reversed"},
        height=390,
        margin={"l": 50, "r": 20, "t": 50, "b": 50},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_timing_chart(
    home: str,
    away: str,
    timing_home: dict[str, float],
    timing_away: dict[str, float],
    timing_any: dict[str, float] | None = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"{home} Cetak Gol",
            x=TIME_BINS,
            y=[timing_home.get(b, 0.0) * 100.0 for b in TIME_BINS],
            marker_color="#10B981",
            text=[f"{timing_home.get(b, 0.0) * 100.0:.1f}%" for b in TIME_BINS],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"{away} Cetak Gol",
            x=TIME_BINS,
            y=[timing_away.get(b, 0.0) * 100.0 for b in TIME_BINS],
            marker_color="#3B82F6",
            text=[f"{timing_away.get(b, 0.0) * 100.0:.1f}%" for b in TIME_BINS],
            textposition="outside",
        )
    )
    if timing_any:
        fig.add_trace(
            go.Scatter(
                name="Total Laga (Ada Gol di Menit Ini)",
                x=TIME_BINS,
                y=[timing_any.get(b, 0.0) * 100.0 for b in TIME_BINS],
                mode="lines+markers+text",
                line={"color": "#F59E0B", "width": 2.5},
                marker={"size": 8},
                text=[f"{timing_any.get(b, 0.0) * 100.0:.1f}%" for b in TIME_BINS],
                textposition="top center",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Estimasi Peluang Terjadinya Gol per Interval 15 Menit (%)",
        xaxis_title="Interval Menit",
        yaxis_title="Peluang Gol (%)",
        height=370,
        margin={"l": 40, "r": 20, "t": 55, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------
def main() -> None:
    models = load_models()
    tables = load_tables()
    metrics = load_metrics_summary()

    st.title("⚽ Football ML Predictor")
    st.caption(f"Multi-Stage Pipeline (Stats → Dixon-Coles → Players → Goal Timing) · Artifacts: `{ARTIFACT_ROOT}`")

    if "stage1" not in models or "stage2" not in models or "match_features" not in tables:
        st.error(
            "Model Stage 1/2 atau `match_features.parquet` belum ditemukan di folder artifacts. "
            "Jalankan terlebih dahulu pipeline training di Colab atau terminal lokal."
        )
        st.code(
            "python -m src.data_loader --source epl_current\n"
            "python -m src.features\n"
            "python -m src.train_stats --backend lightgbm\n"
            "python -m src.train_score --model-type dixon_coles",
            language="bash",
        )
        return

    match_feats = tables["match_features"]
    available_teams = sorted(set(match_feats["home_team"]).union(set(match_feats["away_team"])))
    available_leagues = sorted(match_feats["league"].dropna().unique().tolist()) if "league" in match_feats.columns else []
    latest_date = pd.to_datetime(match_feats["date"]).max()

    # --- Sidebar ---
    with st.sidebar:
        st.header("Pengaturan Prediksi")
        st.caption(
            f"Data terbaru: **{latest_date.strftime('%Y-%m-%d')}** · "
            f"{len(match_feats)} laga · {len(available_leagues)} liga"
        )

        league_options = ["Semua Kompetisi", "UEFA Champions League"] + available_leagues
        selected_league = st.selectbox("Filter Kompetisi / Liga", league_options, index=0)

        if selected_league in ("Semua Kompetisi", "UEFA Champions League") or "league" not in match_feats.columns:
            league_teams = available_teams
        else:
            sub_mf = match_feats[match_feats["league"] == selected_league]
            league_teams = sorted(set(sub_mf["home_team"]).union(set(sub_mf["away_team"])))

        mode = st.radio(
            "Sumber Pertandingan",
            ["Jadwal Live (UCL + Liga Eropa)", "Pilih Tim Manual"],
            index=0,
        )

        selected_home: str | None = None
        selected_away: str | None = None
        selected_kickoff_iso: str | None = None
        fixture_subtitle = ""

        if mode == "Jadwal Live (UCL + Liga Eropa)":
            days_ahead = st.slider("Rentang hari ke depan", min_value=3, max_value=21, value=10)
            api_key_input = st.text_input(
                "football-data.org API Key (opsional jika sudah di .env)",
                type="password",
                placeholder="Kosongkan jika sudah diset di .env / env",
            )
            if st.button("🔄 Refresh Jadwal (UCL + Liga Eropa)", use_container_width=True):
                try:
                    # Resolve API key from sidebar input -> Streamlit Secrets -> env/.env
                    secret_key = ""
                    try:
                        secret_key = str(st.secrets.get("FOOTBALL_DATA_API_KEY", "")).strip()
                    except Exception:
                        secret_key = ""
                    resolved_key = api_key_input.strip() or secret_key or None

                    # Fetch only selected competition if filtered, else all 9 free competitions (<=10 req/min)
                    name_to_code = {v["name"]: k for k, v in LIVE_COMPETITIONS.items()}
                    target_comps = [name_to_code[selected_league]] if selected_league in name_to_code else LIVE_COMPETITION_CODES
                    fresh = fetch_upcoming_fixtures(
                        competitions=target_comps,
                        days_ahead=days_ahead,
                        api_key=resolved_key,
                        known_teams=available_teams,
                    )
                    if not fresh.empty:
                        UPCOMING_FIXTURES_PATH.parent.mkdir(parents=True, exist_ok=True)
                        fresh.to_parquet(UPCOMING_FIXTURES_PATH, index=False)
                        load_tables.clear()
                        tables = load_tables()
                        st.success(f"{len(fresh)} jadwal pertandingan berhasil dimuat!")
                    else:
                        st.info("Tidak ada jadwal pada rentang hari tersebut.")
                except Exception as exc:
                    st.warning(f"Gagal memuat jadwal live: {exc}")

            fixtures_df = tables.get("upcoming_fixtures", pd.DataFrame())
            if not fixtures_df.empty:
                if selected_league != "Semua Kompetisi" and "league" in fixtures_df.columns:
                    fixtures_df = fixtures_df[fixtures_df["league"] == selected_league]

                valid_fixtures = fixtures_df[
                    fixtures_df["home_team"].isin(available_teams) & fixtures_df["away_team"].isin(available_teams)
                ].reset_index(drop=True)

                if not valid_fixtures.empty:
                    labels = [
                        (
                            f"{'🔴 LIVE ' if r.get('status') in ('IN_PLAY', 'PAUSED') else ''}"
                            f"[{r.get('league', 'PL')}] {pd.to_datetime(r['utc_date']).strftime('%d %b %H:%M')} — "
                            f"{r['home_team']} vs {r['away_team']}"
                        )
                        for _, r in valid_fixtures.iterrows()
                    ]
                    pick_idx = st.selectbox("Pilih Laga", range(len(labels)), format_func=lambda i: labels[i])
                    chosen = valid_fixtures.iloc[pick_idx]
                    selected_home = str(chosen["home_team"])
                    selected_away = str(chosen["away_team"])
                    selected_kickoff_iso = pd.to_datetime(chosen["utc_date"]).isoformat()
                    lg_label = chosen.get("league", "")
                    fixture_subtitle = f"{lg_label} · Matchday {chosen.get('matchday', '-')} · {pd.to_datetime(chosen['utc_date']).strftime('%d %b %Y, %H:%M UTC')}"
                else:
                    st.info("Belum ada laga cocok untuk filter ini (atau klub UCL belum ada di 8 liga). Klik Refresh atau Pilih Tim Manual.")
            else:
                st.info("Klik **Refresh Jadwal** di atas, atau gunakan **Pilih Tim Manual**.")

        if selected_home is None or selected_away is None:
            default_home = league_teams.index("Arsenal") if "Arsenal" in league_teams else 0
            selected_home = st.selectbox("Home Team", league_teams, index=default_home)
            away_choices = [t for t in league_teams if t != selected_home]
            away_idx = away_choices.index("Chelsea") if "Chelsea" in away_choices else 0
            selected_away = st.selectbox("Away Team", away_choices, index=away_idx)
            fixture_subtitle = f"Simulasi Head-to-Head ({selected_league})"

        # Auto-fetch free Open-Meteo stadium weather for home club
        live_weather = load_live_weather(selected_home, selected_kickoff_iso)
        weather_options = list(WEATHER_MULTIPLIERS.keys())
        default_weather_idx = (
            weather_options.index(live_weather["category"])
            if live_weather and live_weather.get("category") in weather_options
            else 0
        )

        st.divider()
        with st.expander("🩺 Kondisi Laga (Cedera, Cuaca, Perjalanan)", expanded=False):
            st.caption("Sesuaikan baseline ML jika ada berita cedera pemain kunci, cuaca ekstrem, atau kendala tim away.")
            home_missing_key = st.slider(
                f"Pemain kunci absen ({selected_home})",
                min_value=0,
                max_value=3,
                value=0,
            )
            away_missing_key = st.slider(
                f"Pemain kunci absen ({selected_away})",
                min_value=0,
                max_value=3,
                value=0,
            )
            weather_label = st.selectbox(
                "Cuaca Stadion (otomatis dari Open-Meteo, bisa diubah manual)",
                weather_options,
                index=default_weather_idx,
                key=f"weather_{selected_home}_{selected_kickoff_iso or 'manual'}",
            )
            away_travel_label = st.selectbox("Kondisi Perjalanan Tim Away", list(AWAY_TRAVEL_MULTIPLIERS.keys()), index=0)

        with st.expander("Update Data & Retrain (8 Liga Eropa + UCL)"):
            st.code(
                "python -m src.data_loader --source europe_current\n"
                "python -m src.features\n"
                "python -m src.train_stats --backend lightgbm\n"
                "python -m src.train_score --model-type dixon_coles",
                language="bash",
            )

    # --- Compute Prediction ---
    mult_h, mult_a, is_adjusted = compute_context_multipliers(
        home_missing_key=home_missing_key,
        away_missing_key=away_missing_key,
        weather_label=weather_label,
        away_travel_label=away_travel_label,
    )
    pred = run_full_prediction(
        selected_home,
        selected_away,
        models,
        tables,
        home_lambda_mult=mult_h,
        away_lambda_mult=mult_a,
        kickoff_utc_iso=selected_kickoff_iso,
    )
    sc = pred["score"]
    stt = pred["stats"]

    # --- Header Matchup Card ---
    with st.container(border=True):
        st.subheader(f"{selected_home}  vs  {selected_away}")
        if live_weather:
            weather_note = (
                f" · 🌤️ {live_weather['city']}: {live_weather['temp_c']}°C, "
                f"Hujan {live_weather['precip_mm']} mm/j, Angin {live_weather['wind_kmh']} km/j"
            )
        else:
            weather_note = ""
        st.caption(f"{fixture_subtitle}{weather_note}")
        if is_adjusted:
            st.info(
                f"Penyesuaian kondisi laga aktif · "
                f"λ {selected_home}: {sc['base_lambda_home']:.2f} → **{sc['lambda_home']:.2f}** | "
                f"λ {selected_away}: {sc['base_lambda_away']:.2f} → **{sc['lambda_away']:.2f}**"
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{selected_home} Menang", f"{sc['p_home'] * 100:.1f}%")
        c2.metric("Seri (Draw)", f"{sc['p_draw'] * 100:.1f}%")
        c3.metric(f"{selected_away} Menang", f"{sc['p_away'] * 100:.1f}%")
        pred_sc = sc["predicted_score"]
        c4.metric(
            "Prediksi Skor",
            pred_sc["Skor"],
            f"{pred_sc['Probabilitas'] * 100:.1f}%",
            help="Skor paling mungkin yang konsisten dengan hasil W/D/L tertinggi & ekspektasi gol (λ).",
        )

        st.plotly_chart(
            build_wdl_bar(selected_home, selected_away, sc["p_home"], sc["p_draw"], sc["p_away"]),
            use_container_width=True,
        )

    # --- Stage 1 Stats & Stage 2 Score Matrix ---
    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        with st.container(border=True):
            st.plotly_chart(
                build_score_heatmap(sc["matrix"], selected_home, selected_away),
                use_container_width=True,
            )

    with right_col:
        with st.container(border=True):
            st.markdown("#### Prediksi Statistik Tim (Stage 1)")
            stats_df = pd.DataFrame(
                [
                    {"Statistik": "Expected Goals (xG)", selected_home: round(stt["xg_home"], 2), selected_away: round(stt["xg_away"], 2)},
                    {"Statistik": "Calibrated λ (Stage 2)", selected_home: round(sc["lambda_home"], 2), selected_away: round(sc["lambda_away"], 2)},
                    {"Statistik": "Total Shots", selected_home: round(stt["shots_home"], 1), selected_away: round(stt["shots_away"], 1)},
                    {"Statistik": "Shots on Target", selected_home: round(stt["sot_home"], 1), selected_away: round(stt["sot_away"], 1)},
                    {"Statistik": "Possession Est. (%)", selected_home: round(stt["poss_home"], 1), selected_away: round(stt["poss_away"], 1)},
                ]
            )
            st.dataframe(stats_df, use_container_width=True, hide_index=True)

            m1, m2 = st.columns(2)
            m1.metric("Over 2.5 Gol", f"{sc['p_over_25'] * 100:.1f}%")
            m2.metric("BTTS (Kedua Tim Cetak)", f"{sc['p_btts'] * 100:.1f}%")

            st.markdown("#### Top 5 Skor Paling Mungkin")
            top_df = pd.DataFrame(sc["top_scores"][:5])
            top_df["Probabilitas (%)"] = (top_df["Probabilitas"] * 100.0).round(2)
            st.dataframe(
                top_df[["Skor", "Hasil", "Probabilitas (%)"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Probabilitas (%)": st.column_config.ProgressColumn(
                        "Probabilitas (%)",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=30.0,
                    )
                },
            )

    # Resolve league of selected teams for live Stage 3 scorers lookup
    def _team_league(team: str) -> str:
        if "league" not in match_feats.columns:
            return "Premier League"
        sub = match_feats[(match_feats["home_team"] == team) | (match_feats["away_team"] == team)]
        return str(sub.sort_values("date")["league"].iloc[-1]) if not sub.empty else "Premier League"

    home_league = _team_league(selected_home)
    away_league = _team_league(selected_away)

    # Resolve API key for football-data.org /scorers (non-EPL leagues)
    resolved_api_key: str | None = None
    try:
        secret_k = str(st.secrets.get("FOOTBALL_DATA_API_KEY", "")).strip()
        if secret_k:
            resolved_api_key = secret_k
    except Exception:
        pass
    if not resolved_api_key:
        resolved_api_key = os.environ.get("FOOTBALL_DATA_API_KEY", "").strip() or None

    def _get_live_scorers_and_injuries(team: str, team_league: str, team_lam: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        if team_league == "Premier League":
            fpl_data = load_fpl_data_cached()
            scorers, injuries = predict_fpl_anytime_scorers(team, team_lam, fpl_data, top_k=5)
            if scorers:
                return scorers, injuries, "FPL Official API (Live EPL)"
        comp_code = competition_code_from_league_name(team_league)
        if comp_code:
            comp_scorers = load_comp_scorers_cached(comp_code, resolved_api_key)
            scorers = predict_fdorg_anytime_scorers(team, team_lam, comp_scorers, top_k=5)
            if scorers:
                return scorers, [], f"football-data.org ({team_league})"
        return [], [], ""

    home_scorers, home_injuries, home_src = _get_live_scorers_and_injuries(selected_home, home_league, sc["lambda_home"])
    away_scorers, away_injuries, away_src = _get_live_scorers_and_injuries(selected_away, away_league, sc["lambda_away"])

    # Compute realistic per-15-min goal probabilities for Stage 4
    tf_ref = tables.get("timing_features")
    interval_probs = compute_interval_goal_probs(
        selected_home,
        selected_away,
        sc["lambda_home"],
        sc["lambda_away"],
        pred["timing"].get("home", {}),
        pred["timing"].get("away", {}),
        tf_ref,
    )

    # --- Tabs: Stage 3 Players, Stage 4 Timing, Model Metrics ---
    tab_players, tab_timing, tab_metrics = st.tabs(
        ["🎯 Pencetak Gol & Cedera (Stage 3)", "⏱️ Estimasi Menit Gol (Stage 4)", "📊 Metrik Model"]
    )

    with tab_players:
        if not home_scorers and not away_scorers:
            st.info(
                "Data pencetak gol musim berjalan belum tersedia untuk kedua tim ini. "
                "Pastikan `FOOTBALL_DATA_API_KEY` aktif di Streamlit Secrets (untuk non-EPL) atau koneksi internet tersedia."
            )
        else:
            p1, p2 = st.columns(2)
            for col_box, team_label, rows, injuries, src_label in (
                (p1, selected_home, home_scorers, home_injuries, home_src),
                (p2, selected_away, away_scorers, away_injuries, away_src),
            ):
                with col_box:
                    st.markdown(f"**{team_label} — Top 5 Anytime Goalscorer**")
                    if src_label:
                        st.caption(f"Sumber: {src_label} · dinormalisasi ke λ = {sc['lambda_home' if team_label == selected_home else 'lambda_away']:.2f}")
                    if rows:
                        p_df = pd.DataFrame(rows).rename(
                            columns={
                                "player": "Pemain",
                                "goals_season": "Gol Musim Ini",
                                "xg_season": "xG Musim Ini",
                                "lambda_player": "λ Gol",
                                "p_anytime_goalscorer": "Peluang Gol (%)",
                            }
                        )
                        p_df["Peluang Gol (%)"] = (p_df["Peluang Gol (%)"] * 100.0).round(1)
                        display_cols = [c for c in ("Pemain", "Gol Musim Ini", "xG Musim Ini", "λ Gol", "Peluang Gol (%)") if c in p_df.columns]
                        st.dataframe(
                            p_df[display_cols],
                            use_container_width=True,
                            hide_index=True,
                            column_config={
                                "Peluang Gol (%)": st.column_config.ProgressColumn(
                                    "Peluang Gol (%)",
                                    format="%.1f%%",
                                    min_value=0.0,
                                    max_value=80.0,
                                )
                            },
                        )
                    else:
                        st.caption("Belum ada data pencetak gol teratas untuk tim ini di daftar top scorers liga.")

                    if injuries:
                        with st.expander(f"🚑 Info Cedera / Diragukan {team_label} ({len(injuries)} pemain)"):
                            st.dataframe(pd.DataFrame(injuries), use_container_width=True, hide_index=True)

    with tab_timing:
        st.plotly_chart(
            build_timing_chart(
                selected_home,
                selected_away,
                interval_probs["home"],
                interval_probs["away"],
                interval_probs["any"],
            ),
            use_container_width=True,
        )
        peak_bin = max(TIME_BINS, key=lambda b: interval_probs["any"][b])
        st.caption(
            f"Interval paling rawan gol: **{peak_bin}'** "
            f"(peluang ≥ 1 gol di rentang ini: **{interval_probs['any'][peak_bin] * 100:.1f}%** · "
            f"dihitung dari $1 - e^{{-\\lambda \\cdot p_k}}$ gabungan Stage 2 & Stage 4)."
        )

    with tab_metrics:
        if not metrics:
            st.info("Jalankan `python -m src.evaluate` untuk menghasilkan `metrics_summary.json`.")
        else:
            rows = []
            for stage_name, payload in metrics.items():
                test_m = payload.get("test", {})
                if not test_m:
                    continue
                row = {"Stage": stage_name}
                for k in ("macro_mae", "xg_home_mae", "xg_away_mae", "rps", "log_loss", "brier_score", "accuracy"):
                    if k in test_m:
                        row[k] = test_m[k]
                if isinstance(test_m.get("calibration"), dict):
                    row["ece"] = test_m["calibration"].get("ece")
                rows.append(row)
                if stage_name == "stage2_score" and isinstance(payload.get("market_benchmark_test"), dict) and payload["market_benchmark_test"]:
                    mkt = payload["market_benchmark_test"]
                    mkt_row = {"Stage": "market_odds_benchmark"}
                    for k in ("rps", "log_loss", "brier_score", "accuracy"):
                        if k in mkt:
                            mkt_row[k] = mkt[k]
                    if isinstance(mkt.get("calibration"), dict):
                        mkt_row["ece"] = mkt["calibration"].get("ece")
                    rows.append(mkt_row)
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
