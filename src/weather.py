"""Free, no-API-key real-time stadium weather lookup via Open-Meteo API.

Provides hourly kick-off weather forecasts (temperature, precipitation, wind, snowfall)
for European football clubs and maps them to match-context weather categories.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import requests

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

# Canonical club -> (latitude, longitude, city) for fast zero-latency lookup
CLUB_COORDINATES: dict[str, tuple[float, float, str]] = {
    # Premier League & Championship
    "Arsenal": (51.5549, -0.1084, "London"),
    "Chelsea": (51.4817, -0.1910, "London"),
    "Tottenham": (51.6043, -0.0664, "London"),
    "West Ham": (51.5387, -0.0166, "London"),
    "Crystal Palace": (51.3983, -0.0855, "London"),
    "Fulham": (51.4749, -0.2217, "London"),
    "Brentford": (51.4907, -0.2886, "London"),
    "QPR": (51.5093, -0.2321, "London"),
    "Millwall": (51.4859, -0.0509, "London"),
    "Liverpool": (53.4308, -2.9608, "Liverpool"),
    "Everton": (53.4388, -2.9663, "Liverpool"),
    "Man City": (53.4831, -2.2004, "Manchester"),
    "Man United": (53.4631, -2.2913, "Manchester"),
    "Aston Villa": (52.5092, -1.8848, "Birmingham"),
    "Newcastle": (54.9756, -1.6217, "Newcastle"),
    "Sunderland": (54.9144, -1.3882, "Sunderland"),
    "Brighton": (50.8616, -0.0837, "Brighton"),
    "Bournemouth": (50.7352, -1.8383, "Bournemouth"),
    "Wolves": (52.5902, -2.1304, "Wolverhampton"),
    "Nott'm Forest": (52.9399, -1.1328, "Nottingham"),
    "Leicester": (52.6204, -1.1422, "Leicester"),
    "Leeds": (53.7779, -1.5721, "Leeds"),
    "Southampton": (50.9058, -1.3910, "Southampton"),
    "Ipswich": (52.0551, 1.1447, "Ipswich"),
    "Burnley": (53.7890, -2.2302, "Burnley"),
    "Sheffield United": (53.3703, -1.4709, "Sheffield"),
    # La Liga
    "Real Madrid": (40.4531, -3.6883, "Madrid"),
    "Ath Madrid": (40.4362, -3.5995, "Madrid"),
    "Vallecano": (40.3919, -3.6589, "Madrid"),
    "Getafe": (40.3256, -3.7149, "Getafe"),
    "Leganes": (40.3404, -3.7606, "Leganes"),
    "Barcelona": (41.3809, 2.1228, "Barcelona"),
    "Espanol": (41.3479, 2.0757, "Barcelona"),
    "Girona": (41.9614, 2.8286, "Girona"),
    "Sevilla": (37.3840, -5.9706, "Seville"),
    "Betis": (37.3565, -5.9818, "Seville"),
    "Valencia": (39.4747, -0.3583, "Valencia"),
    "Villarreal": (39.9442, -0.1035, "Villarreal"),
    "Ath Bilbao": (43.2641, -2.9494, "Bilbao"),
    "Sociedad": (43.3014, -1.9736, "San Sebastian"),
    "Celta": (42.2118, -8.7397, "Vigo"),
    "Osasuna": (42.7967, -1.6371, "Pamplona"),
    "Mallorca": (39.5900, 2.6300, "Palma"),
    "Las Palmas": (28.1003, -15.4567, "Las Palmas"),
    "Alaves": (42.8371, -2.6880, "Vitoria-Gasteiz"),
    "Valladolid": (41.6444, -4.7611, "Valladolid"),
    # Bundesliga
    "Bayern Munich": (48.2188, 11.6247, "Munich"),
    "Dortmund": (51.4926, 7.4519, "Dortmund"),
    "Leverkusen": (51.0383, 7.0022, "Leverkusen"),
    "RB Leipzig": (51.3458, 12.3482, "Leipzig"),
    "Stuttgart": (48.7923, 9.2321, "Stuttgart"),
    "Ein Frankfurt": (50.0686, 8.6454, "Frankfurt"),
    "Freiburg": (48.0211, 7.8299, "Freiburg"),
    "Wolfsburg": (52.4326, 10.8039, "Wolfsburg"),
    "M'gladbach": (51.1746, 6.3855, "Monchengladbach"),
    "Werder Bremen": (53.0664, 8.8376, "Bremen"),
    "Union Berlin": (52.4572, 13.5681, "Berlin"),
    "Mainz": (49.9840, 8.2244, "Mainz"),
    "Augsburg": (48.3231, 10.8858, "Augsburg"),
    "Hoffenheim": (49.2381, 8.8876, "Sinsheim"),
    "St Pauli": (53.5546, 9.9677, "Hamburg"),
    "Hamburg": (53.5872, 9.8986, "Hamburg"),
    "FC Koln": (50.9335, 6.8750, "Cologne"),
    "Heidenheim": (48.6685, 10.1394, "Heidenheim"),
    # Serie A
    "Inter": (45.4781, 9.1240, "Milan"),
    "Milan": (45.4781, 9.1240, "Milan"),
    "Juventus": (45.1096, 7.6413, "Turin"),
    "Torino": (45.0418, 7.6500, "Turin"),
    "Napoli": (40.8279, 14.1930, "Naples"),
    "Roma": (41.9341, 12.4547, "Rome"),
    "Lazio": (41.9341, 12.4547, "Rome"),
    "Atalanta": (45.7092, 9.6808, "Bergamo"),
    "Fiorentina": (43.7808, 11.2824, "Florence"),
    "Bologna": (44.4923, 11.3098, "Bologna"),
    "Genoa": (44.4165, 8.9526, "Genoa"),
    "Udinese": (46.0816, 13.2001, "Udine"),
    "Verona": (45.4354, 10.9686, "Verona"),
    "Cagliari": (39.1994, 9.1375, "Cagliari"),
    "Lecce": (40.3653, 18.2090, "Lecce"),
    "Parma": (44.7950, 10.3383, "Parma"),
    "Como": (45.8140, 9.0725, "Como"),
    "Empoli": (43.7264, 10.9550, "Empoli"),
    "Monza": (45.5829, 9.3081, "Monza"),
    "Venezia": (45.4278, 12.3636, "Venice"),
    "Sassuolo": (44.7147, 10.6497, "Reggio Emilia"),
    # Ligue 1
    "Paris SG": (48.8414, 2.2530, "Paris"),
    "Paris FC": (48.8186, 2.3464, "Paris"),
    "Marseille": (43.2699, 5.3959, "Marseille"),
    "Lyon": (45.7653, 4.9820, "Lyon"),
    "Monaco": (43.7276, 7.4156, "Monaco"),
    "Lille": (50.6120, 3.1305, "Lille"),
    "Nice": (43.7051, 7.1926, "Nice"),
    "Lens": (50.4329, 2.8150, "Lens"),
    "Rennes": (48.1075, -1.7128, "Rennes"),
    "Strasbourg": (48.5600, 7.7551, "Strasbourg"),
    "Brest": (48.4030, -4.4616, "Brest"),
    "Nantes": (47.2560, -1.5247, "Nantes"),
    "Toulouse": (43.5832, 1.4341, "Toulouse"),
    "Reims": (49.2467, 4.0250, "Reims"),
    "Montpellier": (43.6221, 3.8120, "Montpellier"),
    "Auxerre": (47.7867, 3.5886, "Auxerre"),
    "Le Havre": (49.4989, 0.1695, "Le Havre"),
    "Angers": (47.4605, -0.5308, "Angers"),
    "St Etienne": (45.4608, 4.3901, "Saint-Etienne"),
    # Eredivisie & Primeira Liga
    "Ajax": (52.3144, 4.9419, "Amsterdam"),
    "PSV Eindhoven": (51.4417, 5.4675, "Eindhoven"),
    "Feyenoord": (51.8939, 4.5231, "Rotterdam"),
    "AZ Alkmaar": (52.6126, 4.7426, "Alkmaar"),
    "Twente": (52.2367, 6.8375, "Enschede"),
    "Utrecht": (52.0783, 5.1458, "Utrecht"),
    "Benfica": (38.7527, -9.1847, "Lisbon"),
    "Sp Lisbon": (38.7612, -9.1608, "Lisbon"),
    "Porto": (41.1618, -8.5836, "Porto"),
    "Sp Braga": (41.5624, -8.4307, "Braga"),
}


def resolve_club_coordinates(team_name: str) -> tuple[float, float, str] | None:
    """Resolve stadium coordinates from curated map or free Open-Meteo Geocoding API."""
    if team_name in CLUB_COORDINATES:
        return CLUB_COORDINATES[team_name]
    try:
        resp = requests.get(
            OPEN_METEO_GEOCODE_URL,
            params={"name": team_name, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if results:
            r = results[0]
            return float(r["latitude"]), float(r["longitude"]), str(r.get("name", team_name))
    except Exception:
        return None
    return None


def classify_weather_category(precip_mm: float, wind_kmh: float, snowfall_cm: float) -> str:
    """Map meteorological readings to dashboard weather adjustment label."""
    if snowfall_cm >= 0.5:
        return "Salju / Lapangan Berat (-16% gol)"
    if precip_mm >= 2.5 or wind_kmh >= 38.0:
        return "Hujan Deras / Angin Kencang (-12% gol)"
    if precip_mm >= 0.4 or wind_kmh >= 26.0:
        return "Hujan Ringan (-5% gol)"
    return "Normal / Cerah"


def fetch_stadium_weather(home_team: str, kickoff_utc_iso: str | None = None) -> dict[str, Any] | None:
    """Fetch hourly kick-off weather from free Open-Meteo API (no API key required)."""
    coords = resolve_club_coordinates(home_team)
    if coords is None:
        return None
    lat, lon, city = coords

    now_utc = datetime.now(timezone.utc)
    if kickoff_utc_iso:
        try:
            target_dt = datetime.fromisoformat(kickoff_utc_iso.replace("Z", "+00:00"))
            if target_dt.tzinfo is None:
                target_dt = target_dt.replace(tzinfo=timezone.utc)
        except Exception:
            target_dt = now_utc
    else:
        target_dt = now_utc

    days_diff = (target_dt.date() - now_utc.date()).days
    if days_diff < -1 or days_diff > 15:
        return None  # Outside Open-Meteo 16-day forecast horizon

    target_date_str = target_dt.strftime("%Y-%m-%d")
    target_hour_str = target_dt.strftime("%Y-%m-%dT%H:00")

    try:
        resp = requests.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,precipitation,wind_speed_10m,snowfall",
                "timezone": "UTC",
                "start_date": target_date_str,
                "end_date": target_date_str,
            },
            timeout=8,
        )
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        times: list[str] = hourly.get("time", [])
        if not times:
            return None

        idx = times.index(target_hour_str) if target_hour_str in times else min(len(times) - 1, target_dt.hour)
        temp_c = float(hourly["temperature_2m"][idx])
        precip_mm = float(hourly["precipitation"][idx])
        wind_kmh = float(hourly["wind_speed_10m"][idx])
        snowfall_cm = float(hourly["snowfall"][idx])

        category = classify_weather_category(precip_mm, wind_kmh, snowfall_cm)
        return {
            "city": city,
            "hour_utc": times[idx],
            "temp_c": round(temp_c, 1),
            "precip_mm": round(precip_mm, 2),
            "wind_kmh": round(wind_kmh, 1),
            "snowfall_cm": round(snowfall_cm, 2),
            "category": category,
        }
    except Exception:
        return None
