# ⚽ Football ML Predictor

Modular multi-stage football prediction pipeline & interactive Streamlit dashboard covering **UEFA Champions League** and **8 European Leagues** (Premier League, La Liga, Bundesliga, Serie A, Ligue 1, Eredivisie, Primeira Liga, Championship).

## Pipeline Architecture
1. **Stage 1 (`src/train_stats.py`)**: Regularized multi-output LightGBM/CatBoost/Ridge predicting team `xG`, `shots`, `shots_on_target`, and `possession`.
2. **Stage 2 (`src/train_score.py`)**: Calibrated Dixon-Coles / Bivariate Poisson MLE producing the `0–5` exact score matrix, Win/Draw/Loss, Over/Under 2.5, and BTTS probabilities.
3. **Stage 3 (`src/train_players.py`)**: Poisson player goal model normalized to Stage 2 team $\lambda$ for Anytime Goalscorer probabilities ($1 - e^{-\lambda}$).
4. **Stage 4 (`src/train_timing.py`)**: Temperature-scaled 6-interval goal timing classifier (`0-15'` to `76-90+'`).

## Deploy on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app** → select this repo and set Main file path to `app.py`.
3. In **Advanced settings → Secrets**, add:
   ```toml
   FOOTBALL_DATA_API_KEY = "your_football_data_org_token"
   ```
4. Click **Deploy**!

## Update Data & Retrain Locally (or in Colab)
```bash
python -m src.data_loader --source europe_current
python -m src.features
python -m src.train_stats --backend lightgbm
python -m src.train_score --model-type dixon_coles
python -m src.evaluate
python -m src.fixtures --days 10
```
