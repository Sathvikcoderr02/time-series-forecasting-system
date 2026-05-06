# End-to-End Time Series Forecasting System (Backend + API)

This project implements a production-style forecasting pipeline that:

- Trains **SARIMA**, **Prophet**, **XGBoost (lag features)**, and **LSTM**
- Evaluates each model per state on a strict time-based validation split
- Automatically selects the best-performing model
- Serves next 8-week state-level forecasts through a REST API

## Project Structure

`data/` - Input Excel/CSV dataset  
`src/` - Data processing, feature engineering, model training, API  
`models/` - Saved trained models  
`artifacts/` - Scores, best model mapping, and forecast outputs

## Assumed Input Columns

The loader auto-detects:
- A date-like column (`date`)
- A state column (`state`)
- A sales column (`sales`/`sale`/`revenue`/`amount`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Training

1. Place your shared Excel file inside `data/`.
2. Run:

```bash
python train.py
```

Generated outputs:
- `artifacts/model_scores.csv` (RMSE + MAPE for all models and states)
- `artifacts/best_models.json` (best model per state)
- `artifacts/forecasts.json` (next 8-week predictions per state)

## Run API

```bash
uvicorn src.api:app --reload --port 8000
```

Endpoints:
- `GET /health`
- `GET /states`
- `GET /forecast/{state}`

## Unique UI Dashboard

Open the visual dashboard from `ui/index.html` (use Live Server extension or any static file server).

The dashboard includes:
- Animated glassmorphism theme
- State selector and API base URL switcher
- KPI cards (total, average, chosen model)
- Interactive line chart for 8-week forecast
- Prediction table

## Assignment Coverage

- Missing dates handled by per-state reindexing to inferred frequency
- Missing values handled using interpolation + forward/back fill
- Seasonality and trend captured through SARIMA/Prophet and learned features
- Feature engineering includes lag (`t-1`, `t-7`, `t-30`), rolling mean/std, day-of-week, month, holiday flag
- Time-series train/validation split uses last 8 periods for validation (no leakage)
- Automatic model selection based on validation RMSE (MAPE tie-breaker)

## Video Walkthrough (Required)

Record a short video showing:
1. Data loading and preprocessing logic
2. Model training and comparison output (`artifacts/model_scores.csv`)
3. Best model selection file (`artifacts/best_models.json`)
4. API demo using `/forecast/{state}` endpoint
5. Brief architecture explanation of backend-style design
