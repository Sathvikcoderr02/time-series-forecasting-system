from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import holidays
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from src.config import ARTIFACTS_DIR, DATA_DIR, DEFAULT_HORIZON, MODELS_DIR, VALIDATION_HORIZON
from src.data_processing import fill_missing_dates_and_values, infer_frequency, load_dataset, train_valid_split_time
from src.feature_engineering import build_supervised_dataset
from src.models import (
    EvalResult,
    XGBOOST_AVAILABLE,
    forecast_lstm,
    forecast_prophet,
    forecast_sarima,
    metrics,
    recursive_forecast_ml,
    train_lstm,
    train_prophet,
    train_sarima,
    train_xgboost,
)


def _holiday_fn(country: str = "US"):
    cal = holidays.country_holidays(country)
    return lambda dt: int(dt.date() in cal)


def _safe_seasonal_period(freq: str, n_rows: int) -> int:
    if freq.startswith("D"):
        return min(7, max(2, n_rows // 4))
    if freq.startswith("W"):
        return min(52, max(2, n_rows // 4))
    return min(12, max(2, n_rows // 4))


def _evaluate_state(state_df: pd.DataFrame) -> Dict:
    freq = infer_frequency(state_df["date"])
    train_df, valid_df = train_valid_split_time(state_df, VALIDATION_HORIZON)
    train_supervised = build_supervised_dataset(train_df)

    results: Dict[str, EvalResult] = {}
    model_store: Dict[str, object] = {}

    seasonal_period = _safe_seasonal_period(freq, len(train_df))
    sarima = train_sarima(train_df, seasonal_period=seasonal_period)
    sarima_pred = forecast_sarima(sarima, VALIDATION_HORIZON)
    results["sarima"] = metrics(valid_df["sales"].to_numpy(), sarima_pred)
    model_store["sarima"] = sarima

    prophet = train_prophet(train_df)
    prophet_pred = forecast_prophet(prophet, train_df, VALIDATION_HORIZON, freq=freq)
    results["prophet"] = metrics(valid_df["sales"].to_numpy(), prophet_pred)
    model_store["prophet"] = prophet

    if XGBOOST_AVAILABLE:
        xgb = train_xgboost(train_supervised)
        xgb_pred = recursive_forecast_ml(xgb, train_df, VALIDATION_HORIZON, freq=freq, holiday_fn=_holiday_fn())
        results["xgboost"] = metrics(valid_df["sales"].to_numpy(), xgb_pred)
        model_store["xgboost"] = xgb

    lstm_model, lstm_scaler, lookback = train_lstm(train_df)
    lstm_pred = forecast_lstm(lstm_model, lstm_scaler, train_df, VALIDATION_HORIZON, lookback=lookback)
    results["lstm"] = metrics(valid_df["sales"].to_numpy(), lstm_pred)
    model_store["lstm"] = {"model": lstm_model, "scaler": lstm_scaler, "lookback": lookback}

    # Select by RMSE then MAPE.
    best_model = sorted(results.items(), key=lambda kv: (kv[1].rmse, kv[1].mape))[0][0]

    # Retrain on full data for future forecasting.
    full_supervised = build_supervised_dataset(state_df)
    seasonal_period_full = _safe_seasonal_period(freq, len(state_df))

    trained_full = {}
    trained_full["sarima"] = train_sarima(state_df, seasonal_period=seasonal_period_full)
    trained_full["prophet"] = train_prophet(state_df)
    if XGBOOST_AVAILABLE:
        trained_full["xgboost"] = train_xgboost(full_supervised)
    lstm_m, lstm_s, lstm_lb = train_lstm(state_df)
    trained_full["lstm"] = {"model": lstm_m, "scaler": lstm_s, "lookback": lstm_lb}

    return {
        "freq": freq,
        "results": results,
        "best_model": best_model,
        "trained_full": trained_full,
    }


def _forecast_with_model(model_name: str, model_obj, state_df: pd.DataFrame, horizon: int, freq: str) -> np.ndarray:
    if model_name == "sarima":
        return forecast_sarima(model_obj, horizon)
    if model_name == "prophet":
        return forecast_prophet(model_obj, state_df, horizon, freq=freq)
    if model_name == "xgboost":
        return recursive_forecast_ml(model_obj, state_df, horizon, freq=freq, holiday_fn=_holiday_fn())
    if model_name == "lstm":
        return forecast_lstm(model_obj["model"], model_obj["scaler"], state_df, horizon, lookback=model_obj["lookback"])
    raise ValueError(f"Unsupported model name: {model_name}")


def _save_models_for_state(state: str, trained_full: Dict[str, object]):
    for name, model_obj in trained_full.items():
        if name == "lstm":
            keras_path = MODELS_DIR / f"{state}_lstm.keras"
            model_obj["model"].save(keras_path)
            scaler_path = MODELS_DIR / f"{state}_lstm_scaler.joblib"
            joblib.dump({"scaler": model_obj["scaler"], "lookback": model_obj["lookback"]}, scaler_path)
            continue
        model_path = MODELS_DIR / f"{state}_{name}.joblib"
        joblib.dump(model_obj, model_path)


def run_training(data_path: Path):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_dataset(data_path)
    clean = fill_missing_dates_and_values(raw)

    scores_rows: List[Dict] = []
    best_models: Dict[str, str] = {}
    state_meta: Dict[str, Dict] = {}
    forecasts: Dict[str, Dict] = {}
    warnings: List[str] = []

    if not XGBOOST_AVAILABLE:
        warnings.append("XGBoost skipped: missing runtime dependency (install libomp on macOS).")

    for state, sdf in clean.groupby("state", sort=False):
        sdf = sdf.sort_values("date").reset_index(drop=True)
        state_eval = _evaluate_state(sdf)
        best_model = state_eval["best_model"]
        freq = state_eval["freq"]
        trained_full = state_eval["trained_full"]

        for name, eval_result in state_eval["results"].items():
            scores_rows.append(
                {
                    "state": state,
                    "model": name,
                    "rmse": eval_result.rmse,
                    "mape": eval_result.mape,
                }
            )

        pred = _forecast_with_model(best_model, trained_full[best_model], sdf, DEFAULT_HORIZON, freq)
        future_dates = pd.date_range(sdf["date"].max(), periods=DEFAULT_HORIZON + 1, freq=freq)[1:]
        forecasts[state] = {
            "state": state,
            "best_model": best_model,
            "horizon": DEFAULT_HORIZON,
            "freq": freq,
            "predictions": [
                {"date": d.strftime("%Y-%m-%d"), "prediction": float(v)} for d, v in zip(future_dates, pred)
            ],
        }
        best_models[state] = best_model
        state_meta[state] = {"freq": freq}
        _save_models_for_state(state, trained_full)

    pd.DataFrame(scores_rows).to_csv(ARTIFACTS_DIR / "model_scores.csv", index=False)
    (ARTIFACTS_DIR / "best_models.json").write_text(json.dumps(best_models, indent=2))
    (ARTIFACTS_DIR / "forecasts.json").write_text(json.dumps(forecasts, indent=2))

    # Save cleaned history for API transparency and possible extension.
    clean.to_csv(ARTIFACTS_DIR / "clean_history.csv", index=False)
    (ARTIFACTS_DIR / "state_meta.json").write_text(json.dumps(state_meta, indent=2))

    return {
        "n_states": int(clean["state"].nunique()),
        "states": sorted(clean["state"].unique().tolist()),
        "artifacts_dir": str(ARTIFACTS_DIR),
        "warnings": warnings,
    }


if __name__ == "__main__":
    candidates = list(DATA_DIR.glob("*.xlsx")) + list(DATA_DIR.glob("*.xls")) + list(DATA_DIR.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError("No dataset found under data/. Please place your Excel/CSV file there.")
    result = run_training(candidates[0])
    print(json.dumps(result, indent=2))
