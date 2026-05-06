from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBRegressor = None
    XGBOOST_AVAILABLE = False

from src.config import LAG_WINDOWS, MODELS_DIR, ROLLING_WINDOW
from src.feature_engineering import feature_columns


@dataclass
class EvalResult:
    rmse: float
    mape: float


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> EvalResult:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(mean_absolute_percentage_error(y_true, y_pred))
    return EvalResult(rmse=rmse, mape=mape)


def train_sarima(train: pd.DataFrame, seasonal_period: int = 52):
    model = SARIMAX(
        train["sales"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, seasonal_period),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def forecast_sarima(fitted, steps: int) -> np.ndarray:
    return np.asarray(fitted.forecast(steps=steps))


def train_prophet(train: pd.DataFrame):
    pdf = train.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]]
    model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    model.fit(pdf)
    return model


def forecast_prophet(model: Prophet, history: pd.DataFrame, steps: int, freq: str) -> np.ndarray:
    last_date = history["date"].max()
    future = pd.DataFrame({"ds": pd.date_range(last_date, periods=steps + 1, freq=freq)[1:]})
    out = model.predict(future)
    return out["yhat"].to_numpy()


def train_xgboost(train_supervised: pd.DataFrame):
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("XGBoost is unavailable in this environment (likely missing libomp on macOS).")
    cols = list(feature_columns())
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(train_supervised[cols], train_supervised["sales"])
    return model


def _build_next_row(history_sales: List[float], next_date: pd.Timestamp, country_holiday_flag: int) -> Dict[str, float]:
    row: Dict[str, float] = {
        "day_of_week": float(next_date.dayofweek),
        "month": float(next_date.month),
        "is_holiday": float(country_holiday_flag),
        "lag_1": float(history_sales[-1]),
        "lag_7": float(history_sales[-7] if len(history_sales) >= 7 else history_sales[-1]),
        "lag_30": float(history_sales[-30] if len(history_sales) >= 30 else history_sales[-1]),
    }
    recent = history_sales[-ROLLING_WINDOW:] if len(history_sales) >= ROLLING_WINDOW else history_sales
    row[f"rolling_mean_{ROLLING_WINDOW}"] = float(np.mean(recent))
    row[f"rolling_std_{ROLLING_WINDOW}"] = float(np.std(recent))
    return row


def recursive_forecast_ml(
    model,
    history: pd.DataFrame,
    steps: int,
    freq: str,
    holiday_fn,
) -> np.ndarray:
    cols = list(feature_columns())
    sales_hist = history["sales"].astype(float).tolist()
    current_date = history["date"].max()
    preds = []
    for _ in range(steps):
        current_date = current_date + pd.tseries.frequencies.to_offset(freq)
        row = _build_next_row(sales_hist, current_date, holiday_fn(current_date))
        x = pd.DataFrame([row])[cols]
        pred = float(model.predict(x)[0])
        preds.append(pred)
        sales_hist.append(pred)
    return np.array(preds)


def _make_lstm_sequences(df: pd.DataFrame, lookback: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    values = df["sales"].to_numpy(dtype="float32")
    x, y = [], []
    for i in range(lookback, len(values)):
        x.append(values[i - lookback : i])
        y.append(values[i])
    x = np.array(x)
    y = np.array(y)
    x = x.reshape((x.shape[0], x.shape[1], 1))
    return x, y


def train_lstm(train: pd.DataFrame, lookback: int = 12):
    scaler = StandardScaler()
    scaled = train.copy()
    scaled["sales"] = scaler.fit_transform(train[["sales"]]).reshape(-1)
    x_train, y_train = _make_lstm_sequences(scaled, lookback=lookback)
    model = Sequential(
        [
            LSTM(64, input_shape=(lookback, 1), return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    model.fit(x_train, y_train, epochs=20, batch_size=16, verbose=0)
    return model, scaler, lookback


def forecast_lstm(model, scaler: StandardScaler, history: pd.DataFrame, steps: int, lookback: int = 12):
    scaled_history = scaler.transform(history[["sales"]]).reshape(-1).tolist()
    preds_scaled = []
    window = scaled_history[-lookback:]
    for _ in range(steps):
        x = np.array(window).reshape(1, lookback, 1)
        yhat = float(model.predict(x, verbose=0)[0][0])
        preds_scaled.append(yhat)
        window = window[1:] + [yhat]
    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).reshape(-1)
    return preds


def save_serialized_model(state: str, model_name: str, obj) -> str:
    model_path = MODELS_DIR / f"{state}_{model_name}.joblib"
    joblib.dump(obj, model_path)
    return str(model_path)
