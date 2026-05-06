from __future__ import annotations

from typing import Iterable

import holidays
import pandas as pd

from src.config import LAG_WINDOWS, ROLLING_WINDOW


def add_time_features(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    out = df.copy()
    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    holiday_calendar = holidays.country_holidays(country)
    out["is_holiday"] = out["date"].dt.date.map(lambda d: int(d in holiday_calendar))
    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for lag in LAG_WINDOWS:
        out[f"lag_{lag}"] = out["sales"].shift(lag)
    out[f"rolling_mean_{ROLLING_WINDOW}"] = out["sales"].rolling(ROLLING_WINDOW).mean()
    out[f"rolling_std_{ROLLING_WINDOW}"] = out["sales"].rolling(ROLLING_WINDOW).std()
    return out


def build_supervised_dataset(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    out = add_lag_and_rolling_features(out)
    out = out.dropna().reset_index(drop=True)
    return out


def feature_columns() -> Iterable[str]:
    return [
        "day_of_week",
        "month",
        "is_holiday",
        "lag_1",
        "lag_7",
        "lag_30",
        f"rolling_mean_{ROLLING_WINDOW}",
        f"rolling_std_{ROLLING_WINDOW}",
    ]
