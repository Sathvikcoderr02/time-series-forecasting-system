from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")
    return standardize_columns(df)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    columns = {c.lower().strip(): c for c in df.columns}

    date_col = next((columns[c] for c in columns if "date" in c), None)
    state_col = next((columns[c] for c in columns if "state" in c), None)
    sales_col = next(
        (columns[c] for c in columns if c in {"sales", "sale", "revenue", "amount"}),
        None,
    )

    if not date_col or not state_col or not sales_col:
        raise ValueError(
            "Could not infer required columns. Expected date, state, and sales-like columns."
        )

    out = df[[date_col, state_col, sales_col]].copy()
    out.columns = ["date", "state", "sales"]
    out["date"] = pd.to_datetime(out["date"])
    out["state"] = out["state"].astype(str).str.strip()
    out["sales"] = pd.to_numeric(out["sales"], errors="coerce")
    out = out.dropna(subset=["date", "state"])
    out = out.sort_values(["state", "date"]).reset_index(drop=True)
    return out


def fill_missing_dates_and_values(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for state, sdf in df.groupby("state", sort=False):
        sdf = sdf.sort_values("date").copy()
        freq = infer_frequency(sdf["date"])
        full_dates = pd.date_range(sdf["date"].min(), sdf["date"].max(), freq=freq)
        sdf = sdf.set_index("date").reindex(full_dates).rename_axis("date").reset_index()
        sdf["state"] = state
        # Time-based interpolation first, then fallback.
        sdf["sales"] = sdf["sales"].interpolate(method="linear")
        sdf["sales"] = sdf["sales"].bfill().ffill()
        sdf["sales"] = sdf["sales"].fillna(0.0)
        frames.append(sdf)
    return pd.concat(frames, ignore_index=True)


def infer_frequency(dates: pd.Series) -> str:
    inferred = pd.infer_freq(pd.to_datetime(dates).sort_values())
    if inferred:
        return inferred

    # Fallback: determine typical gap and map to frequency.
    deltas = pd.Series(pd.to_datetime(dates).sort_values()).diff().dropna().dt.days
    if deltas.empty:
        return "W"
    mode_days = int(deltas.mode().iloc[0])
    if mode_days <= 1:
        return "D"
    if mode_days <= 7:
        return "W"
    return "MS"


def train_valid_split_time(df: pd.DataFrame, valid_horizon: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if len(df) <= valid_horizon:
        raise ValueError("Not enough records for time-based train/validation split.")
    return df.iloc[:-valid_horizon].copy(), df.iloc[-valid_horizon:].copy()
