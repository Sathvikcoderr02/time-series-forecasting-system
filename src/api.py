from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import ARTIFACTS_DIR, BASE_DIR
from src.schemas import ForecastResponse

app = FastAPI(title="State Sales Forecasting API", version="1.0.0")
UI_DIR = BASE_DIR / "ui"


def _load_forecasts() -> dict:
    path = ARTIFACTS_DIR / "forecasts.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(UI_DIR / "index.html")


@app.get("/index.html")
def index_html():
    return FileResponse(UI_DIR / "index.html")


@app.get("/states")
def states():
    forecasts = _load_forecasts()
    return {"states": sorted(forecasts.keys())}


@app.get("/forecast/{state}", response_model=ForecastResponse)
def forecast(state: str):
    forecasts = _load_forecasts()
    key = state.strip()
    if key not in forecasts:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found. Run training first.")
    return forecasts[key]


app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")
