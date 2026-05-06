from pydantic import BaseModel


class ForecastPoint(BaseModel):
    date: str
    prediction: float


class ForecastResponse(BaseModel):
    state: str
    best_model: str
    horizon: int
    freq: str
    predictions: list[ForecastPoint]
