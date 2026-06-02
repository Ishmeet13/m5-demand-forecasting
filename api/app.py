"""
FastAPI server that loads the trained LightGBM model and returns demand
forecasts for incoming feature rows.

Run:  uvicorn api.app:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src import config

app = FastAPI(
    title="Retail Demand Forecasting API",
    description="Serve 28-day item-store demand forecasts.",
    version="1.0.0",
)

_MODEL = None
_FEATURES: List[str] = []


def _load_model():
    global _MODEL, _FEATURES
    path = os.path.join(config.MODELS_DIR, "lgbm.joblib")
    if not os.path.exists(path):
        raise RuntimeError("Model not found — run `python main.py` first.")
    bundle = joblib.load(path)
    _MODEL, _FEATURES = bundle["model"], bundle["features"]


class FeatureRow(BaseModel):
    # Free-form feature dict; missing features default to 0.
    features: dict


class PredictRequest(BaseModel):
    rows: List[FeatureRow]


class PredictResponse(BaseModel):
    forecast: List[float]
    model: str = "LightGBM"


@app.on_event("startup")
def startup():
    try:
        _load_model()
    except Exception as e:  # don't crash on boot; surface at predict time
        print(f"[api] model not loaded yet: {e}")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _MODEL is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _MODEL is None:
        try:
            _load_model()
        except Exception as e:
            raise HTTPException(status_code=503, detail=str(e))
    X = np.array([[row.features.get(f, 0) for f in _FEATURES] for row in req.rows],
                 dtype=float)
    preds = np.clip(_MODEL.predict(X), 0, None)
    return PredictResponse(forecast=[round(float(p), 3) for p in preds])
