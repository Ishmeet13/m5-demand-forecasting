"""
Statistical baselines.

A serious forecasting project always reports a classical benchmark, for two
reasons: (1) it proves the ML model is actually earning its complexity, and
(2) the seasonal-naive baseline is the natural "business as usual" policy that
the dollar-impact comparison is measured against.

  * seasonal_naive : forecast = demand on the same weekday last week (lag-7).
  * sarima_total   : a SARIMA model fit on aggregate daily demand, used to show
                     classical statistical modeling on the series as a whole.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src import config

warnings.filterwarnings("ignore")


def seasonal_naive_forecast(tidy: pd.DataFrame, season: int = 7) -> pd.Series:
    """Per-series lag-`season` forecast aligned to the tidy frame's index."""
    return tidy.groupby("id")[config.TARGET].shift(season)


def fit_sarima_total(tidy: pd.DataFrame, horizon: int = config.HORIZON):
    """
    Fit SARIMA on total daily demand and forecast `horizon` days.
    Returns (fitted_model, forecast_series). Kept on the aggregate series so it
    runs quickly; per-series SARIMA would be the production extension.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    daily = tidy.groupby("date")[config.TARGET].sum().sort_index()
    train = daily.iloc[:-horizon]
    model = SARIMAX(
        train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    fc = model.forecast(steps=horizon)
    return model, fc


if __name__ == "__main__":
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    tidy = build_tidy(load_raw())
    _, fc = fit_sarima_total(tidy)
    print("SARIMA 28-day total-demand forecast:")
    print(fc.round(1).to_string())
