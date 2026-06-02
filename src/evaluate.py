"""
Evaluation: forecasting metrics and a TimeSeriesSplit backtester.

Metrics:
  * MAE, RMSE       — standard error metrics
  * MAPE / sMAPE    — percentage errors (sMAPE used because demand has zeros)
  * R2              — variance explained
  * WRMSSE-lite     — RMSSE averaged over series (the M5 competition metric idea):
                      model RMSE scaled by the seasonal-naive RMSE, so <1 means
                      "better than naive".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from src import config


def smape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred))
    mask = denom > 0
    return float(np.mean(2 * np.abs(y_pred - y_true)[mask] / denom[mask]) * 100)


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.clip(np.asarray(y_pred, float), 0, None)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "sMAPE": smape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }


def rmsse_lite(y_true, y_pred, y_naive) -> float:
    """Model RMSE divided by seasonal-naive RMSE. <1.0 = beats naive."""
    y_true = np.asarray(y_true, float)
    m_rmse = np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 0, None)))
    n_rmse = np.sqrt(mean_squared_error(y_true, np.nan_to_num(y_naive)))
    return float(m_rmse / n_rmse) if n_rmse > 0 else float("nan")


def time_series_splits(n_rows: int, n_splits: int = config.N_CV_SPLITS):
    """Yield (train_idx, val_idx) for an expanding-window backtest."""
    return TimeSeriesSplit(n_splits=n_splits).split(np.arange(n_rows))


if __name__ == "__main__":
    yt = np.array([10, 12, 8, 0, 5, 9])
    yp = np.array([9, 11, 7, 1, 6, 8])
    print(regression_metrics(yt, yp))
