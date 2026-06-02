"""
Produce the 28-day-ahead forecast for every item-store series.

For the held-out test window we already have features, so the "forecast" is a
direct multi-output prediction over those 28 dates. This module saves the
per-series forecast table and a plot of total demand: actual vs ML vs naive.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config


def build_forecast_table(test_df: pd.DataFrame, ml_pred: np.ndarray,
                         naive_pred: np.ndarray) -> pd.DataFrame:
    out = test_df[["id", "item_id", "store_id", "date", config.TARGET,
                   "sell_price"]].copy()
    out = out.rename(columns={config.TARGET: "actual"})
    out["forecast_ml"] = np.clip(ml_pred, 0, None).round(2)
    out["forecast_naive"] = np.nan_to_num(naive_pred).round(2)
    path = os.path.join(config.DATA_PROCESSED, "forecast_28d.csv")
    out.to_csv(path, index=False)
    return out


def plot_total_demand(forecast_df: pd.DataFrame) -> str:
    agg = forecast_df.groupby("date").agg(
        actual=("actual", "sum"),
        ml=("forecast_ml", "sum"),
        naive=("forecast_naive", "sum"),
    ).reset_index()
    plt.figure(figsize=(10, 5))
    plt.plot(agg["date"], agg["actual"], label="Actual", color="#1a202c", lw=2)
    plt.plot(agg["date"], agg["ml"], label="ML ensemble", color="#2b6cb0", lw=2)
    plt.plot(agg["date"], agg["naive"], label="Seasonal naive",
             color="#e53e3e", ls="--", lw=1.5)
    plt.title("Total daily demand — 28-day forecast vs actual")
    plt.ylabel("units"); plt.legend(); plt.tight_layout()
    out = os.path.join(config.FIGURES_DIR, "forecast_total_demand.png")
    plt.savefig(out, dpi=130); plt.close()
    return out
