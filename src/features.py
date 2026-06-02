"""
Feature engineering for demand forecasting.

This is where most of the forecasting skill lives. We build:
  * autoregressive lag features (demand 7/14/28 days ago)
  * rolling-window statistics (mean, std) over trailing windows
  * calendar features (day of week, month, week-of-year cycles)
  * price features (current price, % change vs last week, price vs item median)
  * event / SNAP flags

Every lag and rolling feature is computed PER SERIES and only from the past,
so there is no leakage from the future into the features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dayofweek"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["day"] = df["date"].dt.day
    # cyclical encodings
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("id")[config.TARGET]
    for lag in config.LAG_DAYS:
        df[f"lag_{lag}"] = g.shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # shift(1) first so the window never includes the current day (no leakage).
    base = df.groupby("id")[config.TARGET].shift(1)
    for w in config.ROLLING_WINDOWS:
        df[f"roll_mean_{w}"] = base.groupby(df["id"]).transform(
            lambda s: s.rolling(w, min_periods=max(2, w // 2)).mean())
        df[f"roll_std_{w}"] = base.groupby(df["id"]).transform(
            lambda s: s.rolling(w, min_periods=max(2, w // 2)).std())
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("id")["sell_price"]
    df["price_change"] = g.pct_change().fillna(0.0)
    item_median = df.groupby("item_id")["sell_price"].transform("median")
    df["price_rel_to_median"] = df["sell_price"] / item_median
    df["is_promo"] = (df["price_rel_to_median"] < 0.95).astype(int)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        df[col + "_code"] = df[col].astype("category").cat.codes
    return df


FEATURE_COLUMNS = (
    [f"lag_{l}" for l in config.LAG_DAYS]
    + [f"roll_mean_{w}" for w in config.ROLLING_WINDOWS]
    + [f"roll_std_{w}" for w in config.ROLLING_WINDOWS]
    + ["sell_price", "price_change", "price_rel_to_median", "is_promo",
       "dayofweek", "is_weekend", "week", "day",
       "month_sin", "month_cos", "dow_sin", "dow_cos",
       "snap", "is_event",
       "item_id_code", "dept_id_code", "cat_id_code", "store_id_code", "state_id_code"]
)


def build_features(tidy: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    df = add_calendar_features(tidy)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_price_features(df)
    df = encode_categoricals(df)
    if dropna:
        df = df.dropna(subset=[f"lag_{max(config.LAG_DAYS)}",
                               f"roll_mean_{max(config.ROLLING_WINDOWS)}"])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    feats = build_features(build_tidy(load_raw()))
    print(feats.shape)
    print([c for c in FEATURE_COLUMNS if c in feats.columns])
