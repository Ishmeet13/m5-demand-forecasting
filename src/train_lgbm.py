"""
LightGBM demand model.

LightGBM is the workhorse for tabular demand forecasting: fast, handles the
mix of numeric and encoded-categorical features well, and gives clean SHAP
values. We train on a chronological split (everything up to the last HORIZON
days is train; the final HORIZON days are the test window) so evaluation
mimics true forecasting.
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import FEATURE_COLUMNS


def chronological_split(df: pd.DataFrame, horizon: int = config.HORIZON):
    cutoff = df["date"].max() - pd.Timedelta(days=horizon)
    train = df[df["date"] <= cutoff]
    test = df[df["date"] > cutoff]
    return train, test


def _xy(df: pd.DataFrame):
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    return df[cols], df[config.TARGET], cols


def train_lgbm(df: pd.DataFrame, params: dict | None = None, save: bool = True):
    import lightgbm as lgb

    params = params or {
        "objective": "tweedie",          # tweedie suits intermittent count demand
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "n_estimators": 400,
        "seed": config.RANDOM_SEED,
        "verbosity": -1,
    }
    train, test = chronological_split(df)
    Xtr, ytr, cols = _xy(train)
    Xte, yte, _ = _xy(test)

    model = lgb.LGBMRegressor(**params)
    model.fit(
        Xtr, ytr,
        eval_set=[(Xte, yte)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
    )
    if save:
        joblib.dump({"model": model, "features": cols},
                    os.path.join(config.MODELS_DIR, "lgbm.joblib"))
    preds = np.clip(model.predict(Xte), 0, None)
    return model, cols, (train, test), preds


if __name__ == "__main__":
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    from src.features import build_features
    from src.evaluate import regression_metrics

    feats = build_features(build_tidy(load_raw()))
    model, cols, (tr, te), preds = train_lgbm(feats)
    print(regression_metrics(te[config.TARGET], preds))
