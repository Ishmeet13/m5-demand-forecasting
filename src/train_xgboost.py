"""
XGBoost demand model. Mirrors the LightGBM trainer so the two (plus CatBoost)
can be blended into an ensemble in main.py.
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import FEATURE_COLUMNS
from src.train_lgbm import chronological_split, _xy


def train_xgboost(df: pd.DataFrame, params: dict | None = None, save: bool = True):
    import xgboost as xgb

    params = params or {
        "objective": "reg:tweedie",
        "tweedie_variance_power": 1.1,
        "learning_rate": 0.05,
        "max_depth": 8,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_estimators": 400,
        "random_state": config.RANDOM_SEED,
        "n_jobs": -1,
    }
    train, test = chronological_split(df)
    Xtr, ytr, cols = _xy(train)
    Xte, yte, _ = _xy(test)

    model = xgb.XGBRegressor(**params)
    model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
    if save:
        joblib.dump({"model": model, "features": cols},
                    os.path.join(config.MODELS_DIR, "xgboost.joblib"))
    preds = np.clip(model.predict(Xte), 0, None)
    return model, cols, (train, test), preds


if __name__ == "__main__":
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    from src.features import build_features
    from src.evaluate import regression_metrics

    feats = build_features(build_tidy(load_raw()))
    model, cols, (tr, te), preds = train_xgboost(feats)
    print(regression_metrics(te[config.TARGET], preds))
