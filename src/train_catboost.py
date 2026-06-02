"""
CatBoost demand model. Included as the third gradient-boosting learner in the
ensemble; CatBoost's ordered boosting often helps on retail data with many
categorical levels (item/store/department).
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from src import config
from src.train_lgbm import chronological_split, _xy


def train_catboost(df: pd.DataFrame, params: dict | None = None, save: bool = True):
    from catboost import CatBoostRegressor

    params = params or {
        "loss_function": "RMSE",
        "learning_rate": 0.05,
        "depth": 8,
        "iterations": 400,
        "random_seed": config.RANDOM_SEED,
        "verbose": False,
    }
    train, test = chronological_split(df)
    Xtr, ytr, cols = _xy(train)
    Xte, yte, _ = _xy(test)

    model = CatBoostRegressor(**params)
    model.fit(Xtr, ytr, eval_set=(Xte, yte), verbose=False)
    if save:
        joblib.dump({"model": model, "features": cols},
                    os.path.join(config.MODELS_DIR, "catboost.joblib"))
    preds = np.clip(model.predict(Xte), 0, None)
    return model, cols, (train, test), preds


if __name__ == "__main__":
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    from src.features import build_features
    from src.evaluate import regression_metrics

    feats = build_features(build_tidy(load_raw()))
    model, cols, (tr, te), preds = train_catboost(feats)
    print(regression_metrics(te[config.TARGET], preds))
