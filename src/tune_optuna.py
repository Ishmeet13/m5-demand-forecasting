"""
Hyperparameter optimization with Optuna.

The objective uses a TimeSeriesSplit backtest (expanding window) and minimizes
mean RMSE across folds, so the search respects the temporal ordering of the
data instead of leaking future information through random CV folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.features import FEATURE_COLUMNS
from src.evaluate import time_series_splits


def tune_lgbm(df: pd.DataFrame, n_trials: int = 30, n_splits: int = config.N_CV_SPLITS):
    import lightgbm as lgb
    import optuna
    from sklearn.metrics import mean_squared_error

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df = df.sort_values("date").reset_index(drop=True)
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[cols].to_numpy()
    y = df[config.TARGET].to_numpy()

    def objective(trial):
        params = {
            "objective": "tweedie",
            "tweedie_variance_power": trial.suggest_float("tvp", 1.0, 1.9),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 200),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "n_estimators": 300,
            "seed": config.RANDOM_SEED,
            "verbosity": -1,
        }
        scores = []
        for tr_idx, va_idx in time_series_splits(len(df), n_splits):
            model = lgb.LGBMRegressor(**params)
            model.fit(X[tr_idx], y[tr_idx])
            pred = np.clip(model.predict(X[va_idx]), 0, None)
            scores.append(np.sqrt(mean_squared_error(y[va_idx], pred)))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    # map short names back to LGBM params
    return {
        "objective": "tweedie",
        "tweedie_variance_power": best["tvp"],
        "learning_rate": best["lr"],
        "num_leaves": best["num_leaves"],
        "min_data_in_leaf": best["min_data_in_leaf"],
        "feature_fraction": best["feature_fraction"],
        "bagging_fraction": best["bagging_fraction"],
        "n_estimators": 600,
        "seed": config.RANDOM_SEED,
        "verbosity": -1,
    }, study.best_value


if __name__ == "__main__":
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    from src.features import build_features

    feats = build_features(build_tidy(load_raw()))
    params, score = tune_lgbm(feats, n_trials=15)
    print("Best CV RMSE:", round(score, 4))
    print("Best params:", params)
