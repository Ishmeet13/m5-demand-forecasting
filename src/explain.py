"""
Model explainability with SHAP.

For demand forecasting, explainability answers the question a planner actually
asks: "why is the model telling me to order more this week?" We produce a
global feature-importance (mean |SHAP|) summary and save the plot, plus a
helper to explain any single prediction.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config


def global_importance(model, X: pd.DataFrame, max_samples: int = 3000):
    """Return a DataFrame of mean |SHAP| per feature and save a bar plot."""
    import shap

    if len(X) > max_samples:
        X = X.sample(max_samples, random_state=config.RANDOM_SEED)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    mean_abs = np.abs(shap_values).mean(axis=0)
    imp = (pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs})
           .sort_values("mean_abs_shap", ascending=False)
           .reset_index(drop=True))

    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["mean_abs_shap"], color="#2b6cb0")
    plt.xlabel("mean |SHAP value|  (impact on forecasted units)")
    plt.title("Top demand drivers (global SHAP importance)")
    plt.tight_layout()
    out = os.path.join(config.FIGURES_DIR, "shap_global_importance.png")
    plt.savefig(out, dpi=130)
    plt.close()
    return imp, out


if __name__ == "__main__":
    import joblib
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    from src.features import build_features
    from src.train_lgbm import train_lgbm, _xy, chronological_split

    feats = build_features(build_tidy(load_raw()))
    model, cols, (tr, te), _ = train_lgbm(feats)
    Xte, _, _ = _xy(te)
    imp, path = global_importance(model, Xte)
    print(imp.head(10).to_string(index=False))
    print("saved:", path)
