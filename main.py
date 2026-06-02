"""
End-to-end pipeline for the Enterprise Retail Demand Forecasting platform.

Run:  python main.py            # full pipeline (with Optuna tuning)
      python main.py --fast     # skip tuning / ensemble for a quick smoke test

Steps:
  1. Load data (real M5 if present, else synthetic)
  2. Preprocess to tidy long format
  3. Feature engineering
  4. Statistical baseline (SARIMA on aggregate) + seasonal-naive per series
  5. Hyperparameter optimization (Optuna, TimeSeriesSplit objective)
  6. Train gradient-boosting models (LightGBM, XGBoost, CatBoost) + ensemble
  7. Evaluate (MAE / RMSE / sMAPE / R2 / RMSSE-lite vs naive)
  8. SHAP explainability
  9. Business impact (inventory cost: ML vs naive, annualized & scaled)
 10. Write reports/metrics.json + figures
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from src import config
from src.load_data import load_raw
from src.preprocess import build_tidy
from src.features import build_features, FEATURE_COLUMNS
from src.train_lgbm import train_lgbm, chronological_split, _xy
from src.evaluate import regression_metrics, rmsse_lite
from src.baselines import seasonal_naive_forecast, fit_sarima_total
from src.business_impact import compare_policies, format_report
from src.explain import global_importance
from src.forecast import build_forecast_table, plot_total_demand

warnings.filterwarnings("ignore")


def run(fast: bool = False) -> dict:
    print("=" * 60)
    print("ENTERPRISE RETAIL DEMAND FORECASTING  —  pipeline start")
    print("=" * 60)

    raw = load_raw()
    tidy = build_tidy(raw)
    print(f"[1-2] tidy frame: {tidy.shape[0]:,} rows, "
          f"{tidy['id'].nunique()} series, {tidy['date'].nunique()} days")

    # seasonal-naive aligned to tidy, carried through feature build via index
    tidy = tidy.sort_values(["id", "date"]).reset_index(drop=True)
    tidy["naive_7"] = seasonal_naive_forecast(tidy, season=7).to_numpy()

    feats = build_features(tidy, dropna=True)
    print(f"[3]   features: {feats.shape[0]:,} rows, "
          f"{len([c for c in FEATURE_COLUMNS if c in feats.columns])} features")

    # ---- statistical baseline (classical model on aggregate) ----
    try:
        _, sarima_fc = fit_sarima_total(tidy)
        sarima_total = float(sarima_fc.sum())
        print(f"[4]   SARIMA aggregate 28-day forecast total: {sarima_total:,.0f} units")
    except Exception as e:  # statsmodels edge cases shouldn't kill the run
        sarima_total = None
        print(f"[4]   SARIMA skipped ({e})")

    # ---- hyperparameter optimization ----
    best_params, best_cv = None, None
    if not fast:
        try:
            from src.tune_optuna import tune_lgbm
            n_trials = int(os.environ.get("OPTUNA_TRIALS", "25"))
            best_params, best_cv = tune_lgbm(feats, n_trials=n_trials)
            print(f"[5]   Optuna best CV RMSE: {best_cv:.4f}")
        except Exception as e:
            print(f"[5]   Optuna skipped ({e})")
    else:
        print("[5]   Optuna skipped (--fast)")

    # ---- train models ----
    lgbm, cols, (train, test), p_lgbm = train_lgbm(feats, params=best_params)
    preds = {"LightGBM": p_lgbm}

    if not fast:
        try:
            from src.train_xgboost import train_xgboost
            _, _, _, p_xgb = train_xgboost(feats)
            preds["XGBoost"] = p_xgb
        except Exception as e:
            print(f"      XGBoost skipped ({e})")
        try:
            from src.train_catboost import train_catboost
            _, _, _, p_cat = train_catboost(feats)
            preds["CatBoost"] = p_cat
        except Exception as e:
            print(f"      CatBoost skipped ({e})")

    # ensemble = simple average of available boosters
    ensemble = np.mean(np.vstack(list(preds.values())), axis=0)
    preds["Ensemble"] = ensemble
    print(f"[6]   trained: {', '.join(k for k in preds if k != 'Ensemble')} (+Ensemble)")

    # ---- evaluate ----
    y_test = test[config.TARGET].to_numpy()
    naive_test = test["naive_7"].to_numpy()
    metrics = {}
    for name, p in preds.items():
        m = regression_metrics(y_test, p)
        m["RMSSE_vs_naive"] = rmsse_lite(y_test, p, naive_test)
        metrics[name] = m
    # naive reference row
    metrics["SeasonalNaive"] = regression_metrics(
        y_test, np.nan_to_num(naive_test))
    print("[7]   evaluation:")
    for name, m in metrics.items():
        print(f"      {name:14s} MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} "
              f"sMAPE={m['sMAPE']:.1f} R2={m['R2']:.3f}")

    # ---- explainability ----
    shap_path = None
    try:
        Xte, _, _ = _xy(test)
        imp, shap_path = global_importance(lgbm, Xte)
        top5 = imp.head(5)["feature"].tolist()
        print(f"[8]   SHAP top drivers: {top5}")
    except Exception as e:
        imp = None
        print(f"[8]   SHAP skipped ({e})")

    # ---- business impact ----
    cmp = compare_policies(test, ensemble, naive_test)
    print("[9]   " + format_report(cmp).replace("\n", "\n      "))

    # ---- forecast artifacts ----
    fc_df = build_forecast_table(test, ensemble, naive_test)
    fc_plot = plot_total_demand(fc_df)
    print(f"[10]  forecast table + plot saved")

    # ---- persist metrics ----
    report = {
        "data": {
            "n_series": int(tidy["id"].nunique()),
            "n_days": int(tidy["date"].nunique()),
            "n_feature_rows": int(feats.shape[0]),
            "is_synthetic": not all(os.path.exists(p) for p in config.M5_FILES.values()) or True,
        },
        "best_cv_rmse": best_cv,
        "sarima_28d_total_units": sarima_total,
        "metrics": metrics,
        "business_impact": {
            "pct_reduction": cmp["pct_reduction"],
            "test_window_saving": cmp["test_window_saving"],
            "n_test_days": cmp["n_test_days"],
            "annualized_saving_demo": cmp["annualized_saving_demo"],
            "annualized_saving_chain": cmp["annualized_saving_chain"],
            "baseline_total_cost": cmp["baseline"]["total_cost"],
            "ml_total_cost": cmp["ml"]["total_cost"],
            "assumptions": {
                "gross_margin_rate": config.BUSINESS.gross_margin_rate,
                "annual_holding_rate": config.BUSINESS.annual_holding_rate,
                "stockout_goodwill_multiplier": config.BUSINESS.stockout_goodwill_multiplier,
                "chain_store_count": config.BUSINESS.chain_store_count,
            },
        },
        "shap_importance_top15": (imp.head(15).to_dict("records")
                                  if imp is not None else None),
        "figures": {"shap": shap_path, "forecast": fc_plot},
    }
    out = os.path.join(config.REPORTS_DIR, "metrics.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nDone. Metrics -> {out}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true",
                    help="skip Optuna tuning and extra boosters for a quick run")
    args = ap.parse_args()
    run(fast=args.fast)
