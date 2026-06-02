# Enterprise Retail Demand Forecasting & Explainable ML Platform

Forecasts item-level daily demand 28 days ahead across a retail store network,
benchmarks gradient-boosting models against a classical statistical baseline,
explains every prediction with SHAP, and **translates forecast accuracy into
inventory-cost dollars** through an explicit business cost model.

The project is built around one idea that most forecasting repos miss: a model
is only as valuable as the decision it improves. Here, a better forecast maps
directly to less overstock and fewer stockouts — and that saving is quantified,
not hand-waved.

---

## Business problem

Retailers lose money in two directions every day. **Over-ordering** ties up
capital and shelf space and leads to markdowns and spoilage. **Under-ordering**
causes stockouts — lost sales and lost customer goodwill. Both are driven by the
quality of the demand forecast that feeds the replenishment system. The standard
"order what we sold last week" rule (seasonal-naive) leaves significant money on
the table.

**Goal:** replace the seasonal-naive replenishment signal with an explainable ML
forecast and measure the inventory cost avoided.

---

## What the platform does

| Capability | Implementation |
|---|---|
| Supervised learning | Item-store daily demand regression (`src/train_*.py`) |
| Statistical baseline | ARIMA/SARIMA on aggregate demand + seasonal-naive per series (`src/baselines.py`) |
| Gradient boosting | LightGBM, XGBoost, CatBoost with Tweedie objective for intermittent demand |
| Ensemble | Averaged booster ensemble (`main.py`) |
| Feature engineering | Lags (7/14/28), rolling mean/std, calendar cycles, price & promo, events, SNAP (`src/features.py`) |
| Hyperparameter optimization | Optuna with a **TimeSeriesSplit** objective (`src/tune_optuna.py`) |
| Cross validation | Expanding-window `TimeSeriesSplit` backtesting (`src/evaluate.py`) |
| Model explainability | Global + local SHAP on the tree ensemble (`src/explain.py`) |
| Time series forecasting | 28-day horizon, leakage-safe features (`src/forecast.py`) |
| **Business impact** | Order-up-to inventory cost model: ML vs naive, annualized & scaled (`src/business_impact.py`) |
| MLOps | FastAPI serving (`api/app.py`), Airflow DAG (`airflow/`), Docker, model registry in `models/` |

---

## Results (demo run)

> The repo ships with a synthetic data generator that mirrors the M5 schema, so
> these numbers come from a **reproducible synthetic dataset** (600 series ×
> 730 days). Drop the real Kaggle M5 files into `data/raw/` and re-run to get
> numbers on real data — the pipeline is identical.

Model accuracy on the held-out 28-day window (lower is better, except R²):

| Model | MAE | RMSE | sMAPE | R² | RMSSE vs naive |
|---|---|---|---|---|---|
| Seasonal-naive (baseline) | 5.83 | 9.65 | 78.2 | 0.38 | 1.00 |
| LightGBM | 3.76 | 6.08 | 66.7 | 0.76 | 0.63 |
| XGBoost | 3.84 | 6.37 | 66.9 | 0.73 | 0.66 |
| CatBoost | 3.75 | 6.02 | 66.2 | 0.76 | 0.62 |
| **Ensemble** | **3.75** | **6.07** | **66.4** | **0.76** | **0.63** |

- The ensemble cuts forecast error **~36% below the seasonal-naive baseline**
  (MAE 5.83 → 3.75; RMSSE 0.63, i.e. 37% lower RMSE than naive).

Business impact (modeled inventory cost on the test window):

- **33.9% reduction in inventory cost** vs the seasonal-naive replenishment policy.
- Holding cost + stockout cost fall from ~$131k to ~$87k on the 28-day test window
  (10-store demo).
- Annualized and scaled to a 500-store chain under the documented assumptions:
  **~$29M/yr** modeled saving. *(The percentage is the robust figure; the dollar
  total scales linearly with the cost assumptions in `src/config.py` — keep it
  honest and adjust to your scenario.)*

Top demand drivers (global SHAP): trailing 28-day rolling mean, day-of-week,
trailing 7-day rolling mean, event flag, and 28-day lag — i.e. recent demand
level, weekly seasonality, and holidays, which is exactly what a planner expects.

![SHAP global importance](reports/figures/shap_global_importance.png)
![Forecast vs actual](reports/figures/forecast_total_demand.png)

---

## How the dollar figure is computed

`src/business_impact.py` runs an order-up-to policy on the test window: order the
forecast each day, then charge a **holding cost** on over-forecast units (capital
+ storage, as a daily fraction of unit cost) and a **stockout cost** on
under-forecast units (lost gross margin × a goodwill multiplier). The same policy
is run on the seasonal-naive forecast and on the ML forecast; the difference is
the modeled saving. All assumptions (margin, holding rate, goodwill multiplier,
chain size) live in `BusinessConfig` in `src/config.py` so they are transparent
and easy to sensitivity-test.

---

## Quickstart

```bash
# 1. install
pip install -r requirements.txt

# 2. run the whole pipeline (generates synthetic data on first run)
python main.py            # full: Optuna tuning + 3-booster ensemble + SHAP + impact
python main.py --fast     # quick smoke test (LightGBM only, no tuning)

# 3. (optional) use real data — download M5 from Kaggle and place in data/raw/:
#    calendar.csv, sales_train_validation.csv, sell_prices.csv
#    then re-run: python main.py
```

Outputs land in `reports/metrics.json`, `reports/figures/`, and
`data/processed/forecast_28d.csv`.

### Serve forecasts

```bash
uvicorn api.app:app --reload      # POST /predict with feature rows -> demand
```

### Orchestrate

`airflow/demand_forecasting_dag.py` defines a daily DAG: ingest → features →
train → forecast → publish.

### Docker

```bash
docker build -t retail-demand .
docker run -p 8000:8000 retail-demand
```

---

## Project structure

```
enterprise-retail-demand-forecasting/
├── data/{raw,processed}/        # raw M5 (or synthetic) + processed outputs
├── notebooks/                   # 01 EDA, 02 features, 03 training, 04 SHAP
├── src/                         # all pipeline modules
│   ├── config.py                # paths, horizon, feature windows, cost model
│   ├── make_synthetic_data.py   # M5-schema synthetic generator
│   ├── load_data.py preprocess.py features.py
│   ├── baselines.py             # SARIMA + seasonal-naive
│   ├── train_lgbm.py train_xgboost.py train_catboost.py
│   ├── tune_optuna.py           # TimeSeriesSplit hyperparameter search
│   ├── evaluate.py              # metrics + backtesting
│   ├── business_impact.py       # inventory cost model (the $$ layer)
│   ├── explain.py forecast.py
├── api/app.py                   # FastAPI model server
├── airflow/demand_forecasting_dag.py
├── models/  reports/figures/
├── main.py  requirements.txt  Dockerfile
```

---

## Notes on methodology

- **No leakage:** every lag/rolling feature is computed per series and shifted so
  the current day is never in its own feature window. Evaluation uses a strictly
  chronological train/test split and expanding-window CV.
- **Tweedie objective:** retail demand is intermittent and right-skewed with many
  zeros; Tweedie loss handles this better than plain RMSE objectives.
- **Honest baseline:** the seasonal-naive benchmark is the policy the business
  actually uses today, so beating it is the real test — and it's what the dollar
  saving is measured against.
