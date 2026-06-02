"""
Airflow DAG: daily retail demand forecasting pipeline.

ingest -> build features -> train ensemble -> forecast 28d -> compute impact -> publish

This is a thin orchestration layer over the functions in `src/`. Each task is a
PythonOperator calling the same code the CLI uses, so there is one source of
truth for the pipeline logic.
"""
from __future__ import annotations

from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    _AIRFLOW = True
except Exception:  # allow import without airflow installed (for linting/CI)
    _AIRFLOW = False


def _ingest(**_):
    from src.load_data import load_raw
    from src.preprocess import build_tidy
    tidy = build_tidy(load_raw())
    tidy.to_parquet("/tmp/tidy.parquet")


def _features(**_):
    import pandas as pd
    from src.features import build_features
    from src.baselines import seasonal_naive_forecast
    tidy = pd.read_parquet("/tmp/tidy.parquet").sort_values(["id", "date"])
    tidy["naive_7"] = seasonal_naive_forecast(tidy, 7).to_numpy()
    build_features(tidy).to_parquet("/tmp/features.parquet")


def _train_and_forecast(**_):
    import pandas as pd
    from src.train_lgbm import train_lgbm
    feats = pd.read_parquet("/tmp/features.parquet")
    train_lgbm(feats)


def _impact(**_):
    # In production this would read the latest forecast + actuals and log the
    # modeled saving to a metrics store / dashboard.
    print("Computing business impact and publishing to dashboard...")


default_args = {
    "owner": "ml-platform",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

if _AIRFLOW:
    with DAG(
        dag_id="demand_forecasting_daily",
        default_args=default_args,
        schedule_interval="0 5 * * *",   # 5am daily
        start_date=datetime(2024, 1, 1),
        catchup=False,
        tags=["retail", "forecasting"],
    ) as dag:
        ingest = PythonOperator(task_id="ingest", python_callable=_ingest)
        features = PythonOperator(task_id="features", python_callable=_features)
        train = PythonOperator(task_id="train_forecast",
                               python_callable=_train_and_forecast)
        impact = PythonOperator(task_id="business_impact", python_callable=_impact)

        ingest >> features >> train >> impact
