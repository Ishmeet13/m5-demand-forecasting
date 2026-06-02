"""
Synthetic data generator that mirrors the Kaggle M5 schema
(calendar.csv, sales_train_validation.csv, sell_prices.csv).

Why this exists: the real M5 dataset requires a Kaggle account and is ~450MB,
so it cannot ship in the repo. This generator produces a smaller dataset with
the SAME column structure and realistic dynamics — weekly/annual seasonality,
price elasticity, event spikes, SNAP effects, and intermittent demand — so the
entire pipeline (features -> models -> SHAP -> business impact) runs end-to-end
out of the box. Drop the real M5 CSVs into data/raw/ and load_data.py will use
them instead automatically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def _make_calendar(n_days: int, start_date: str) -> pd.DataFrame:
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    cal = pd.DataFrame({"date": dates})
    cal["d"] = [f"d_{i+1}" for i in range(n_days)]
    cal["wm_yr_wk"] = cal["date"].dt.isocalendar().year * 100 + cal["date"].dt.isocalendar().week
    cal["weekday"] = cal["date"].dt.day_name()
    cal["wday"] = cal["date"].dt.dayofweek + 1
    cal["month"] = cal["date"].dt.month
    cal["year"] = cal["date"].dt.year

    # Events: a handful of recurring holidays that move demand.
    cal["event_name_1"] = ""
    cal["event_type_1"] = ""
    holiday_mask = (
        ((cal["month"] == 12) & (cal["date"].dt.day.between(20, 26)))   # Christmas
        | ((cal["month"] == 11) & (cal["date"].dt.day.between(22, 28))) # Thanksgiving
        | ((cal["month"] == 7) & (cal["date"].dt.day == 4))            # July 4th
        | ((cal["month"] == 2) & (cal["date"].dt.day.between(12, 14)))  # Valentine
    )
    cal.loc[holiday_mask, "event_name_1"] = "Holiday"
    cal.loc[holiday_mask, "event_type_1"] = "National"

    # SNAP benefit days (first ~10 days of month boost staple demand).
    for st in config.SYNTHETIC.states:
        cal[f"snap_{st}"] = (cal["date"].dt.day <= 10).astype(int)
    return cal


def generate(seed: int | None = None) -> dict:
    """Return dict of DataFrames: {'calendar', 'sales', 'prices'} in M5 layout."""
    sc = config.SYNTHETIC
    rng = np.random.default_rng(config.RANDOM_SEED if seed is None else seed)
    cal = _make_calendar(sc.n_days, sc.start_date)
    n_days = sc.n_days

    cats = ["FOODS", "HOUSEHOLD", "HOBBIES"]
    rows, price_rows = [], []
    day_cols = [f"d_{i+1}" for i in range(n_days)]

    t = np.arange(n_days)
    weekly = np.sin(2 * np.pi * t / 7)
    annual = np.sin(2 * np.pi * t / 365.25)
    is_holiday = (cal["event_name_1"] != "").to_numpy().astype(float)

    items_per_store = sc.n_items
    for s in range(sc.n_stores):
        state = sc.states[s % len(sc.states)]
        store_id = f"{state}_{s+1}"
        snap = cal[f"snap_{state}"].to_numpy().astype(float)
        for it in range(items_per_store):
            cat = cats[it % len(cats)]
            item_id = f"{cat}_{it+1:03d}"
            dept_id = f"{cat}_1"

            base = rng.uniform(2.0, 14.0)
            trend = rng.uniform(-0.0015, 0.0025) * t
            wk_amp = rng.uniform(0.2, 0.7)
            yr_amp = rng.uniform(0.1, 0.5)

            # Price path: occasional promos (drops) that should lift demand.
            base_price = rng.uniform(2.5, 9.5)
            price = np.full(n_days, base_price)
            n_promos = rng.integers(4, 12)
            for _ in range(n_promos):
                start = rng.integers(0, n_days - 14)
                dur = rng.integers(7, 21)
                price[start:start + dur] = base_price * rng.uniform(0.7, 0.9)
            elasticity = rng.uniform(0.8, 2.2)
            price_effect = (base_price / price) ** elasticity

            signal = (
                base
                * (1 + trend)
                * (1 + wk_amp * weekly)
                * (1 + yr_amp * annual)
                * price_effect
                * (1 + 0.6 * is_holiday)
                * (1 + 0.15 * snap * (cat == "FOODS"))
            )
            signal = np.clip(signal, 0.05, None)
            sales = rng.poisson(signal).astype(int)
            # Inject intermittency for hobby items (lots of zero-demand days).
            if cat == "HOBBIES":
                sales = sales * (rng.random(n_days) > 0.35)

            row = {
                "id": f"{item_id}_{store_id}_validation",
                "item_id": item_id,
                "dept_id": dept_id,
                "cat_id": cat,
                "store_id": store_id,
                "state_id": state,
            }
            row.update(dict(zip(day_cols, sales)))
            rows.append(row)

            # weekly prices
            wk_price = pd.DataFrame({"wm_yr_wk": cal["wm_yr_wk"], "p": price})
            wk_price = wk_price.groupby("wm_yr_wk", as_index=False)["p"].mean()
            for _, r in wk_price.iterrows():
                price_rows.append({
                    "store_id": store_id, "item_id": item_id,
                    "wm_yr_wk": int(r["wm_yr_wk"]), "sell_price": round(float(r["p"]), 2),
                })

    sales_df = pd.DataFrame(rows)
    prices_df = pd.DataFrame(price_rows)
    return {"calendar": cal, "sales": sales_df, "prices": prices_df}


def generate_and_save() -> dict:
    data = generate()
    data["calendar"].to_csv(config.M5_FILES["calendar"], index=False)
    data["sales"].to_csv(config.M5_FILES["sales"], index=False)
    data["prices"].to_csv(config.M5_FILES["prices"], index=False)
    return data


if __name__ == "__main__":
    d = generate_and_save()
    print("Synthetic M5-schema data written to data/raw/")
    print(f"  series : {len(d['sales']):,}")
    print(f"  days   : {d['calendar'].shape[0]:,}")
    print(f"  prices : {len(d['prices']):,} rows")
