"""
Reshape the wide M5 sales table into a long, tidy (id, date, sales) frame and
join the calendar and price information onto it. The output of this module is
the single tidy DataFrame every other step consumes.
"""
from __future__ import annotations

import pandas as pd

from src import config


def melt_sales(sales: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.melt(
        id_vars=id_cols, value_vars=day_cols,
        var_name="d", value_name=config.TARGET,
    )
    cal_cols = ["d", "date", "wm_yr_wk", "wday", "month", "year",
                "event_name_1", "event_type_1"]
    snap_cols = [c for c in calendar.columns if c.startswith("snap_")]
    long = long.merge(calendar[cal_cols + snap_cols], on="d", how="left")
    long["date"] = pd.to_datetime(long["date"])
    return long


def attach_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    out = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    # Forward/back fill missing prices within each series.
    out["sell_price"] = (
        out.sort_values("date")
        .groupby(["store_id", "item_id"])["sell_price"]
        .transform(lambda s: s.ffill().bfill())
    )
    out["sell_price"] = out["sell_price"].fillna(out["sell_price"].median())
    return out


def build_tidy(raw: dict) -> pd.DataFrame:
    long = melt_sales(raw["sales"], raw["calendar"])
    tidy = attach_prices(long, raw["prices"])
    # SNAP flag relevant to each row's own state.
    def _snap_for_state(r):
        col = f"snap_{r['state_id']}"
        return r[col] if col in r and pd.notna(r[col]) else 0
    snap_cols = [c for c in tidy.columns if c.startswith("snap_")]
    if snap_cols:
        tidy["snap"] = tidy.apply(_snap_for_state, axis=1)
        tidy = tidy.drop(columns=snap_cols)
    else:
        tidy["snap"] = 0
    tidy["is_event"] = (tidy["event_name_1"].fillna("") != "").astype(int)
    tidy = tidy.sort_values(["id", "date"]).reset_index(drop=True)
    return tidy


if __name__ == "__main__":
    from src.load_data import load_raw
    tidy = build_tidy(load_raw())
    print(tidy.shape)
    print(tidy.head())
