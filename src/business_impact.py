"""
Business-impact engine.

This is the module that turns a forecast into a dollar figure — the part that
makes the project legible to a hiring manager, not just a data scientist.

Model: a simple order-up-to inventory policy. Each day, for each item-store,
we order the forecasted demand. Then:

  * Over-forecast  (forecast > actual): leftover units incur a HOLDING cost
                    (capital tied up, storage, spoilage), charged per unit per day.
  * Under-forecast (forecast < actual): unmet demand is a STOCKOUT, costing the
                    lost gross margin on each missed sale, plus a goodwill penalty.

We compute total inventory cost under two policies on the same test window:
  1. Seasonal-naive forecast  -> "business as usual" baseline
  2. ML forecast              -> proposed system

The reduction between them is the modeled saving. We report it on the test
window and annualized & scaled to a realistic chain size, with every
assumption surfaced so the number is defensible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def _unit_economics(prices: np.ndarray) -> dict:
    b = config.BUSINESS
    unit_cost = prices * b.cogs_rate
    unit_margin = prices * b.gross_margin_rate
    holding_per_day = unit_cost * b.daily_holding_rate
    return {"unit_cost": unit_cost, "unit_margin": unit_margin,
            "holding_per_day": holding_per_day}


def inventory_cost(actual: np.ndarray, forecast: np.ndarray, prices: np.ndarray) -> dict:
    """Total cost of an order-up-to policy that orders `forecast` units."""
    b = config.BUSINESS
    actual = np.asarray(actual, float)
    forecast = np.clip(np.asarray(forecast, float), 0, None)
    econ = _unit_economics(np.asarray(prices, float))

    over = np.clip(forecast - actual, 0, None)     # excess inventory
    under = np.clip(actual - forecast, 0, None)    # missed sales

    holding_cost = over * econ["holding_per_day"]
    stockout_cost = under * econ["unit_margin"] * b.stockout_goodwill_multiplier

    return {
        "holding_cost": float(holding_cost.sum()),
        "stockout_cost": float(stockout_cost.sum()),
        "total_cost": float(holding_cost.sum() + stockout_cost.sum()),
        "units_overstock": float(over.sum()),
        "units_stockout": float(under.sum()),
    }


def compare_policies(test_df: pd.DataFrame, ml_pred: np.ndarray,
                     naive_pred: np.ndarray) -> dict:
    """Compare ML vs seasonal-naive inventory cost on the test window."""
    actual = test_df[config.TARGET].to_numpy()
    prices = test_df["sell_price"].to_numpy()
    naive = np.nan_to_num(np.asarray(naive_pred, float))

    base = inventory_cost(actual, naive, prices)
    ml = inventory_cost(actual, ml_pred, prices)

    saving = base["total_cost"] - ml["total_cost"]
    pct = (saving / base["total_cost"] * 100) if base["total_cost"] > 0 else 0.0

    # Annualize and scale to a full chain.
    b = config.BUSINESS
    n_days = test_df["date"].nunique()
    daily_saving = saving / max(n_days, 1)
    annual_demo = daily_saving * 365
    scale = b.chain_store_count / b.demo_store_count
    annual_chain = annual_demo * scale

    return {
        "baseline": base,
        "ml": ml,
        "test_window_saving": saving,
        "pct_reduction": pct,
        "n_test_days": int(n_days),
        "annualized_saving_demo": annual_demo,
        "annualized_saving_chain": annual_chain,
        "chain_store_count": b.chain_store_count,
        "demo_store_count": b.demo_store_count,
    }


def format_report(cmp: dict) -> str:
    b = cmp["baseline"]; m = cmp["ml"]
    lines = [
        "BUSINESS IMPACT (modeled inventory cost on test window)",
        "-" * 56,
        f"Baseline (seasonal-naive)  total cost : ${b['total_cost']:,.0f}",
        f"   holding ${b['holding_cost']:,.0f}  |  stockout ${b['stockout_cost']:,.0f}",
        f"ML ensemble                total cost : ${m['total_cost']:,.0f}",
        f"   holding ${m['holding_cost']:,.0f}  |  stockout ${m['stockout_cost']:,.0f}",
        "-" * 56,
        f"Cost reduction on {cmp['n_test_days']}-day window : "
        f"${cmp['test_window_saving']:,.0f}  ({cmp['pct_reduction']:.1f}%)",
        f"Annualized (demo {cmp['demo_store_count']} stores)  : "
        f"${cmp['annualized_saving_demo']:,.0f}",
        f"Annualized (scaled to {cmp['chain_store_count']} stores): "
        f"${cmp['annualized_saving_chain']:,.0f}",
    ]
    return "\n".join(lines)
