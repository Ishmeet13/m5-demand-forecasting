"""
Central configuration for the Enterprise Retail Demand Forecasting platform.

Everything tunable lives here: paths, the forecast horizon, the feature
windows, and — importantly — the business cost assumptions that turn a
forecast-accuracy number into a dollar figure. Keeping the cost model
explicit and in one place is what lets the project speak to a business
audience rather than only a data-science one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
REPORTS_DIR = os.path.join(ROOT, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    os.makedirs(_d, exist_ok=True)

# Real M5 files (drop these in data/raw/ to run on the real dataset)
M5_FILES = {
    "calendar": os.path.join(DATA_RAW, "calendar.csv"),
    "sales": os.path.join(DATA_RAW, "sales_train_validation.csv"),
    "prices": os.path.join(DATA_RAW, "sell_prices.csv"),
}

RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# Forecasting setup
# --------------------------------------------------------------------------- #
HORIZON = 28                 # M5 forecasts 28 days ahead
N_CV_SPLITS = 3              # TimeSeriesSplit folds for backtesting
LAG_DAYS = [7, 14, 28]       # autoregressive lags
ROLLING_WINDOWS = [7, 14, 28]
TARGET = "sales"

# --------------------------------------------------------------------------- #
# Business cost model
# --------------------------------------------------------------------------- #
# These are the assumptions that translate units of forecast error into money.
# They are intentionally conservative and fully documented so the dollar impact
# is defensible in an interview. Override via environment or edit directly.
@dataclass
class BusinessConfig:
    # Average gross margin on a unit (fraction of selling price kept as profit).
    gross_margin_rate: float = 0.30
    # Annual holding cost as a fraction of unit cost (storage, capital, spoilage).
    annual_holding_rate: float = 0.25
    # Cost of goods as a fraction of selling price.
    cogs_rate: float = 0.70
    # Extra penalty multiplier on a stockout beyond lost margin
    # (captures customer goodwill / substitution loss).
    stockout_goodwill_multiplier: float = 1.5
    # Scale-up assumptions for the annualized headline number.
    # The M5 demo covers 10 stores; a mid-size grocery chain runs far more.
    chain_store_count: int = 500
    demo_store_count: int = 10

    @property
    def daily_holding_rate(self) -> float:
        return self.annual_holding_rate / 365.0


BUSINESS = BusinessConfig()

# --------------------------------------------------------------------------- #
# Synthetic data generator (used when real M5 files are absent)
# --------------------------------------------------------------------------- #
@dataclass
class SyntheticConfig:
    n_items: int = 60
    n_stores: int = 10
    n_days: int = 730
    start_date: str = "2014-01-01"
    states: list = field(default_factory=lambda: ["CA", "TX", "WI"])


SYNTHETIC = SyntheticConfig()
