"""
Load the M5 raw files. If they aren't present in data/raw/, transparently
generate a synthetic dataset with the same schema so nothing downstream
has to change.
"""
from __future__ import annotations

import os

import pandas as pd

from src import config
from src import make_synthetic_data


def _real_files_present() -> bool:
    return all(os.path.exists(p) for p in config.M5_FILES.values())


def load_raw(force_synthetic: bool = False) -> dict:
    """Return {'calendar', 'sales', 'prices'} as DataFrames."""
    if not force_synthetic and _real_files_present():
        print("[load_data] Found real M5 files in data/raw/ — using them.")
        return {
            "calendar": pd.read_csv(config.M5_FILES["calendar"]),
            "sales": pd.read_csv(config.M5_FILES["sales"]),
            "prices": pd.read_csv(config.M5_FILES["prices"]),
        }
    print("[load_data] Real M5 files not found — generating synthetic dataset.")
    return make_synthetic_data.generate_and_save()


if __name__ == "__main__":
    d = load_raw()
    for k, v in d.items():
        print(f"{k:9s}: {v.shape}")
