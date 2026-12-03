"""Feature engineering for a 16-day-ahead forecast.

All lag features use a minimum lag of 16 days (the forecast horizon), so the
model never "sees" information that would not be available at prediction time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 16
LAGS = [16, 21, 28, 35, 364]
ROLL_WINDOWS = [7, 14, 28]

CATEGORICAL = ["store_nbr", "family", "city", "state", "type", "cluster"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby(["store_nbr", "family"], sort=False)["sales"]

    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)

    shifted = g.shift(HORIZON)
    key = [df["store_nbr"], df["family"]]
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = shifted.groupby(key).transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = shifted.groupby(key).transform(lambda s: s.rolling(28, min_periods=2).std())

    # calendar
    df["dayofweek"] = df["date"].dt.day_of_week
    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["is_payday"] = ((df["day"] == 15) | df["date"].dt.is_month_end).astype(int)  # public sector paydays

    df["log_promo"] = np.log1p(df["onpromotion"])

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"id", "date", "sales", "is_test"}
    return [c for c in df.columns if c not in exclude]
