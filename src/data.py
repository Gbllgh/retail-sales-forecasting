"""Load and merge the raw Kaggle files for the Favorita Store Sales competition."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Read every CSV of the competition into a dict of DataFrames."""
    files = {
        "train": "train.csv",
        "test": "test.csv",
        "stores": "stores.csv",
        "oil": "oil.csv",
        "holidays": "holidays_events.csv",
        "transactions": "transactions.csv",
    }
    missing = [f for f in files.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files in {raw_dir}: {missing}. "
            "Download them with: kaggle competitions download -c store-sales-time-series-forecasting"
        )
    dfs = {k: pd.read_csv(raw_dir / v) for k, v in files.items()}
    for name in ("train", "test", "oil", "holidays", "transactions"):
        dfs[name]["date"] = pd.to_datetime(dfs[name]["date"])
    return dfs


def national_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    """Days that are effectively national holidays (transferred ones excluded)."""
    h = holidays[(holidays["locale"] == "National") & (~holidays["transferred"].astype(bool))]
    h = h[h["type"] != "Work Day"]
    return h[["date"]].drop_duplicates().assign(is_national_holiday=1)


def build_panel(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate train + test into one panel and attach store, oil and holiday info."""
    train = dfs["train"].assign(is_test=0)
    test = dfs["test"].assign(is_test=1, sales=float("nan"))
    df = pd.concat([train, test], ignore_index=True)

    df = df.merge(dfs["stores"], on="store_nbr", how="left")

    # oil has gaps (weekends/holidays): reindex to all days and forward-fill
    oil = dfs["oil"].set_index("date").reindex(
        pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    )
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill()
    oil = oil.rename_axis("date").reset_index()
    df = df.merge(oil, on="date", how="left")

    df = df.merge(national_holidays(dfs["holidays"]), on="date", how="left")
    df["is_national_holiday"] = df["is_national_holiday"].fillna(0).astype(int)
    return df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
