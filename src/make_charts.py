"""README charts: sales trend, weekly pattern and actual vs forecast.

Run after `python -m src.train` (it needs reports/last_fold_predictions.csv).
Usage:  python -m src.make_charts
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import build_panel, load_raw

ROOT = Path(__file__).resolve().parents[1]
IMAGES, REPORTS = ROOT / "images", ROOT / "reports"
BLUE, ORANGE, GREY = "#1f4e8c", "#e67e22", "#9aa5b1"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def main() -> None:
    IMAGES.mkdir(exist_ok=True)
    df = build_panel(load_raw())
    train = df[df["is_test"] == 0]

    # 1. trend + weekday pattern
    daily = train.groupby("date")["sales"].sum()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    a1.plot(daily.index, daily.rolling(28).mean() / 1e3, color=BLUE, lw=2)
    a1.set_title("Total daily sales, 28-day moving average (thousand units)", loc="left", fontweight="bold")
    wd = train.assign(d=train["date"].dt.day_name()).groupby("d")["sales"].mean()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wd = wd.reindex(order) / wd.mean() * 100 - 100
    a2.bar([d[:3] for d in order], wd, color=[ORANGE if v > 0 else GREY for v in wd])
    a2.axhline(0, color="#333", lw=0.8)
    a2.set_title("Sales vs weekly average (%)", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(IMAGES / "sales_overview.png", dpi=140); plt.close(fig)

    # 2. actual vs forecast, last validation window
    p = pd.read_csv(REPORTS / "last_fold_predictions.csv", parse_dates=["date"])
    tot = p.groupby("date")[["sales", "baseline", "lightgbm"]].sum() / 1e3
    fam = p[(p["store_nbr"] == 44) & (p["family"] == "GROCERY I")].set_index("date")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, d, title in [(a1, tot, "All stores, all families (thousand units)"),
                         (a2, fam[["sales", "baseline", "lightgbm"]], "Store 44 · GROCERY I (units)")]:
        ax.plot(d.index, d["sales"], color="#222", lw=2, label="actual")
        ax.plot(d.index, d["lightgbm"], color=BLUE, lw=2, ls="--", label="LightGBM")
        ax.plot(d.index, d["baseline"], color=GREY, lw=1.5, ls=":", label="baseline")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    a1.legend(frameon=False)
    fig.suptitle("Forecast vs actual: last validation window (16 days, never seen in training)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(IMAGES / "forecast_example.png", dpi=140); plt.close(fig)
    print("Charts saved to", IMAGES)


if __name__ == "__main__":
    main()
