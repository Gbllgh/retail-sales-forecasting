"""Train and evaluate forecasting models with walk-forward validation.

Usage:
    python -m src.train                # validation + Kaggle submission
    python -m src.train --folds 3      # number of 16-day validation windows
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import build_panel, load_raw
from src.features import HORIZON, add_features, feature_columns

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def rmsle(y_true, y_pred) -> float:
    y_pred = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def baseline_last_14_mean(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    """Naive baseline: average of the last 14 days per store/family, by weekday-agnostic mean."""
    last = train[train["date"] > train["date"].max() - pd.Timedelta(days=14)]
    means = last.groupby(["store_nbr", "family"], observed=True)["sales"].mean().rename("pred")
    return valid.join(means, on=["store_nbr", "family"])["pred"].fillna(0).to_numpy()


LGB_PARAMS = dict(
    objective="regression",
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    n_estimators=600,
    verbose=-1,
)


def fit_lgb(train: pd.DataFrame, feats: list[str]) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(train[feats], np.log1p(train["sales"]))
    return model


def predict_lgb(model, df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return np.clip(np.expm1(model.predict(df[feats])), 0, None)


def walk_forward(df: pd.DataFrame, feats: list[str], folds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate on `folds` consecutive 16-day windows ending at the last training day."""
    hist = df[df["is_test"] == 0]
    last_day = hist["date"].max()
    rows = []
    for k in range(folds, 0, -1):
        valid_start = last_day - pd.Timedelta(days=HORIZON * k - 1)
        valid_end = valid_start + pd.Timedelta(days=HORIZON - 1)
        tr = hist[(hist["date"] < valid_start) & hist["lag_364"].notna()]
        va = hist[(hist["date"] >= valid_start) & (hist["date"] <= valid_end)]

        base = baseline_last_14_mean(hist[hist["date"] < valid_start], va)
        model = fit_lgb(tr, feats)
        pred = predict_lgb(model, va, feats)

        rows += [
            {"fold": f"{valid_start.date()}→{valid_end.date()}", "model": "Baseline (14-day mean)",
             "rmsle": rmsle(va["sales"], base)},
            {"fold": f"{valid_start.date()}→{valid_end.date()}", "model": "LightGBM",
             "rmsle": rmsle(va["sales"], pred)},
        ]
        print(rows[-2], rows[-1], sep="\n")
    # last window's predictions, kept for the actual-vs-forecast chart
    last_fold = va[["date", "store_nbr", "family", "sales"]].assign(baseline=base, lightgbm=pred)
    return pd.DataFrame(rows), last_fold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--no-submission", action="store_true")
    args = ap.parse_args()

    REPORTS.mkdir(exist_ok=True)
    df = add_features(build_panel(load_raw()))
    feats = feature_columns(df)

    results, last_fold = walk_forward(df, feats, args.folds)
    last_fold.to_csv(REPORTS / "last_fold_predictions.csv", index=False)
    summary = results.groupby("model")["rmsle"].agg(["mean", "std"]).round(4)
    results.to_csv(REPORTS / "validation_folds.csv", index=False)
    summary.to_csv(REPORTS / "validation_summary.csv")
    print("\nValidation summary (RMSLE):\n", summary)

    # feature importance + final model on all history
    hist = df[(df["is_test"] == 0) & df["lag_364"].notna()]
    model = fit_lgb(hist, feats)
    imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
    imp.to_csv(REPORTS / "feature_importance.csv", header=["importance"])

    if not args.no_submission:
        test = df[df["is_test"] == 1]
        sub = pd.DataFrame({"id": test["id"].astype(int), "sales": predict_lgb(model, test, feats)})
        sub.to_csv(REPORTS / "submission.csv", index=False)
        print(f"Kaggle submission saved to {REPORTS / 'submission.csv'}")


if __name__ == "__main__":
    main()
