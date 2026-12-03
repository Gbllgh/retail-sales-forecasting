import numpy as np
import pandas as pd
import pytest

from src.data import build_panel, load_raw
from src.features import HORIZON, LAGS, ROLL_WINDOWS, add_features, feature_columns
from src.train import baseline_last_14_mean, rmsle, walk_forward


@pytest.fixture(scope="module")
def panel(raw_dir):
    return build_panel(load_raw(raw_dir))


@pytest.fixture(scope="module")
def features(panel):
    return add_features(panel)


def test_missing_files_give_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle competitions download"):
        load_raw(tmp_path)


def test_panel_contains_train_and_test(panel):
    assert set(panel["is_test"]) == {0, 1}
    assert panel.loc[panel.is_test == 1, "sales"].isna().all()


def test_oil_has_no_gaps_after_forward_fill(panel):
    assert panel["dcoilwtico"].notna().all()


def test_only_non_transferred_national_holidays_are_flagged(panel):
    flagged = set(panel.loc[panel.is_national_holiday == 1, "date"].dt.strftime("%Y-%m-%d"))
    assert flagged == {"2016-01-01", "2016-12-25"}  # 2017-01-01 was transferred


def test_no_feature_uses_information_inside_the_forecast_horizon():
    assert min(LAGS) >= HORIZON


def test_lag_is_shifted_within_each_series(features):
    g = features[(features.store_nbr == 1) & (features.family == "GROCERY I")].reset_index(drop=True)
    assert g.loc[100, "lag_16"] == pytest.approx(g.loc[100 - 16, "sales"])


def test_rolling_means_start_after_the_horizon(features):
    g = features[(features.store_nbr == 2) & (features.family == "BEVERAGES")].reset_index(drop=True)
    expected = g.loc[200 - 16 - 6:200 - 16, "sales"].mean()  # 7-day window ending 16 days before
    assert g.loc[200, f"roll_mean_{ROLL_WINDOWS[0]}"] == pytest.approx(expected)


def test_target_and_ids_are_not_features(features):
    feats = feature_columns(features)
    assert not {"sales", "id", "date", "is_test"} & set(feats)


def test_rmsle():
    assert rmsle(np.array([0, 1, 2]), np.array([0, 1, 2])) == 0
    assert rmsle(np.array([1.0]), np.array([-5.0])) == pytest.approx(np.log(2))  # negatives clipped to 0


def test_baseline_uses_last_14_days(features):
    hist = features[features.is_test == 0]
    cut = hist["date"].max() - pd.Timedelta(days=15)
    pred = baseline_last_14_mean(hist[hist.date <= cut], hist[hist.date > cut])
    assert len(pred) == (hist.date > cut).sum() and np.isfinite(pred).all()


def test_walk_forward_beats_nothing_and_returns_both_models(features):
    res, last_fold = walk_forward(features, feature_columns(features), folds=1)
    assert len(last_fold) == 16 * 4  # 16 days x 4 series
    assert set(res["model"]) == {"Baseline (14-day mean)", "LightGBM"}
    assert (res["rmsle"] >= 0).all()
