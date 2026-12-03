"""Tiny synthetic dataset with the exact schema of the Kaggle competition files.

Lets the tests (and CI) run without downloading the real data.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-06-01", "2017-08-15")
    test_dates = pd.date_range("2017-08-16", "2017-08-31")
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Guayaquil"], "state": ["Pichincha", "Guayas"],
                           "type": ["A", "B"], "cluster": [1, 2]})
    fams = ["GROCERY I", "BEVERAGES"]

    rows, i = [], 0
    for s in stores.store_nbr:
        for f in fams:
            base = rng.uniform(50, 300)
            for d in dates:
                weekend = 1.3 if d.day_of_week >= 5 else 1.0
                rows.append((i, d.date(), s, f, max(0.0, base * weekend + rng.normal(0, 10)), int(rng.poisson(2))))
                i += 1
    pd.DataFrame(rows, columns=["id", "date", "store_nbr", "family", "sales", "onpromotion"]).to_csv(out / "train.csv", index=False)

    trows = [(i + k, d.date(), s, f, 1) for k, (s, f, d) in enumerate(
        (s, f, d) for s in stores.store_nbr for f in fams for d in test_dates)]
    pd.DataFrame(trows, columns=["id", "date", "store_nbr", "family", "onpromotion"]).to_csv(out / "test.csv", index=False)

    stores.to_csv(out / "stores.csv", index=False)
    business = dates[dates.day_of_week < 5]
    oil = np.where(rng.random(len(business)) < 0.05, np.nan, 50 + rng.normal(0, 2, len(business)))
    pd.DataFrame({"date": business.date, "dcoilwtico": oil}).to_csv(out / "oil.csv", index=False)
    pd.DataFrame({"date": ["2016-01-01", "2016-12-25", "2017-01-01"], "type": ["Holiday"] * 3,
                  "locale": ["National"] * 3, "locale_name": ["Ecuador"] * 3, "description": ["x"] * 3,
                  "transferred": [False, False, True]}).to_csv(out / "holidays_events.csv", index=False)
    pd.DataFrame({"date": dates.date, "store_nbr": 1, "transactions": 1000}).to_csv(out / "transactions.csv", index=False)
    return out
