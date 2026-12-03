# 🛒 Retail Sales Forecasting: Corporación Favorita

[![tests](https://github.com/Gbllgh/retail-sales-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/Gbllgh/retail-sales-forecasting/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

> Forecasting 16 days of daily sales for 54 stores × 33 product families of an Ecuadorian grocery chain, comparing a naive baseline with a LightGBM model under walk-forward validation.

![forecast](images/forecast_example.png)

## 📌 Business Problem
Bad forecasts mean empty shelves (lost sales) or overstock (waste, especially for perishables). The goal is to predict daily unit sales per store and product family 16 days ahead, so replenishment can be planned.

## 📊 Data
[Kaggle: Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) (2013–2017)

| File | Content |
|---|---|
| train.csv | Daily sales and number of items on promotion per store/family |
| test.csv | 16 days to forecast |
| stores.csv | City, state, store type, cluster |
| oil.csv | Daily oil price (Ecuador's economy is oil-dependent) |
| holidays_events.csv | National/regional/local holidays, incl. transferred days |

## 🔍 Approach
1. **EDA** ([notebook](notebooks/01_eda.ipynb)): trend, weekly seasonality, promotion lift, oil price, holidays
2. **Feature engineering** ([features.py](src/features.py)):
   - Lags ≥ 16 days (= forecast horizon) to **avoid data leakage**
   - Rolling means/std, calendar features, paydays (15th and month-end)
   - Promotions, oil price (forward-filled), national holidays
3. **Models** ([train.py](src/train.py)): naive 14-day mean baseline vs LightGBM trained on `log1p(sales)`
4. **Validation**: walk-forward with consecutive 16-day windows (no random split on time series)

## ✅ Results
Walk-forward validation, 3 consecutive 16-day windows (Jun 29 – Aug 15, 2017), 1,782 series each:

| Model | RMSLE (mean ± std) |
|---|---|
| Baseline: 14-day mean | 0.485 ± 0.031 |
| **LightGBM** | **0.399 ± 0.019** |

- LightGBM reduced the error by **18%** against the baseline, and it won in every one of the 3 windows
- At total level the forecast follows the weekly peaks closely. In the last days of the window it overestimates, which is typical when the most recent lags are 16+ days old.
- Most used features (split count): store, product family, oil price, month, day of month, 7-day rolling mean, day of week. The high rank of oil price probably reflects a time trend, not a causal effect (see the EDA notebook).
- A Kaggle submission is generated in `reports/submission.csv`

![overview](images/sales_overview.png)

**EDA highlights** ([notebook](notebooks/01_eda.ipynb)): sales grew 2.2× from 2013 to 2017; Saturday (+21%) and Sunday (+29%) sell well above the weekly average, Thursday is the weakest day (−21%); December is the best month (+26%); stores are closed on 25 December. The level shifts in 2014–2015 are mostly a **recording artefact**: 789 of the 1,782 store–family series have zero sales in all of 2013 (PRODUCE, for example, is practically absent), against only 67 in 2017. This is why the model is trained only on rows with a full year of history (`lag_364` available).

## 🧪 Tests & Reproducibility
- `pytest` runs 11 unit tests on a small **synthetic dataset with the Kaggle schema** (no download needed): feature engineering, leakage guards (every lag ≥ the 16-day horizon), the metric, the baseline and the walk-forward loop.
- GitHub Actions runs the tests on every push ([workflow](.github/workflows/tests.yml)).
- Results above were reproduced from a clean virtual environment with the real data (`python -m src.train --no-submission`). LightGBM uses a fixed seed; small differences (third decimal) can appear across LightGBM versions or CPUs.

```bash
pip install -r requirements-dev.txt
pytest -q
```

## 📁 Project Structure
```
├── data/raw/            # Kaggle CSVs (not versioned)
├── notebooks/01_eda.ipynb
├── src/
│   ├── data.py          # loading and merging
│   ├── features.py      # feature engineering
│   ├── train.py         # validation, final model, submission
│   └── make_charts.py   # README charts
├── reports/             # metrics, feature importance, submission
└── requirements.txt
```

## ▶️ How to Run
```bash
git clone https://github.com/Gbllgh/retail-sales-forecasting.git
cd retail-sales-forecasting
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
unzip data/raw/store-sales-time-series-forecasting.zip -d data/raw
python -m src.train
python -m src.make_charts
```

## 🚀 Next Steps
- Hyperparameter tuning with Optuna
- One model per product family
- Use earthquake (Apr 2016) as an event feature

## 📜 Data License
Data from the Kaggle competition *Store Sales – Time Series Forecasting* (Corporación Favorita). It is **not redistributed** in this repository: download it with the Kaggle CLI after accepting the competition rules. Code is MIT-licensed.

## 👤 Author
**Gustavo Ballogh**: [LinkedIn](https://www.linkedin.com/in/gustavo-ballogh/) · gustavoballogh@gmail.com
