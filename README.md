# Spacecraft Telemetry Anomaly Detection

> **Status: work in progress** – started December 2026. Current stage: exploratory data analysis → baseline methods.

Detecting anomalies in real spacecraft telemetry from NASA's **SMAP** and **MSL** (Curiosity rover) missions, with a planned extension to the **ESA Anomaly Detection Benchmark (ESA-ADB)**.

## Why it matters

Spacecraft send thousands of telemetry channels to the ground. Operators must spot abnormal behaviour quickly, but every false alarm costs their time. The goal of this project is to compare simple statistical methods with machine-learning models and evaluate them the way operators would: **per anomaly event, not per data point**.

## Data

- **NASA SMAP/MSL** – real telemetry with labelled anomalies (Hundman et al., 2018), distributed on [Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl).
- **ESA-ADB** (planned) – large, annotated telemetry from ESA missions ([paper](https://arxiv.org/abs/2406.17826), [code](https://github.com/kplabs-pl/esa-adb)).

## Progress

- [x] Reproducible setup: `uv` environment, data preparation script, data loading module
- [x] Exploratory data analysis – [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)
- [ ] Baselines: rolling z-score, Isolation Forest
- [ ] Event-wise evaluation (precision / recall / F1 per anomaly)
- [ ] Sequence model (LSTM forecasting)
- [ ] Transfer to ESA-ADB

## Key findings so far

- Anomalous points make up only a small share of the test data, so accuracy is not a meaningful metric.
- ...

## How to run

```bash
# 1. Install dependencies (requires uv: https://docs.astral.sh/uv/)
uv sync

# 2. Download the ZIP from the Kaggle page above into data/raw/, then:
uv run python scripts/download_data.py

# 3. Open the notebooks
uv run jupyter lab
```

## Project structure

```
├── data/            # not tracked – created by the download script
├── notebooks/       # analysis notebooks
├── scripts/         # data download / preparation
├── src/             # reusable code (data loading, models, evaluation)
└── tests/
```

## Author

Jędrzej Dziewiatowski – Applied Mathematics (Data Analysis), Gdańsk University of Technology
[LinkedIn](https://www.linkedin.com/checkpoint/challengesV2/AQFnz8QN8sGP-AAAAaJ1ZdLNW__Q3QB2jsHoYWedgZKGctxZKioczy3L2IKA7C9CtcCw5ANwhj-htVXCpFECG9JgaWExaEhBsQ?ut=3TjHlAcRC04sA1) · jrdziewiatowski@gmail.com
