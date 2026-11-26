# Crop Yield Forecast

This project predicts annual rice yield for Indian districts from prior-year crop, weather, fertilizer, irrigation, and harvest price data. The target is rice yield in kilograms per hectare. The benchmark asks whether a learned model can improve on carrying forward the district's previous yield.

## Results

| Model | Expanding-window CV MAE | 2017–2019 test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | **343.65** | 372.87 | **508.03** | **0.7276** |
| XGBoost | 365.68 | **371.30** | 513.25 | 0.7220 |
| Histogram Gradient Boosting | 364.82 | 372.74 | 513.62 | 0.7216 |
| Ridge | 370.41 | 387.37 | 538.98 | 0.6934 |
| Previous-year yield | 349.81 | 393.31 | 576.75 | 0.6489 |

MAE and RMSE are in kg/ha. Random Forest was selected by pooled validation MAE before ranking the test results. Its test MAE was 5.2% lower than the previous-year baseline. XGBoost had the lowest test MAE by 1.57 kg/ha. Random Forest had the lowest test RMSE. See the [aggregate results](reports/) for yearly and fold-level metrics.

## Data and evaluation

The local source exports correspond to the [ICRISAT District Level Database](https://www.icrisat.org/public/resources/data/district-level-data). Raw CSVs, the processed training table, and fitted models are local inputs and outputs. To reproduce the recorded scores, use the same source exports and schema. The current public portal may provide different versions.

- 13,725 district-year observations from 1991–2019 and 33 numeric features.
- Features are joined on district code and the prior calendar year. Annual weather aggregates require all 12 months. Source sentinel values are treated as missing.
- Four expanding validation windows end in 2013. A separate check uses 2014–2016, followed by a final fit through 2016 and evaluation on 1,617 records from 2017–2019.
- Where previous-year yield is missing, the baseline uses the median target in its training window. A common-row test with observed prior-year yield covers 1,610 records.
- The test years were also inspected during earlier project development. The scores describe a retrospective comparison. The method assumes prior-year data is available at forecast time and can miss abrupt changes in yield.

## Run locally

Use Python 3.14 and the original source exports. Place the following files in `data/raw/partioned/` or point `--raw-dir` to their folder. Exact names and columns are required.

| Source | Files |
| --- | --- |
| Crop history | `Crops_Area Production Yield.csv` |
| Weather | `Environment_Precipitation.csv`, `Environment_Evapotranspiration.csv`, `Environment_Temperature Maximum.csv`, `Environment_Temperature Minimum.csv` |
| Farm inputs and prices | `Inputs_Fertilizer Consumption.csv`, `Irrigation_Sourcewise Irrigated Area.csv`, `Prices_Farm Harvest Prices.csv` |

```sh
python -m pip install -r requirements.txt
python prepare_data.py
python crop_yield.py benchmark
python crop_yield.py predict --district 1 --year 2019
```

The benchmark writes CSV reports and a model to `models/comparison/`. The prediction command is a historical demo for district-year records from 2017–2019. Run `python crop_yield.py predict` for the interactive prompt.

## Docker and MLflow

With the same raw CSVs under `data/raw/partioned/`, run:

```sh
docker compose up -d --wait tracking
docker compose run --rm --build app prepare_data.py
docker compose run --rm app crop_yield.py benchmark --tracking-uri http://tracking:5000
docker compose run --rm app crop_yield.py predict --district 1 --year 2019
```

Open [MLflow](http://localhost:5000) and select the `crop-yield` experiment. Each run records the model's settings and CV, validation, and test metrics. The selected run also stores the fitted pipeline and evaluation summaries. The local Compose volume keeps runs and artifacts between sessions.

For a local Python client and an existing MLflow endpoint, install `requirements-tracking.txt` and pass its URL to `benchmark --tracking-uri`.
