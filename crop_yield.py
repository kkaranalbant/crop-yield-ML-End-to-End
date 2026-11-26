import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "models" / "comparison"
MODEL_PATH = OUTPUT_DIR / "selected_model.joblib"
TARGET = "target_rice_yield"
LAG = "crop_prev_year_rice_yield"
KEY = ["Dist Code", "Year"]
SEED = 42
BASELINE = "Persistence"
FOLDS = [(2004, 2006), (2007, 2009), (2010, 2011), (2012, 2013)]
VALIDATION = (2014, 2016)
TEST = (2017, 2019)


def load_data():
    data = pd.read_csv(DATA_DIR / "agroyield_selected.csv")
    features = pd.read_csv(DATA_DIR / "agroyield_feature_manifest.csv")["Feature"].tolist()
    if len(set(features)) != len(features) or TARGET in features:
        raise ValueError("Özellik listesinde tekrar veya hedef sütunu var.")
    if data[KEY].isna().any().any() or data.duplicated(KEY).any():
        raise ValueError("İlçe ve yıl anahtarları dolu ve benzersiz olmalı.")
    data[features] = data[features].replace([np.inf, -np.inf], np.nan)
    return data.sort_values(["Year", "Dist Code"]), features


def candidate_models():
    return {
        "Ridge": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestRegressor(
                n_estimators=300, max_features=0.7, min_samples_leaf=3,
                random_state=SEED, n_jobs=4,
            ),
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, max_leaf_nodes=31, learning_rate=0.05,
            early_stopping=False, random_state=SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            objective="reg:squarederror", tree_method="hist",
            random_state=SEED, n_jobs=4,
        ),
    }


def evaluate_period(data, features, candidates, period):
    start, end = period
    train = data.loc[data["Year"].between(1991, start - 1)]
    evaluation = data.loc[data["Year"].between(start, end)]
    if train.empty or set(evaluation["Year"]) != set(range(start, end + 1)):
        raise ValueError(f"{start}-{end} dönemi için veri eksik.")

    result = evaluation[KEY + ["Dist Name", TARGET, LAG]].copy()
    result[BASELINE] = result[LAG].fillna(train[TARGET].median())

    fitted = {}
    for name, estimator in candidates.items():
        print(f"{start}-{end} | {name}", flush=True)
        fitted[name] = clone(estimator).fit(train[features], train[TARGET])
        result[name] = fitted[name].predict(evaluation[features])
    return result, fitted


def metric_table(predictions, model_names):
    actual = predictions[TARGET]
    return pd.DataFrame([
        {
            "model": name,
            "records": len(actual),
            "mae": mean_absolute_error(actual, predictions[name]),
            "rmse": root_mean_squared_error(actual, predictions[name]),
            "r2": r2_score(actual, predictions[name]),
        }
        for name in model_names
    ]).sort_values(["mae", "model"], ignore_index=True)


def benchmark(tracking_uri=None):
    data, features = load_data()
    candidates = candidate_models()
    names = [BASELINE, *candidates]
    fold_predictions = []
    fold_metrics = []
    with threadpool_limits(limits=4):
        for start, end in FOLDS:
            predictions, _ = evaluate_period(data, features, candidates, (start, end))
            fold_predictions.append(predictions)
            fold_metrics.append(metric_table(predictions, names).assign(period=f"{start}-{end}"))
        pooled = metric_table(pd.concat(fold_predictions), names)
        selected = pooled.loc[pooled["model"].isin(candidates), "model"].iat[0]
        print(f"Temporal CV selection: {selected}", flush=True)

        validation, _ = evaluate_period(data, features, candidates, VALIDATION)
        test, fitted = evaluate_period(data, features, candidates, TEST)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    by_year = [
        metric_table(rows, names).assign(year=year)
        for year, rows in test.groupby("Year")
    ]
    test_metrics = metric_table(test, names)
    test_common = metric_table(test.loc[test[LAG].notna()], names)
    tables = {
        "cv_metrics.csv": pooled,
        "cv_folds.csv": pd.concat(fold_metrics, ignore_index=True),
        "validation_metrics.csv": metric_table(validation, names),
        "test_metrics.csv": test_metrics,
        "test_common_metrics.csv": test_common,
        "test_by_year.csv": pd.concat(by_year, ignore_index=True),
        "test_predictions.csv": test,
    }
    for filename, table in tables.items():
        table.to_csv(OUTPUT_DIR / filename, index=False)

    joblib.dump(
        {"name": selected, "pipeline": fitted[selected], "features": features},
        MODEL_PATH,
        compress=3,
    )
    if tracking_uri:
        from tracking import log_benchmark

        log_benchmark(tracking_uri, tables, candidates, selected, MODEL_PATH)
    print("\nPooled temporal CV\n" + pooled.round(4).to_string(index=False))
    print("\nTest 2017-2019\n" + test_metrics.round(4).to_string(index=False))
    print(f"\nOutput: {OUTPUT_DIR}")


def predict(args, parser):
    if not MODEL_PATH.is_file():
        parser.error("Önce 'python crop_yield.py benchmark' komutunu çalıştırın.")
    try:
        district = args.district
        year = args.year
        if district is None:
            district = int(input("İlçe kodu (ör. 1): "))
        if year is None:
            year = int(input("Tahmin yılı (2017-2019): "))
    except (ValueError, EOFError):
        parser.error("İlçe kodu ve yıl için tam sayı girin.")
    if not TEST[0] <= year <= TEST[1]:
        parser.error("Geçmiş veri demosu için 2017-2019 arasında bir yıl girin.")

    data, _ = load_data()
    row = data.loc[(data["Dist Code"] == district) & (data["Year"] == year)]
    if row.empty:
        parser.error("Bu ilçe ve yıl için veri setinde kayıt bulunamadı.")
    artifact = joblib.load(MODEL_PATH)
    with threadpool_limits(limits=4):
        prediction = artifact["pipeline"].predict(row[artifact["features"]])[0]
    district_name = row["Dist Name"].iat[0]
    print(f"{district_name} (ilçe {district}), {year} için tahmini pirinç verimi "
          f"{prediction:,.1f} kg/ha. Model: {artifact['name']}.")


def main():
    parser = argparse.ArgumentParser(description="Crop Yield model karşılaştırması ve tahmin demosu")
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark_parser = commands.add_parser("benchmark", help="Modelleri eğit ve karşılaştır.")
    benchmark_parser.add_argument("--tracking-uri", help="MLflow tracking server URL")
    predict_parser = commands.add_parser("predict", help="Geçmiş bir ilçe-yıl için tahmin üret.")
    predict_parser.add_argument("--district", type=int, help="Dist Code sütunundaki ilçe kodu")
    predict_parser.add_argument("--year", type=int, help="Tahmin yılı (2017-2019)")
    args = parser.parse_args()
    if args.command == "benchmark":
        benchmark(args.tracking_uri)
    else:
        predict(args, predict_parser)


if __name__ == "__main__":
    main()
