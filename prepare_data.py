import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
KEY = ["Dist Code", "Year"]
METADATA = [*KEY, "State Code", "State Name", "Dist Name"]
TARGET = "target_rice_yield"
RICE_COLUMNS = {
    "RICE AREA (1000 ha)": "crop_prev_year_rice_area",
    "RICE PRODUCTION (1000 tons)": "crop_prev_year_rice_production",
    "RICE YIELD (Kg per ha)": "crop_prev_year_rice_yield",
}
CLIMATE = {
    "Environment_Precipitation.csv": ("annual_precipitation", "sum"),
    "Environment_Evapotranspiration.csv": ("annual_evapotranspiration", "sum"),
    "Environment_Temperature Maximum.csv": ("mean_monthly_max_temperature", "mean"),
    "Environment_Temperature Minimum.csv": ("mean_monthly_min_temperature", "mean"),
}
SOURCES = {
    "Inputs_Fertilizer Consumption.csv": "fertilizer",
    "Irrigation_Sourcewise Irrigated Area.csv": "irrigation",
    "Prices_Farm Harvest Prices.csv": "price",
}


def lag_one_year(frame):
    return frame.assign(Year=frame["Year"] + 1)


def prepare_data(raw_dir, manifest):
    features = manifest["Feature"].tolist()
    crops = pd.read_csv(raw_dir / "Crops_Area Production Yield.csv")
    yield_column = "RICE YIELD (Kg per ha)"
    valid = crops[list(RICE_COLUMNS)].gt(0).all(axis=1)
    data = crops.loc[
        valid & crops["Year"].gt(crops["Year"].min()),
        [*METADATA, yield_column],
    ].rename(columns={yield_column: TARGET})
    history = crops[KEY + list(RICE_COLUMNS)].rename(columns=RICE_COLUMNS)
    history[list(RICE_COLUMNS.values())] = history[list(RICE_COLUMNS.values())].replace(-1, np.nan)
    inputs = [history]

    for filename, (name, aggregate) in CLIMATE.items():
        source = pd.read_csv(raw_dir / filename)
        monthly = source.drop(columns=METADATA).replace(-1, np.nan)
        if monthly.shape[1] != 12:
            raise ValueError(f"{filename}: expected 12 monthly fields.")
        annual = monthly.sum(axis=1, min_count=12) if aggregate == "sum" else monthly.mean(axis=1)
        inputs.append(source[KEY].assign(
            **{f"climate_prev_year_{name}": annual.where(monthly.notna().all(axis=1))}
        ))

    for filename, family in SOURCES.items():
        prefix = f"{family}_prev_year_"
        rename = {name.removeprefix(prefix): name for name in features if name.startswith(prefix)}
        source = pd.read_csv(raw_dir / filename, usecols=KEY + list(rename))
        source[list(rename)] = source[list(rename)].replace(-1, np.nan)
        inputs.append(source.rename(columns=rename))

    for source in inputs:
        data = data.merge(lag_one_year(source), on=KEY, how="left", validate="one_to_one")
    return data[[*METADATA, TARGET, *features]]


def main():
    parser = argparse.ArgumentParser(description="Build the rice yield training table.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "partioned")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    manifest = pd.read_csv(ROOT / "feature_manifest.csv")
    data = prepare_data(args.raw_dir, manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir / "agroyield_selected.csv", index=False)
    manifest.to_csv(args.output_dir / "agroyield_feature_manifest.csv", index=False)
    print(f"Prepared {len(data):,} district-year records and {len(manifest)} features.")


if __name__ == "__main__":
    main()
