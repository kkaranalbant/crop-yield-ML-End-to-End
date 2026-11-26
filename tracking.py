import numpy as np


def log_benchmark(uri, tables, candidates, selected, model_path):
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("crop-yield")
    stages = {
        "cv": "cv_metrics.csv",
        "validation": "validation_metrics.csv",
        "test": "test_metrics.csv",
    }
    names = tables["test_metrics.csv"]["model"]
    for name in names:
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model": name, "selected_by_cv": str(name == selected).lower()})
            if name in candidates:
                params = {
                    key: value
                    for key, value in candidates[name].get_params().items()
                    if isinstance(value, (str, bool, int, float)) and not (
                        isinstance(value, float) and np.isnan(value)
                    )
                }
                mlflow.log_params(params)
            for stage, filename in stages.items():
                row = tables[filename].set_index("model").loc[name]
                mlflow.log_metrics({
                    f"{stage}_{metric}": float(row[metric])
                    for metric in ("mae", "rmse", "r2", "records")
                })
            if name == selected:
                for filename in ("cv_folds.csv", "test_by_year.csv", "test_common_metrics.csv"):
                    mlflow.log_artifact(str(model_path.parent / filename), artifact_path="evaluation")
                mlflow.log_artifact(str(model_path), artifact_path="model")
