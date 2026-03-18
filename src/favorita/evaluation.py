from __future__ import annotations

from pathlib import Path

import pandas as pd

from favorita.metrics import metric_frame
from favorita.paths import ensure_directories


def aggregate_metrics(config: dict) -> tuple[pd.DataFrame, Path]:
    metrics_dir = Path(config["paths"]["metrics_dir"])
    ensure_directories(metrics_dir)
    metric_frames = []
    for path in sorted(metrics_dir.glob("*_metrics.csv")):
        metric_frames.append(pd.read_csv(path))
    if not metric_frames:
        raise FileNotFoundError(f"No metric files found in {metrics_dir}")
    metrics = pd.concat(metric_frames, ignore_index=True)
    aggregate = (
        metrics.groupby(["model_name"], as_index=False)["metric_value"]
        .agg(metric_mean="mean", metric_std="std")
        .sort_values("metric_mean")
    )
    aggregate["fold_id"] = "aggregate"
    aggregate["metric_name"] = "weighted_rmsle"
    aggregate = aggregate.rename(columns={"metric_mean": "metric_value"})
    summary = pd.concat(
        [
            metrics[["model_name", "fold_id", "metric_name", "metric_value"]].copy(),
            aggregate[["model_name", "fold_id", "metric_name", "metric_value", "metric_std"]],
        ],
        ignore_index=True,
        sort=False,
    )
    summary_path = metrics_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    return metrics, summary_path


def maybe_build_blend(config: dict) -> dict[str, Path]:
    model_dir = Path(config["paths"]["models_dir"])
    metrics_dir = Path(config["paths"]["metrics_dir"])
    cat_cv = model_dir / "catboost" / "cv_predictions.parquet"
    nhits_cv = model_dir / "nhits" / "cv_predictions.parquet"
    outputs: dict[str, Path] = {}

    if cat_cv.exists() and nhits_cv.exists():
        cat = pd.read_parquet(cat_cv)
        nhits = pd.read_parquet(nhits_cv)
        merged = cat.merge(
            nhits[["unique_id", "target_ds", "prediction", "fold_id"]],
            on=["unique_id", "target_ds", "fold_id"],
            how="inner",
            suffixes=("_cat", "_nhits"),
        )
        merged["prediction"] = 0.6 * merged["prediction_cat"] + 0.4 * merged["prediction_nhits"]
        metrics_parts = []
        for fold_id, frame in merged.groupby("fold_id", sort=False):
            metrics_parts.append(
                metric_frame(
                    model_name="Blend",
                    fold_id=fold_id,
                    y_true=frame["actual_y"],
                    y_pred=frame["prediction"],
                    perishable=frame["perishable"],
                )
            )
        metrics = pd.concat(metrics_parts, ignore_index=True)
        blend_dir = model_dir / "blend"
        ensure_directories(blend_dir)
        cv_path = blend_dir / "cv_predictions.parquet"
        metrics_path = metrics_dir / "blend_metrics.csv"
        merged.to_parquet(cv_path, index=False)
        metrics.to_csv(metrics_path, index=False)
        outputs["cv_predictions"] = cv_path
        outputs["metrics"] = metrics_path

    cat_final = model_dir / "catboost" / "final_predictions.parquet"
    nhits_final = model_dir / "nhits" / "final_predictions.parquet"
    if cat_final.exists() and nhits_final.exists():
        cat = pd.read_parquet(cat_final)
        nhits = pd.read_parquet(nhits_final)
        merged = cat.merge(
            nhits[["id", "prediction"]],
            on="id",
            how="inner",
            suffixes=("_cat", "_nhits"),
        )
        merged["prediction"] = 0.6 * merged["prediction_cat"] + 0.4 * merged["prediction_nhits"]
        blend_dir = model_dir / "blend"
        ensure_directories(blend_dir)
        final_path = blend_dir / "final_predictions.parquet"
        merged.to_parquet(final_path, index=False)
        outputs["final_predictions"] = final_path

    return outputs


def choose_submission_source(config: dict) -> tuple[str, Path]:
    model_dir = Path(config["paths"]["models_dir"])
    metrics, _ = aggregate_metrics(config)
    grouped = metrics.groupby("model_name")["metric_value"].mean().sort_values()
    if grouped.empty:
        raise ValueError("No metrics available for model selection.")

    selected_model = grouped.index[0]
    best_mean = float(grouped.iloc[0])

    if "CatBoost" in grouped.index and float(grouped["CatBoost"]) <= best_mean * 1.01:
        selected_model = "CatBoost"
        best_mean = float(grouped["CatBoost"])

    if "Blend" in grouped.index:
        blend_mean = float(grouped["Blend"])
        best_individual = float(grouped[[name for name in grouped.index if name != "Blend"]].min())
        blend_metrics = metrics[metrics["model_name"] == "Blend"].set_index("fold_id")["metric_value"]
        wins = 0
        for fold_id, value in blend_metrics.items():
            baseline = (
                metrics[(metrics["fold_id"] == fold_id) & (metrics["model_name"].isin(["CatBoost", "NHITS"]))]
                ["metric_value"]
                .min()
            )
            if value < baseline:
                wins += 1
        if blend_mean <= best_individual * 0.99 and wins >= 2:
            selected_model = "Blend"

    path_map = {
        "CatBoost": model_dir / "catboost" / "final_predictions.parquet",
        "NHITS": model_dir / "nhits" / "final_predictions.parquet",
        "Blend": model_dir / "blend" / "final_predictions.parquet",
    }
    selected_path = path_map[selected_model]
    if not selected_path.exists():
        raise FileNotFoundError(f"Selected model predictions not found: {selected_path}")
    return selected_model, selected_path
