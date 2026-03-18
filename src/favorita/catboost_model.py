from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from favorita.data import load_processed_frame
from favorita.features import (
    add_historical_features,
    apply_fallback_predictions,
    build_catboost_training_frame,
    build_inference_frame,
    catboost_feature_columns,
    fallback_reference,
    save_fallback_reference,
)
from favorita.metrics import metric_frame
from favorita.paths import ensure_directories
from favorita.validation import build_folds


def _fit_model(train_frame: pd.DataFrame, config: dict):
    try:
        from catboost import CatBoostRegressor, Pool
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "catboost is required for train-catboost. Install requirements.txt first."
        ) from exc

    feature_cols, categorical_cols = catboost_feature_columns(config)
    model_frame = _prepare_model_frame(train_frame[feature_cols].copy(), categorical_cols)
    target = train_frame["target"].astype(float)
    model = CatBoostRegressor(
        loss_function="RMSE",
        eval_metric="RMSE",
        iterations=400,
        learning_rate=0.05,
        depth=8,
        random_seed=int(config["seed"]),
        allow_writing_files=False,
        verbose=False,
    )
    pool = Pool(model_frame, label=target, cat_features=categorical_cols)
    model.fit(pool)
    return model, feature_cols, categorical_cols


def _prepare_model_frame(frame: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    prepared = frame.copy()
    for col in categorical_cols:
        prepared[col] = prepared[col].fillna("unknown").astype(str)
    return prepared


def run_catboost(config: dict, run_final: bool = True) -> dict[str, Path]:
    panel = load_processed_frame(config, "panel")
    future = load_processed_frame(config, "future")
    featured_panel = add_historical_features(panel, config)
    folds = build_folds(config)

    metrics_dir = Path(config["paths"]["metrics_dir"])
    model_dir = Path(config["paths"]["models_dir"]) / "catboost"
    ensure_directories(metrics_dir, model_dir)

    metrics_parts: list[pd.DataFrame] = []
    cv_parts: list[pd.DataFrame] = []
    feature_cols: list[str] = []
    categorical_cols: list[str] = []

    for fold in folds:
        train_panel = panel.loc[panel["ds"] <= fold.train_end].copy()
        fallback_dir = model_dir / fold.fold_id / "fallback"
        ensure_directories(fallback_dir)
        fallback_ref = fallback_reference(train_panel)
        save_fallback_reference(fallback_ref, fallback_dir)

        train_frame = build_catboost_training_frame(featured_panel, fold=fold, config=config)
        model, feature_cols, categorical_cols = _fit_model(train_frame, config=config)
        valid_future = panel.loc[
            (panel["ds"] >= fold.valid_start) & (panel["ds"] <= fold.valid_end)
        ].copy()
        valid_frame = build_inference_frame(
            featured_panel=featured_panel,
            future_frame=valid_future,
            cutoff=fold.train_end,
            horizon=fold.horizon,
            config=config,
        )
        pred_raw = np.expm1(
            model.predict(_prepare_model_frame(valid_frame[feature_cols].copy(), categorical_cols))
        )
        pred = apply_fallback_predictions(valid_frame, pred_raw, fallback_ref)
        fold_predictions = valid_frame[
            ["unique_id", "target_ds", "horizon", "perishable", "future_dow"]
        ].copy()
        fold_predictions["prediction"] = pred
        actual = valid_future.rename(columns={"ds": "target_ds", "y": "actual_y"})[
            ["unique_id", "target_ds", "actual_y"]
        ]
        fold_predictions = fold_predictions.merge(actual, on=["unique_id", "target_ds"], how="left")
        fold_predictions["fold_id"] = fold.fold_id
        cv_parts.append(fold_predictions)
        metrics_parts.append(
            metric_frame(
                model_name="CatBoost",
                fold_id=fold.fold_id,
                y_true=fold_predictions["actual_y"],
                y_pred=fold_predictions["prediction"],
                perishable=fold_predictions["perishable"],
            )
        )
        model.save_model(str(model_dir / fold.fold_id / "model.cbm"))

    cv_predictions = pd.concat(cv_parts, ignore_index=True)
    metrics = pd.concat(metrics_parts, ignore_index=True)
    cv_predictions_path = model_dir / "cv_predictions.parquet"
    metrics_path = metrics_dir / "catboost_metrics.csv"
    cv_predictions.to_parquet(cv_predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)

    outputs: dict[str, Path] = {"metrics": metrics_path, "cv_predictions": cv_predictions_path}

    if run_final:
        final_cutoff = pd.Timestamp(config["history_end"])
        fallback_ref = fallback_reference(panel)
        save_fallback_reference(fallback_ref, model_dir / "final_fallback")
        full_train = build_catboost_training_frame(
            featured_panel,
            fold=build_folds(
                {
                    **config,
                    "folds": [
                        {
                            "id": "final",
                            "train_end": config["history_end"],
                            "valid_start": pd.Timestamp(config["history_end"]) + pd.Timedelta(days=1),
                            "valid_end": pd.Timestamp(config["history_end"]) + pd.Timedelta(days=int(config["forecast_horizon"])),
                        }
                    ],
                }
            )[0],
            config=config,
        )
        model, feature_cols, categorical_cols = _fit_model(full_train, config=config)
        inference = build_inference_frame(
            featured_panel=featured_panel,
            future_frame=future,
            cutoff=final_cutoff,
            horizon=int(config["forecast_horizon"]),
            config=config,
        )
        pred_raw = np.expm1(
            model.predict(_prepare_model_frame(inference[feature_cols].copy(), categorical_cols))
        )
        pred = apply_fallback_predictions(inference, pred_raw, fallback_ref)
        final_predictions = inference[["unique_id", "target_ds", "horizon", "id"]].copy()
        final_predictions["prediction"] = pred
        final_predictions_path = model_dir / "final_predictions.parquet"
        final_predictions.to_parquet(final_predictions_path, index=False)
        model.save_model(str(model_dir / "final_model.cbm"))
        metadata = {
            "feature_columns": feature_cols,
            "categorical_columns": categorical_cols,
            "forecast_horizon": int(config["forecast_horizon"]),
        }
        (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        outputs["final_predictions"] = final_predictions_path

    return outputs
