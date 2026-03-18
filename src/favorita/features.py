from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from favorita.schemas import FoldSpec


def add_historical_features(panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    feature_cfg = config["features"]
    result = panel.sort_values(["unique_id", "ds"]).copy()
    group = result.groupby("unique_id", sort=False)

    result["history_points"] = group.cumcount() + 1
    result["lag_1"] = result["y"]
    for lag in feature_cfg["lags"]:
        if lag == 1:
            continue
        result[f"lag_{lag}"] = group["y"].shift(lag - 1)

    for window in feature_cfg["rolling_mean"]:
        result[f"rolling_mean_{window}"] = (
            group["y"]
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    for window in feature_cfg["rolling_std"]:
        result[f"rolling_std_{window}"] = (
            group["y"]
            .rolling(window=window, min_periods=2)
            .std()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
        )
    for window in feature_cfg["promo_count"]:
        result[f"promo_count_{window}"] = (
            group["onpromotion"]
            .rolling(window=window, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
        )

    zero_runs = group["y"].transform(_zero_run_length)
    result["zero_run_length"] = zero_runs.astype(int)
    return result


def _zero_run_length(series: pd.Series) -> pd.Series:
    out = []
    streak = 0
    for value in series.fillna(0.0):
        if float(value) == 0.0:
            streak += 1
        else:
            streak = 0
        out.append(streak)
    return pd.Series(out, index=series.index)


def fallback_reference(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base = panel.copy()
    base["dow"] = base["dow"].astype(int)
    ref = {
        "store_family_dow": base.groupby(["store_nbr", "family", "dow"], as_index=False)["y"].median(),
        "family_cluster_dow": base.groupby(["family", "cluster", "dow"], as_index=False)["y"].median(),
        "family_dow": base.groupby(["family", "dow"], as_index=False)["y"].median(),
        "global_dow": base.groupby(["dow"], as_index=False)["y"].median(),
    }
    return ref


def save_fallback_reference(reference: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in reference.items():
        frame.to_parquet(output_dir / f"{name}.parquet", index=False)


def load_fallback_reference(output_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "store_family_dow": pd.read_parquet(output_dir / "store_family_dow.parquet"),
        "family_cluster_dow": pd.read_parquet(output_dir / "family_cluster_dow.parquet"),
        "family_dow": pd.read_parquet(output_dir / "family_dow.parquet"),
        "global_dow": pd.read_parquet(output_dir / "global_dow.parquet"),
    }


def build_catboost_training_frame(featured_panel: pd.DataFrame, fold: FoldSpec, config: dict) -> pd.DataFrame:
    origin_start = pd.Timestamp(config["catboost_origin_start"])
    origin_step = int(config.get("catboost_origin_step_days", 1))
    max_h = int(config["forecast_horizon"])
    base = featured_panel[
        (featured_panel["ds"] >= origin_start) & (featured_panel["ds"] <= fold.train_end)
    ].copy()
    if origin_step > 1:
        offsets = ((base["ds"] - origin_start).dt.days % origin_step) == 0
        base = base[offsets].copy()
    group = base.groupby("unique_id", sort=False)
    frames: list[pd.DataFrame] = []
    for horizon in range(1, max_h + 1):
        frame = base.copy()
        frame["horizon"] = horizon
        frame["target_ds"] = frame["ds"] + pd.to_timedelta(horizon, unit="D")
        frame["target"] = np.log1p(group["y"].shift(-horizon))
        for col in ["onpromotion", "is_holiday", "is_weekend", "dow", "weekofyear", "month", "is_payday", "dow_sin", "dow_cos"]:
            frame[f"future_{col}"] = group[col].shift(-horizon)
        frame = frame[frame["target_ds"] <= fold.train_end]
        frames.append(frame)
    train_frame = pd.concat(frames, ignore_index=True)
    train_frame = train_frame.dropna(subset=["target"])
    return train_frame.reset_index(drop=True)


def build_inference_frame(
    featured_panel: pd.DataFrame,
    future_frame: pd.DataFrame,
    cutoff: pd.Timestamp,
    horizon: int,
    config: dict,
) -> pd.DataFrame:
    current = featured_panel[featured_panel["ds"] == cutoff].copy()
    future = future_frame.copy()
    future = future.sort_values(["unique_id", "ds"])
    if "horizon" not in future.columns:
        future["horizon"] = future.groupby("unique_id").cumcount() + 1
    future = future[future["horizon"] <= horizon]
    if current.empty:
        current = future[
            [
                "unique_id",
                "store_nbr",
                "item_nbr",
                "family",
                "class",
                "perishable",
                "city",
                "state",
                "type",
                "cluster",
                "family_code",
                "class_code",
                "cluster_code",
                "is_cold_start",
            ]
        ].drop_duplicates("unique_id")
        current["ds"] = cutoff
        current["y"] = 0.0
        current["history_points"] = 0
        current["lag_1"] = 0.0
        current["zero_run_length"] = 0
        for lag in config["features"]["lags"]:
            if lag == 1:
                continue
            current[f"lag_{lag}"] = np.nan
        for window in config["features"]["rolling_mean"]:
            current[f"rolling_mean_{window}"] = 0.0
        for window in config["features"]["rolling_std"]:
            current[f"rolling_std_{window}"] = 0.0
        for window in config["features"]["promo_count"]:
            current[f"promo_count_{window}"] = 0.0

    missing_ids = set(future["unique_id"].unique()) - set(current["unique_id"].unique())
    if missing_ids:
        missing = future[future["unique_id"].isin(missing_ids)][
            [
                "unique_id",
                "store_nbr",
                "item_nbr",
                "family",
                "class",
                "perishable",
                "city",
                "state",
                "type",
                "cluster",
                "family_code",
                "class_code",
                "cluster_code",
                "is_cold_start",
            ]
        ].drop_duplicates("unique_id")
        missing["ds"] = cutoff
        missing["y"] = 0.0
        missing["history_points"] = 0
        missing["lag_1"] = 0.0
        missing["zero_run_length"] = 0
        for lag in config["features"]["lags"]:
            if lag == 1:
                continue
            missing[f"lag_{lag}"] = np.nan
        for window in config["features"]["rolling_mean"]:
            missing[f"rolling_mean_{window}"] = 0.0
        for window in config["features"]["rolling_std"]:
            missing[f"rolling_std_{window}"] = 0.0
        for window in config["features"]["promo_count"]:
            missing[f"promo_count_{window}"] = 0.0
        current = pd.concat([current, missing], ignore_index=True)

    frames: list[pd.DataFrame] = []
    for step in range(1, horizon + 1):
        fut = future[future["horizon"] == step].copy()
        fut = fut.rename(
            columns={
                "ds": "target_ds",
                "onpromotion": "future_onpromotion",
                "is_holiday": "future_is_holiday",
                "is_weekend": "future_is_weekend",
                "dow": "future_dow",
                "weekofyear": "future_weekofyear",
                "month": "future_month",
                "is_payday": "future_is_payday",
                "dow_sin": "future_dow_sin",
                "dow_cos": "future_dow_cos",
                "y": "actual_y",
            }
        )
        keep_cols = [
            "unique_id",
            "target_ds",
            "future_onpromotion",
            "future_is_holiday",
            "future_is_weekend",
            "future_dow",
            "future_weekofyear",
            "future_month",
            "future_is_payday",
            "future_dow_sin",
            "future_dow_cos",
        ]
        if "actual_y" in fut:
            keep_cols.append("actual_y")
        if "id" in fut:
            keep_cols.append("id")
        fut = fut[keep_cols]
        merged = current.merge(fut, on="unique_id", how="left")
        merged["horizon"] = step
        frames.append(merged)

    inference = pd.concat(frames, ignore_index=True)
    max_lag = max(config["features"]["lags"])
    inference["use_fallback"] = (
        inference["history_points"].fillna(0).astype(int) < max_lag
    ) | inference["is_cold_start"].fillna(False)
    return inference


def apply_fallback_predictions(
    frame: pd.DataFrame,
    predictions: pd.Series | np.ndarray,
    reference: dict[str, pd.DataFrame],
) -> pd.Series:
    result = frame.copy()
    result["prediction"] = np.asarray(predictions, dtype=float)

    store_map = reference["store_family_dow"].rename(columns={"y": "pred_store_family", "dow": "future_dow"})
    cluster_map = reference["family_cluster_dow"].rename(columns={"y": "pred_family_cluster", "dow": "future_dow"})
    family_map = reference["family_dow"].rename(columns={"y": "pred_family", "dow": "future_dow"})
    global_map = reference["global_dow"].rename(columns={"y": "pred_global", "dow": "future_dow"})

    result = result.merge(store_map, on=["store_nbr", "family", "future_dow"], how="left")
    result = result.merge(cluster_map, on=["family", "cluster", "future_dow"], how="left")
    result = result.merge(family_map, on=["family", "future_dow"], how="left")
    result = result.merge(global_map, on=["future_dow"], how="left")

    fallback = (
        result["pred_store_family"]
        .fillna(result["pred_family_cluster"])
        .fillna(result["pred_family"])
        .fillna(result["pred_global"])
        .fillna(0.0)
    )
    result["prediction"] = np.where(
        result["use_fallback"] | ~np.isfinite(result["prediction"]),
        fallback,
        result["prediction"],
    )
    return result["prediction"].clip(lower=0.0)


def catboost_feature_columns(config: dict) -> tuple[list[str], list[str]]:
    feature_cols = [
        "lag_1",
        "history_points",
        "zero_run_length",
        "future_onpromotion",
        "future_is_holiday",
        "future_is_weekend",
        "future_dow",
        "future_weekofyear",
        "future_month",
        "future_is_payday",
        "future_dow_sin",
        "future_dow_cos",
        "store_nbr",
        "item_nbr",
        "family",
        "class",
        "city",
        "state",
        "type",
        "cluster",
        "perishable",
        "horizon",
    ]
    for lag in config["features"]["lags"]:
        if lag == 1:
            continue
        feature_cols.append(f"lag_{lag}")
    for window in config["features"]["rolling_mean"]:
        feature_cols.append(f"rolling_mean_{window}")
    for window in config["features"]["rolling_std"]:
        feature_cols.append(f"rolling_std_{window}")
    for window in config["features"]["promo_count"]:
        feature_cols.append(f"promo_count_{window}")

    categorical_cols = ["store_nbr", "item_nbr", "family", "class", "city", "state", "type", "cluster", "horizon"]
    return feature_cols, categorical_cols


def nhits_feature_frames(
    panel: pd.DataFrame,
    future: pd.DataFrame,
    fold: FoldSpec | None,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end = pd.Timestamp(config["history_end"]) if fold is None else fold.train_end
    futr_exog = list(config["nhits"]["futr_exog"])
    stat_exog = list(config["nhits"]["stat_exog"])

    train_cols = ["unique_id", "ds", "y"] + futr_exog
    train_df = panel.loc[panel["ds"] <= train_end, train_cols].copy()
    train_df["y"] = np.log1p(train_df["y"].clip(lower=0.0))

    future_cols = ["unique_id", "ds"] + futr_exog
    for optional_col in ["y", "perishable", "id"]:
        if optional_col in future.columns:
            future_cols.append(optional_col)
    future_df = future[future_cols].copy()

    static_cols = ["unique_id"] + stat_exog
    static_df = (
        panel[static_cols]
        .drop_duplicates("unique_id")
        .sort_values("unique_id")
        .reset_index(drop=True)
    )[static_cols]

    if fold is not None:
        future_df = future_df[
            (future_df["ds"] >= fold.valid_start) & (future_df["ds"] <= fold.valid_end)
        ].copy()

    return train_df, future_df, static_df
