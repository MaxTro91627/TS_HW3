from __future__ import annotations

from pathlib import Path

import pandas as pd

from favorita.data import load_processed_frame
from favorita.features import fallback_reference
from favorita.paths import ensure_directories
from favorita.submission import write_submission


def build_hybrid_submission(
    full_config: dict,
    subset_prediction_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    panel = load_processed_frame(full_config, "panel")
    future = load_processed_frame(full_config, "future")
    ref = fallback_reference(panel)

    fallback = future[["id", "unique_id", "ds", "store_nbr", "family", "cluster", "dow"]].copy()
    store_map = ref["store_family_dow"].rename(columns={"y": "pred_store_family"})
    cluster_map = ref["family_cluster_dow"].rename(columns={"y": "pred_family_cluster"})
    family_map = ref["family_dow"].rename(columns={"y": "pred_family"})
    global_map = ref["global_dow"].rename(columns={"y": "pred_global"})

    fallback = fallback.merge(store_map, on=["store_nbr", "family", "dow"], how="left")
    fallback = fallback.merge(cluster_map, on=["family", "cluster", "dow"], how="left")
    fallback = fallback.merge(family_map, on=["family", "dow"], how="left")
    fallback = fallback.merge(global_map, on=["dow"], how="left")
    fallback["prediction"] = (
        fallback["pred_store_family"]
        .fillna(fallback["pred_family_cluster"])
        .fillna(fallback["pred_family"])
        .fillna(fallback["pred_global"])
        .fillna(0.0)
    )
    fallback = fallback[["id", "unique_id", "ds", "prediction"]]

    if subset_prediction_path is not None and subset_prediction_path.exists():
        subset_preds = pd.read_parquet(subset_prediction_path).copy()
        if "target_ds" in subset_preds.columns:
            subset_preds = subset_preds.rename(columns={"target_ds": "ds"})
        subset_preds = subset_preds[["id", "prediction"]].rename(columns={"prediction": "subset_prediction"})
        fallback = fallback.merge(subset_preds, on="id", how="left")
        fallback["prediction"] = fallback["subset_prediction"].fillna(fallback["prediction"])
        fallback = fallback.drop(columns=["subset_prediction"])

    submissions_dir = Path(full_config["paths"]["submissions_dir"])
    ensure_directories(submissions_dir)
    return write_submission(full_config, predictions=fallback, output_path=output_path or submissions_dir / "submission.csv")
