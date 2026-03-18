from __future__ import annotations

from pathlib import Path

import pandas as pd

from favorita.data import load_processed_frame
from favorita.paths import ensure_directories


def build_research_subset(full_config: dict, subset_config: dict) -> dict[str, Path]:
    panel = load_processed_frame(full_config, "panel")
    future = load_processed_frame(full_config, "future")
    static = load_processed_frame(full_config, "static")
    calendar = load_processed_frame(full_config, "calendar")

    subset_cfg = subset_config["subset"]
    history_end = pd.Timestamp(subset_config["history_end"])
    recent_start = history_end - pd.Timedelta(days=27)

    stats = (
        panel.groupby("unique_id")
        .agg(
            history_days=("ds", "size"),
            nonzero_days=("y", lambda x: int((x > 0).sum())),
            recent_sales=("y", lambda x: float(x.loc[x.index[-28:]].sum()) if len(x) >= 28 else float(x.sum())),
            total_sales=("y", "sum"),
        )
        .reset_index()
    )
    recent = (
        panel.loc[panel["ds"] >= recent_start]
        .groupby("unique_id", as_index=False)["y"]
        .sum()
        .rename(columns={"y": "recent_sales_window"})
    )
    stats = stats.merge(recent, on="unique_id", how="left")
    stats["recent_sales_window"] = stats["recent_sales_window"].fillna(0.0)
    candidates = static.merge(stats, on="unique_id", how="left").fillna(
        {"history_days": 0, "nonzero_days": 0, "recent_sales": 0.0, "total_sales": 0.0, "recent_sales_window": 0.0}
    )
    candidates = candidates[
        (~candidates["is_cold_start"])
        & (candidates["history_days"] >= int(subset_cfg["min_history_days"]))
        & (candidates["nonzero_days"] >= int(subset_cfg["min_nonzero_days"]))
        & (candidates["recent_sales_window"] >= float(subset_cfg["min_recent_sales"]))
    ].copy()
    candidates = candidates.sort_values(
        ["family", "recent_sales_window", "total_sales", "unique_id"],
        ascending=[True, False, False, True],
    )
    subset_ids = (
        candidates.groupby("family", sort=False)
        .head(int(subset_cfg["series_per_family"]))["unique_id"]
        .drop_duplicates()
    )

    panel_subset = panel[panel["unique_id"].isin(subset_ids)].copy()
    future_subset = future[future["unique_id"].isin(subset_ids)].copy()
    static_subset = static[static["unique_id"].isin(subset_ids)].copy()

    processed_dir = Path(subset_config["paths"]["processed_dir"])
    ensure_directories(processed_dir)
    paths = {
        "panel": processed_dir / "panel.parquet",
        "future": processed_dir / "future.parquet",
        "static": processed_dir / "static.parquet",
        "calendar": processed_dir / "calendar.parquet",
    }
    panel_subset.to_parquet(paths["panel"], index=False)
    future_subset.to_parquet(paths["future"], index=False)
    static_subset.to_parquet(paths["static"], index=False)
    calendar.to_parquet(paths["calendar"], index=False)
    return paths
