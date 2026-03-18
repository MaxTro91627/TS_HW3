from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from favorita.paths import ensure_directories

REQUIRED_RAW_FILES = (
    "train.csv",
    "test.csv",
    "items.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
)


def ensure_raw_files(raw_dir: Path) -> dict[str, Path]:
    mapping = {name: raw_dir / name for name in REQUIRED_RAW_FILES}
    missing = [name for name, path in mapping.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw competition files in {raw_dir}: {', '.join(sorted(missing))}"
        )
    return mapping


def download_competition_data(config: dict, force: bool = False) -> list[Path]:
    raw_dir = Path(config["paths"]["raw_dir"])
    ensure_directories(raw_dir)
    archive_path = raw_dir / f"{config['competition']}.zip"
    if archive_path.exists() and not force:
        existing = [raw_dir / name for name in REQUIRED_RAW_FILES if (raw_dir / name).exists()]
        if existing:
            return existing

    command = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        config["competition"],
        "-p",
        str(raw_dir),
    ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError:
        files_output = subprocess.run(
            ["kaggle", "competitions", "files", "-c", config["competition"]],
            check=True,
            capture_output=True,
            text=True,
        )
        archive_names = [
            line.split()[0]
            for line in files_output.stdout.splitlines()
            if line.strip().endswith(".7z") or line.strip().endswith(".csv") or line.strip().endswith(".zip")
        ]
        for archive_name in archive_names:
            subprocess.run(
                [
                    "kaggle",
                    "competitions",
                    "download",
                    "-c",
                    config["competition"],
                    "-f",
                    archive_name,
                    "-p",
                    str(raw_dir),
                ],
                check=True,
            )
    if archive_path.exists():
        with zipfile.ZipFile(archive_path, "r") as handle:
            handle.extractall(raw_dir)
    _extract_7z_archives(raw_dir)
    return list(ensure_raw_files(raw_dir).values())


def _extract_7z_archives(raw_dir: Path) -> None:
    archives = sorted(raw_dir.glob("*.7z"))
    if not archives:
        return
    try:
        import py7zr
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "py7zr is required to unpack Kaggle competition archives. Install requirements.txt first."
        ) from exc

    for archive in archives:
        with py7zr.SevenZipFile(archive, mode="r") as handle:
            handle.extractall(path=raw_dir)


def _read_reference_tables(raw_dir: Path) -> tuple[pd.DataFrame, ...]:
    items = pd.read_csv(raw_dir / "items.csv")
    stores = pd.read_csv(raw_dir / "stores.csv")
    oil = pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(raw_dir / "holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(raw_dir / "transactions.csv", parse_dates=["date"])
    return items, stores, oil, holidays, transactions


def _series_uid(store_nbr: pd.Series, item_nbr: pd.Series) -> pd.Series:
    return store_nbr.astype(str) + "_" + item_nbr.astype(str)


def _load_test_frame(raw_dir: Path, sample_series: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    test = pd.read_csv(
        raw_dir / "test.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "item_nbr": "int32", "id": "int64"},
    )
    test["onpromotion"] = test["onpromotion"].fillna(False).astype(int)
    test["unique_id"] = _series_uid(test["store_nbr"], test["item_nbr"])
    pairs = test[["unique_id", "store_nbr", "item_nbr"]].drop_duplicates().sort_values("unique_id")
    if sample_series is not None:
        keep_ids = pairs["unique_id"].head(sample_series)
        pairs = pairs[pairs["unique_id"].isin(keep_ids)].copy()
        test = test[test["unique_id"].isin(keep_ids)].copy()
    return test, pairs


def _load_filtered_train_history(
    raw_dir: Path,
    pairs: pd.DataFrame,
    history_start: pd.Timestamp,
    history_end: pd.Timestamp,
) -> pd.DataFrame:
    pair_keys = pairs[["store_nbr", "item_nbr"]].drop_duplicates()
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        raw_dir / "train.csv",
        parse_dates=["date"],
        usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
        chunksize=2_000_000,
    ):
        chunk = chunk.merge(pair_keys, on=["store_nbr", "item_nbr"], how="inner")
        chunk = chunk[(chunk["date"] >= history_start) & (chunk["date"] <= history_end)]
        if chunk.empty:
            continue
        chunk = chunk.copy()
        chunk["y"] = chunk["unit_sales"].clip(lower=0).astype(float)
        chunk["onpromotion"] = chunk["onpromotion"].fillna(False).astype(int)
        chunk["unique_id"] = _series_uid(chunk["store_nbr"], chunk["item_nbr"])
        chunks.append(chunk[["unique_id", "date", "store_nbr", "item_nbr", "y", "onpromotion"]])

    if not chunks:
        return pd.DataFrame(columns=["unique_id", "date", "store_nbr", "item_nbr", "y", "onpromotion"])

    history = pd.concat(chunks, ignore_index=True)
    history = history.sort_values(["unique_id", "date"]).drop_duplicates(
        ["unique_id", "date"], keep="last"
    )
    return history


def _build_static_frame(
    pairs: pd.DataFrame,
    items: pd.DataFrame,
    stores: pd.DataFrame,
    observed_ids: set[str],
) -> pd.DataFrame:
    static_df = (
        pairs.merge(items, on="item_nbr", how="left")
        .merge(stores, on="store_nbr", how="left")
        .sort_values("unique_id")
        .reset_index(drop=True)
    )
    static_df["perishable"] = static_df["perishable"].fillna(0).astype(int)
    static_df["family"] = static_df["family"].fillna("unknown").astype(str)
    static_df["class"] = static_df["class"].fillna(-1).astype(int)
    static_df["city"] = static_df["city"].fillna("unknown").astype(str)
    static_df["state"] = static_df["state"].fillna("unknown").astype(str)
    static_df["type"] = static_df["type"].fillna("unknown").astype(str)
    static_df["cluster"] = static_df["cluster"].fillna(-1).astype(int)
    static_df["family_code"] = static_df["family"].astype("category").cat.codes.astype(int)
    static_df["class_code"] = static_df["class"].astype("category").cat.codes.astype(int)
    static_df["cluster_code"] = static_df["cluster"].astype("category").cat.codes.astype(int)
    static_df["is_cold_start"] = ~static_df["unique_id"].isin(observed_ids)
    return static_df


def _densify_history(
    history: pd.DataFrame,
    static_df: pd.DataFrame,
    history_start: pd.Timestamp,
    history_end: pd.Timestamp,
) -> pd.DataFrame:
    dense_parts: list[pd.DataFrame] = []
    if not history.empty:
        for unique_id, group in history.groupby("unique_id", sort=False):
            first_seen = max(history_start, group["date"].min())
            grid = pd.DataFrame({"ds": pd.date_range(first_seen, history_end, freq="D")})
            group = (
                group.rename(columns={"date": "ds"})
                .merge(grid, on="ds", how="right")
                .sort_values("ds")
            )
            group["unique_id"] = unique_id
            group["store_nbr"] = int(group["store_nbr"].dropna().iloc[0])
            group["item_nbr"] = int(group["item_nbr"].dropna().iloc[0])
            group["y"] = group["y"].fillna(0.0)
            group["onpromotion"] = group["onpromotion"].fillna(0).astype(int)
            dense_parts.append(group[["unique_id", "ds", "store_nbr", "item_nbr", "y", "onpromotion"]])

    cold_ids = static_df.loc[static_df["is_cold_start"], "unique_id"]
    if not cold_ids.empty:
        cold = static_df[static_df["unique_id"].isin(cold_ids)][["unique_id", "store_nbr", "item_nbr"]].copy()
        cold["ds"] = history_end
        cold["y"] = 0.0
        cold["onpromotion"] = 0
        dense_parts.append(cold[["unique_id", "ds", "store_nbr", "item_nbr", "y", "onpromotion"]])

    if not dense_parts:
        return pd.DataFrame(columns=["unique_id", "ds", "store_nbr", "item_nbr", "y", "onpromotion"])

    panel = pd.concat(dense_parts, ignore_index=True)
    panel = panel.sort_values(["unique_id", "ds"]).drop_duplicates(["unique_id", "ds"], keep="last")
    return panel


def _build_base_calendar(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    calendar = pd.DataFrame({"ds": pd.date_range(start, end, freq="D")})
    calendar["is_weekend"] = (calendar["ds"].dt.dayofweek >= 5).astype(int)
    calendar["dow"] = calendar["ds"].dt.dayofweek.astype(int)
    calendar["weekofyear"] = calendar["ds"].dt.isocalendar().week.astype(int)
    calendar["month"] = calendar["ds"].dt.month.astype(int)
    calendar["day"] = calendar["ds"].dt.day.astype(int)
    calendar["is_payday"] = calendar["day"].isin([15]).astype(int)
    month_end = calendar["ds"] + pd.offsets.MonthEnd(0)
    calendar["is_payday"] = np.where(
        (calendar["is_payday"] == 1) | (calendar["ds"].dt.day == month_end.dt.day),
        1,
        0,
    )
    calendar["dow_sin"] = np.sin(2 * np.pi * calendar["dow"] / 7.0)
    calendar["dow_cos"] = np.cos(2 * np.pi * calendar["dow"] / 7.0)
    return calendar.drop(columns=["day"])


def _apply_holiday_flags(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    holidays = holidays.copy()
    holidays = holidays[holidays["transferred"].fillna(False) == False]  # noqa: E712
    holidays = holidays[holidays["type"].fillna("") != "Transfer"]

    national = holidays.loc[holidays["locale"] == "National", ["date"]].drop_duplicates()
    state = holidays.loc[holidays["locale"] == "Regional", ["date", "locale_name"]].drop_duplicates()
    city = holidays.loc[holidays["locale"] == "Local", ["date", "locale_name"]].drop_duplicates()

    flagged = df.merge(national.assign(_nat=1), left_on="ds", right_on="date", how="left").drop(
        columns=["date"], errors="ignore"
    )
    flagged = flagged.merge(
        state.assign(_state=1),
        left_on=["ds", "state"],
        right_on=["date", "locale_name"],
        how="left",
    ).drop(columns=["date", "locale_name"], errors="ignore")
    flagged = flagged.merge(
        city.assign(_city=1),
        left_on=["ds", "city"],
        right_on=["date", "locale_name"],
        how="left",
    ).drop(columns=["date", "locale_name"], errors="ignore")
    flagged["is_holiday"] = (
        flagged[["_nat", "_state", "_city"]].fillna(0).sum(axis=1) > 0
    ).astype(int)
    return flagged.drop(columns=["_nat", "_state", "_city"], errors="ignore")


def prepare_processed_datasets(config: dict, sample_series: int | None = None) -> dict[str, Path]:
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    ensure_directories(raw_dir, processed_dir)
    ensure_raw_files(raw_dir)

    history_start = pd.Timestamp(config["history_start"])
    history_end = pd.Timestamp(config["history_end"])

    test, pairs = _load_test_frame(raw_dir, sample_series=sample_series)
    items, stores, oil, holidays, transactions = _read_reference_tables(raw_dir)
    history = _load_filtered_train_history(raw_dir, pairs, history_start=history_start, history_end=history_end)
    observed_ids = set(history["unique_id"].unique())
    static_df = _build_static_frame(pairs=pairs, items=items, stores=stores, observed_ids=observed_ids)
    panel = _densify_history(history=history, static_df=static_df, history_start=history_start, history_end=history_end)

    calendar = _build_base_calendar(start=history_start, end=test["date"].max())
    panel = panel.merge(static_df, on=["unique_id", "store_nbr", "item_nbr"], how="left")
    panel = panel.merge(calendar, on="ds", how="left")
    panel = _apply_holiday_flags(panel, holidays=holidays)
    panel = panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    future = (
        test.rename(columns={"date": "ds"})
        .merge(static_df, on=["unique_id", "store_nbr", "item_nbr"], how="left")
        .merge(calendar, on="ds", how="left")
    )
    future = _apply_holiday_flags(future, holidays=holidays)
    future = future.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    future["horizon"] = future.groupby("unique_id").cumcount() + 1

    panel_path = processed_dir / "panel.parquet"
    future_path = processed_dir / "future.parquet"
    static_path = processed_dir / "static.parquet"
    calendar_path = processed_dir / "calendar.parquet"
    oil_path = processed_dir / "oil.parquet"
    transactions_path = processed_dir / "transactions.parquet"

    panel.to_parquet(panel_path, index=False)
    future.to_parquet(future_path, index=False)
    static_df.to_parquet(static_path, index=False)
    calendar.to_parquet(calendar_path, index=False)
    oil.to_parquet(oil_path, index=False)
    transactions.to_parquet(transactions_path, index=False)

    return {
        "panel": panel_path,
        "future": future_path,
        "static": static_path,
        "calendar": calendar_path,
        "oil": oil_path,
        "transactions": transactions_path,
    }


def load_processed_frame(config: dict, name: str) -> pd.DataFrame:
    processed_dir = Path(config["paths"]["processed_dir"])
    path = processed_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed file not found: {path}")
    return pd.read_parquet(path)
