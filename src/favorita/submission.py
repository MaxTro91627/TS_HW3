from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from favorita.data import load_processed_frame
from favorita.paths import ensure_directories


def build_submission_frame(predictions: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    if "target_ds" in frame.columns:
        frame = frame.rename(columns={"target_ds": "ds"})
    merged = future[["id", "unique_id", "ds"]].merge(
        frame[["id", "unique_id", "ds", "prediction"]] if "id" in frame.columns else frame[["unique_id", "ds", "prediction"]],
        on=[col for col in ["id", "unique_id", "ds"] if col in frame.columns or col == "unique_id" or col == "ds"],
        how="left",
    )
    submission = merged[["id"]].copy()
    submission["unit_sales"] = merged["prediction"].fillna(0.0).clip(lower=0.0)
    submission = submission.sort_values("id").reset_index(drop=True)
    return submission


def write_submission(config: dict, predictions: pd.DataFrame, output_path: Path | None = None) -> Path:
    submissions_dir = Path(config["paths"]["submissions_dir"])
    ensure_directories(submissions_dir)
    future = load_processed_frame(config, "future")
    submission = build_submission_frame(predictions=predictions, future=future)
    path = output_path or submissions_dir / "submission.csv"
    submission.to_csv(path, index=False)
    return path


def submit_to_kaggle(config: dict, submission_path: Path, message: str) -> str:
    command = [
        "kaggle",
        "competitions",
        "submit",
        "-c",
        config["competition"],
        "-f",
        str(submission_path),
        "-m",
        message,
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    output = completed.stdout.strip()
    notes_path = Path(config["paths"]["submissions_dir"]) / "notes.md"
    ensure_directories(notes_path.parent)
    timestamp = datetime.now(timezone.utc).isoformat()
    with notes_path.open("a", encoding="utf-8") as handle:
        handle.write(f"- {timestamp} | {message} | {output}\n")
    return output
