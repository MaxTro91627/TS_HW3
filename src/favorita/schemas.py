from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class FoldSpec:
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    horizon: int
    fold_id: str

    @classmethod
    def from_dict(cls, payload: dict[str, object], horizon: int) -> "FoldSpec":
        return cls(
            train_end=pd.Timestamp(payload["train_end"]),
            valid_start=pd.Timestamp(payload["valid_start"]),
            valid_end=pd.Timestamp(payload["valid_end"]),
            horizon=horizon,
            fold_id=str(payload["id"]),
        )

    @property
    def span_days(self) -> int:
        return int((self.valid_end - self.valid_start).days) + 1

    def validate(self) -> None:
        if self.train_end >= self.valid_start:
            raise ValueError(f"{self.fold_id}: train_end must be before valid_start")
        if self.valid_end < self.valid_start:
            raise ValueError(f"{self.fold_id}: valid_end must be >= valid_start")
        if self.span_days != self.horizon:
            raise ValueError(
                f"{self.fold_id}: span {self.span_days} does not match horizon {self.horizon}"
            )


@dataclass(frozen=True)
class RunResult:
    model_name: str
    fold_id: str
    metric_name: str
    metric_value: float
    artifact_dir: Path
