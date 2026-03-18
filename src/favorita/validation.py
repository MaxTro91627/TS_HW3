from __future__ import annotations

from collections.abc import Iterable

from favorita.schemas import FoldSpec


def build_folds(config: dict) -> list[FoldSpec]:
    horizon = int(config["forecast_horizon"])
    folds = [FoldSpec.from_dict(payload, horizon=horizon) for payload in config["folds"]]
    validate_folds(folds)
    return folds


def validate_folds(folds: Iterable[FoldSpec]) -> None:
    for fold in folds:
        fold.validate()
