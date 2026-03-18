from __future__ import annotations

import numpy as np
import pandas as pd


def perishability_weights(perishable: pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(perishable, dtype=float)
    return np.where(values > 0, 1.25, 1.0)


def weighted_rmsle(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    perishable: pd.Series | np.ndarray,
) -> float:
    truth = np.clip(np.asarray(y_true, dtype=float), 0.0, None)
    pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    weights = perishability_weights(perishable)
    errors = np.square(np.log1p(pred) - np.log1p(truth))
    return float(np.sqrt(np.sum(weights * errors) / np.sum(weights)))


def metric_frame(
    model_name: str,
    fold_id: str,
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    perishable: pd.Series | np.ndarray,
) -> pd.DataFrame:
    score = weighted_rmsle(y_true=y_true, y_pred=y_pred, perishable=perishable)
    return pd.DataFrame(
        [
            {
                "model_name": model_name,
                "fold_id": fold_id,
                "metric_name": "weighted_rmsle",
                "metric_value": score,
            }
        ]
    )
