"""Core contracts and output validators for GymTS tasks."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class TimeSeriesSolution(ABC):
    """Standard code-delivery contract for ts-code tasks."""

    def fit(self, train_df: pd.DataFrame, metadata: dict[str, Any], artifacts_dir: Path) -> None:
        """Train model on train_df and persist any learned artifacts into artifacts_dir."""
        raise NotImplementedError("Subclasses must implement fit()")

    @abstractmethod
    def load(self, artifacts_dir: Path) -> None:
        """Load offline artifacts required for inference."""

    @abstractmethod
    def predict(
        self,
        history_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        metadata: dict[str, Any],
    ) -> pd.DataFrame:
        """Causal inference interface.

        - forecasting: returns [series_id, timestamp, y_pred]
        - anomaly_detection: returns [series_id, timestamp, anomaly_score]
        - classification: returns [series_id, prob_<c0>, prob_<c1>, ...]
        """


def load_metadata(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_forecast_output(
    pred_df: pd.DataFrame,
    expected_keys: pd.DataFrame,
    id_col: str = "series_id",
    time_col: str = "timestamp",
    pred_col: str = "y_pred",
) -> pd.DataFrame:
    """Validate forecasting output contract and return key-aligned DataFrame."""
    if not isinstance(pred_df, pd.DataFrame):
        raise ValueError(f"predict() must return a pandas.DataFrame, got {type(pred_df).__name__}")

    required = {id_col, time_col, pred_col}
    missing = required - set(pred_df.columns)
    if missing:
        raise ValueError(f"Missing required prediction columns: {sorted(missing)}")

    if len(pred_df) != len(expected_keys):
        raise ValueError(f"Expected {len(expected_keys)} prediction rows, got {len(pred_df)}")

    out = pred_df[[id_col, time_col, pred_col]].copy()
    exp = expected_keys[[id_col, time_col]].copy()
    out[id_col] = out[id_col].astype(str)
    exp[id_col] = exp[id_col].astype(str)
    out[time_col] = pd.to_datetime(out[time_col], utc=False)
    exp[time_col] = pd.to_datetime(exp[time_col], utc=False)

    if out.duplicated(subset=[id_col, time_col]).any():
        raise ValueError("Duplicate (series_id, timestamp) rows found in predictions")

    merged = exp.merge(out, on=[id_col, time_col], how="left", sort=False)
    if merged[pred_col].isna().any():
        raise ValueError("Predictions missing timestamps or contain NaN values")

    vals = pd.to_numeric(merged[pred_col], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError("Predictions contain non-finite (NaN/Inf) values")

    merged[pred_col] = vals
    return merged
