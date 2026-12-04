"""Starter seasonal-24 Naive baseline solution."""

from pathlib import Path
import pandas as pd
from gymts.contracts import TimeSeriesSolution as BaseSolution


class TimeSeriesSolution(BaseSolution):
    def fit(self, train_df: pd.DataFrame, metadata: dict, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    def load(self, artifacts_dir: Path) -> None:
        pass

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame | None, metadata: dict) -> pd.DataFrame:
        assert future_df is not None
        out = future_df[["series_id", "timestamp"]].copy()
        last_24 = history_df.sort_values("timestamp")["target"].iloc[-len(out):].to_numpy()
        out["y_pred"] = last_24
        return out
