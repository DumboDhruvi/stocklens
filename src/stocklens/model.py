"""Lightweight time-series stock price predictor and evaluation metrics."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.preprocessing import MinMaxScaler


@dataclass(frozen=True)
class EvaluationMetrics:
    """Regression metrics computed in original price units."""

    mae: float
    rmse: float
    mape: float
    r2: float


class StockLensPredictor:
    """Fast, offline-friendly sliding-window Ridge regression predictor.

    Flattens ``(samples, window_size, features)`` sequences into tabular lag vectors
    so training and evaluation run in milliseconds on CPU without requiring TensorFlow.
    Properly handles 1-column ``output_scaler`` inverse transformation.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)
        self.input_scaler = MinMaxScaler(feature_range=(0, 1))
        self.output_scaler = MinMaxScaler(feature_range=(0, 1))
        self._is_fitted = False

    @staticmethod
    def _flatten(x_seq: np.ndarray) -> np.ndarray:
        if x_seq.ndim != 3:
            raise ValueError(
                f"Expected 3D input array (samples, window, features), got {x_seq.shape}."
            )
        return x_seq.reshape(x_seq.shape[0], -1)

    def fit(self, x_train: np.ndarray, y_train_scaled: np.ndarray) -> StockLensPredictor:
        """Fit the predictor on scaled sliding-window sequences."""
        x_flat = self._flatten(x_train)
        y_flat = y_train_scaled.reshape(-1)
        self.model.fit(x_flat, y_flat)
        self._is_fitted = True
        return self

    def predict_scaled(self, x_seq: np.ndarray) -> np.ndarray:
        """Predict scaled target prices of shape ``(samples, 1)``."""
        if not self._is_fitted:
            raise RuntimeError("StockLensPredictor must be fitted before predicting.")
        preds = self.model.predict(self._flatten(x_seq))
        return np.asarray(preds, dtype=float).reshape(-1, 1)

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        """Predict prices in original currency units via ``output_scaler``."""
        scaled = self.predict_scaled(x_seq)
        return np.asarray(self.output_scaler.inverse_transform(scaled), dtype=float).reshape(-1)

    def evaluate(
        self,
        x_test: np.ndarray,
        y_test_scaled: np.ndarray,
    ) -> tuple[EvaluationMetrics, np.ndarray, np.ndarray]:
        """Evaluate on scaled test data and return ``(metrics, y_true, y_pred)`` in price units."""
        y_pred = self.predict(x_test)
        y_true = np.asarray(
            self.output_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)),
            dtype=float,
        ).reshape(-1)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mape = float(mean_absolute_percentage_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0

        return (
            EvaluationMetrics(
                mae=round(mae, 4),
                rmse=round(rmse, 4),
                mape=round(mape, 4),
                r2=round(r2, 4),
            ),
            y_true,
            y_pred,
        )

    def save(self, path: str | Path) -> None:
        """Serialize model and scalers to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(
                {
                    "alpha": self.alpha,
                    "model": self.model,
                    "input_scaler": self.input_scaler,
                    "output_scaler": self.output_scaler,
                    "is_fitted": self._is_fitted,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> StockLensPredictor:
        """Load a serialized predictor from disk."""
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        predictor = cls(alpha=state["alpha"])
        predictor.model = state["model"]
        predictor.input_scaler = state["input_scaler"]
        predictor.output_scaler = state["output_scaler"]
        predictor._is_fitted = bool(state["is_fitted"])
        return predictor
