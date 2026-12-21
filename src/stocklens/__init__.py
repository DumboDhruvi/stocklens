"""StockLens — Technical indicator analysis and time-series stock price forecasting."""

from __future__ import annotations

from stocklens.data import (
    FEATURE_COLUMNS,
    create_time_series_data,
    generate_synthetic_ohlcv,
    prepare_and_combine_stock_data,
    prepare_stock_data,
)
from stocklens.indicators import add_technical_indicators
from stocklens.model import EvaluationMetrics, StockLensPredictor

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FEATURE_COLUMNS",
    "EvaluationMetrics",
    "StockLensPredictor",
    "add_technical_indicators",
    "create_time_series_data",
    "generate_synthetic_ohlcv",
    "prepare_and_combine_stock_data",
    "prepare_stock_data",
]
