"""Stock data loading, synthetic offline fallback, and sliding-window preparation."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from stocklens.indicators import add_technical_indicators

FEATURE_COLUMNS: list[str] = [
    "RSI",
    "MACD",
    "bb_bbh",
    "bb_bbm",
    "bb_bbl",
    "Volatility",
    "SMA_50",
    "EMA_200",
    "open",
    "high",
    "low",
    "close",
    "volume",
]


def _ticker_seed(ticker: str) -> int:
    digest = hashlib.sha256(ticker.upper().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def generate_synthetic_ohlcv(
    ticker: str,
    start_date: str = "2020-01-01",
    end_date: str = "2024-01-01",
) -> pd.DataFrame:
    """Generate deterministic synthetic OHLCV market data for offline demos and tests."""
    dates = pd.bdate_range(start=start_date, end=end_date)
    if len(dates) < 10:
        raise ValueError("Date range must span at least 10 business days.")

    rng = np.random.default_rng(_ticker_seed(ticker))
    base_price = float(rng.uniform(70.0, 320.0))
    drift = float(rng.uniform(0.0001, 0.0008))
    vol = float(rng.uniform(0.012, 0.025))

    returns = rng.normal(loc=drift, scale=vol, size=len(dates))
    close = base_price * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = base_price * (1.0 + float(rng.normal(0.0, 0.005)))

    spread = np.abs(rng.normal(0.008, 0.004, size=len(dates)))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = rng.integers(5_000_000, 45_000_000, size=len(dates)).astype(float)

    return pd.DataFrame(
        {
            "date": dates,
            "open": np.round(open_, 2),
            "high": np.round(high, 2),
            "low": np.round(low, 2),
            "close": np.round(close, 2),
            "volume": volume,
        }
    )


def prepare_stock_data(
    ticker: str,
    start_date: str = "2020-01-01",
    end_date: str = "2024-01-01",
    *,
    use_live_data: bool = False,
    drop_na: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load OHLCV stock data and compute technical indicators.

    Returns ``(dataframe, source_label)`` where ``source_label`` is ``"yfinance"``
    or ``"synthetic"``. When ``use_live_data=True`` fails (offline or missing
    ``yfinance``), it falls back gracefully to deterministic synthetic data.
    """
    raw_df: pd.DataFrame | None = None
    source = "synthetic"

    if use_live_data:
        try:
            import yfinance as yf  # type: ignore[import-not-found]

            downloaded = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if downloaded is not None and not downloaded.empty:
                raw_df = pd.DataFrame(
                    {
                        "date": downloaded.index,
                        "open": downloaded["Open"].to_numpy().flatten(),
                        "high": downloaded["High"].to_numpy().flatten(),
                        "low": downloaded["Low"].to_numpy().flatten(),
                        "close": downloaded["Close"].to_numpy().flatten(),
                        "volume": downloaded["Volume"].to_numpy().flatten(),
                    }
                )
                source = "yfinance"
        except Exception:
            raw_df = None

    if raw_df is None:
        raw_df = generate_synthetic_ohlcv(ticker, start_date=start_date, end_date=end_date)
        source = "synthetic"

    enriched = add_technical_indicators(raw_df, drop_na=drop_na)
    return enriched, source


def create_time_series_data(
    data: np.ndarray,
    window_size: int = 50,
    targets: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences ``(X, y)`` for time-series forecasting.

    Parameters
    ----------
    data:
        2D array of shape ``(timesteps, features)``.
    window_size:
        Number of historical timesteps per sequence.
    targets:
        Optional 1D or 2D target array aligned with ``data``. If omitted,
        ``data[i + window_size]`` is used as the target (matching the original notebook).
    """
    if not isinstance(data, np.ndarray) or data.ndim != 2:
        raise ValueError("Input data must be a 2D NumPy array.")
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if window_size >= len(data):
        raise ValueError("Window size must be smaller than the length of the data.")
    if targets is not None and len(targets) != len(data):
        raise ValueError("targets must have the same length as data.")

    x_list = []
    y_list = []
    target_source = data if targets is None else targets
    for i in range(len(data) - window_size):
        x_list.append(data[i : i + window_size, :])
        y_list.append(target_source[i + window_size - (0 if targets is None else 1)])

    return np.asarray(x_list, dtype=float), np.asarray(y_list, dtype=float)


def prepare_and_combine_stock_data(
    tickers: Sequence[str],
    input_scaler: MinMaxScaler,
    output_scaler: MinMaxScaler,
    *,
    start_date: str = "2020-01-01",
    end_date: str = "2024-01-01",
    test_size: float = 0.2,
    window_size: int = 30,
    use_live_data: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare scaled train/test sliding-window splits across one or more tickers.

    Uses chronological splitting (no future leakage) per ticker before combining.
    """
    if not tickers:
        raise ValueError("At least one ticker symbol is required.")
    if not (0.05 <= test_size <= 0.5):
        raise ValueError("test_size must be between 0.05 and 0.5.")

    raw_features: list[np.ndarray] = []
    raw_targets: list[np.ndarray] = []

    for ticker in tickers:
        df, _ = prepare_stock_data(
            ticker,
            start_date=start_date,
            end_date=end_date,
            use_live_data=use_live_data,
        )
        if len(df) <= window_size + 5:
            continue
        raw_features.append(df[FEATURE_COLUMNS].to_numpy(dtype=float))
        raw_targets.append(df["Target_Price"].to_numpy(dtype=float).reshape(-1, 1))

    if not raw_features:
        raise ValueError("No valid stock data available for the given tickers and window_size.")

    if not hasattr(input_scaler, "n_features_in_"):
        input_scaler.fit(np.vstack(raw_features))
    if not hasattr(output_scaler, "n_features_in_"):
        output_scaler.fit(np.vstack(raw_targets))

    x_train_parts, x_test_parts = [], []
    y_train_parts, y_test_parts = [], []

    for feat, targ in zip(raw_features, raw_targets, strict=True):
        feat_scaled = input_scaler.transform(feat)
        targ_scaled = output_scaler.transform(targ)

        x_seq, y_seq = create_time_series_data(
            feat_scaled, window_size=window_size, targets=targ_scaled
        )
        split_idx = max(1, int(len(x_seq) * (1.0 - test_size)))
        x_train_parts.append(x_seq[:split_idx])
        x_test_parts.append(x_seq[split_idx:])
        y_train_parts.append(y_seq[:split_idx])
        y_test_parts.append(y_seq[split_idx:])

    return (
        np.vstack(x_train_parts),
        np.vstack(x_test_parts),
        np.vstack(y_train_parts),
        np.vstack(y_test_parts),
    )
