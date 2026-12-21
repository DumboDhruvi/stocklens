"""Pure pandas/numpy technical indicator calculations matching StockLens features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style Relative Strength Index (RSI) in [0, 100]."""
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    avg_gain = gains.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0.0, 100.0).fillna(50.0).where(close.index.notna())


def compute_macd(
    close: pd.Series,
    window_fast: int = 12,
    window_slow: int = 26,
    window_sign: int = 9,
) -> tuple[pd.Series, pd.Series]:
    """Compute MACD line and signal line."""
    ema_fast = close.ewm(span=window_fast, adjust=False).mean()
    ema_slow = close.ewm(span=window_slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=window_sign, adjust=False).mean()
    return macd, signal


def compute_bollinger_bands(
    close: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute middle, upper, and lower Bollinger Bands."""
    middle = close.rolling(window=window).mean()
    std = close.rolling(window=window).std(ddof=0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return middle, upper, lower


def add_technical_indicators(
    df: pd.DataFrame,
    *,
    drop_na: bool = True,
) -> pd.DataFrame:
    """Enrich an OHLCV DataFrame with technical indicators and next-day Target_Price.

    Expects lowercase columns: ``open``, ``high``, ``low``, ``close``, ``volume``.
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")

    out = df.copy()
    close = out["close"].astype(float)

    out["RSI"] = compute_rsi(close, window=14)
    macd, macd_signal = compute_macd(close, window_fast=12, window_slow=26, window_sign=9)
    out["MACD"] = macd
    out["MACD_signal"] = macd_signal

    bb_m, bb_h, bb_l = compute_bollinger_bands(close, window=20, num_std=2.0)
    out["bb_bbm"] = bb_m
    out["bb_bbh"] = bb_h
    out["bb_bbl"] = bb_l

    out["Volatility"] = close.pct_change().rolling(window=20).std()
    out["SMA_50"] = close.rolling(window=50).mean()
    out["EMA_200"] = close.ewm(span=200, adjust=False).mean()
    out["Target_Price"] = close.shift(-1)

    if drop_na:
        out = out.dropna().reset_index(drop=True)

    return out
