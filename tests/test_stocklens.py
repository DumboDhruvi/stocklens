"""Offline unit tests for StockLens data, technical indicators, and predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stocklens.data import (
    FEATURE_COLUMNS,
    create_time_series_data,
    generate_synthetic_ohlcv,
    prepare_and_combine_stock_data,
    prepare_stock_data,
)
from stocklens.indicators import (
    add_technical_indicators,
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
)
from stocklens.model import StockLensPredictor


def test_generate_synthetic_ohlcv_is_deterministic() -> None:
    df1 = generate_synthetic_ohlcv("AAPL", "2021-01-01", "2022-01-01")
    df2 = generate_synthetic_ohlcv("AAPL", "2021-01-01", "2022-01-01")
    assert df1.equals(df2)
    assert set(["date", "open", "high", "low", "close", "volume"]).issubset(df1.columns)
    assert (df1["high"] >= df1["low"]).all()


def test_technical_indicators_ranges_and_columns() -> None:
    raw = generate_synthetic_ohlcv("MSFT", "2020-01-01", "2023-01-01")
    rsi = compute_rsi(raw["close"], window=14)
    assert ((rsi >= 0.0) & (rsi <= 100.0)).all()

    macd, signal = compute_macd(raw["close"])
    assert len(macd) == len(raw) and len(signal) == len(raw)

    bbm, bbh, bbl = compute_bollinger_bands(raw["close"])
    valid = bbm.dropna().index
    assert (bbh.loc[valid] >= bbm.loc[valid]).all()
    assert (bbm.loc[valid] >= bbl.loc[valid]).all()

    enriched = add_technical_indicators(raw)
    assert not enriched.isna().any().any()
    assert all(col in enriched.columns for col in FEATURE_COLUMNS)
    assert "Target_Price" in enriched.columns


def test_prepare_stock_data_offline_fallback() -> None:
    df, source = prepare_stock_data("GOOGL", "2020-01-01", "2023-01-01", use_live_data=False)
    assert source == "synthetic"
    assert len(df) > 200


def test_create_time_series_data_shapes_and_validation() -> None:
    arr = np.arange(100, dtype=float).reshape(50, 2)
    x_seq, y_seq = create_time_series_data(arr, window_size=10)
    assert x_seq.shape == (40, 10, 2)
    assert y_seq.shape == (40, 2)

    with pytest.raises(ValueError, match="2D"):
        create_time_series_data(np.arange(10), window_size=3)
    with pytest.raises(ValueError, match="smaller"):
        create_time_series_data(arr, window_size=50)


def test_predictor_train_evaluate_and_save_load(tmp_path: Path) -> None:
    predictor = StockLensPredictor(alpha=1.0)
    x_train, x_test, y_train, y_test = prepare_and_combine_stock_data(
        tickers=["AAPL", "TSLA"],
        input_scaler=predictor.input_scaler,
        output_scaler=predictor.output_scaler,
        start_date="2020-01-01",
        end_date="2023-06-01",
        test_size=0.2,
        window_size=20,
        use_live_data=False,
    )
    predictor.fit(x_train, y_train)
    metrics, y_true, y_pred = predictor.evaluate(x_test, y_test)

    assert len(y_true) == len(y_pred) == len(x_test)
    assert metrics.mae >= 0.0
    assert metrics.rmse >= metrics.mae
    assert np.isfinite(metrics.mape)
    assert np.isfinite(metrics.r2)

    model_file = tmp_path / "stocklens_model.pkl"
    predictor.save(model_file)
    loaded = StockLensPredictor.load(model_file)
    loaded_preds = loaded.predict(x_test)
    np.testing.assert_allclose(y_pred, loaded_preds)
