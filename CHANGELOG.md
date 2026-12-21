# Changelog

All notable changes to **StockLens** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Added
- **Reusable Python package (`src/stocklens/`)** extracted from `stocklens2.ipynb`:
  - `indicators.py`: Pure `pandas`/`numpy` technical indicators — RSI (14), MACD (12/26/9), MACD Signal, Bollinger Bands (20, 2σ), rolling Volatility, SMA_50, and EMA_200.
  - `data.py`: `prepare_stock_data()` with optional live `yfinance` download and deterministic offline synthetic OHLCV fallback, `create_time_series_data()` sliding-window builder, and `prepare_and_combine_stock_data()`.
  - `model.py`: Lightweight `StockLensPredictor` (flattened sliding-window Ridge regression baseline with optional model save/load, MAE/RMSE/MAPE/R² evaluation metrics, and next-day forecast).
- **Fixed inverse-scaling bug** present in the original notebook's `test_stock_model()` where a multi-column placeholder was passed to a 1-column `output_scaler`.
- **Interactive Streamlit dashboard (`app.py`)** with offline demo mode, ticker selector, Price + SMA/EMA/Bollinger Bands chart, RSI/MACD panels, and train/evaluate/forecast workflow.
- **Offline test suite (`tests/`)** covering indicators, data prep, synthetic fallback, sliding windows, predictor lifecycle, and Streamlit `AppTest` smoke tests.
- **CI/CD workflow** (`.github/workflows/ci.yml`) running `ruff check`, `ruff format --check`, and `pytest`.
- **Documentation & Pages**: MIT `LICENSE`, polished `README.md`, `CHANGELOG.md`, `pyproject.toml`, `.gitignore`, and `docs/index.html` landing page.
- Preserved original `stocklens2.ipynb` Colab notebook.
