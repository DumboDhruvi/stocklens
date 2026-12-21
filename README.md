# StockLens — Technical Analysis & Time-Series Stock Forecasting

[![CI](https://github.com/DumboDhruvi/stocklens/actions/workflows/ci.yml/badge.svg)](https://github.com/DumboDhruvi/stocklens/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg)](https://streamlit.io/)
[![Release](https://img.shields.io/github/v/release/DumboDhruvi/stocklens)](https://github.com/DumboDhruvi/stocklens/releases)

**StockLens** is a clean, offline-ready Python toolkit and interactive Streamlit dashboard for stock technical-indicator engineering and sliding-window price forecasting. Extracted and modernized from the original `stocklens2.ipynb` Colab notebook, it computes RSI, MACD, Bollinger Bands, rolling Volatility, SMA, and EMA in pure `pandas`/`numpy` and supports optional live `yfinance` feeds with deterministic synthetic market data fallback.

> 📖 **Docs & Landing Page:** [https://dumbodhruvi.github.io/stocklens/](https://dumbodhruvi.github.io/stocklens/)

---

## Key Features

- **Pure-Python Technical Indicators (`stocklens.indicators`):** RSI (14), MACD (12/26/9) + Signal, Bollinger Bands (20, 2σ), 20-day Volatility, SMA_50, and EMA_200 — zero heavy TA C-extension required.
- **Offline-First Data Pipeline (`stocklens.data`):** Optional live `yfinance` fetch with graceful deterministic synthetic OHLCV fallback, chronological train/test splits (preventing future leakage), and sliding-window sequence generation.
- **Lightweight Forecasting Engine (`stocklens.model`):** CPU-friendly sliding-window Ridge regression baseline with properly fixed 1D `output_scaler` inverse transformation, model serialization, and MAE/RMSE/MAPE/R² evaluation metrics.
- **Interactive Streamlit Dashboard (`app.py`):** Select tickers, toggle live vs. offline demo data, inspect Price/Bollinger/MA and RSI/MACD charts, and run interactive train/evaluate/forecast experiments.
- **Original Notebook Preserved:** `stocklens2.ipynb` remains available for reference (Keras LSTM exploration).

---

## Project Structure

```text
app.py                          # Interactive Streamlit dashboard
src/stocklens/
  __init__.py                   # Public package API & version
  indicators.py                 # RSI, MACD, Bollinger Bands, Volatility, SMA/EMA
  data.py                       # OHLCV loader, synthetic fallback, sliding windows
  model.py                      # StockLensPredictor & EvaluationMetrics
tests/
  test_stocklens.py             # Offline unit tests for data, indicators, and model
  test_dashboard.py             # Streamlit AppTest smoke test
docs/
  index.html                    # GitHub Pages landing & documentation site
stocklens2.ipynb                # Original Colab notebook (LSTM prototype)
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/DumboDhruvi/stocklens.git
cd stocklens
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ui]"

# Optional: enable live Yahoo Finance downloads
pip install -e ".[live]"
```

### 2. Launch the Interactive Dashboard

```bash
streamlit run app.py
```

By default, StockLens runs completely offline using deterministic synthetic OHLCV data. Toggle **Attempt Live yfinance Data** in the sidebar to pull live market quotes when online.

### 3. Programmatic Usage

```python
from stocklens import StockLensPredictor, prepare_and_combine_stock_data

predictor = StockLensPredictor(alpha=1.0)
X_train, X_test, y_train, y_test = prepare_and_combine_stock_data(
    tickers=["AAPL", "TSLA"],
    input_scaler=predictor.input_scaler,
    output_scaler=predictor.output_scaler,
    window_size=30,
    use_live_data=False,  # deterministic offline mode
)
predictor.fit(X_train, y_train)
metrics, y_true, y_pred = predictor.evaluate(X_test, y_test)
print(metrics)
```

---

## Quality Checks

```bash
ruff check src tests app.py
ruff format --check src tests app.py
pytest --tb=short
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
