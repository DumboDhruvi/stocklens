"""Interactive Streamlit dashboard for StockLens — Technical Analysis & Price Forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from stocklens.data import (
    FEATURE_COLUMNS,
    prepare_and_combine_stock_data,
    prepare_stock_data,
)
from stocklens.model import StockLensPredictor

DEFAULT_TICKERS = ["AAPL", "TSLA", "GOOGL", "AMZN", "MSFT", "NVDA"]


def main() -> None:
    st.set_page_config(
        page_title="StockLens — Technical Analysis & Forecasting",
        page_icon="📈",
        layout="wide",
    )

    st.title("📈 StockLens — Technical Analysis & Price Forecasting")
    st.caption(
        "Explore technical indicators (RSI, MACD, Bollinger Bands, SMA/EMA) and train a "
        "sliding-window forecasting model. Runs 100% offline with deterministic synthetic data "
        "when live market data is disabled or unavailable."
    )

    with st.sidebar:
        st.header("Configuration")
        selected = st.selectbox("Ticker Symbol", options=DEFAULT_TICKERS, index=0)
        custom_ticker = st.text_input("Or Custom Ticker", value="")
        ticker = custom_ticker.strip().upper() or selected

        start_date = st.text_input("Start Date", value="2020-01-01")
        end_date = st.text_input("End Date", value="2024-01-01")
        use_live = st.toggle("Attempt Live yfinance Data", value=False)

        st.divider()
        st.subheader("Model Settings")
        window_size = st.slider("Sliding Window (days)", min_value=10, max_value=60, value=30)
        test_size = st.slider(
            "Test Split Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05
        )
        alpha = st.slider("Ridge Regularization (alpha)", 0.1, 10.0, 1.0, 0.1)

    try:
        df, source = prepare_stock_data(
            ticker,
            start_date=start_date,
            end_date=end_date,
            use_live_data=use_live,
        )
    except ValueError as exc:
        st.error(f"Could not prepare data for {ticker}: {exc}")
        return

    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    delta_close = float(latest["close"] - prev["close"])
    delta_pct = (delta_close / float(prev["close"]) * 100.0) if prev["close"] else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{ticker} Close", f"${latest['close']:.2f}", f"{delta_pct:+.2f}%")
    m2.metric("RSI (14)", f"{latest['RSI']:.1f}")
    m3.metric("Volatility (20d)", f"{latest['Volatility']:.4f}")
    m4.metric("Data Source", source.upper())

    tab_chart, tab_indicators, tab_forecast, tab_data = st.tabs(
        ["Price & Bands", "RSI & MACD", "Train & Forecast", "Raw Features"]
    )

    with tab_chart:
        st.subheader(f"{ticker} Close Price with Moving Averages & Bollinger Bands")
        price_df = df.set_index("date")[["close", "SMA_50", "EMA_200", "bb_bbh", "bb_bbl"]]
        st.line_chart(price_df, use_container_width=True)

    with tab_indicators:
        col_rsi, col_macd = st.columns(2)
        with col_rsi:
            st.subheader("RSI (14)")
            st.line_chart(df.set_index("date")[["RSI"]], use_container_width=True)
        with col_macd:
            st.subheader("MACD vs Signal")
            st.line_chart(df.set_index("date")[["MACD", "MACD_signal"]], use_container_width=True)

    with tab_forecast:
        st.subheader(f"Sliding-Window Price Forecasting ({ticker})")
        st.caption(
            "Fits a chronological train/test split using StockLensPredictor (Ridge regression "
            "over flattened technical-indicator lag windows) with proper 1D inverse scaling."
        )

        predictor = StockLensPredictor(alpha=alpha)
        x_train, x_test, y_train, y_test = prepare_and_combine_stock_data(
            tickers=[ticker],
            input_scaler=predictor.input_scaler,
            output_scaler=predictor.output_scaler,
            start_date=start_date,
            end_date=end_date,
            test_size=test_size,
            window_size=window_size,
            use_live_data=use_live,
        )
        predictor.fit(x_train, y_train)
        metrics, y_true, y_pred = predictor.evaluate(x_test, y_test)

        # Next-day forecast using the most recent window
        last_window_raw = df[FEATURE_COLUMNS].to_numpy(dtype=float)[-window_size:]
        last_window_scaled = predictor.input_scaler.transform(last_window_raw)
        next_day_price = float(predictor.predict(np.expand_dims(last_window_scaled, axis=0))[0])

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("MAE ($)", f"{metrics.mae:.2f}")
        k2.metric("RMSE ($)", f"{metrics.rmse:.2f}")
        k3.metric("MAPE (%)", f"{metrics.mape * 100:.2f}%")
        k4.metric("R² Score", f"{metrics.r2:.3f}")
        k5.metric("Next-Day Forecast", f"${next_day_price:.2f}")

        pred_df = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
        st.line_chart(pred_df, use_container_width=True)

    with tab_data:
        st.subheader("Engineered Feature Matrix (Latest 25 Rows)")
        st.dataframe(df.tail(25), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
