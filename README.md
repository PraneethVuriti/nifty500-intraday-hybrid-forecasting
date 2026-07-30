# Bridging Econometrics and Deep Learning: A Hybrid Framework for Intraday Return and Volatility Forecasting in NIFTY 500

MSc dissertation (Applied Data Science, University of Essex, 2025) investigating whether hybrid models that combine econometric forecasting with deep learning can outperform either approach alone on intraday stock return and volatility forecasting.

**Author:** Praneeth Vuriti · **Supervisor:** Gao Tao · **Programme:** MSc Applied Data Science, University of Essex

## Problem

Can hybrid models combining deep learning and econometrics outperform traditional models in forecasting intraday returns and volatility in NIFTY 500 equities?

The stock market is volatile, noisy, and non-linear. Traditional econometric models (ARIMA, GARCH, linear regression) are interpretable but assume linearity and struggle with high-frequency jumps. Deep learning models (LSTM, Transformers) capture non-linear structure but act as black boxes. This project builds and evaluates nine hybrid architectures that combine both approaches.

## Data

Minute-level OHLCV data for NIFTY 500 constituents (2015–2025), sourced from [Kaggle: Algo Trading Data — NIFTY 100 with Indicators](https://www.kaggle.com/datasets/debashis74017/algo-trading-data-nifty-100-data-with-indicators). A representative 20-stock sample was used for feature engineering and model training due to compute constraints.

## Methods

**Baselines:** ARIMA, GARCH(1,1), Linear Regression
**ML/DL models:** Random Forest, LSTM, encoder-only Transformer (self-attention, sinusoidal positional encoding)
**Hybrids (9 total):** ARIMA+XGBoost+LSTM→LR, ARIMA+LSTM, GARCH+LSTM, GARCH+Random Forest, ARIMA+Random Forest, LSTM+Random Forest, ARIMA+Transformer→LR, Transformer→LR, Linear Regression+LSTM

**Feature engineering:** RSI, MACD, VWAP, Bollinger Bands, realised volatility, lagged returns/indicators, RSI×MACD interaction term.

**Evaluation:** MAE, RMSE, Theil's U, directional accuracy, Sharpe ratio (long/short strategy), rolling-window backtesting, residual diagnostics (Ljung-Box, Q-Q).

## Key results

| Model | MAE | RMSE | Sharpe |
|---|---|---|---|
| **HYB2 (ARIMA+LSTM)** | 0.00387 | 0.00612 | **2.96** |
| LSTM (baseline) | 0.00389 | 0.00612 | 2.96 |
| Linear Regression | 0.00396 | 0.00586 | 2.72 |
| ARIMA | 0.00388 | 0.00614 | — |
| GARCH | 0.01710 | 0.01801 | — |

The **ARIMA+LSTM hybrid** was the strongest overall performer: lowest error among top models, Theil's U of 0.72 (28% RMSE reduction vs. a naive forecast), and the highest risk-adjusted return of any model tested. Simpler two-stage hybrids consistently beat more complex stacked ensembles — the four-model ARIMA+XGBoost+LSTM→LR stack underperformed the plain ARIMA+LSTM pairing, suggesting added complexity introduced noise rather than signal.

Full methodology, literature review, and results are in [`dissertation_report.pdf`](./dissertation_report.pdf).

## Repository contents

- [`forecasting_notebook.ipynb`](./forecasting_notebook.ipynb) — full implementation: data pipeline, feature engineering, all baseline/ML/DL/hybrid models, evaluation, and rolling-window backtests.
- [`dissertation_report.pdf`](./dissertation_report.pdf) — full written dissertation (abstract, literature review, methodology, results, conclusion).
- [`presentation.pdf`](./presentation.pdf) — summary presentation slides.

## Tech stack

Python · Pandas · NumPy · Statsmodels · `arch` · Scikit-learn · XGBoost · TensorFlow/Keras
