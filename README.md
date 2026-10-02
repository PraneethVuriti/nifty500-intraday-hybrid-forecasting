# Bridging Econometrics and Deep Learning: A Hybrid Framework for Intraday Return and Volatility Forecasting in NIFTY 500

**MSc Applied Data Science dissertation · University of Essex · 2025**
**Author:** Praneeth Vuriti · **Supervisor:** Gao Tao

## In 30 seconds

- **The question:** Can combining classic statistical forecasting models (ARIMA, GARCH) with deep learning (LSTM, Transformer) predict short-term Indian stock returns better than either approach on its own?
- **What I built:** An end-to-end Python pipeline over 10 years of minute-level stock data (15M+ rows): data cleaning, technical-indicator features, 7 baseline models, 9 hybrid models, and a trading backtest with transaction costs.
- **What I found:** The **ARIMA + LSTM hybrid** came out on top in the overall ranking. It turned its forecasts into the best risk-adjusted trading return (**Sharpe ratio 2.96**, tied with a plain LSTM) and had the lowest forecast error relative to a naive "no change" guess (**Theil's U 0.72**). Simple two-model hybrids beat a more complex four-model stack.
- **Skills shown:** time-series forecasting, econometrics, deep learning (TensorFlow/Keras), feature engineering, backtesting, model evaluation.

## Results

Hourly return forecasts for a sample NIFTY stock (COFORGE), evaluated on held-out 2023 data. The Sharpe ratio is for a simple long/short strategy that follows each model's forecast, with next-bar execution and 2 bp trading costs. Lower MAE/RMSE is better; a higher Sharpe is better.

| Model | Type | MAE | RMSE | Sharpe ratio |
|---|---|---:|---:|---:|
| **ARIMA + LSTM (HYB2)** | Hybrid | 0.00387 | 0.00612 | **2.96** |
| LSTM | Deep learning | 0.00389 | 0.00612 | 2.96 |
| Linear Regression | Baseline | 0.00396 | 0.00586 | 2.72 |
| Linear Regression + LSTM (HYB9) | Hybrid | 0.00379 | 0.00587 | 2.43 |
| Transformer | Deep learning | 0.00389 | 0.00613 | 1.87 |
| ARIMA + XGBoost + LSTM → LR (HYB1) | Hybrid | 0.00385 | 0.00606 | 1.27 |
| ARIMA + Random Forest (HYB5) | Hybrid | **0.00371** | **0.00567** | 1.10 |
| Random Forest | Machine learning | 0.00393 | 0.00575 | 1.10 |
| ARIMA | Baseline | 0.00388 | 0.00614 | −1.87 |
| GARCH(1,1) | Baseline | 0.01710 | 0.01801 | 1.87 |
| *Naive persistence (benchmark)* | — | 0.00576 | 0.00855 | 1.87 |

*Selected models shown. All figures come from the notebook's final evaluation table (with trading costs); Table 5.1 of [`dissertation_report.pdf`](./dissertation_report.pdf) reports the same values. The full table of all 16 models plus the naive benchmark (with directional accuracy, Theil's U and cumulative return) is in the notebook.*

**Takeaways**

- The **lowest raw forecast error** came from the Random Forest hybrids (ARIMA+RF), but they produced weaker trading signals (Sharpe 1.10).
- The **best trading performance** came from the LSTM-based models. ARIMA+LSTM matched the plain LSTM on Sharpe and slightly improved its error metrics.
- **More complexity didn't help.** The four-model ARIMA+XGBoost+LSTM→LR stack reached a Sharpe of only 1.27, against 2.96 for the two-model ARIMA+LSTM pairing.

### Forecast error by model

![RMSE by model — lower is better](images/rmse_by_model.png)

### Accuracy vs. a naive forecast (Theil's U)

Values below 1.0 mean the model beats a naive "next return = last return" forecast. ARIMA+LSTM scores lowest (0.72).

![Theil's U by model — lower is better](images/theils_u_by_model.png)

## Problem

Can hybrid models combining deep learning and econometrics outperform traditional models in forecasting intraday returns and volatility in NIFTY 500 equities?

The stock market is volatile, noisy, and non-linear. Traditional econometric models (ARIMA, GARCH, linear regression) are interpretable but assume linearity and struggle with high-frequency jumps. Deep learning models (LSTM, Transformers) capture non-linear structure but act as black boxes. This project builds and evaluates nine hybrid architectures that combine both approaches.

## Data

Minute-level OHLCV data for NIFTY 500 constituents (2015–2025), sourced from [Kaggle: Algo Trading Data — NIFTY 100 with Indicators](https://www.kaggle.com/datasets/debashis74017/algo-trading-data-nifty-100-data-with-indicators). A representative 20-stock sample was used for feature engineering and model training due to compute constraints. Data is split chronologically: train 2015–2022, validation 2023, test 2024–2025.

## Methods

**Baselines:** ARIMA, GARCH(1,1), Linear Regression
**ML/DL models:** Random Forest, XGBoost, LSTM, encoder-only Transformer (self-attention, sinusoidal positional encoding)
**Hybrids (9 total):** ARIMA+XGBoost+LSTM→LR, ARIMA+LSTM, GARCH+LSTM, GARCH+Random Forest, ARIMA+Random Forest, LSTM+Random Forest, ARIMA+Transformer→LR, Transformer→LR, Linear Regression+LSTM

**Feature engineering:** RSI, MACD, VWAP, Bollinger Bands, realised volatility, lagged returns/indicators, RSI×MACD interaction term.

**Evaluation:** MAE, RMSE, Theil's U, directional accuracy, Sharpe ratio (long/short strategy), rolling-window backtesting, residual diagnostics (Ljung-Box, Q-Q).

## Repository contents

- [`forecasting_notebook.ipynb`](./forecasting_notebook.ipynb): the full implementation, covering the data pipeline, feature engineering, all baseline/ML/DL/hybrid models, evaluation, and rolling-window backtests.
- [`dissertation_report.pdf`](./dissertation_report.pdf): the full written dissertation (abstract, literature review, methodology, results, conclusion).
- [`presentation.pdf`](./presentation.pdf): summary presentation slides.
- [`images/`](./images): charts exported from the notebook's outputs.
- [`requirements.txt`](./requirements.txt): Python libraries used by the notebook.

## Running the notebook

The notebook was developed in Google Colab. It mounts Google Drive and downloads the dataset with `kagglehub` (this needs Kaggle credentials). To run it locally, install the dependencies and update the `BASE_DIR` data paths:

```bash
pip install -r requirements.txt
```

## Tech stack

Python · Pandas · NumPy · Statsmodels · `arch` · Scikit-learn · XGBoost · TensorFlow/Keras · Matplotlib/Seaborn
