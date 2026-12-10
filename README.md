# Predictive Forecasting of Care Load & Placement Demand (UAC Program)

End-to-end time-series and machine learning forecasting pipeline and interactive Streamlit decision-support system built on U.S. Department of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) data (2023–2025).

## Project Structure
- `scripts/01_preprocess_and_eda.py`: Cleans raw HHS records, reconstructs daily continuity across 1,075 days, performs weekly seasonal decomposition, and saves EDA visuals.
- `scripts/02_feature_engineering.py`: Generates 41 leak-free features including lags (`t-1`, `t-7`, `t-14`), rolling statistics, net flow pressure (`Transfers - Discharges`), and US federal holiday indicators.
- `scripts/03_train_and_evaluate.py`: Trains and evaluates 6 models (Naive Persistence, 7-Day Moving Average, SARIMA, Holt-Winters Exponential Smoothing, Random Forest, Gradient Boosting) using strict chronological splits, walk-forward validation, and custom HHS KPIs.
- `scripts/04_generate_reports.py`: Generates the Technical Research Report and Executive Summary PDFs in `docs/`.
- `app.py`: Interactive Streamlit dashboard featuring horizon controls, model toggles, 95% confidence intervals, and scenario comparisons.

## Live Dashboard
- **Streamlit App:** https://uac-care-forecasting-4wehpdlsgw7ttbknv3cjf2.streamlit.app
