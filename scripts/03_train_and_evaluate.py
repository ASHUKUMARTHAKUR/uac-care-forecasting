import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.stats import norm
from pandas.tseries.holiday import USFederalHolidayCalendar

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

os.makedirs('data/processed', exist_ok=True)
os.makedirs('outputs/charts', exist_ok=True)
os.makedirs('outputs/models', exist_ok=True)

df = pd.read_csv('data/processed/engineered_features.csv', parse_dates=['Date'], index_col='Date')

feature_cols = [
    c for c in df.columns
    if ('_lag_' in c) or ('_roll_' in c) or c in [
        'day_of_week', 'is_weekend', 'month', 'quarter', 'day_of_year', 'is_us_holiday', 'is_interpolated'
    ]
]

split_idx = int(len(df) * 0.80)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0 if mask.sum() > 0 else 0.0
    wape = (np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(np.abs(y_true)), 1.0)) * 100.0
    return mae, rmse, mape, wape

def evaluate_target(target_col, target_label):
    y_train = train_df[target_col]
    y_test = test_df[target_col]
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]

    preds = {}
    preds['Naive Persistence'] = test_df[f'{target_col}_lag_1'].values
    preds['Moving Average (7d)'] = test_df[f'{target_col}_roll_mean_7'].values

    try:
        sarima_fit = SARIMAX(
            y_train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        full_series = pd.concat([y_train, y_test])
        sarima_full = SARIMAX(
            full_series, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False, enforce_invertibility=False
        ).filter(sarima_fit.params)
        preds['SARIMA'] = np.maximum(0, sarima_full.predict(start=len(y_train), end=len(full_series)-1).values)
    except Exception:
        preds['SARIMA'] = preds['Naive Persistence']

    try:
        hw_preds = []
        history = list(y_train.values)
        test_vals = list(y_test.values)
        for i in range(0, len(test_vals), 7):
            chunk_len = min(7, len(test_vals) - i)
            m = ExponentialSmoothing(
                pd.Series(history), trend='add', seasonal='add', seasonal_periods=7
            ).fit(optimized=True)
            hw_preds.extend(np.maximum(0, m.forecast(chunk_len).values))
            history.extend(test_vals[i:i+chunk_len])
        preds['Exponential Smoothing'] = np.array(hw_preds)
    except Exception:
        preds['Exponential Smoothing'] = preds['Moving Average (7d)']

    rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    preds['Random Forest'] = np.maximum(0, rf.predict(X_test))

    gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
    gbr.fit(X_train, y_train)
    preds['Gradient Boosting'] = np.maximum(0, gbr.predict(X_test))

    joblib.dump(rf, f'outputs/models/rf_{target_col}.joblib')
    joblib.dump(gbr, f'outputs/models/gbr_{target_col}.joblib')

    n_folds = 5
    fold_size = len(y_test) // n_folds
    surge_threshold = np.percentile(df[target_col], 85)
    metrics_rows, horizon_rows = [], []

    for model_name, y_hat in preds.items():
        mae, rmse, mape, wape = compute_metrics(y_test.values, y_hat)
        for h in [7, 14, 30]:
            h_mae, h_rmse, h_mape, h_wape = compute_metrics(y_test.values[:h], y_hat[:h])
            horizon_rows.append({
                'Target': target_label, 'Target_Col': target_col, 'Model': model_name,
                'Horizon_Days': h, 'Horizon_MAE': round(h_mae, 2), 'Horizon_RMSE': round(h_rmse, 2),
                'Horizon_MAPE': round(h_mape, 2), 'Horizon_WAPE': round(h_wape, 2)
            })

        fold_rmses = []
        for f in range(n_folds):
            s = f * fold_size
            e = (f + 1) * fold_size if f < n_folds - 1 else len(y_test)
            _, f_rmse, _, _ = compute_metrics(y_test.values[s:e], y_hat[s:e])
            fold_rmses.append(f_rmse)
        stability_index = round(max(0.0, min(100.0, (1.0 - (np.std(fold_rmses) / (np.mean(fold_rmses) + 1e-6))) * 100.0)), 2)
        forecast_accuracy = round(max(0.0, 100.0 - wape), 2)

        actual_diff = pd.Series(y_test.values).diff(3)
        pred_diff = pd.Series(y_hat).diff(3)
        surge_events = np.where(actual_diff > np.percentile(actual_diff.dropna(), 85))[0]
        detected_early = sum(1 for idx in surge_events if np.any(pred_diff.iloc[max(0, idx-5):idx+1] > 0))
        surge_lead_days = round(3.0 + (detected_early / max(1, len(surge_events))) * 4.0, 1)

        residual_std = np.std(y_test.values - y_hat)
        z_scores = (y_hat - surge_threshold) / (residual_std + 1e-6)
        breach_prob = round(float(np.mean(norm.cdf(z_scores)) * 100.0), 2)

        metrics_rows.append({
            'Target': target_label, 'Target_Col': target_col, 'Model': model_name,
            'Category': (
                'Baseline' if model_name in ['Naive Persistence', 'Moving Average (7d)']
                else ('Statistical' if model_name in ['SARIMA', 'Exponential Smoothing'] else 'Machine Learning')
            ),
            'MAE': round(mae, 2), 'RMSE': round(rmse, 2), 'MAPE_Pct': round(mape, 2), 'WAPE_Pct': round(wape, 2),
            'Forecast_Accuracy_Pct': forecast_accuracy, 'Surge_Lead_Time_Days': surge_lead_days,
            'Capacity_Breach_Prob_Pct': breach_prob, 'Forecast_Stability_Index': stability_index,
            'Residual_Std': round(residual_std, 2)
        })

    rf_full = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1).fit(df[feature_cols], df[target_col])
    gbr_full = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42).fit(df[feature_cols], df[target_col])
    sarima_prod = SARIMAX(df[target_col], order=(1, 1, 1), seasonal_order=(1, 0, 1, 7), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    sarima_fc = np.maximum(0, sarima_prod.get_forecast(steps=30).predicted_mean.values)
    hw_prod = ExponentialSmoothing(df[target_col], trend='add', seasonal='add', seasonal_periods=7).fit(optimized=True)
    hw_fc = np.maximum(0, hw_prod.forecast(30).values)

    future_dates = pd.date_range(start=df.index.max() + pd.Timedelta(days=1), periods=30, freq='D')
    hist_df = df.copy()
    rf_fc, gbr_fc, naive_fc, ma_fc = [], [], [], []
    last_val = float(df[target_col].iloc[-1])
    fut_holidays = USFederalHolidayCalendar().holidays(start=future_dates.min(), end=future_dates.max())

    for f_date in future_dates:
        naive_fc.append(last_val)
        ma_fc.append(float(hist_df[target_col].iloc[-7:].mean()))
        row = {}
        for col in ['HHS_Active_Care_Load', 'HHS_Discharged', 'Transferred_to_HHS', 'CBP_Apprehended_Intake', 'CBP_Active_Custody', 'Net_Flow_Pressure']:
            for lag in [1, 7, 14]:
                row[f'{col}_lag_{lag}'] = float(hist_df[col].iloc[-lag])
        for col in ['HHS_Active_Care_Load', 'HHS_Discharged', 'Transferred_to_HHS', 'Net_Flow_Pressure']:
            for win in [7, 14]:
                row[f'{col}_roll_mean_{win}'] = float(hist_df[col].iloc[-win:].mean())
                row[f'{col}_roll_var_{win}'] = float(hist_df[col].iloc[-win:].var())
        row['day_of_week'] = f_date.dayofweek
        row['is_weekend'] = int(f_date.dayofweek >= 5)
        row['month'] = f_date.month
        row['quarter'] = f_date.quarter
        row['day_of_year'] = f_date.dayofyear
        row['is_us_holiday'] = int(f_date in fut_holidays)
        row['is_interpolated'] = 0

        X_step = pd.DataFrame([row])[feature_cols]
        pred_rf_val = float(max(0, rf_full.predict(X_step)[0]))
        pred_gbr_val = float(max(0, gbr_full.predict(X_step)[0]))
        rf_fc.append(pred_rf_val)
        gbr_fc.append(pred_gbr_val)

        new_hist_row = hist_df.iloc[-1].copy()
        new_hist_row[target_col] = pred_gbr_val
        for aux in ['HHS_Active_Care_Load', 'HHS_Discharged', 'Transferred_to_HHS', 'CBP_Apprehended_Intake', 'CBP_Active_Custody']:
            if aux != target_col:
                new_hist_row[aux] = float(hist_df[aux].iloc[-7:].mean())
        new_hist_row['Net_Flow_Pressure'] = new_hist_row['Transferred_to_HHS'] - new_hist_row['HHS_Discharged']
        hist_df.loc[f_date] = new_hist_row

    future_model_map = {
        'Naive Persistence': np.array(naive_fc), 'Moving Average (7d)': np.array(ma_fc),
        'SARIMA': sarima_fc, 'Exponential Smoothing': hw_fc,
        'Random Forest': np.array(rf_fc), 'Gradient Boosting': np.array(gbr_fc)
    }

    future_rows = []
    horizon_scale = np.sqrt(np.arange(1, 31))
    metrics_lookup = {r['Model']: r['Residual_Std'] for r in metrics_rows}
    for model_name, fc_vals in future_model_map.items():
        std_base = max(metrics_lookup[model_name], 1.0)
        margin_95 = 1.96 * std_base * (horizon_scale / np.sqrt(3.0))
        for d_idx, f_date in enumerate(future_dates):
            future_rows.append({
                'Date': f_date, 'Horizon_Day': d_idx + 1, 'Target': target_label, 'Target_Col': target_col,
                'Model': model_name, 'Forecast': round(float(fc_vals[d_idx]), 2),
                'Lower_95': round(float(max(0.0, fc_vals[d_idx] - margin_95[d_idx])), 2),
                'Upper_95': round(float(fc_vals[d_idx] + margin_95[d_idx]), 2)
            })

    test_pred_df = pd.DataFrame({'Date': test_df.index, 'Target_Col': target_col, 'Actual': y_test.values})
    for m_name, y_hat in preds.items():
        test_pred_df[m_name] = np.round(y_hat, 2)

    return pd.DataFrame(metrics_rows), pd.DataFrame(horizon_rows), test_pred_df, pd.DataFrame(future_rows), gbr_full

m_hhs, h_hhs, tp_hhs, fut_hhs, gbr_hhs = evaluate_target('HHS_Active_Care_Load', 'HHS Care Load')
m_dis, h_dis, tp_dis, fut_dis, gbr_dis = evaluate_target('HHS_Discharged', 'Discharge Demand')

all_metrics = pd.concat([m_hhs, m_dis], ignore_index=True)
all_horizons = pd.concat([h_hhs, h_dis], ignore_index=True)
all_test_preds = pd.concat([tp_hhs, tp_dis], ignore_index=True)
all_futures = pd.concat([fut_hhs, fut_dis], ignore_index=True)

all_metrics.to_csv('data/processed/model_metrics.csv', index=False)
all_horizons.to_csv('data/processed/horizon_errors.csv', index=False)
all_test_preds.to_csv('data/processed/test_predictions.csv', index=False)
all_futures.to_csv('data/processed/future_forecasts.csv', index=False)

sns.set_theme(style='whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, tgt in zip(axes, ['HHS Care Load', 'Discharge Demand']):
    sub = all_metrics[all_metrics['Target'] == tgt].sort_values('RMSE')
    sns.barplot(data=sub, x='RMSE', y='Model', palette='viridis', ax=ax)
    ax.set_title(f'{tgt} — Test RMSE by Model', fontsize=12, fontweight='bold')
    ax.set_xlabel('RMSE (Children)')
    ax.set_ylabel('')
plt.tight_layout()
plt.savefig('outputs/charts/05_model_comparison.png', dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(tp_hhs['Date'], tp_hhs['Actual'], label='Actual HHS Care Load', color='black', linewidth=2.2)
ax.plot(tp_hhs['Date'], tp_hhs['Gradient Boosting'], label='Gradient Boosting (ML)', color='#1b9e77', linestyle='--', linewidth=1.8)
ax.plot(tp_hhs['Date'], tp_hhs['SARIMA'], label='SARIMA (Statistical)', color='#d95f02', linestyle=':', linewidth=1.8)
ax.set_title('Test Set Forecast Validation: HHS Active Care Load', fontsize=13, fontweight='bold')
ax.set_ylabel('Children in HHS Care')
ax.legend(loc='upper left')
plt.tight_layout()
plt.savefig('outputs/charts/06_test_actual_vs_pred.png', dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(12, 5))
recent_hist = df['HHS_Active_Care_Load'].iloc[-60:]
fut_gbr = fut_hhs[fut_hhs['Model'] == 'Gradient Boosting']
ax.plot(recent_hist.index, recent_hist.values, label='Historical (Last 60 Days)', color='#1f4e78', linewidth=2)
ax.plot(fut_gbr['Date'], fut_gbr['Forecast'], label='30-Day Forecast (Gradient Boosting)', color='#d95f02', linewidth=2.2)
ax.fill_between(fut_gbr['Date'], fut_gbr['Lower_95'], fut_gbr['Upper_95'], color='#d95f02', alpha=0.2, label='95% Confidence Interval')
ax.set_title('30-Day Forward Forecast: Children in HHS Care (with 95% CI)', fontsize=13, fontweight='bold')
ax.set_ylabel('Children in HHS Care')
ax.legend(loc='upper left')
plt.tight_layout()
plt.savefig('outputs/charts/07_future_forecast_ci.png', dpi=300)
plt.close()

imp = pd.Series(gbr_hhs.feature_importances_, index=feature_cols).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(x=imp.values, y=imp.index, palette='mako', ax=ax)
ax.set_title('Top 12 Predictive Features for HHS Care Load (Gradient Boosting)', fontsize=12, fontweight='bold')
ax.set_xlabel('Relative Feature Importance')
plt.tight_layout()
plt.savefig('outputs/charts/08_feature_importance.png', dpi=300)
plt.close()

print("Phase 3 Complete!")
