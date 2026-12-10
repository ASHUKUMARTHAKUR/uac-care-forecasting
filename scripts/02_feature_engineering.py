import pandas as pd
import numpy as np
from pandas.tseries.holiday import USFederalHolidayCalendar

# 1. Cleaned daily data load karo
df = pd.read_csv('data/processed/cleaned_uac_daily.csv', parse_dates=['Date'], index_col='Date')
feat = df.copy()

# 2. Flow-Based Signals (Net pressure & backlog indicators)
feat['Net_Flow_Pressure'] = feat['Transferred_to_HHS'] - feat['HHS_Discharged']
feat['CBP_Backlog_Delta'] = feat['CBP_Apprehended_Intake'] - feat['Transferred_to_HHS']
feat['Discharge_Rate_Pct'] = (feat['HHS_Discharged'] / feat['HHS_Active_Care_Load'].replace(0, np.nan)) * 100
feat['CBP_to_HHS_Transfer_Ratio'] = feat['Transferred_to_HHS'] / (feat['CBP_Active_Custody'] + 1.0)

# 3. Lag Features (t-1, t-7, t-14 values)
lag_cols = [
    'HHS_Active_Care_Load',
    'HHS_Discharged',
    'Transferred_to_HHS',
    'CBP_Apprehended_Intake',
    'CBP_Active_Custody',
    'Net_Flow_Pressure'
]
for col in lag_cols:
    for lag in [1, 7, 14]:
        feat[f'{col}_lag_{lag}'] = feat[col].shift(lag)

# 4. Rolling Statistics (7-day & 14-day rolling mean and variance, shifted by 1 to avoid leakage)
roll_cols = [
    'HHS_Active_Care_Load',
    'HHS_Discharged',
    'Transferred_to_HHS',
    'Net_Flow_Pressure'
]
for col in roll_cols:
    for win in [7, 14]:
        shifted = feat[col].shift(1)
        feat[f'{col}_roll_mean_{win}'] = shifted.rolling(window=win).mean()
        feat[f'{col}_roll_var_{win}'] = shifted.rolling(window=win).var()

# 5. Calendar Effects & US Federal Holiday Proxy
feat['day_of_week'] = feat.index.dayofweek
feat['is_weekend'] = (feat.index.dayofweek >= 5).astype(int)
feat['month'] = feat.index.month
feat['quarter'] = feat.index.quarter
feat['day_of_year'] = feat.index.dayofyear

cal = USFederalHolidayCalendar()
holidays = cal.holidays(start=feat.index.min(), end=feat.index.max())
feat['is_us_holiday'] = feat.index.isin(holidays).astype(int)

# 6. Initial 14-day warm-up NaN rows drop karo aur save karo
feat_clean = feat.dropna().copy()
feat_clean.to_csv('data/processed/engineered_features.csv')

print("Phase 2 Complete!")
print("Engineered rows (after 14-day lag warm-up):", len(feat_clean))
print("Total engineered columns:", feat_clean.shape[1])
print("Any remaining NaNs:", int(feat_clean.isna().sum().sum()))
