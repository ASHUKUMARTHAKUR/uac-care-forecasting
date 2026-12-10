import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

# Output folders ensure karo
os.makedirs('data/processed', exist_ok=True)
os.makedirs('outputs/charts', exist_ok=True)

# 1. Raw dataset load karo
raw_path = 'data/raw/HHS_Unaccompanied_Alien_Children_Program.csv'
df = pd.read_csv(raw_path)

# 2. 450 completely empty rows drop karo
df = df.dropna(how='all').copy()

# 3. Clean & standardized column names
df = df.rename(columns={
    'Children apprehended and placed in CBP custody*': 'CBP_Apprehended_Intake',
    'Children in CBP custody': 'CBP_Active_Custody',
    'Children transferred out of CBP custody': 'Transferred_to_HHS',
    'Children in HHS Care': 'HHS_Active_Care_Load',
    'Children discharged from HHS Care': 'HHS_Discharged'
})

# 4. Commas hata kar numeric float format mein convert karo (e.g., "2,484" -> 2484.0)
numeric_cols = [
    'CBP_Apprehended_Intake',
    'CBP_Active_Custody',
    'Transferred_to_HHS',
    'HHS_Active_Care_Load',
    'HHS_Discharged'
]
for col in numeric_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(',', '', regex=False)
        .str.strip()
        .astype(float)
    )

# 5. Date ko datetime index banao aur ascending order mein sort karo
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').drop_duplicates(subset=['Date']).set_index('Date')

# 6. Daily continuity ensure karo (1,075 days) aur 355 missing days interpolate + flag karo
full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq='D')
df_daily = df.reindex(full_idx)
df_daily.index.name = 'Date'
df_daily['is_interpolated'] = df_daily['HHS_Active_Care_Load'].isna().astype(int)

df_daily[numeric_cols] = df_daily[numeric_cols].interpolate(method='time')

# Cleaned daily dataset save karo
df_daily.to_csv('data/processed/cleaned_uac_daily.csv')

print("Raw valid rows:", len(df))
print("Continuous daily rows:", len(df_daily))
print("Interpolated days:", int(df_daily['is_interpolated'].sum()))
print("Date range:", df_daily.index.min().date(), "to", df_daily.index.max().date())
print("\nSummary Stats:")
print(df_daily[numeric_cols].describe().round(2).to_string())

# 7. Time-Series Decomposition (weekly seasonality period=7)
decomp_hhs = seasonal_decompose(df_daily['HHS_Active_Care_Load'], model='additive', period=7)
decomp_dis = seasonal_decompose(df_daily['HHS_Discharged'], model='additive', period=7)

decomp_df = pd.DataFrame({
    'HHS_Trend': decomp_hhs.trend,
    'HHS_Seasonal': decomp_hhs.seasonal,
    'HHS_Residual': decomp_hhs.resid,
    'Discharge_Trend': decomp_dis.trend,
    'Discharge_Seasonal': decomp_dis.seasonal,
    'Discharge_Residual': decomp_dis.resid,
}, index=df_daily.index)
decomp_df.to_csv('data/processed/ts_decomposition.csv')

# 8. High-Resolution EDA & Decomposition Charts generate karo
sns.set_theme(style='whitegrid')

# Chart 1: HHS Care Load vs CBP Custody
fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(df_daily.index, df_daily['HHS_Active_Care_Load'], color='#1f4e78', linewidth=2, label='Children in HHS Care')
ax1.set_ylabel('Children in HHS Care', color='#1f4e78', fontsize=11, fontweight='bold')
ax1.tick_params(axis='y', labelcolor='#1f4e78')
ax1.set_title('UAC Active Care Load: HHS Care vs. CBP Custody (2023–2025)', fontsize=13, fontweight='bold')

ax2 = ax1.twinx()
ax2.plot(df_daily.index, df_daily['CBP_Active_Custody'], color='#d95f02', alpha=0.65, linewidth=1.2, label='Children in CBP Custody')
ax2.set_ylabel('Children in CBP Custody', color='#d95f02', fontsize=11, fontweight='bold')
ax2.tick_params(axis='y', labelcolor='#d95f02')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
plt.tight_layout()
plt.savefig('outputs/charts/01_care_load_overview.png', dpi=300)
plt.close()

# Chart 2: Daily Flow Dynamics (7-Day Rolling Average)
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df_daily.index, df_daily['CBP_Apprehended_Intake'].rolling(7).mean(), label='CBP Apprehensions (7d Avg)', color='#7570b3', linewidth=1.5)
ax.plot(df_daily.index, df_daily['Transferred_to_HHS'].rolling(7).mean(), label='Transferred to HHS (7d Avg)', color='#e7298a', linewidth=1.8)
ax.plot(df_daily.index, df_daily['HHS_Discharged'].rolling(7).mean(), label='Discharged from HHS (7d Avg)', color='#1b9e77', linewidth=1.8)
ax.set_title('UAC Daily Flow Dynamics (7-Day Rolling Average)', fontsize=13, fontweight='bold')
ax.set_ylabel('Children per Day', fontsize=11)
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig('outputs/charts/02_daily_flow_dynamics.png', dpi=300)
plt.close()

# Chart 3: Seasonal Decomposition of HHS Care Load
fig = decomp_hhs.plot()
fig.set_size_inches(12, 8)
fig.suptitle('Time-Series Decomposition: Children in HHS Care (Weekly Period = 7)', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('outputs/charts/03_hhs_decomposition.png', dpi=300, bbox_inches='tight')
plt.close()

# Chart 4: Daily Net System Pressure (Transfers - Discharges)
net_pressure = df_daily['Transferred_to_HHS'] - df_daily['HHS_Discharged']
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.bar(df_daily.index, net_pressure, color=np.where(net_pressure >= 0, '#d95f02', '#1b9e77'), alpha=0.7, width=1.0)
ax.axhline(0, color='black', linewidth=1)
ax.set_title('Daily Net System Pressure (Transfers into HHS minus Discharges)', fontsize=13, fontweight='bold')
ax.set_ylabel('Net Children Change / Day')
plt.tight_layout()
plt.savefig('outputs/charts/04_net_flow_pressure.png', dpi=300)
plt.close()

print("\nPhase 1 Complete: Saved cleaned CSVs and 4 EDA charts successfully!")
