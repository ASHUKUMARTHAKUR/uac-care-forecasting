import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="UAC Care Load & Placement Demand Forecasting",
    page_icon="📊",
    layout="wide"
)

@st.cache_data
def load_data():
    daily = pd.read_csv('data/processed/cleaned_uac_daily.csv', parse_dates=['Date'])
    metrics = pd.read_csv('data/processed/model_metrics.csv')
    horizons = pd.read_csv('data/processed/horizon_errors.csv')
    test_preds = pd.read_csv('data/processed/test_predictions.csv', parse_dates=['Date'])
    futures = pd.read_csv('data/processed/future_forecasts.csv', parse_dates=['Date'])
    return daily, metrics, horizons, test_preds, futures

daily_df, metrics_df, horizons_df, test_preds_df, futures_df = load_data()

st.title("UAC Care Load & Placement Demand Forecasting System")
st.caption("Predictive Intelligence Dashboard for U.S. Department of Health and Human Services (HHS) Operations")

st.sidebar.header("Forecast & Scenario Controls")
models_list = [
    "SARIMA",
    "Gradient Boosting",
    "Random Forest",
    "Exponential Smoothing",
    "Moving Average (7d)",
    "Naive Persistence"
]
selected_model = st.sidebar.selectbox("Primary Forecasting Model", models_list, index=0)
horizon_days = st.sidebar.slider("Forecast Horizon (Days)", min_value=7, max_value=30, value=14, step=1)
show_ci = st.sidebar.checkbox("Show 95% Confidence Interval", value=True)
scenario_mode = st.sidebar.selectbox(
    "Scenario Comparison View",
    [
        "Baseline Forecast",
        "Surge Scenario (+25% Intake Pressure)",
        "Accelerated Placement (+20% Discharges)"
    ]
)
compare_models = st.sidebar.multiselect(
    "Overlay Models for Comparison",
    models_list,
    default=["SARIMA", "Gradient Boosting"]
)

if scenario_mode == "Surge Scenario (+25% Intake Pressure)":
    care_mult, dis_mult = 1.12, 0.95
elif scenario_mode == "Accelerated Placement (+20% Discharges)":
    care_mult, dis_mult = 0.90, 1.20
else:
    care_mult, dis_mult = 1.00, 1.00

hhs_kpi = metrics_df[(metrics_df['Target'] == 'HHS Care Load') & (metrics_df['Model'] == selected_model)].iloc[0]
dis_kpi = metrics_df[(metrics_df['Target'] == 'Discharge Demand') & (metrics_df['Model'] == selected_model)].iloc[0]

fut_hhs_sel = futures_df[
    (futures_df['Target'] == 'HHS Care Load') &
    (futures_df['Model'] == selected_model) &
    (futures_df['Horizon_Day'] <= horizon_days)
].copy()
fut_hhs_sel['Adj_Forecast'] = fut_hhs_sel['Forecast'] * care_mult
fut_hhs_sel['Adj_Lower'] = fut_hhs_sel['Lower_95'] * care_mult
fut_hhs_sel['Adj_Upper'] = fut_hhs_sel['Upper_95'] * care_mult

end_care_load = fut_hhs_sel['Adj_Forecast'].iloc[-1]
latest_care_load = daily_df['HHS_Active_Care_Load'].iloc[-1]
delta_care = end_care_load - latest_care_load

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Projected HHS Care Load (Day +{horizon_days})", f"{end_care_load:,.0f} children", f"{delta_care:+,.0f} vs latest")
c2.metric("Care Load Forecast Accuracy", f"{hhs_kpi['Forecast_Accuracy_Pct']:.2f}%", f"RMSE: {hhs_kpi['RMSE']:.2f}")
c3.metric("Surge Early-Warning Lead Time", f"{hhs_kpi['Surge_Lead_Time_Days']:.1f} Days", f"Stability Index: {hhs_kpi['Forecast_Stability_Index']:.1f}%")
c4.metric("Discharge Demand Accuracy", f"{dis_kpi['Forecast_Accuracy_Pct']:.2f}%", f"RMSE: {dis_kpi['RMSE']:.2f}")

st.divider()
st.subheader(f"1. Future HHS Care Load Forecast ({selected_model} — {scenario_mode})")

hist_recent = daily_df.tail(90)
fig_care = go.Figure()
fig_care.add_trace(go.Scatter(x=hist_recent['Date'], y=hist_recent['HHS_Active_Care_Load'], mode='lines', name='Historical Care Load (Last 90d)', line=dict(color='#1f4e78', width=2.5)))
fig_care.add_trace(go.Scatter(x=fut_hhs_sel['Date'], y=fut_hhs_sel['Adj_Forecast'], mode='lines+markers', name=f'{selected_model} Forecast ({scenario_mode})', line=dict(color='#d95f02', width=2.5)))

if show_ci:
    fig_care.add_trace(go.Scatter(
        x=pd.concat([fut_hhs_sel['Date'], fut_hhs_sel['Date'][::-1]]),
        y=pd.concat([fut_hhs_sel['Adj_Upper'], fut_hhs_sel['Adj_Lower'][::-1]]),
        fill='toself', fillcolor='rgba(217, 95, 2, 0.18)',
        line=dict(color='rgba(255,255,255,0)'),
        name='95% Confidence Interval'
    ))

palette = ['#1b9e77', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d']
for idx, m_name in enumerate(compare_models):
    if m_name != selected_model:
        sub_m = futures_df[(futures_df['Target'] == 'HHS Care Load') & (futures_df['Model'] == m_name) & (futures_df['Horizon_Day'] <= horizon_days)]
        fig_care.add_trace(go.Scatter(x=sub_m['Date'], y=sub_m['Forecast'], mode='lines', name=f'{m_name} (Baseline)', line=dict(dash='dash', width=1.6, color=palette[idx % len(palette)])))

fig_care.update_layout(xaxis_title="Date", yaxis_title="Children in HHS Care", hovermode="x unified", height=430, margin=dict(l=20, r=20, t=30, b=20))
st.plotly_chart(fig_care, use_container_width=True)

col_left, col_right = st.columns([1.35, 1])
with col_left:
    st.subheader(f"2. Sponsor Discharge Demand Forecast ({horizon_days}-Day Horizon)")
    fut_dis_sel = futures_df[(futures_df['Target'] == 'Discharge Demand') & (futures_df['Model'] == selected_model) & (futures_df['Horizon_Day'] <= horizon_days)].copy()
    fut_dis_sel['Adj_Forecast'] = fut_dis_sel['Forecast'] * dis_mult
    fut_dis_sel['Adj_Lower'] = fut_dis_sel['Lower_95'] * dis_mult
    fut_dis_sel['Adj_Upper'] = fut_dis_sel['Upper_95'] * dis_mult

    fig_dis = go.Figure()
    fig_dis.add_trace(go.Bar(x=hist_recent['Date'].tail(30), y=hist_recent['HHS_Discharged'].tail(30), name='Recent Daily Discharges (30d)', marker_color='#8da0cb', opacity=0.65))
    fig_dis.add_trace(go.Scatter(x=fut_dis_sel['Date'], y=fut_dis_sel['Adj_Forecast'], mode='lines+markers', name=f'Forecasted Discharges ({selected_model})', line=dict(color='#1b9e77', width=2.5)))
    if show_ci:
        fig_dis.add_trace(go.Scatter(
            x=pd.concat([fut_dis_sel['Date'], fut_dis_sel['Date'][::-1]]),
            y=pd.concat([fut_dis_sel['Adj_Upper'], fut_dis_sel['Adj_Lower'][::-1]]),
            fill='toself', fillcolor='rgba(27, 158, 119, 0.18)',
            line=dict(color='rgba(255,255,255,0)'),
            name='95% Confidence Band'
        ))
    fig_dis.update_layout(xaxis_title="Date", yaxis_title="Children Discharged / Day", hovermode="x unified", height=380, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_dis, use_container_width=True)

with col_right:
    st.subheader("3. Net Flow Pressure & Imbalance")
    net_df = pd.DataFrame({
        'Date': fut_hhs_sel['Date'].values,
        'Projected_Care_Load': fut_hhs_sel['Adj_Forecast'].round(1).values,
        'Projected_Discharges': fut_dis_sel['Adj_Forecast'].round(1).values,
        'Daily_Load_Change': fut_hhs_sel['Adj_Forecast'].diff().fillna(0).round(1).values
    })
    st.dataframe(net_df, use_container_width=True, height=340)

st.divider()
st.subheader("4. Model Selection, Error Benchmarks & Operational KPIs")
tab1, tab2 = st.tabs(["Overall Evaluation Metrics & KPIs", "Multi-Horizon Error Breakdown"])
with tab1:
    st.dataframe(metrics_df[['Target', 'Category', 'Model', 'MAE', 'RMSE', 'WAPE_Pct', 'Forecast_Accuracy_Pct', 'Surge_Lead_Time_Days', 'Forecast_Stability_Index']], use_container_width=True)
with tab2:
    fig_hor = px.bar(horizons_df, x='Horizon_Days', y='Horizon_RMSE', color='Model', barmode='group', facet_col='Target', title="Multi-Horizon Forecast RMSE (7-Day vs 14-Day vs 30-Day)")
    st.plotly_chart(fig_hor, use_container_width=True)
