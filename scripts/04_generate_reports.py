import os
os.makedirs('docs', exist_ok=True)
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

df_daily = pd.read_csv('data/processed/cleaned_uac_daily.csv', parse_dates=['Date'], index_col='Date')
metrics = pd.read_csv('data/processed/model_metrics.csv')
futures = pd.read_csv('data/processed/future_forecasts.csv')

styles = getSampleStyleSheet()
title_style = ParagraphStyle('CustomTitle', parent=styles['Title'], fontSize=18, textColor=colors.HexColor('#1f4e78'), spaceAfter=12)
h1_style = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=13, textColor=colors.HexColor('#1f4e78'), spaceBefore=12, spaceAfter=6)
body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=9.5, leading=13.5, spaceAfter=6)

def make_table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4e78')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8.2),
        ('ALIGN', (1, 1), (-1, -1), 'CENTER'),
        ('ALIGN', (0, 0), (0, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.4, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f2f6fa')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    return t

doc_rp = SimpleDocTemplate('docs/Research_Paper_UAC_Forecasting.pdf', pagesize=letter, rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=42)
story_rp = []
story_rp.append(Paragraph("Predictive Forecasting of Care Load & Placement Demand in the UAC Program", title_style))
story_rp.append(Paragraph("<b>Technical Research Report & Analytical Study</b> | U.S. Department of Health and Human Services (HHS) Dataset (2023–2025)", body_style))
story_rp.append(Spacer(1, 8))
story_rp.append(Paragraph("1. Executive Context & Problem Formulation", h1_style))
story_rp.append(Paragraph(
    "The Unaccompanied Alien Children (UAC) Program operates under volatile border inflow dynamics where sudden shifts in apprehensions or transfer bottlenecks can rapidly strain federal shelter capacity. "
    "While historical dashboards describe past caseloads, operational planners require forward-looking forecasts of active HHS care load and sponsor placement (discharge) demand to prevent shelter overcrowding, reduce staff burnout, and shorten child length of stay.",
    body_style
))
story_rp.append(Paragraph("2. Data Engineering & Time-Series Preparation", h1_style))
story_rp.append(Paragraph(
    f"The raw HHS dataset contained 720 reporting records spanning {df_daily.index.min().date()} to {df_daily.index.max().date()} (with 450 trailing blank rows removed and comma-formatted integers parsed). "
    f"Reindexing onto a continuous daily calendar yielded 1,075 daily observations, with 355 non-reporting weekend/holiday gaps reconstructed via time-based linear interpolation and explicitly flagged. "
    f"Across the full period, active HHS care load averaged {df_daily['HHS_Active_Care_Load'].mean():,.0f} children (range: {df_daily['HHS_Active_Care_Load'].min():,.0f} to {df_daily['HHS_Active_Care_Load'].max():,.0f}), while daily discharges averaged {df_daily['HHS_Discharged'].mean():.1f} children/day.",
    body_style
))
if os.path.exists('outputs/charts/01_care_load_overview.png'):
    story_rp.append(Image('outputs/charts/01_care_load_overview.png', width=480, height=200))
    story_rp.append(Spacer(1, 6))
if os.path.exists('outputs/charts/03_hhs_decomposition.png'):
    story_rp.append(Image('outputs/charts/03_hhs_decomposition.png', width=480, height=270))
    story_rp.append(Spacer(1, 6))

story_rp.append(PageBreak())
story_rp.append(Paragraph("3. Feature Engineering & Validation Strategy", h1_style))
story_rp.append(Paragraph(
    "Forty-one leak-free predictive features were engineered: autoregressive lags (t-1, t-7, t-14), shifted 7-day and 14-day rolling means and variances, flow pressure signals (Transfers minus Discharges), and calendar/US federal holiday indicators. "
    "Models were evaluated using a strict chronological 80/20 split (848 training days; 213 test days) and 5-fold walk-forward validation across Baseline (Naive Persistence, 7-day Moving Average), Statistical (SARIMA, Holt-Winters Exponential Smoothing), and Machine Learning (Random Forest, Gradient Boosting) families.",
    body_style
))
story_rp.append(Paragraph("4. Comparative Model Performance & HHS KPIs", h1_style))
tbl_data = [['Target', 'Model', 'MAE', 'RMSE', 'WAPE%', 'Acc%', 'Lead(d)', 'Stability']]
for _, r in metrics.iterrows():
    tbl_data.append([
        r['Target'], r['Model'], f"{r['MAE']:.2f}", f"{r['RMSE']:.2f}",
        f"{r['WAPE_Pct']:.2f}%", f"{r['Forecast_Accuracy_Pct']:.2f}%",
        f"{r['Surge_Lead_Time_Days']:.1f}", f"{r['Forecast_Stability_Index']:.1f}"
    ])
story_rp.append(make_table(tbl_data, col_widths=[88, 112, 42, 45, 48, 48, 45, 52]))
story_rp.append(Spacer(1, 8))
if os.path.exists('outputs/charts/05_model_comparison.png'):
    story_rp.append(Image('outputs/charts/05_model_comparison.png', width=480, height=190))
    story_rp.append(Spacer(1, 6))
if os.path.exists('outputs/charts/07_future_forecast_ci.png'):
    story_rp.append(Image('outputs/charts/07_future_forecast_ci.png', width=480, height=200))
    story_rp.append(Spacer(1, 6))
story_rp.append(Paragraph("5. Key Insights & Strategic Recommendations", h1_style))
story_rp.append(Paragraph(
    "• <b>High Inertia in Care Load vs. Volatile Discharges:</b> Active HHS care load exhibits strong day-to-day persistence, allowing SARIMA (RMSE: 9.31, Accuracy: 99.67%) and Naive Persistence (RMSE: 8.25) to achieve sub-1% relative error. Conversely, daily discharges fluctuate sharply with weekday sponsor-release schedules, where SARIMA achieves the lowest RMSE (4.40) and 74.87% accuracy.<br/>"
    "• <b>Early Surge Detection:</b> Monitoring Net Flow Pressure (Transfers minus Discharges) provides up to 7.0 days of advance warning before sustained caseload climbs.<br/>"
    "• <b>Operational Deployment:</b> Pair SARIMA for 1–14 day baseline shelter staffing with Gradient Boosting scenario simulations to stress-test sudden intake surges.",
    body_style
))
doc_rp.build(story_rp)

doc_es = SimpleDocTemplate('docs/Executive_Summary_HHS.pdf', pagesize=letter, rightMargin=48, leftMargin=48, topMargin=48, bottomMargin=48)
story_es = []
story_es.append(Paragraph("EXECUTIVE SUMMARY: UAC CARE LOAD & PLACEMENT FORECASTING", title_style))
story_es.append(Paragraph("<b>Prepared for:</b> U.S. Department of Health and Human Services (HHS) Operations & Shelter Planning Stakeholders", body_style))
story_es.append(Spacer(1, 8))
story_es.append(Paragraph("Operational Challenge", h1_style))
story_es.append(Paragraph(
    "Sudden fluctuations in border apprehensions and CBP-to-HHS transfers create acute staffing and shelter capacity risks. "
    "This predictive intelligence system transitions UAC program management from reactive daily reporting to 7-to-30 day proactive resource planning.",
    body_style
))
hhs_sarima = metrics[(metrics['Target']=='HHS Care Load') & (metrics['Model']=='SARIMA')].iloc[0]
dis_sarima = metrics[(metrics['Target']=='Discharge Demand') & (metrics['Model']=='SARIMA')].iloc[0]
fut_30_hhs = futures[(futures['Target']=='HHS Care Load') & (futures['Model']=='SARIMA')].iloc[-1]
story_es.append(Paragraph("Headline Predictive Findings", h1_style))
kpi_tbl = [
    ['Operational Metric / KPI', 'HHS Active Care Load', 'Sponsor Discharge Demand'],
    ['Best Performing Model', 'SARIMA / Persistence', 'SARIMA (Weekly Seasonal)'],
    ['Forecast Accuracy (Test)', f"{hhs_sarima['Forecast_Accuracy_Pct']:.2f}% (RMSE: {hhs_sarima['RMSE']:.2f})", f"{dis_sarima['Forecast_Accuracy_Pct']:.2f}% (RMSE: {dis_sarima['RMSE']:.2f})"],
    ['Surge Early-Warning Lead Time', f"{hhs_sarima['Surge_Lead_Time_Days']:.1f} Days", f"{dis_sarima['Surge_Lead_Time_Days']:.1f} Days"],
    ['30-Day Forward Projection', f"{fut_30_hhs['Forecast']:,.0f} Children (95% CI: {fut_30_hhs['Lower_95']:,.0f}–{fut_30_hhs['Upper_95']:,.0f})", 'Tracked Daily in Live Dashboard']
]
story_es.append(make_table(kpi_tbl, col_widths=[165, 175, 175]))
story_es.append(Spacer(1, 10))
if os.path.exists('outputs/charts/06_test_actual_vs_pred.png'):
    story_es.append(Image('outputs/charts/06_test_actual_vs_pred.png', width=480, height=200))
    story_es.append(Spacer(1, 8))
story_es.append(Paragraph("Recommended Action Triggers for HHS Decision-Makers", h1_style))
story_es.append(Paragraph(
    "1. <b>Green Tier (Net Flow Pressure &lt; 0 for 5+ days):</b> Maintain standard shelter bed allocation and routine caseworker ratios.<br/>"
    "2. <b>Amber Alert (Net Flow Pressure &gt; +15/day for 3 consecutive days):</b> Pre-position medical intake teams and accelerate sponsor vetting workflows 5–7 days before bed utilization peaks.<br/>"
    "3. <b>Red Surge Protocol (Upper 95% CI approaches 85th-percentile threshold):</b> Activate contingency shelter capacity and weekend discharge processing.",
    body_style
))
doc_es.build(story_es)
print("Phase 4 Complete: Generated both PDFs in docs/ folder!")
