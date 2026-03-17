import os
import sys
import warnings
import pandas as pd
import numpy as np
from dash import Dash, html, dcc, Input, Output
import plotly.graph_objects as go

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.bess_opt.config import BESS_CONFIG
from src.bess_opt.optimizer import BESSOptimizer
from src.bess_opt.forecast import predict

# ── Constants ──────────────────────────────────────────────────────────────
PRIMARY      = "#24dcac"
ORANGE       = "#f4a261"
RED          = "#ff6b6b"
BG           = "#f4f6f8"
FONT         = "Poppins, sans-serif"
DATA_RAW       = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
DATA_PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "lstm_weights.pth")
SCALER_PATH  = os.path.join(os.path.dirname(__file__), "..", "models", "scaler_6F.pkl")
ENERGY_CAP   = BESS_CONFIG["usable_capacity_mwh"]
POWER_CAP    = BESS_CONFIG["power_mw"]
DT           = 0.25

# ── Styles ─────────────────────────────────────────────────────────────────
card = {"background": "white", "borderRadius": "12px", "padding": "20px 28px",
        "boxShadow": "0 2px 8px rgba(0,0,0,0.07)", "textAlign": "center", "flex": "1"}
tab_s   = {"fontFamily": FONT, "fontSize": "15px", "padding": "12px 22px"}
tab_sel = {**tab_s, "borderTop": f"3px solid {PRIMARY}", "color": PRIMARY, "fontWeight": "700"}

# ── Helpers ────────────────────────────────────────────────────────────────
def kpi(label, value):
    return html.Div([
        html.P(value, style={"fontSize": "30px", "fontWeight": "700",
                             "color": PRIMARY, "fontFamily": FONT, "margin": "0"}),
        html.P(label, style={"fontSize": "13px", "color": "#777",
                             "fontFamily": FONT, "margin": "0"})
    ], style=card)

def wrap(children):
    return html.Div(children, style={"background": "white", "borderRadius": "12px",
                                     "padding": "16px", "marginBottom": "16px",
                                     "boxShadow": "0 2px 8px rgba(0,0,0,0.07)"})

def row(children):
    return html.Div(children, style={"display": "flex", "gap": "16px", "marginBottom": "16px"})

def load_backtest():
    path = os.path.join(DATA_PROCESSED, "backtest_results.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["date"])
    df["cumulative_profit"] = df["total_profit_eur"].cumsum()
    df["price_spread"]      = df["max_price_eur_mwh"] - df["min_price_eur_mwh"]
    df["month"]             = df["date"].dt.to_period("M").astype(str)
    return df

def load_feature_prices(date_str):
    """Load actual DA prices from the features CSV (col DA_price)."""
    path = os.path.join(DATA_RAW, f"features_{date_str}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df["DA_price"].iloc[:96].values

def available_dates():
    if not os.path.exists(DATA_RAW):
        return []
    files = [f for f in os.listdir(DATA_RAW)
             if f.startswith("features_") and f.endswith(".csv")]
    return sorted([f.replace("features_", "").replace(".csv", "") for f in files])

# ── App ─────────────────────────────────────────────────────────────────────
app = Dash(__name__, suppress_callback_exceptions=True)
server = app.server

app.layout = html.Div([
    html.Div([
        html.H1("BESS Optimization Dashboard",
                style={"fontFamily": FONT, "fontSize": "34px",
                       "color": PRIMARY, "fontWeight": "700", "margin": "0"}),
        html.P(f"{BESS_CONFIG['name']}  ·  {POWER_CAP} MW / {ENERGY_CAP} MWh  ·  DE-LU",
               style={"fontFamily": FONT, "color": "#888", "fontSize": "14px", "margin": "4px 0 0 0"})
    ], style={"background": "white", "padding": "22px 40px",
              "boxShadow": "0 2px 6px rgba(0,0,0,0.06)", "marginBottom": "24px"}),

    dcc.Tabs(id="tabs", value="overview", children=[
        dcc.Tab(label="Performance Overview", value="overview",  style=tab_s, selected_style=tab_sel),
        dcc.Tab(label="Daily Battery Detail", value="daily",     style=tab_s, selected_style=tab_sel),
        dcc.Tab(label="Price Analysis",       value="price",     style=tab_s, selected_style=tab_sel),
        dcc.Tab(label="Market Analysis",      value="market",    style=tab_s, selected_style=tab_sel),
        dcc.Tab(label="Forecast Performance", value="forecast",  style=tab_s, selected_style=tab_sel),
    ], style={"marginBottom": "24px"}),

    html.Div(id="content", style={"padding": "0 40px 40px"})
], style={"background": BG, "minHeight": "100vh"})


# ── Router ───────────────────────────────────────────────────────────────────
@app.callback(Output("content", "children"), Input("tabs", "value"))
def render(tab):
    df = load_backtest()
    if tab == "overview": return tab_overview(df)
    if tab == "daily":    return tab_daily()
    if tab == "price":    return tab_price(df)
    if tab == "market":   return tab_market(df)
    if tab == "forecast": return tab_forecast(df)


# ── Tab 1: Performance Overview ──────────────────────────────────────────────
def tab_overview(df):
    if df.empty:
        return html.P("No backtest data. Run: python scripts/backtest.py --start=... --end=...",
                      style={"fontFamily": FONT, "color": "#999"})

    # Cumulative total profit
    fig_cum = go.Figure([go.Scatter(
        x=df["date"], y=df["cumulative_profit"], mode="lines", fill="tozeroy",
        line=dict(color=PRIMARY, width=2), fillcolor="rgba(36,220,172,0.12)",
        name="Cumulative profit"
    )])
    fig_cum.update_layout(title="Cumulative Total Profit (€)", template="plotly_white",
                          font=dict(family=FONT), xaxis_title="Date", yaxis_title="€",
                          hovermode="x unified")

    # Stacked bar: DA profit (green) + ID correction (teal overlay)
    # Shows how much of each day's profit came from the DA bid vs ID correction
    fig_daily = go.Figure()
    fig_daily.add_trace(go.Bar(
        x=df["date"], y=df["da_profit_eur"], name="DA Profit",
        marker_color=PRIMARY
    ))
    fig_daily.add_trace(go.Bar(
        x=df["date"], y=df["id_profit_eur"], name="ID Correction",
        marker_color=ORANGE
    ))
    fig_daily.update_layout(
        title="Daily Profit: DA vs ID Correction (€)",
        barmode="relative",   # stacked, handles negatives correctly
        template="plotly_white", font=dict(family=FONT),
        xaxis_title="Date", yaxis_title="€",
        legend=dict(orientation="h", y=1.08)
    )

    return html.Div([
        row([
            kpi("Total Profit",     f"€{df['total_profit_eur'].sum():,.0f}"),
            kpi("DA Profit",        f"€{df['da_profit_eur'].sum():,.0f}"),
            kpi("ID Correction",    f"€{df['id_profit_eur'].sum():,.0f}"),
            kpi("Avg Daily Profit", f"€{df['total_profit_eur'].mean():,.0f}"),
            kpi("Days Simulated",   str(len(df))),
        ]),
        wrap(dcc.Graph(figure=fig_cum)),
        wrap(dcc.Graph(figure=fig_daily)),
    ])


# ── Tab 2: Daily Battery Detail ───────────────────────────────────────────────
def tab_daily():
    dates = available_dates()
    if not dates:
        return html.P("No features CSV files in data/raw/.", style={"fontFamily": FONT, "color": "#999"})

    return html.Div([
        html.Div([
            html.Label("Date:", style={"fontFamily": FONT, "marginRight": "10px"}),
            dcc.Dropdown(id="dd-date",
                         options=[{"label": d, "value": d} for d in dates],
                         value=dates[-1],
                         style={"width": "180px", "fontFamily": FONT}),
            html.Label("n_cycles:", style={"fontFamily": FONT, "margin": "0 10px"}),
            dcc.Input(id="dd-cycles", type="number", value=2.0,
                      min=0.1, max=5.0, step=0.1,
                      style={"width": "70px", "padding": "6px", "fontFamily": FONT})
        ], style={"display": "flex", "alignItems": "center", "marginBottom": "20px"}),
        html.Div(id="daily-out")
    ])


@app.callback(Output("daily-out", "children"),
              Input("dd-date", "value"),
              Input("dd-cycles", "value"))
def update_daily(date_str, n_cycles):
    actual_prices = load_feature_prices(date_str)
    if actual_prices is None:
        return html.P(f"No features file for {date_str}", style={"fontFamily": FONT, "color": "#999"})

    # Run forecast for this date (pre-auction view)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast_prices = predict(date_str, DATA_RAW, MODEL_PATH, SCALER_PATH)
    except Exception:
        forecast_prices = None

    # DA optimization on forecast (realistic) — falls back to actual if forecast unavailable
    opt = BESSOptimizer(solver_executable="glpsol", bess_config=BESS_CONFIG)
    price_for_opt = forecast_prices if forecast_prices is not None else actual_prices
    soc, ch, dis, profit_forecast = opt.DA_optimization(
        n_cycles=n_cycles or 2.0,
        energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
        DA_price_vector=price_for_opt
    )
    # Evaluate the DA schedule at actual prices
    da_profit_actual = float(np.sum((dis - ch) * actual_prices) * POWER_CAP * DT)

    T   = [f"{(i*15)//60:02d}:{(i*15)%60:02d}" for i in range(96)]
    T97 = T + ["24:00"]

    # Schedule chart: charge/discharge bars + forecast price + actual price
    fig_sch = go.Figure()
    fig_sch.add_trace(go.Bar(x=T, y=ch * POWER_CAP,
                             name="Charge (MW)", marker_color=PRIMARY))
    fig_sch.add_trace(go.Bar(x=T, y=[-d * POWER_CAP for d in dis],
                             name="Discharge (MW)", marker_color=RED))
    fig_sch.add_trace(go.Scatter(x=T, y=actual_prices, name="Actual Price",
                                 line=dict(color="#aaa", dash="dot"), yaxis="y2"))
    if forecast_prices is not None:
        fig_sch.add_trace(go.Scatter(x=T, y=forecast_prices, name="Forecast Price",
                                     line=dict(color=ORANGE, dash="dash", width=2), yaxis="y2"))
    fig_sch.update_layout(
        title=f"Schedule — {date_str} — DA profit at actual prices: €{da_profit_actual:,.0f}",
        barmode="overlay", template="plotly_white", font=dict(family=FONT),
        yaxis=dict(title="Power (MW)"),
        yaxis2=dict(title="€/MWh", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.08)
    )

    fig_soc = go.Figure([go.Scatter(
        x=T97, y=soc, mode="lines", fill="tozeroy",
        line=dict(color=PRIMARY, width=2), fillcolor="rgba(36,220,172,0.15)"
    )])
    fig_soc.add_hline(y=ENERGY_CAP, line_dash="dash", line_color="#ccc",
                      annotation_text=f"Capacity: {ENERGY_CAP} MWh")
    fig_soc.update_layout(title="State of Charge (MWh)", template="plotly_white",
                          font=dict(family=FONT), yaxis_title="MWh", xaxis_title="Time")

    return html.Div([wrap(dcc.Graph(figure=fig_sch)), wrap(dcc.Graph(figure=fig_soc))])


# ── Tab 3: Price Analysis ─────────────────────────────────────────────────────
def tab_price(df):
    dates = available_dates()
    if not dates:
        return html.P("No price data.", style={"fontFamily": FONT, "color": "#999"})

    all_p = [p for d in dates if (p := load_feature_prices(d)) is not None]
    T     = [f"{(i*15)//60:02d}:{(i*15)%60:02d}" for i in range(96)]
    avg_p = np.mean(all_p, axis=0)
    std_p = np.std(all_p, axis=0)

    fig_prof = go.Figure()
    fig_prof.add_trace(go.Scatter(x=T, y=avg_p + std_p, mode="lines",
                                  line=dict(width=0), showlegend=False))
    fig_prof.add_trace(go.Scatter(x=T, y=avg_p - std_p, fill="tonexty", mode="lines",
                                  line=dict(width=0), fillcolor="rgba(36,220,172,0.2)",
                                  name="±1 std"))
    fig_prof.add_trace(go.Scatter(x=T, y=avg_p, mode="lines",
                                  line=dict(color=PRIMARY, width=2), name="Avg price"))
    fig_prof.update_layout(title="Average 15-min Price Profile (all days)", template="plotly_white",
                           font=dict(family=FONT), xaxis_title="Time", yaxis_title="€/MWh")

    charts = [wrap(dcc.Graph(figure=fig_prof))]

    if not df.empty:
        fig_spread = go.Figure([go.Bar(x=df["date"], y=df["price_spread"], marker_color=PRIMARY)])
        fig_spread.update_layout(title="Daily Price Spread (Max−Min €/MWh)", template="plotly_white",
                                 font=dict(family=FONT), xaxis_title="Date", yaxis_title="€/MWh")

        fig_hist = go.Figure([go.Histogram(x=df["avg_price_eur_mwh"],
                                           nbinsx=25, marker_color=PRIMARY, opacity=0.85)])
        fig_hist.update_layout(title="Distribution of Daily Avg Prices", template="plotly_white",
                               font=dict(family=FONT), xaxis_title="€/MWh", yaxis_title="Count")

        charts.append(row([
            html.Div(wrap(dcc.Graph(figure=fig_spread)), style={"flex": "1"}),
            html.Div(wrap(dcc.Graph(figure=fig_hist)),   style={"flex": "1"})
        ]))

    return html.Div(charts)


# ── Tab 4: Market Analysis ────────────────────────────────────────────────────
def tab_market(df):
    if df.empty:
        return html.P("No backtest data.", style={"fontFamily": FONT, "color": "#999"})

    def scatter(x, y, xt, yt, title, x_fmt="€", y_fmt="€"):
        fig = go.Figure([go.Scatter(
            x=df[x], y=df[y], mode="markers",
            marker=dict(color=PRIMARY, size=7, opacity=0.7),
            text=df["date"].astype(str),
            hovertemplate=f"<b>%{{text}}</b><br>{xt}: %{{x:.1f}}<br>{yt}: %{{y:,.0f}}<extra></extra>"
        )])
        fig.update_layout(title=title, template="plotly_white", font=dict(family=FONT),
                          xaxis_title=xt, yaxis_title=yt)
        return fig

    monthly = df.groupby("month")["total_profit_eur"].sum().reset_index()
    fig_mo = go.Figure([go.Bar(x=monthly["month"], y=monthly["total_profit_eur"],
                               marker_color=PRIMARY)])
    fig_mo.update_layout(title="Monthly Total Profit (€)", template="plotly_white",
                         font=dict(family=FONT), xaxis_title="Month", yaxis_title="€")

    fig_cyc = go.Figure([go.Scatter(x=df["date"], y=df["cycles_used"], mode="lines+markers",
                                    line=dict(color=PRIMARY, width=2), marker=dict(size=4))])
    fig_cyc.update_layout(title="Daily Cycles Used", template="plotly_white",
                          font=dict(family=FONT), xaxis_title="Date", yaxis_title="Cycles")

    # Forecast MAE vs ID profit — key insight: bad forecast days → more ID value captured
    fig_mae_id = go.Figure([go.Scatter(
        x=df["forecast_mae"], y=df["id_profit_eur"], mode="markers",
        marker=dict(color=ORANGE, size=7, opacity=0.7),
        text=df["date"].astype(str),
        hovertemplate="<b>%{text}</b><br>MAE: %{x:.1f} €/MWh<br>ID profit: €%{y:,.0f}<extra></extra>"
    )])
    fig_mae_id.update_layout(
        title="Forecast MAE vs ID Correction Profit",
        template="plotly_white", font=dict(family=FONT),
        xaxis_title="Forecast MAE (€/MWh)", yaxis_title="ID Profit (€)"
    )

    return html.Div([
        row([
            html.Div(wrap(dcc.Graph(figure=scatter("price_spread", "total_profit_eur",
                "Price Spread (€/MWh)", "Total Profit (€)", "Price Spread vs Total Profit"))), style={"flex": "1"}),
            html.Div(wrap(dcc.Graph(figure=scatter("avg_price_eur_mwh", "total_profit_eur",
                "Avg Price (€/MWh)", "Total Profit (€)", "Avg Price vs Total Profit"))), style={"flex": "1"}),
        ]),
        row([
            html.Div(wrap(dcc.Graph(figure=fig_mae_id)), style={"flex": "1"}),
            html.Div(wrap(dcc.Graph(figure=fig_cyc)),    style={"flex": "1"}),
        ]),
        row([
            html.Div(wrap(dcc.Graph(figure=fig_mo)), style={"flex": "1"}),
        ]),
    ])


# ── Tab 5: Forecast Performance ───────────────────────────────────────────────
def tab_forecast(df):
    if df.empty:
        return html.P("No backtest data — run backtest first.", style={"fontFamily": FONT, "color": "#999"})

    # Rolling 30-day average MAE to show trend
    df = df.sort_values("date").copy()
    df["mae_30d"] = df["forecast_mae"].rolling(30, min_periods=1).mean()

    pct_good = (df["forecast_mae"] < 10).mean() * 100   # % days with MAE < 10 €/MWh

    # MAE over time with rolling average
    fig_mae = go.Figure()
    fig_mae.add_trace(go.Scatter(x=df["date"], y=df["forecast_mae"], mode="lines",
                                 name="Daily MAE", line=dict(color="#ccc", width=1)))
    fig_mae.add_trace(go.Scatter(x=df["date"], y=df["mae_30d"], mode="lines",
                                 name="30-day avg", line=dict(color=ORANGE, width=2)))
    fig_mae.update_layout(title="LSTM Forecast MAE over Time (€/MWh)", template="plotly_white",
                          font=dict(family=FONT), xaxis_title="Date", yaxis_title="MAE (€/MWh)",
                          hovermode="x unified", legend=dict(orientation="h", y=1.08))

    # MAE distribution histogram
    fig_hist = go.Figure([go.Histogram(x=df["forecast_mae"], nbinsx=30,
                                       marker_color=ORANGE, opacity=0.85)])
    fig_hist.add_vline(x=df["forecast_mae"].mean(), line_dash="dash", line_color=RED,
                       annotation_text=f"Mean: {df['forecast_mae'].mean():.1f}")
    fig_hist.add_vline(x=df["forecast_mae"].quantile(0.9), line_dash="dot", line_color="#999",
                       annotation_text=f"P90: {df['forecast_mae'].quantile(0.9):.1f}")
    fig_hist.update_layout(title="Distribution of Daily Forecast MAE", template="plotly_white",
                           font=dict(family=FONT), xaxis_title="MAE (€/MWh)", yaxis_title="Days")

    # MAE by month — shows seasonal forecast difficulty
    monthly_mae = df.groupby("month")["forecast_mae"].mean().reset_index()
    fig_monthly = go.Figure([go.Bar(x=monthly_mae["month"], y=monthly_mae["forecast_mae"],
                                    marker_color=ORANGE)])
    fig_monthly.update_layout(title="Average Forecast MAE by Month", template="plotly_white",
                              font=dict(family=FONT), xaxis_title="Month",
                              yaxis_title="Avg MAE (€/MWh)")

    # Per-day forecast vs actual selector
    dates = available_dates()
    default_date = df.iloc[len(df)//2]["date"].strftime("%Y-%m-%d")  # mid-period as default

    return html.Div([
        row([
            kpi("Avg Forecast MAE",   f"{df['forecast_mae'].mean():.1f} €/MWh"),
            kpi("Best Day MAE",       f"{df['forecast_mae'].min():.1f} €/MWh"),
            kpi("Worst Day MAE",      f"{df['forecast_mae'].max():.1f} €/MWh"),
            kpi("Days MAE < 10 €/MWh", f"{pct_good:.0f}%"),
        ]),
        wrap(dcc.Graph(figure=fig_mae)),
        row([
            html.Div(wrap(dcc.Graph(figure=fig_hist)),    style={"flex": "1"}),
            html.Div(wrap(dcc.Graph(figure=fig_monthly)), style={"flex": "1"}),
        ]),
        # Per-day forecast vs actual
        wrap(html.Div([
            html.Div([
                html.Label("Select date:", style={"fontFamily": FONT, "marginRight": "10px"}),
                dcc.Dropdown(id="fc-date",
                             options=[{"label": d, "value": d} for d in dates],
                             value=default_date,
                             style={"width": "180px", "fontFamily": FONT}),
            ], style={"display": "flex", "alignItems": "center", "marginBottom": "16px"}),
            html.Div(id="fc-day-out")
        ]))
    ])


@app.callback(Output("fc-day-out", "children"), Input("fc-date", "value"))
def update_fc_day(date_str):
    if not date_str:
        return html.P("Select a date.", style={"fontFamily": FONT, "color": "#999"})

    actual_prices = load_feature_prices(date_str)
    if actual_prices is None:
        return html.P(f"No features file for {date_str}.", style={"fontFamily": FONT, "color": "#999"})

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast_prices = predict(date_str, DATA_RAW, MODEL_PATH, SCALER_PATH)
    except Exception as e:
        return html.P(f"Forecast failed: {e}", style={"fontFamily": FONT, "color": RED})

    T   = [f"{(i*15)//60:02d}:{(i*15)%60:02d}" for i in range(96)]
    mae = float(np.mean(np.abs(forecast_prices - actual_prices)))
    err = forecast_prices - actual_prices

    # Forecast vs actual overlay
    fig_vs = go.Figure()
    fig_vs.add_trace(go.Scatter(x=T, y=actual_prices, name="Actual",
                                line=dict(color="#aaa", width=2)))
    fig_vs.add_trace(go.Scatter(x=T, y=forecast_prices, name="Forecast",
                                line=dict(color=ORANGE, width=2, dash="dash")))
    fig_vs.update_layout(
        title=f"Forecast vs Actual — {date_str} — MAE: {mae:.1f} €/MWh",
        template="plotly_white", font=dict(family=FONT),
        xaxis_title="Time (UTC)", yaxis_title="€/MWh",
        legend=dict(orientation="h", y=1.08), hovermode="x unified"
    )

    # Error per slot (forecast − actual): positive = over-estimated, negative = under-estimated
    fig_err = go.Figure([go.Bar(
        x=T, y=err,
        marker_color=[ORANGE if v > 0 else RED for v in err],
        name="Error"
    )])
    fig_err.add_hline(y=0, line_color="#999")
    fig_err.update_layout(
        title="Forecast Error per Slot (Forecast − Actual €/MWh)",
        template="plotly_white", font=dict(family=FONT),
        xaxis_title="Time (UTC)", yaxis_title="Error (€/MWh)"
    )

    return html.Div([
        dcc.Graph(figure=fig_vs),
        dcc.Graph(figure=fig_err),
    ])


if __name__ == "__main__":
    app.run(debug=True, port=8052)