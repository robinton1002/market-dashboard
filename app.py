import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

import streamlit as st
from datetime import datetime

import streamlit as st
from datetime import datetime
import yfinance as yf

# -------------------------
# Default ticker
# -------------------------
default_ticker = "SPY"

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title=f"{default_ticker} Market Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------
# Sidebar: Ticker & Years
# -------------------------
st.sidebar.header("Select Ticker and Time Range")
ticker = st.sidebar.selectbox("Ticker", ["SPY", "QQQ"], index=0)
years = st.sidebar.selectbox("Years of Data", [1,2,3,4,5,6,7,8], index=7)  # default 8 years



# -------------------------
# Header (dynamic after ticker selection)
# -------------------------
st.markdown(
    f"""
    <div style="
        background-color:#1f1f1f;
        padding:20px;
        border-radius:10px;
        text-align:center;
        color:white;
        box-shadow: 2px 2px 8px rgba(0,0,0,0.5);
    ">
        <h1 style="margin:0"> {ticker} Market Structure Dashboard</h1>
        <p style="margin:5px 0 0 0; font-size:16px;">Last Updated: {datetime.today().strftime('%Y-%m-%d')}</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)  # spacing

# -------------------------
# Sidebar - Ticker & Years
# -------------------------
st.sidebar.header("Market Options")




# Convert years to period string for yfinance
period = f"{years}y"

st.markdown("---")  # horizontal line


# -------------------------
# Sidebar: Dictionary & Methodology
# -------------------------

st.sidebar.header("Indicator Dictionary")

st.sidebar.markdown(f"""
### RSI(14)
- **What it measures:** 14-day momentum of {ticker}.
- **How we interpret it:** Identifies short-term momentum extremes.
  - >70 = stretched upside momentum  
  - <30 = stretched downside momentum  
- **In this dashboard:** Used as a momentum intensity gauge within the current regime.

### Realized Volatility (20d)
- **What it measures:** Annualized standard deviation of daily returns over the past 20 trading days.
- **How we interpret it:** Measures current market risk and speed of price movement.
- **In this dashboard:** Determines whether volatility is expanding or compressing — a key input to regime classification and next-day range expectations.

### CLV (20d)
- **What it measures:** Where price closes within its daily range, averaged over 20 days.
- **How we interpret it:** 
  - >0.5 = consistent closing strength  
  - <0.5 = persistent selling pressure  
- **In this dashboard:** Captures short-term directional pressure inside the broader regime.

### ATR(14)
- **What it measures:** Average True Range over 14 days (in price units).
- **How we interpret it:** Typical daily movement magnitude.
- **In this dashboard:** Used as a raw volatility reference for tactical risk sizing.

### Moving Averages (MA20 / MA50 / MA200)
- **What they measure:** Rolling average price levels over short, medium, and long horizons.
- **How we interpret them:** 
  - Price > MA50 & MA200 → structural bullish trend  
  - Price < MA50 & MA200 → structural bearish trend  
- **In this dashboard:** Define the *trend component* of the market regime.

### Market Regime
- **What it represents:** A structural classification combining trend direction and volatility state.
- **Components:**
  - Trend (via moving averages)
  - Volatility (via RV20 vs its rolling average)
- **Why it matters:** Different regimes historically produce different next-day return distributions.
- **Used for:** Conditioning the expected next-day price range forecast.
""")

st.sidebar.header("Methodology")

st.sidebar.markdown(f"""
### Framework Overview

This dashboard follows a **regime-conditioned distribution approach**:

1. **Trend Identification**
   - Based on MA20, MA50, MA200 alignment.

2. **Volatility State Detection**
   - Volatility is considered expanding when RV20 > its rolling average.

3. **Regime Classification**
   - Four structural environments combining trend + volatility.

4. **Next-Day Range Forecast**
   - Uses the historical distribution of next-day absolute returns.
   - Conditions only on past observations within the *current regime*.
   - Estimates:
     - Median expected move
     - 25–75% historical range
   - Converts expected move into price units using the latest close.

### Interpretation

The forecast does **not** predict direction.
It estimates the statistically typical magnitude of tomorrow’s move given the current market structure.

This makes the range:
- Ticker-specific
- Regime-sensitive
- Time-adaptive
""")



# -------------------------
# Download Data
# -------------------------
@st.cache_data(ttl=3600)
def load_data(ticker, years):
    period = f"{years}y"
    df = yf.download(ticker, period=period, interval="1d")
    df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df

df = load_data(ticker, years)

st.write(f"Loaded {ticker} data for the last {years} year(s)")
st.dataframe(df.tail())


# -------------------------
# Indicators
# -------------------------

# Moving averages
df["MA20"] = df["Close"].rolling(20).mean()
df["MA50"] = df["Close"].rolling(50).mean()
df["MA200"] = df["Close"].rolling(200).mean()

# Returns & Realized Volatility
df["Return"] = df["Close"].pct_change()
log_ret = np.log(df["Close"] / df["Close"].shift())
df["RV20"] = log_ret.rolling(20).std() * np.sqrt(252)

# Daily range
df["Range"] = df["High"] - df["Low"]

# Close location value
df["CLV"] = np.where(
    (df["High"] - df["Low"]) == 0,
    np.nan,
    (df["Close"] - df["Low"]) / (df["High"] - df["Low"])
)
df["CLV_mean20"] = df["CLV"].rolling(20).mean()

# RSI
delta = df["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(alpha=1/14, min_periods=14).mean()
avg_loss = loss.ewm(alpha=1/14, min_periods=14).mean()
rs = avg_gain / avg_loss
df["RSI14"] = 100 - (100 / (1 + rs))

# ATR for volatility plots
tr1 = df["High"] - df["Low"]
tr2 = (df["High"] - df["Close"].shift()).abs()
tr3 = (df["Low"] - df["Close"].shift()).abs()
df["TR"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
df["ATR14"] = df["TR"].rolling(14).mean()
df["ATR_pct"] = df["ATR14"] / df["Close"] * 100


# -------------------------
# Regime Classification (Consistent)
# -------------------------

df["bullish"] = (df["Close"] > df["MA50"]) & (df["MA20"] > df["MA50"])

df["RV20_MA"] = df["RV20"].rolling(20, min_periods=20).mean()
df["vol_expanding"] = df["RV20"] > df["RV20_MA"]

conditions = [
    (df["bullish"] & df["vol_expanding"]),
    (df["bullish"] & ~df["vol_expanding"]),
    (~df["bullish"] & df["vol_expanding"]),
    (~df["bullish"] & ~df["vol_expanding"])
]

choices = [
    "Trending + Vol expansion",
    "Trending low vol",
    "Choppy / risk regime",
    "Compression / consolidation"
]

df["regime"] = np.select(conditions, choices, default="Undefined")

# Latest regime
latest_regime = df["regime"].iloc[-1]




# -------------------------
# Executive Summary (Dark Mode)
# -------------------------

latest = df.iloc[-1]

st.subheader(f"Executive Summary — {ticker}")

col1, col2, col3, col4, col5 = st.columns([2, 1, 1, 1, 2])

# Dark colors for dark mode
regime_color_dark = {
    "Trending + Vol expansion": "#00b300",   # bright green
    "Trending low vol": "#3399ff",           # bright blue
    "Choppy / risk regime": "#ff3333",       # bright red
    "Compression / consolidation": "#ff9933" # bright orange
}

# Current Regime Box
col1.markdown(
    f"<div style='padding:20px; background-color:{regime_color_dark.get(latest['regime'], '#666666')}; "
    f"border-radius:10px; text-align:center;'>"
    f"<h3 style='color:white;margin:0'>Current Regime</h3>"
    f"<h2 style='color:white;margin:0'>{latest['regime']}</h2>"
    f"</div>",
    unsafe_allow_html=True
)

# Trend metrics (RSI, Vol, CLV)
metric_bg = "#222222"  # dark gray background
metric_template = "padding:10px; background-color:{bg}; border-radius:10px; text-align:center; color:white;"

col2.markdown(f"<div style='{metric_template.format(bg=metric_bg)}'><h4>RSI(14)</h4><h3>{round(latest['RSI14'],1)}</h3></div>", unsafe_allow_html=True)
col3.markdown(f"<div style='{metric_template.format(bg=metric_bg)}'><h4>Realized Vol (20d)</h4><h3>{round(latest['RV20'],1)}</h3></div>", unsafe_allow_html=True)
col4.markdown(f"<div style='{metric_template.format(bg=metric_bg)}'><h4>CLV Bias (20d)</h4><h3>{round(latest['CLV_mean20'],2)}</h3></div>", unsafe_allow_html=True)

# Daily Stats Box
daily_range = latest["High"] - latest["Low"]
next_day_hint = "Bullish" if latest["Close"] > latest["Open"] and latest["RSI14"] < 70 else \
                "Bearish" if latest["Close"] < latest["Open"] and latest["RSI14"] > 30 else "Neutral"

col5.markdown(
    f"<div style='padding:15px; background-color:#333333; border-radius:10px; text-align:center; color:white;'>"
    f"<h4 style='margin:0'>{ticker} Daily Stats</h4>"
    f"<p style='margin:0'>Open: {latest['Open']:.2f} | Close: {latest['Close']:.2f}</p>"
    f"<p style='margin:0'>High: {latest['High']:.2f} | Low: {latest['Low']:.2f}</p>"
    f"<p style='margin:0'>Daily Range: {daily_range:.2f}</p>"
    f"<p style='margin:0'><b>Next-Day Bias: {next_day_hint}</b></p>"
    f"</div>",
    unsafe_allow_html=True
)


# --------------------------------
# REGIME-CONDITIONED NEXT-DAY RANGE FORECAST
# --------------------------------

# Forward absolute next-day return
df["abs_return_next"] = df["Return"].shift(-1).abs()

# Current regime
current_regime = df["regime"].iloc[-1]

lookback = 252  # 1 trading year
min_samples = 40

# Use only last 252 trading days
df_recent = df.iloc[-lookback:].copy()

# Filter for current regime only
regime_subset = df_recent[df_recent["regime"] == current_regime]
regime_subset = regime_subset.dropna(subset=["abs_return_next"])

# Conditional distribution estimate
if len(regime_subset) >= min_samples:
    typical_move = regime_subset["abs_return_next"].median()
    q25 = regime_subset["abs_return_next"].quantile(0.25)
    q75 = regime_subset["abs_return_next"].quantile(0.75)
else:
    fallback = df_recent["abs_return_next"].dropna()
    typical_move = fallback.median()
    q25 = fallback.quantile(0.25)
    q75 = fallback.quantile(0.75)

# Convert to percent
typical_move_pct = typical_move * 100
q25_pct = q25 * 100
q75_pct = q75 * 100

# Convert to dollar units
latest_close = df["Close"].iloc[-1]

typical_move_dollar = latest_close * typical_move
q25_dollar = latest_close * q25
q75_dollar = latest_close * q75

expected_upper = latest_close + typical_move_dollar
expected_lower = latest_close - typical_move_dollar

iqr_upper = latest_close + q75_dollar
iqr_lower = latest_close - q75_dollar


# -------------------------------
# DISPLAY SECTION
# -------------------------------

st.subheader("Next-Day Market Expectations")

st.markdown(
    f"""
    <div style='padding:20px; background-color:#222222; border-radius:10px; color:white;'>
    <h4>Range Forecast ({ticker})</h4>
    <p><b>Current Regime:</b> {current_regime}</p>
    <p><b>Latest Close:</b> ${latest_close:.2f}</p>
    <hr>
    <p><b>Typical Move:</b> {typical_move_pct:.2f}% (~${typical_move_dollar:.2f})</p>
    <p><b>Expected Range:</b> ${expected_lower:.2f} – ${expected_upper:.2f}</p>
    <hr>
    <p><b>25–75% Historical Range:</b></p>
    <p>${iqr_lower:.2f} – ${iqr_upper:.2f}</p>
    </div>
    """,
    unsafe_allow_html=True
)







# -------------------------
# Bollinger Bands
# -------------------------

ma20 = df["Close"].rolling(20).mean()
std20 = df["Close"].rolling(20).std()

upper = ma20 + 2 * std20
lower = ma20 - 2 * std20


# -------------------------
# Price Chart (Dynamic) — Window-Scaled Version
# -------------------------
st.subheader(f"{ticker} Price Structure")

# Indicators
ma20 = df["Close"].rolling(20).mean()
ma50 = df["Close"].rolling(50).mean()
std20 = df["Close"].rolling(20).std()
upper = ma20 + 2 * std20
lower = ma20 - 2 * std20

fig = go.Figure()

# Candlestick
fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name=ticker,
    increasing_line_color="#26a69a",
    decreasing_line_color="#ef5350"
))

# Overlays
fig.add_trace(go.Scatter(x=df.index, y=ma20, name="MA20",
                         line=dict(color="orange", width=1.5)))
fig.add_trace(go.Scatter(x=df.index, y=ma50, name="MA50",
                         line=dict(color="blue", width=1.5)))
fig.add_trace(go.Scatter(x=df.index, y=upper, name="BB Upper",
                         line=dict(color="gray", width=1, dash="dot"), opacity=0.5))
fig.add_trace(go.Scatter(x=df.index, y=lower, name="BB Lower",
                         line=dict(color="gray", width=1, dash="dot"), opacity=0.5))

# ---- Helper to compute window-specific y-range ----
def window_range(months):
    end = df.index[-1]
    start = end - pd.DateOffset(months=months)
    dff = df[df.index >= start]

    if dff.empty:
        return None, None

    y_min = min(
        dff["Low"].min(),
        ma20[dff.index].min(),
        ma50[dff.index].min(),
        upper[dff.index].min(),
        lower[dff.index].min()
    )

    y_max = max(
        dff["High"].max(),
        ma20[dff.index].max(),
        ma50[dff.index].max(),
        upper[dff.index].max(),
        lower[dff.index].max()
    )

    pad = (y_max - y_min) * 0.08
    return start, [y_min - pad, y_max + pad]


# Precompute window ranges
start_1m, yr_1m = window_range(1)
start_3m, yr_3m = window_range(3)
start_6m, yr_6m = window_range(6)
start_12m, yr_12m = window_range(12)

# ---- Custom Zoom Buttons (X + Y together) ----
fig.update_layout(
    template="plotly_white",
    height=650,
    hovermode="x unified",
    updatemenus=[dict(
        type="buttons",
        direction="right",
        x=0.5,
        xanchor="center",
        y=1.12,
        yanchor="top",
        buttons=[
            dict(label="1M",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_1m, df.index[-1]],
                     "yaxis.range": yr_1m
                 }]),
            dict(label="3M",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_3m, df.index[-1]],
                     "yaxis.range": yr_3m
                 }]),
            dict(label="6M",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_6m, df.index[-1]],
                     "yaxis.range": yr_6m
                 }]),
            dict(label="1Y",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_12m, df.index[-1]],
                     "yaxis.range": yr_12m
                 }]),
            dict(label="ALL",
                 method="relayout",
                 args=[{
                     "xaxis.autorange": True,
                     "yaxis.autorange": True
                 }])
        ]
    )],
    xaxis=dict(type="date"),
    yaxis=dict(fixedrange=False)
)

st.plotly_chart(fig, use_container_width=True)




# -------------------------
# RSI Momentum Chart — Fully Dynamic Version
# -------------------------
st.subheader("RSI Momentum")

# Recompute RSI for current df (guaranteed fresh)
delta = df["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss
rsi = 100 - (100 / (1 + rs))

fig_rsi = go.Figure()

# RSI Line
fig_rsi.add_trace(go.Scatter(
    x=df.index,
    y=rsi,
    name="RSI(14)",
    line=dict(width=2)
))

# Overbought / Oversold shading
fig_rsi.add_hrect(y0=70, y1=100, fillcolor="rgba(200,0,0,0.08)", line_width=0, layer="below")
fig_rsi.add_hrect(y0=0, y1=30, fillcolor="rgba(0,150,0,0.08)", line_width=0, layer="below")

# Threshold Lines
fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
fig_rsi.add_hline(y=50, line_dash="dot", line_color="gray")

# Layout
fig_rsi.update_layout(
    template="plotly_dark",
    hovermode="x unified",
    yaxis=dict(range=[0, 100]),
    xaxis=dict(
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(step="all")
            ]
        ),
        rangeslider=dict(visible=False),
        type="date"
    )
)

st.plotly_chart(fig_rsi, use_container_width=True)









# -------------------------
# Volatility Regime — Window-Scaled Version
# -------------------------
st.subheader("Volatility Regime")

# ----- Moving Averages -----
ma20 = df["Close"].rolling(20).mean()
ma50 = df["Close"].rolling(50).mean()

# ----- Realized Vol (20d annualized) -----
log_ret = np.log(df["Close"] / df["Close"].shift())
rv20 = log_ret.rolling(20).std() * np.sqrt(252) * 100
rv20_ma = rv20.rolling(20, min_periods=20).mean()

# ----- Trend Structure -----
bullish = (df["Close"] > ma50) & (ma20 > ma50)

# ----- Vol Regime -----
vol_expanding = rv20 > rv20_ma

conditions = [
    (bullish & vol_expanding),
    (bullish & ~vol_expanding),
    (~bullish & vol_expanding),
    (~bullish & ~vol_expanding)
]

choices = [
    "Trending + Vol expansion",
    "Trending low vol",
    "Choppy / risk regime",
    "Compression / consolidation"
]

regime = pd.Series(np.select(conditions, choices, default="Undefined"), index=df.index)

# ----- ATR -----
tr1 = df["High"] - df["Low"]
tr2 = (df["High"] - df["Close"].shift()).abs()
tr3 = (df["Low"] - df["Close"].shift()).abs()
tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
atr14 = tr.rolling(14).mean()
atr_pct = atr14 / df["Close"] * 100

# -------------------------
# Helper: Window-Specific Y Ranges
# -------------------------
def vol_window_range(months):
    end = df.index[-1]
    start = end - pd.DateOffset(months=months)
    dff = df[df.index >= start]

    if dff.empty:
        return None, None, None

    atr_min = atr_pct[dff.index].min()
    atr_max = atr_pct[dff.index].max()

    rv_min = rv20[dff.index].min()
    rv_max = rv20[dff.index].max()

    atr_pad = (atr_max - atr_min) * 0.08
    rv_pad = (rv_max - rv_min) * 0.08

    return start, [atr_min - atr_pad, atr_max + atr_pad], \
           [rv_min - rv_pad, rv_max + rv_pad]


# Precompute ranges
start_1m, y1_1m, y2_1m = vol_window_range(1)
start_3m, y1_3m, y2_3m = vol_window_range(3)
start_6m, y1_6m, y2_6m = vol_window_range(6)
start_12m, y1_12m, y2_12m = vol_window_range(12)

# -------------------------
# Build Chart
# -------------------------
fig_vol = go.Figure()

fig_vol.add_trace(go.Scatter(
    x=df.index,
    y=atr_pct,
    name="ATR14 (% of price)",
    line=dict(width=2, dash="dot"),
    yaxis="y1"
))

fig_vol.add_trace(go.Scatter(
    x=df.index,
    y=rv20,
    name="20d Realized Vol (ann.)",
    line=dict(width=2),
    yaxis="y2"
))

fig_vol.update_layout(
    template="plotly_dark",
    hovermode="x unified",
    updatemenus=[dict(
        type="buttons",
        direction="right",
        x=0.5,
        xanchor="center",
        y=1.15,
        yanchor="top",
        buttons=[
            dict(label="1M",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_1m, df.index[-1]],
                     "yaxis.range": y1_1m,
                     "yaxis2.range": y2_1m
                 }]),
            dict(label="3M",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_3m, df.index[-1]],
                     "yaxis.range": y1_3m,
                     "yaxis2.range": y2_3m
                 }]),
            dict(label="6M",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_6m, df.index[-1]],
                     "yaxis.range": y1_6m,
                     "yaxis2.range": y2_6m
                 }]),
            dict(label="1Y",
                 method="relayout",
                 args=[{
                     "xaxis.range": [start_12m, df.index[-1]],
                     "yaxis.range": y1_12m,
                     "yaxis2.range": y2_12m
                 }]),
            dict(label="ALL",
                 method="relayout",
                 args=[{
                     "xaxis.autorange": True,
                     "yaxis.autorange": True,
                     "yaxis2.autorange": True
                 }])
        ]
    )],
    xaxis=dict(type="date"),
    yaxis=dict(title="ATR (% of price)", fixedrange=False),
    yaxis2=dict(title="Realized Vol (%)",
                overlaying="y",
                side="right",
                fixedrange=False),
    legend=dict(orientation="h", y=1.02, x=1, xanchor="right")
)

# -------------------------
# Regime Shading
# -------------------------
current_regime = regime.iloc[0]
start_date = df.index[0]

color_map = {
    "Trending + Vol expansion": "rgba(0,150,0,0.1)",
    "Trending low vol": "rgba(0,200,0,0.05)",
    "Choppy / risk regime": "rgba(200,0,0,0.1)",
    "Compression / consolidation": "rgba(150,150,150,0.07)"
}

for i in range(1, len(df)):
    if regime.iloc[i] != current_regime:
        if current_regime in color_map:
            fig_vol.add_vrect(
                x0=start_date,
                x1=df.index[i],
                fillcolor=color_map[current_regime],
                layer="below",
                line_width=0
            )
        start_date = df.index[i]
        current_regime = regime.iloc[i]

if current_regime in color_map:
    fig_vol.add_vrect(
        x0=start_date,
        x1=df.index[-1],
        fillcolor=color_map[current_regime],
        layer="below",
        line_width=0
    )

st.plotly_chart(fig_vol, use_container_width=True)

# ----- Latest regime -----
latest_regime = regime.iloc[-1]







