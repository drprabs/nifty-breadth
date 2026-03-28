# ============================================================
# N5TH — Nifty 500 Breadth Candlestick Chart
# % Stocks Above 50 or 200-Day SMA  |  Daily / Weekly / Monthly
# + Nifty 500 Index in background (secondary axis, autoscaled)
# Output: C:\Users\drpra\OneDrive\Trading\python\BREADTH
# ============================================================

import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import requests, io, os, warnings
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

OUTPUT_DIR  = r"C:\Users\drpra\OneDrive\Trading\python\BREADTH"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "nifty500_breadth.html")
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_DATE = (datetime.today() - timedelta(days=10 * 365 + 3)).strftime("%Y-%m-%d")
END_DATE   = datetime.today().strftime("%Y-%m-%d")

# ─────────────────────────────────────────────
# STEP 1: Download Nifty 500 Constituent List
# ─────────────────────────────────────────────
NSE_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

print("Downloading Nifty 500 list...")
try:
    r = requests.get(NSE_URL, headers=HEADERS, timeout=15)
    r.raise_for_status()
    df_stocks = pd.read_csv(io.StringIO(r.text))
except Exception as e:
    print(f"  Primary URL failed ({e}), trying fallback...")
    ALT = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    r = requests.get(ALT, headers=HEADERS, timeout=15)
    df_stocks = pd.read_csv(io.StringIO(r.text))

symbols_raw = df_stocks["Symbol"].dropna().str.strip().str.upper().tolist()
yf_symbols  = [s + ".NS" for s in symbols_raw]
print(f"  {len(yf_symbols)} symbols loaded")

# ─────────────────────────────────────────────
# STEP 2: Batch Download Close Prices
# ─────────────────────────────────────────────
print(f"Fetching price data ({START_DATE} to {END_DATE})...")
all_close = pd.DataFrame()
BATCH   = 100
skipped = 0

for i in range(0, len(yf_symbols), BATCH):
    batch = yf_symbols[i : i + BATCH]
    print(f"  Batch {i // BATCH + 1}/{-(-len(yf_symbols) // BATCH)}...", end="\r")
    try:
        raw = yf.download(batch, start=START_DATE, end=END_DATE,
                          auto_adjust=True, progress=False, threads=True)
        if raw is None or raw.empty:
            skipped += len(batch)
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            close_batch = raw["Close"]
        else:
            close_batch = raw[["Close"]].rename(columns={"Close": batch[0]})
        if isinstance(close_batch, pd.Series):
            close_batch = close_batch.to_frame()
        before = close_batch.shape[1]
        close_batch = close_batch.dropna(axis=1, how="all")
        skipped += (before - close_batch.shape[1])
        if not close_batch.empty:
            all_close = pd.concat([all_close, close_batch], axis=1)
    except Exception as e:
        print(f"\n  Batch {i} skipped: {e}")
        skipped += len(batch)
        continue

all_close = all_close.dropna(axis=1, how="all")
print(f"\n  {all_close.shape[1]} stocks retained  |  {skipped} skipped/not found")

# ─────────────────────────────────────────────
# STEP 3: Compute Daily Breadth % for SMA50 and SMA200
# ─────────────────────────────────────────────
print("Computing SMA breadth (50 & 200)...")

def compute_breadth(closes: pd.DataFrame, period: int) -> pd.Series:
    min_p = min(period, 30)
    sma   = closes.rolling(window=period, min_periods=min_p).mean()
    above = (closes > sma)
    return (above.mean(axis=1) * 100).dropna()

breadth_200 = compute_breadth(all_close, 200)
breadth_50  = compute_breadth(all_close, 50)
print(f"  SMA200: {len(breadth_200)} days  |  SMA50: {len(breadth_50)} days")

# ─────────────────────────────────────────────
# STEP 4: Download Nifty 500 / Nifty 50 Index
# ─────────────────────────────────────────────
def get_index_close(ticker: str, start: str, end: str) -> pd.Series:
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.Series(dtype=float)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    close = raw["Close"].squeeze()
    if not isinstance(close, pd.Series):
        close = pd.Series(close)
    close.index = pd.to_datetime(close.index)
    return close.dropna()

print("Fetching index...")
idx_close = get_index_close("^CRSLDX", START_DATE, END_DATE)
if idx_close.empty:
    idx_close = get_index_close("^NSEI", START_DATE, END_DATE)
    index_name = "Nifty 50"
else:
    index_name = "Nifty 500"
print(f"  {index_name}: {len(idx_close)} days")

# ─────────────────────────────────────────────
# STEP 5: Build OHLC for D / W / M
# ─────────────────────────────────────────────
def make_ohlc(series: pd.Series, freq: str) -> pd.DataFrame:
    s = series.squeeze()
    if not isinstance(s, pd.Series):
        s = pd.Series(s)
    s.index = pd.to_datetime(s.index)
    s = s.sort_index().dropna()
    if freq == "D":
        df = pd.DataFrame({"close": s.values}, index=s.index)
        df["open"] = df["close"].shift(1)
        df["high"] = df[["open", "close"]].max(axis=1)
        df["low"]  = df[["open", "close"]].min(axis=1)
        return df.dropna()
    rule = "W-FRI" if freq == "W" else "ME"
    return pd.DataFrame({
        "open":  s.resample(rule).first(),
        "high":  s.resample(rule).max(),
        "low":   s.resample(rule).min(),
        "close": s.resample(rule).last(),
    }).dropna()

b200_d = make_ohlc(breadth_200, "D")
b200_w = make_ohlc(breadth_200, "W")
b200_m = make_ohlc(breadth_200, "M")
b50_d  = make_ohlc(breadth_50,  "D")
b50_w  = make_ohlc(breadth_50,  "W")
b50_m  = make_ohlc(breadth_50,  "M")
idx_d  = make_ohlc(idx_close,   "D")
idx_w  = make_ohlc(idx_close,   "W")
idx_m  = make_ohlc(idx_close,   "M")
print(f"  OHLC done — 200D:{len(b200_d)} 200W:{len(b200_w)} 200M:{len(b200_m)}")

# ─────────────────────────────────────────────
# STEP 6: Build Plotly Chart
#
# Trace index (9 total):
#   0 = idx  D   yaxis2
#   1 = idx  W   yaxis2
#   2 = idx  M   yaxis2
#   3 = b200 D   yaxis1  teal/red
#   4 = b200 W   yaxis1
#   5 = b200 M   yaxis1
#   6 = b50  D   yaxis1  blue/orange
#   7 = b50  W   yaxis1
#   8 = b50  M   yaxis1
# ─────────────────────────────────────────────
ZONES = [
    (83.10, "rgba(255,82,82,0.90)",   "(83.10)"),
    (75.44, "rgba(255,150,150,0.80)", "(75.44)"),
    (63.41, "rgba(255,150,150,0.70)", "(63.41)"),
    (20.00, "rgba(255,150,150,0.70)", "(20.00)"),
    (12.10, "rgba(255,82,82,0.90)",   "(12.10)"),
]

def mk_breadth(df, name, visible, cup="#26a69a", cdn="#ef5350"):
    return go.Candlestick(
        x=df.index, open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        name=name, visible=visible,
        increasing_line_color=cup, increasing_fillcolor=cup,
        decreasing_line_color=cdn, decreasing_fillcolor=cdn,
        line=dict(width=1), yaxis="y1",
    )

def mk_index(df, name, visible):
    return go.Candlestick(
        x=df.index, open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        name=name, visible=visible,
        increasing_line_color="rgba(38,166,154,0.15)",
        increasing_fillcolor="rgba(38,166,154,0.15)",
        decreasing_line_color="rgba(239,83,80,0.15)",
        decreasing_fillcolor="rgba(239,83,80,0.15)",
        line=dict(width=0.5), yaxis="y2", showlegend=False,
    )

fig = go.Figure()

fig.add_trace(mk_index(idx_d, f"{index_name} D", True))
fig.add_trace(mk_index(idx_w, f"{index_name} W", False))
fig.add_trace(mk_index(idx_m, f"{index_name} M", False))

fig.add_trace(mk_breadth(b200_d, "Above 200-SMA D", True))
fig.add_trace(mk_breadth(b200_w, "Above 200-SMA W", False))
fig.add_trace(mk_breadth(b200_m, "Above 200-SMA M", False))

fig.add_trace(mk_breadth(b50_d, "Above 50-SMA D",  False, "#2196f3", "#ff9800"))
fig.add_trace(mk_breadth(b50_w, "Above 50-SMA W",  False, "#2196f3", "#ff9800"))
fig.add_trace(mk_breadth(b50_m, "Above 50-SMA M",  False, "#2196f3", "#ff9800"))

for level, color, label in ZONES:
    fig.add_hline(y=level, line_dash="dash", line_color=color, line_width=1.4,
                  annotation_text=label, annotation_position="right",
                  annotation_font_color=color, annotation_font_size=11)
fig.add_hrect(y0=75.44, y1=100, fillcolor="rgba(239,83,80,0.06)", line_width=0)
fig.add_hrect(y0=0,     y1=20,  fillcolor="rgba(239,83,80,0.06)", line_width=0)
fig.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,0.18)", line_width=1)

current_200 = float(breadth_200.iloc[-1])
current_50  = float(breadth_50.iloc[-1])
current_idx = float(idx_close.iloc[-1])
last_date   = breadth_200.index[-1].strftime("%d %b %Y")

# Visibility maps [idx_D, idx_W, idx_M, b200_D, b200_W, b200_M, b50_D, b50_W, b50_M]
V = {
    "200D_ON":  [True,  False, False, True,  False, False, False, False, False],
    "200W_ON":  [False, True,  False, False, True,  False, False, False, False],
    "200M_ON":  [False, False, True,  False, False, True,  False, False, False],
    "50D_ON":   [True,  False, False, False, False, False, True,  False, False],
    "50W_ON":   [False, True,  False, False, False, False, False, True,  False],
    "50M_ON":   [False, False, True,  False, False, False, False, False, True ],
    "200D_OFF": [False, False, False, True,  False, False, False, False, False],
    "200W_OFF": [False, False, False, False, True,  False, False, False, False],
    "200M_OFF": [False, False, False, False, False, True,  False, False, False],
    "50D_OFF":  [False, False, False, False, False, False, True,  False, False],
    "50W_OFF":  [False, False, False, False, False, False, False, True,  False],
    "50M_OFF":  [False, False, False, False, False, False, False, False, True ],
}

fig.update_layout(
    template="plotly_dark",
    title=dict(
        text=(
            f"<b>N5TH · Nifty 500 — Stocks Above SMA</b>  "
            f"<span style='font-size:13px;font-weight:normal;color:#aaaaaa'>"
            f"200-SMA: {current_200:.1f}%  ·  "
            f"50-SMA: {current_50:.1f}%  ·  "
            f"{index_name}: {current_idx:,.0f}  ·  "
            f"{last_date}  ·  Stocks: {all_close.shape[1]}</span>"
        ),
        font=dict(size=14), x=0, y=0.99,
        xanchor="left", yanchor="top",
    ),
    updatemenus=[
        # SMA + Timeframe buttons — TOP RIGHT
        dict(
            type="buttons",
            direction="right",
            x=1.0, y=1.08,
            xanchor="right",
            yanchor="top",
            showactive=True,
            bgcolor="#2a2e39",
            bordercolor="#666",
            font=dict(color="#ffffff", size=11),
            buttons=[
                dict(label="200·D", method="update",
                     args=[{"visible": V["200D_ON"]},
                           {"yaxis2.autorange": True, "xaxis.rangeslider.visible": False}]),
                dict(label="200·W", method="update",
                     args=[{"visible": V["200W_ON"]},
                           {"yaxis2.autorange": True, "xaxis.rangeslider.visible": False}]),
                dict(label="200·M", method="update",
                     args=[{"visible": V["200M_ON"]},
                           {"yaxis2.autorange": True, "xaxis.rangeslider.visible": False}]),
                dict(label="50·D",  method="update",
                     args=[{"visible": V["50D_ON"]},
                           {"yaxis2.autorange": True, "xaxis.rangeslider.visible": False}]),
                dict(label="50·W",  method="update",
                     args=[{"visible": V["50W_ON"]},
                           {"yaxis2.autorange": True, "xaxis.rangeslider.visible": False}]),
                dict(label="50·M",  method="update",
                     args=[{"visible": V["50M_ON"]},
                           {"yaxis2.autorange": True, "xaxis.rangeslider.visible": False}]),
            ],
        ),
        # Index ON/OFF toggle — TOP RIGHT second row
        dict(
            type="buttons",
            direction="right",
            x=1.0, y=1.01,
            xanchor="right",
            yanchor="top",
            showactive=True,
            bgcolor="#2a2e39",
            bordercolor="#666",
            font=dict(color="#ffffff", size=11),
            buttons=[
                dict(label=f"◉ {index_name} ON",  method="update",
                     args=[{"visible": V["200D_ON"]},
                           {"yaxis2.autorange": True, "yaxis2.visible": True}]),
                dict(label=f"○ {index_name} OFF", method="update",
                     args=[{"visible": V["200D_OFF"]},
                           {"yaxis2.visible": False}]),
            ],
        ),
    ],
    xaxis=dict(
        rangeslider=dict(visible=False),
        type="date",
        gridcolor="rgba(255,255,255,0.05)",
        rangeselector=dict(
            bgcolor="#2a2e39", activecolor="#555", bordercolor="#555",
            font=dict(color="#fff", size=11),
            x=0, y=1.0, xanchor="left", yanchor="bottom",
            buttons=[
                dict(count=3,  label="3M",  step="month", stepmode="backward"),
                dict(count=6,  label="6M",  step="month", stepmode="backward"),
                dict(count=1,  label="1Y",  step="year",  stepmode="backward"),
                dict(count=3,  label="3Y",  step="year",  stepmode="backward"),
                dict(count=5,  label="5Y",  step="year",  stepmode="backward"),
                dict(step="all", label="All"),
            ],
        ),
    ),
    yaxis=dict(
        title_text="% Above SMA",
        range=[-2, 108],
        ticksuffix="%",
        gridcolor="rgba(255,255,255,0.05)",
        zeroline=False,
        side="left",
    ),
    yaxis2=dict(
        title_text=index_name,
        overlaying="y",
        side="right",
        showgrid=False,
        zeroline=False,
        tickformat=",",
        autorange=True,
        automargin=True,
    ),
    plot_bgcolor="#131722",
    paper_bgcolor="#131722",
    showlegend=False,
    height=820,
    margin=dict(r=90, t=70, l=65, b=40),
    hoverlabel=dict(bgcolor="#1e222d", font_size=13),
)

fig.write_html(OUTPUT_FILE, include_plotlyjs="cdn", full_html=True)
print(f"\n✅ Saved → {OUTPUT_FILE}")
print(f"   Above 200-SMA   : {current_200:.2f}%")
print(f"   Above 50-SMA    : {current_50:.2f}%")
print(f"   {index_name:<15} : {current_idx:,.0f}")
print(f"   Date            : {last_date}")
print(f"   Stocks analysed : {all_close.shape[1]}")
print(f"   Data from       : {breadth_200.index[0].strftime('%d %b %Y')} → {breadth_200.index[-1].strftime('%d %b %Y')}")