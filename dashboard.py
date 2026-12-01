from __future__ import annotations
import os
import json
import base64
import html
import re
import pandas as pd
import numpy as np
import sys
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from types import SimpleNamespace

# --------------------------------------------------------------------------- #
#  Paths
# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))          # agents / models / live tabs
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")

# --------------------------------------------------------------------------- #
#  Design tokens
# --------------------------------------------------------------------------- #
BG        = "#0b0f17"
SURFACE   = "#121824"
SURFACE_2 = "#0e141f"
BORDER    = "#1e2635"
BORDER_HI = "#2b3647"
TEXT      = "#e8edf4"
MUTED     = "#7d8899"
FAINT     = "#55606f"
ACCENT    = "#4c8dff"
ACCENT_SOFT = "rgba(76,141,255,0.14)"
R_HIGH    = "#f0616d"   # high risk
R_MID     = "#e0a63a"   # elevated
R_LOW     = "#35c28b"   # calm / good
GRID      = "#1a2230"

MONO = "'JetBrains Mono','SFMono-Regular',Menlo,Consolas,monospace"
SANS = "'Inter',-apple-system,'Segoe UI',Roboto,sans-serif"

st.set_page_config(page_title="FINTRUST · Risk Terminal",
                   page_icon="▣", layout="wide",
                   initial_sidebar_state="expanded")


# --------------------------------------------------------------------------- #
#  Global stylesheet
# --------------------------------------------------------------------------- #
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

.stApp {{ background: {BG}; }}
html, body, [class*="css"] {{ font-family: {SANS}; color: {TEXT}; }}
.block-container {{ padding: 1.4rem 2.2rem 3rem; max-width: 1520px; }}

/* strip Streamlit chrome */
#MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display:none; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: {SURFACE_2}; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.6rem; }}

/* headings */
h1,h2,h3,h4 {{ font-family:{SANS}; color:{TEXT}; letter-spacing:-0.01em; }}

/* tabs → segmented control */
.stTabs [data-baseweb="tab-list"] {{ gap:4px; background:{SURFACE_2};
   padding:4px; border:1px solid {BORDER}; border-radius:10px; }}
.stTabs [data-baseweb="tab"] {{ height:38px; padding:0 18px; background:transparent;
   border-radius:7px; color:{MUTED}; font-size:0.82rem; font-weight:600;
   letter-spacing:0.02em; }}
.stTabs [aria-selected="true"] {{ background:{SURFACE}; color:{TEXT};
   box-shadow:inset 0 0 0 1px {BORDER_HI}; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}

/* widgets */
[data-testid="stSelectbox"] label, [data-testid="stRadio"] label {{
   font-size:0.7rem; text-transform:uppercase; letter-spacing:0.08em;
   color:{MUTED}; font-weight:600; }}

/* scrollbar */
::-webkit-scrollbar {{ width:9px; height:9px; }}
::-webkit-scrollbar-thumb {{ background:{BORDER_HI}; border-radius:5px; }}
::-webkit-scrollbar-track {{ background:{SURFACE_2}; }}

/* ---- custom components ---- */
.topbar {{ display:flex; align-items:baseline; justify-content:space-between;
   border-bottom:1px solid {BORDER}; padding-bottom:16px; margin-bottom:22px; }}
.wordmark {{ font-family:{SANS}; font-weight:700; font-size:1.55rem;
   letter-spacing:0.14em; color:{TEXT}; }}
.wordmark .dot {{ color:{ACCENT}; }}
.subtle {{ color:{MUTED}; font-size:0.78rem; letter-spacing:0.02em; }}
.statusrow {{ display:flex; gap:22px; align-items:center; }}
.status-item {{ font-family:{MONO}; font-size:0.74rem; color:{MUTED}; }}
.status-item b {{ color:{TEXT}; font-weight:600; }}
.pill {{ display:inline-flex; align-items:center; gap:7px; padding:5px 11px;
   border-radius:999px; font-size:0.72rem; font-weight:600; font-family:{MONO};
   border:1px solid {BORDER_HI}; }}
.pill .led {{ width:7px; height:7px; border-radius:50%; display:inline-block; }}

.kpi-grid {{ display:grid; grid-template-columns:repeat(6,1fr); gap:12px;
   margin:4px 0 6px; }}
.kpi {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:11px;
   padding:15px 16px 14px; position:relative; overflow:hidden; }}
.kpi::before {{ content:''; position:absolute; top:0; left:0; right:0; height:2px;
   background:var(--bar,{BORDER_HI}); opacity:0.9; }}
.kpi .lab {{ font-size:0.64rem; text-transform:uppercase; letter-spacing:0.09em;
   color:{MUTED}; font-weight:600; }}
.kpi .val {{ font-family:{MONO}; font-size:1.58rem; font-weight:600;
   color:{TEXT}; margin-top:7px; line-height:1; }}
.kpi .sub {{ font-family:{MONO}; font-size:0.68rem; color:{FAINT}; margin-top:5px; }}

.panel {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px;
   padding:18px 20px; margin-bottom:4px; }}
.panel-title {{ font-size:0.74rem; text-transform:uppercase; letter-spacing:0.09em;
   color:{MUTED}; font-weight:600; margin-bottom:2px; }}

table.ft {{ width:100%; border-collapse:collapse; font-family:{MONO};
   font-size:0.76rem; }}
table.ft th {{ text-align:left; color:{MUTED}; font-weight:600; font-size:0.64rem;
   text-transform:uppercase; letter-spacing:0.06em; padding:9px 12px;
   border-bottom:1px solid {BORDER_HI}; }}
table.ft td {{ padding:9px 12px; border-bottom:1px solid {BORDER};
   color:{TEXT}; white-space:nowrap; }}
table.ft tr:last-child td {{ border-bottom:none; }}
table.ft td.num {{ text-align:right; }}
table.ft td.hl {{ white-space:normal; color:{MUTED}; font-family:{SANS};
   font-size:0.78rem; }}
.riskbar {{ display:inline-block; height:7px; border-radius:3px; vertical-align:middle; }}
.tag {{ padding:2px 8px; border-radius:5px; font-size:0.66rem; font-weight:600;
   letter-spacing:0.02em; }}
.exhibit {{ background:#ffffff; border:1px solid {BORDER_HI}; border-radius:10px;
   padding:10px; }}
.exhibit img {{ width:100%; display:block; border-radius:4px; }}
.cap {{ color:{FAINT}; font-size:0.72rem; font-family:{MONO}; margin-top:7px;
   text-align:center; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  Data loading
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_data():
    tl_path = os.path.join(OUT, "risk_timeline.csv")
    if not os.path.exists(tl_path):
        return None
    d = {"timeline": pd.read_csv(tl_path, parse_dates=["timestamp"])}
    ap = os.path.join(OUT, "top_alerts.csv")
    d["alerts"] = pd.read_csv(ap, parse_dates=["timestamp"]) if os.path.exists(ap) else pd.DataFrame()
    ep = os.path.join(OUT, "event_calendar.csv")
    d["events"] = pd.read_csv(ep) if os.path.exists(ep) else pd.DataFrame()
    sp = os.path.join(OUT, "run_summary.json")
    d["summary"] = json.load(open(sp)) if os.path.exists(sp) else {}
    rp = os.path.join(OUT, "event_report.txt")
    d["report"] = open(rp).read() if os.path.exists(rp) else ""
    return d


data = load_data()


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def risk_color(v):
    return R_HIGH if v >= 0.60 else R_MID if v >= 0.40 else R_LOW


def plotly_base(fig, height=340, legend=True):
    fig.update_layout(
        height=height, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO.replace("'", ""), size=11, color=MUTED),
        margin=dict(l=46, r=18, t=18, b=34), hovermode="x unified",
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER_HI,
                        font=dict(family=MONO.replace("'", ""), size=11, color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left",
                    x=0, font=dict(size=10, color=MUTED)) if legend else dict(),
        showlegend=legend)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=BORDER,
                     tickfont=dict(size=10, color=FAINT))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=BORDER,
                     tickfont=dict(size=10, color=FAINT))
    return fig


_NAMES = {"RELIANCE": "reliance", "TCS": "tcs", "HDFCBANK": "hdfc bank",
          "INFY": "infosys", "ICICIBANK": "icici bank"}


def tidy_headline(text, symbol):
    """Display-only clean-up of the synthetic headlines: drop doubled words
    ("margins margins") and name the row's own company instead of a random one."""
    t = re.sub(r"\b(\w+)( \1\b)+", r"\1", str(text))
    own = _NAMES.get(symbol)
    if own:
        for other in _NAMES.values():
            if other != own:
                t = re.sub(rf"\b{other}\b", own, t)
    return t


def img_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def exhibit(path, caption):
    if os.path.exists(path):
        st.markdown(
            f'<div class="exhibit"><img src="data:image/png;base64,{img_b64(path)}"/></div>'
            f'<div class="cap">{html.escape(caption)}</div>',
            unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  Guard
# --------------------------------------------------------------------------- #
if data is None:
    st.markdown('<div class="wordmark">FIN<span class="dot">·</span>TRUST</div>',
                unsafe_allow_html=True)
    st.error("No results found in `outputs/`. Run  `python src/main.py`  first, "
             "then reload.")
    st.stop()

tl = data["timeline"]
summary = data["summary"]
m = summary.get("anomaly_metrics", {})

# --------------------------------------------------------------------------- #
#  Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(f'<div style="font-family:{SANS};font-weight:700;font-size:1.1rem;'
                f'letter-spacing:0.14em;margin-bottom:2px;">FIN<span style="color:'
                f'{ACCENT};">·</span>TRUST</div>'
                f'<div class="subtle" style="margin-bottom:20px;">Risk Surveillance '
                f'Terminal</div>', unsafe_allow_html=True)

    symbols = sorted(tl["symbol"].unique())
    symbol = st.selectbox("Instrument", symbols, index=0)
    days = sorted(tl[tl.symbol == symbol]["day"].unique())
    day_mode = st.radio("Session scope", ["All sessions", "Single session"], index=0)
    sel_day = st.selectbox("Trading day", days, index=0) if day_mode == "Single session" else None

    st.markdown(f'<hr style="border-color:{BORDER};margin:18px 0;">',
                unsafe_allow_html=True)
    ba = summary.get("backend_anomaly", "—")
    live = ba == "tensorflow"
    led = R_LOW if live else R_MID
    label = "TensorFlow" if live else "Fallback"
    st.markdown(
        f'<div class="subtle" style="margin-bottom:8px;">COMPUTE BACKEND</div>'
        f'<span class="pill"><span class="led" style="background:{led};"></span>'
        f'{label}</span>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="status-item" style="margin-top:16px;line-height:1.9;">'
        f'anomaly&nbsp;&nbsp;<b>{summary.get("backend_anomaly","—")}</b><br>'
        f'event&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>{summary.get("backend_event","—")}</b><br>'
        f'runtime&nbsp;&nbsp;<b>{summary.get("wall_clock_sec","—")}s</b></div>',
        unsafe_allow_html=True)
    st.markdown(f'<hr style="border-color:{BORDER};margin:18px 0;">',
                unsafe_allow_html=True)
    st.radio("Demo mode", ["Auto (live if available)", "Force offline"],
             key="demo_mode", help="Force offline = use only saved files. "
             "Use this if the live models misbehave on stage.")
    st.markdown(f'<hr style="border-color:{BORDER};margin:18px 0;">',
                unsafe_allow_html=True)
    st.markdown('<div class="subtle">Source: outputs/ artefacts<br>'
                'Pipeline: src/main.py</div>', unsafe_allow_html=True)

# filter
g = tl[tl.symbol == symbol].copy()
if sel_day is not None:
    g = g[g.day == sel_day].copy()
g = g.reset_index(drop=True)
scope_txt = f"{symbol} · " + (f"session {sel_day}" if sel_day is not None else "all sessions")

# --------------------------------------------------------------------------- #
#  Top bar
# --------------------------------------------------------------------------- #
st.markdown(
    f'<div class="topbar"><div>'
    f'<span class="wordmark">FIN<span class="dot">·</span>TRUST</span>'
    f'<div class="subtle" style="margin-top:3px;">Real-Time Multi-Agent Market-Risk '
    f'&amp; Corporate-Event Anomaly Detection</div></div>'
    f'<div class="statusrow">'
    f'<span class="status-item">INSTRUMENTS&nbsp; <b>{tl.symbol.nunique()}</b></span>'
    f'<span class="status-item">TICKS&nbsp; <b>{summary.get("n_ticks",0):,}</b></span>'
    f'<span class="status-item">ALERTS&nbsp; <b style="color:{R_HIGH};">'
    f'{summary.get("n_alerts",0):,}</b></span>'
    f'</div></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
#  KPI strip
# --------------------------------------------------------------------------- #
def kpi(lab, val, sub, bar=BORDER_HI):
    return (f'<div class="kpi" style="--bar:{bar};"><div class="lab">{lab}</div>'
            f'<div class="val">{val}</div><div class="sub">{sub}</div></div>')

def _thr_card():
    # The old card divided 150,000 ticks by the 400 s *batch wall-clock*, 91% of
    # which is LSTM training.  Show measured per-tick streaming latency instead.
    bp = os.path.join(OUT, "demo_cache", "stream_benchmark.json")
    if os.path.exists(bp):
        b = json.load(open(bp))
        return kpi("Stream latency", f"{b['per_tick_ms_p50']:.0f} ms",
                   f"per tick · p95 {b['per_tick_ms_p95']:.0f} ms", BORDER_HI)
    return kpi("Batch throughput", f"{n_tk/max(summary.get('wall_clock_sec',1),1):,.0f}",
               "ticks/s incl. training", BORDER_HI)


auc = m.get("auc", float("nan"))
f1 = m.get("f1", float("nan"))
acc = summary.get("event_accuracy", float("nan"))
mf1 = summary.get("event_macro_f1", float("nan"))
n_al = summary.get("n_alerts", 0)
n_tk = summary.get("n_ticks", 1)

st.markdown(
    '<div class="kpi-grid">' +
    kpi("Anomaly ROC-AUC", f"{auc:.3f}", "LSTM auto-encoder", ACCENT) +
    kpi("Anomaly F1", f"{f1:.3f}", f"P·R balance", ACCENT) +
    kpi("Event Accuracy", f"{acc*100:.1f}%", "micro language model", R_LOW) +
    kpi("Event Macro-F1", f"{mf1:.3f}", "7-class", R_LOW) +
    kpi("Risk Alerts", f"{n_al:,}", f"{n_al/n_tk*100:.2f}% of ticks", R_HIGH) +
    _thr_card() +
    '</div>', unsafe_allow_html=True)

st.markdown(f'<div class="subtle" style="margin:10px 0 18px;">Scope&nbsp;·&nbsp;'
            f'<b style="color:{TEXT};font-family:{MONO};">{scope_txt}</b>'
            f'&nbsp;&nbsp;—&nbsp;&nbsp;{len(g):,} ticks&nbsp;·&nbsp;'
            f'{int(g.alert.sum()):,} alerts&nbsp;·&nbsp;'
            f'{int(g.is_anomaly.sum()):,} ground-truth anomalies</div>',
            unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  Tabs
# --------------------------------------------------------------------------- #
def _ds(df, maxn=4000):
    return df if len(df) <= maxn else df.iloc[::len(df)//maxn].reset_index(drop=True)

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
    ["RISK MONITOR", "LIQUIDITY & FLOW", "EVENT INTELLIGENCE", "MODEL DIAGNOSTICS",
     "LIVE CLASSIFIER", "STREAMING REPLAY", "WHAT-IF", "OFFLINE BACKUP"])

# ===== TAB 1 ============================================================== #
with tab1:
    gp = _ds(g)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.60, 0.40])
    fig.add_trace(go.Scatter(x=gp.timestamp, y=gp.price, mode="lines",
                  line=dict(color=TEXT, width=1.1), name="Price"), 1, 1)
    truth = gp[gp.is_anomaly == 1]
    fig.add_trace(go.Scatter(x=truth.timestamp, y=truth.price, mode="markers",
                  marker=dict(color=R_MID, size=7, symbol="circle-open",
                              line=dict(width=1.4)), name="Ground truth"), 1, 1)
    al = gp[gp.alert == 1]
    fig.add_trace(go.Scatter(x=al.timestamp, y=al.price, mode="markers",
                  marker=dict(color=R_HIGH, size=6), name="System alert"), 1, 1)
    fig.add_trace(go.Scatter(x=gp.timestamp, y=gp.composite_risk, mode="lines",
                  line=dict(color=ACCENT, width=1.1), fill="tozeroy",
                  fillcolor=ACCENT_SOFT, name="Composite risk"), 2, 1)
    fig.add_hline(y=0.60, line=dict(color=R_HIGH, dash="dot", width=1),
                  annotation_text="alert · 0.60",
                  annotation_font=dict(color=R_HIGH, size=10), row=2, col=1)
    fig.update_yaxes(range=[0, 1], row=2, col=1, title_text="risk")
    fig.update_yaxes(title_text="INR", row=1, col=1)
    plotly_base(fig, height=560)
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False})

    st.markdown('<div class="panel-title" style="margin:14px 0 10px;">'
                'Highest-risk alerts in scope</div>', unsafe_allow_html=True)
    va = (g[g.alert == 1].sort_values("composite_risk", ascending=False).head(10))
    if len(va):
        rows = ""
        for r in va.itertuples():
            c = risk_color(r.composite_risk)
            w = int(r.composite_risk * 60)
            rows += (f'<tr><td>{r.timestamp:%Y-%m-%d %H:%M:%S}</td>'
                     f'<td class="num" style="color:{c};font-weight:600;">{r.composite_risk:.3f}</td>'
                     f'<td><span class="riskbar" style="width:{w}px;background:{c};"></span></td>'
                     f'<td class="num">{r.anomaly_score:.3f}</td>'
                     f'<td class="num">{r.liq_stress:.3f}</td>'
                     f'<td class="num">{r.event_risk:.2f}</td></tr>')
        st.markdown(
            f'<table class="ft"><tr><th>Timestamp</th><th class="num">Composite</th>'
            f'<th></th><th class="num">Anomaly</th><th class="num">Liquidity</th>'
            f'<th class="num">Event</th></tr>{rows}</table>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="subtle">No alerts in this selection.</div>',
                    unsafe_allow_html=True)

# ===== TAB 2 ============================================================== #
with tab2:
    gp = _ds(g)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel-title" style="margin-bottom:8px;">'
                    'Liquidity-stress regime</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=gp.timestamp, y=gp.liq_stress, mode="lines",
                      line=dict(color=ACCENT, width=1.1), fill="tozeroy",
                      fillcolor=ACCENT_SOFT, name="Liquidity stress"))
        fig.add_hline(y=0.75, line=dict(color=R_MID, dash="dot", width=1),
                      annotation_text="stress · 0.75",
                      annotation_font=dict(color=R_MID, size=10))
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(plotly_base(fig, 320, legend=False),
                        use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown('<div class="panel-title" style="margin-bottom:8px;">'
                    'Volume &amp; order-flow imbalance</div>', unsafe_allow_html=True)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=gp.timestamp, y=gp.volume,
                      marker_color="rgba(76,141,255,0.30)", name="Volume"),
                      secondary_y=False)
        fig.add_trace(go.Scatter(x=gp.timestamp, y=gp.ofi, mode="lines",
                      line=dict(color=R_MID, width=1), name="OFI"), secondary_y=True)
        st.plotly_chart(plotly_base(fig, 320), use_container_width=True,
                        config={"displayModeBar": False})

    st.markdown('<div class="panel-title" style="margin:16px 0 8px;">'
                'Signal contribution to composite risk</div>', unsafe_allow_html=True)
    W = {"Anomaly": 0.35, "Liquidity": 0.25, "Event": 0.30, "Volatility": 0.10}
    col = {"Anomaly": "anomaly_score", "Liquidity": "liq_stress",
           "Event": "event_risk", "Volatility": "vol_score"}
    allt = [W[k] * g[col[k]].mean() for k in W]
    alrt = g[g.alert == 1]
    alertc = [W[k] * (alrt[col[k]].mean() if len(alrt) else 0) for k in W]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(W), y=allt, name="All ticks",
                  marker_color="rgba(125,136,153,0.55)"))
    fig.add_trace(go.Bar(x=list(W), y=alertc, name="Alert ticks",
                  marker_color=R_HIGH))
    fig.update_layout(barmode="group")
    st.plotly_chart(plotly_base(fig, 300), use_container_width=True,
                    config={"displayModeBar": False})

# ===== TAB 3 ============================================================== #
with tab3:
    ev = data["events"]
    TAGCOL = {"FRAUD_PROBE": R_HIGH, "REGULATORY": R_HIGH, "MGMT_EXIT": R_MID,
              "MNA": R_MID, "EARNINGS_MISS": R_MID, "EARNINGS_BEAT": R_LOW,
              "ROUTINE": MUTED}
    st.markdown('<div class="panel-title" style="margin-bottom:10px;">'
                'Corporate-event calendar · classified by the micro language model</div>',
                unsafe_allow_html=True)
    if len(ev):
        order = {"FRAUD_PROBE": 6, "REGULATORY": 5, "MGMT_EXIT": 4, "MNA": 3,
                 "EARNINGS_MISS": 2, "EARNINGS_BEAT": 1, "ROUTINE": 0}
        evs = ev.assign(_o=ev.event_type.map(order).fillna(0)) \
                .sort_values(["_o", "event_risk"], ascending=False)
        rows = ""
        for r in evs.head(40).itertuples():
            c = TAGCOL.get(r.event_type, MUTED)
            rows += (f'<tr><td>{r.symbol}</td><td class="num">{r.day}</td>'
                     f'<td><span class="tag" style="background:{c}22;color:{c};">'
                     f'{r.event_type}</span></td>'
                     f'<td class="num" style="color:{c};">{r.event_risk:.2f}</td>'
                     f'<td class="num">{r.confidence:.0%}</td>'
                     f'<td class="hl">{html.escape(tidy_headline(r.headline, r.symbol))}</td></tr>')
        st.markdown(
            f'<table class="ft"><tr><th>Sym</th><th class="num">Day</th>'
            f'<th>Event type</th><th class="num">Risk</th><th class="num">Conf.</th>'
            f'<th>Headline</th></tr>{rows}</table>', unsafe_allow_html=True)

        st.markdown('<div class="panel-title" style="margin:18px 0 8px;">'
                    'Event-type distribution</div>', unsafe_allow_html=True)
        cnt = ev.event_type.value_counts()
        cols_ = [TAGCOL.get(i, MUTED) for i in cnt.index]
        fig = go.Figure(go.Bar(x=cnt.values, y=cnt.index, orientation="h",
                        marker_color=cols_))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(plotly_base(fig, 300, legend=False),
                        use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown('<div class="subtle">No event calendar found.</div>',
                    unsafe_allow_html=True)

# ===== TAB 4 ============================================================== #
with tab4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel-title" style="margin-bottom:10px;">'
                    'Anomaly detector · ROC</div>', unsafe_allow_html=True)
        exhibit(os.path.join(FIG, "fig_04_roc.png"),
                "Reconstruction-error ROC — LSTM auto-encoder")
        st.markdown('<div class="panel-title" style="margin:16px 0 10px;">'
                    'Reconstruction error</div>', unsafe_allow_html=True)
        exhibit(os.path.join(FIG, "fig_03_recon_error_hist.png"),
                "Error distribution & calibrated threshold")
    with c2:
        st.markdown('<div class="panel-title" style="margin-bottom:10px;">'
                    'Event classifier · confusion matrix</div>', unsafe_allow_html=True)
        exhibit(os.path.join(FIG, "fig_06_confusion.png"),
                "Micro language model — row-normalised confusion")

        # per-class table parsed from event_report.txt
        rep = data["report"]
        if rep:
            st.markdown('<div class="panel-title" style="margin:16px 0 10px;">'
                        'Per-class performance</div>', unsafe_allow_html=True)
            rows = ""
            for line in rep.splitlines():
                mt = re.match(r"\s*([A-Za-z_ ]+?)\s+([0-1]\.\d\d)\s+([0-1]\.\d\d)\s+([0-1]\.\d\d)\s+(\d+)", line)
                if mt:
                    name, p_, r_, f_, s_ = mt.groups()
                    name = name.strip()
                    if name.lower() in ("accuracy", "macro avg", "weighted avg"):
                        continue
                    rows += (f'<tr><td>{name}</td><td class="num">{p_}</td>'
                             f'<td class="num">{r_}</td>'
                             f'<td class="num" style="color:{ACCENT};">{f_}</td>'
                             f'<td class="num">{s_}</td></tr>')
            if rows:
                st.markdown(
                    f'<table class="ft"><tr><th>Event class</th><th class="num">Prec</th>'
                    f'<th class="num">Rec</th><th class="num">F1</th>'
                    f'<th class="num">N</th></tr>{rows}</table>', unsafe_allow_html=True)

    st.markdown('<div class="panel-title" style="margin:20px 0 8px;">'
                'Per-agent processing latency · full batch</div>', unsafe_allow_html=True)
    lat = summary.get("latency_sec", {})
    if lat:
        names, vals = list(lat.keys()), list(lat.values())
        fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                        marker_color=ACCENT,
                        text=[f"{v:.2f}s" for v in vals], textposition="outside",
                        textfont=dict(color=MUTED, size=10)))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title_text="seconds")
        st.plotly_chart(plotly_base(fig, 300, legend=False),
                        use_container_width=True, config={"displayModeBar": False})

# ===== TABS 5-8: live demo ================================================ #
import dashboard_live as live
from config import CONFIG
_ctx = SimpleNamespace(
    plotly_base=plotly_base, exhibit=exhibit, CONFIG=CONFIG, MONO=MONO, SANS=SANS,
    TEXT=TEXT, MUTED=MUTED, ACCENT=ACCENT, ACCENT_SOFT=ACCENT_SOFT, R_HIGH=R_HIGH,
    R_MID=R_MID, R_LOW=R_LOW, BORDER_HI=BORDER_HI)

with tab5:
    live.live_classifier_tab(_ctx)
with tab6:
    live.streaming_tab(_ctx, tl, data["events"])
with tab7:
    live.whatif_tab(_ctx, tl)
with tab8:
    live.backup_tab(_ctx, summary)

st.markdown(
    f'<div style="border-top:1px solid {BORDER};margin-top:24px;padding-top:14px;" '
    f'class="subtle">FINTRUST · multi-agent market-risk terminal · '
    f'Streamlit + Plotly over the TensorFlow pipeline — read-only view of '
    f'outputs/ artefacts.</div>', unsafe_allow_html=True)