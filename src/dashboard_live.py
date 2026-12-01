"""
dashboard_live.py
=================
The four demo tabs added to dashboard.py:

    live_classifier_tab   type a headline -> micro LM answers instantly
    streaming_tab         tick-by-tick replay, shock injection, bus log, sliders
    whatif_tab            threshold / fusion-weight sliders on the saved timeline
    backup_tab            figures + saved results, usable with no model at all

Every tab degrades gracefully: if the live model is missing (or "Force offline"
is chosen in the sidebar) it falls back to the pre-computed files written by
make_backup.py, so a broken laptop does not end the demo.
"""

from __future__ import annotations
import os
import json
import time
import html

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import streaming
import whatif
from config import EVENT_RISK, EVENT_LABELS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "outputs")
MODELS = os.path.join(OUT, "models")
CACHE = os.path.join(OUT, "demo_cache")
FIG = os.path.join(OUT, "figures")


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
def _load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


@st.cache_resource(show_spinner="Loading saved models…")
def _event_model():
    from models.event_model import EventLanguageModel
    return EventLanguageModel.load(MODELS)


@st.cache_resource(show_spinner="Loading saved auto-encoder…")
def _autoencoder():
    import tensorflow as tf
    return tf.keras.models.load_model(os.path.join(MODELS, "lstm_ae.keras"))


@st.cache_data(show_spinner=False)
def _ticks():
    return pd.read_csv(os.path.join(ROOT, "data", "hf_ticks.csv"), parse_dates=["timestamp"])


def _offline_forced() -> bool:
    return st.session_state.get("demo_mode", "Auto").startswith("Force")


def _tag(ctx, label, color):
    return (f'<span class="tag" style="background:{color}22;color:{color};'
            f'font-size:0.8rem;padding:4px 12px;">{label}</span>')


def _event_color(ctx, label):
    return {"FRAUD_PROBE": ctx.R_HIGH, "REGULATORY": ctx.R_HIGH, "MGMT_EXIT": ctx.R_MID,
            "MNA": ctx.R_MID, "EARNINGS_MISS": ctx.R_MID, "EARNINGS_BEAT": ctx.R_LOW,
            "ROUTINE": ctx.MUTED}.get(label, ctx.MUTED)


def _banner(ctx, text, color=None):
    color = color or ctx.R_MID
    st.markdown(f'<div style="border:1px solid {color}55;background:{color}14;color:{color};'
                f'border-radius:8px;padding:8px 12px;font-size:0.78rem;margin:6px 0 12px;">'
                f'{html.escape(text)}</div>', unsafe_allow_html=True)


def _title(text, top=0):
    st.markdown(f'<div class="panel-title" style="margin:{top}px 0 8px;">{text}</div>',
                unsafe_allow_html=True)


# =========================================================================== #
#  1. LIVE HEADLINE CLASSIFIER
# =========================================================================== #
def live_classifier_tab(ctx):
    samples = _load_json(os.path.join(CACHE, "headline_samples.json"), {})
    ev_eval = _load_json(os.path.join(CACHE, "event_eval.json"), {})

    lm, why = None, ""
    if _offline_forced():
        why = "Force-offline mode is on"
    elif not os.path.exists(os.path.join(MODELS, "event_meta.json")):
        why = "no saved model in outputs/models (run src/train_event_model.py)"
    else:
        try:
            lm = _event_model()
        except Exception as e:                         # pragma: no cover
            why = f"model failed to load ({e.__class__.__name__})"

    if lm is None:
        _banner(ctx, f"Live model unavailable — {why}. Showing pre-computed answers for "
                     f"the sample headlines only.")
    _title("Headline → event type · risk weight · confidence")

    picks = list(samples.keys()) if samples else ["SEBI imposes penalty on HDFC Bank"]
    c1, c2 = st.columns([3, 2])
    with c2:
        pick = st.selectbox("Quick examples", ["— type your own —"] + picks, index=0)
    with c1:
        default = picks[0] if pick == "— type your own —" else pick
        text = st.text_input("Headline", value=default, key=f"hl_{pick}",
                             placeholder="e.g. SEBI imposes penalty on HDFC Bank")
    if not text.strip():
        return

    t0 = time.perf_counter()
    if lm is not None:
        res = lm.analyse(text)
        ms = (time.perf_counter() - t0) * 1000
    else:
        res = samples.get(text)
        ms = None
        if res is None:
            _banner(ctx, "Offline: only the saved sample headlines can be answered. "
                         "Pick one from 'Quick examples'.")
            return

    col = _event_color(ctx, res["label"])
    w_event = ctx.CONFIG.w_event
    rel_txt = ("reliable" if res["reliable"] else "LOW RELIABILITY")
    rel_col = ctx.R_LOW if res["reliable"] else ctx.R_MID
    lat = f"{ms:.0f} ms" if ms is not None else "cached"
    st.markdown(
        f'<div class="panel" style="margin-top:6px;">'
        f'<div style="display:flex;gap:34px;align-items:center;flex-wrap:wrap;">'
        f'<div><div class="panel-title">Event type</div>{_tag(ctx, res["label"], col)}</div>'
        f'<div><div class="panel-title">Risk weight</div>'
        f'<div style="font-family:{ctx.MONO};font-size:1.6rem;color:{col};">{res["risk"]:.2f}</div></div>'
        f'<div><div class="panel-title">Confidence</div>'
        f'<div style="font-family:{ctx.MONO};font-size:1.6rem;">{res["confidence"]:.0%}</div></div>'
        f'<div><div class="panel-title">Composite uplift</div>'
        f'<div style="font-family:{ctx.MONO};font-size:1.6rem;">+{w_event * res["risk"]:.3f}</div>'
        f'<div class="subtle">{w_event:.2f} × {res["risk"]:.2f}  ·  alert line {ctx.CONFIG.risk_alert_threshold:.2f}</div></div>'
        f'<div><div class="panel-title">Check</div>'
        f'<span class="pill" style="color:{rel_col};"><span class="led" style="background:{rel_col};"></span>'
        f'{rel_txt}</span>'
        f'<div class="subtle" style="margin-top:4px;">unknown words {res["oov_frac"]:.0%} · {lat}</div></div>'
        f'</div></div>', unsafe_allow_html=True)

    names = [n for n, _ in res["top3"]]
    probs = [p for _, p in res["top3"]]
    fig = go.Figure(go.Bar(x=probs, y=names, orientation="h",
                           marker_color=[_event_color(ctx, n) for n in names],
                           text=[f"{p:.0%}" for p in probs], textposition="outside",
                           textfont=dict(color=ctx.MUTED, size=10)))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%")
    _title("Top-3 class probabilities", 10)
    st.plotly_chart(ctx.plotly_base(fig, 190, legend=False), use_container_width=True,
                    config={"displayModeBar": False})

    if not res["reliable"]:
        _banner(ctx, "Low reliability: the model has few matching words or is unsure. "
                     "Treat this label as a guess.")

    with st.expander("How much should I trust this? (measured, not assumed)"):
        if ev_eval:
            rows = ""
            nice = {"original_test_split": "Original corpus test split (same templates)",
                    "v2_fresh_draw": "Fresh draw, same phrasing family",
                    "held_out_paraphrases": "Held-out hand-written paraphrases"}
            for k, lab in nice.items():
                r = ev_eval.get(k)
                if r:
                    rows += (f'<tr><td>{lab}</td><td class="num">{r["n"]}</td>'
                             f'<td class="num">{r["accuracy"]:.1%}</td>'
                             f'<td class="num">{r["macro_f1"]:.3f}</td></tr>')
            st.markdown(f'<table class="ft"><tr><th>Evaluation set</th><th class="num">N</th>'
                        f'<th class="num">Accuracy</th><th class="num">Macro-F1</th></tr>{rows}</table>',
                        unsafe_allow_html=True)
            st.markdown('<div class="subtle" style="margin-top:8px;">Trained on synthetic headlines. '
                        'Softmax confidence is NOT calibrated: some wrong held-out answers are '
                        'given at 90%+ confidence.</div>', unsafe_allow_html=True)
            errs = ev_eval.get("held_out_errors", [])
            if errs:
                st.dataframe(pd.DataFrame(errs).rename(columns={"label": "true", "pred": "predicted"}),
                             use_container_width=True, hide_index=True)
        else:
            st.write("Run `python src/train_event_model.py` to record evaluation numbers.")


# =========================================================================== #
#  2. STREAMING REPLAY  (+ shock injection + sliders + bus log)
# =========================================================================== #
def _recorded():
    df = None
    p = os.path.join(CACHE, "replay_recorded.csv")
    if os.path.exists(p):
        df = pd.read_csv(p, parse_dates=["timestamp"])
    bus = _load_json(os.path.join(CACHE, "replay_bus.json"), [])
    return df, bus


def _stream_chart(ctx, df, thr, n_total):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.55, 0.45])
    fig.add_trace(go.Scatter(x=df.tick, y=df.price, mode="lines",
                             line=dict(color=ctx.TEXT, width=1.2), name="Price"), 1, 1)
    inj = df[df.injected == 1]
    if len(inj):
        fig.add_trace(go.Scatter(x=inj.tick, y=inj.price, mode="markers",
                                 marker=dict(color=ctx.R_MID, size=6, symbol="circle-open",
                                             line=dict(width=1.3)), name="Injected shock"), 1, 1)
    al = df[df.alert == 1]
    if len(al):
        fig.add_trace(go.Scatter(x=al.tick, y=al.price, mode="markers",
                                 marker=dict(color=ctx.R_HIGH, size=6), name="Alert"), 1, 1)
    fig.add_trace(go.Scatter(x=df.tick, y=df.composite_risk, mode="lines",
                             line=dict(color=ctx.ACCENT, width=1.4), fill="tozeroy",
                             fillcolor=ctx.ACCENT_SOFT, name="Composite risk"), 2, 1)
    fig.add_trace(go.Scatter(x=df.tick, y=df.anomaly_score, mode="lines",
                             line=dict(color=ctx.R_MID, width=0.9, dash="dot"),
                             name="Anomaly score"), 2, 1)
    fig.add_hline(y=thr, line=dict(color=ctx.R_HIGH, dash="dot", width=1),
                  annotation_text=f"alert · {thr:.2f}",
                  annotation_font=dict(color=ctx.R_HIGH, size=10), row=2, col=1)
    fig.update_yaxes(range=[0, 1.02], row=2, col=1, title_text="risk")
    fig.update_yaxes(title_text="INR", row=1, col=1)
    fig.update_xaxes(range=[0, n_total], title_text="tick in session (1 tick = 15 s)", row=2, col=1)
    st.plotly_chart(ctx.plotly_base(fig, 520), use_container_width=True,
                    config={"displayModeBar": False})


def _bus_html(ctx, msgs):
    col = {"INFO": ctx.MUTED, "SIGNAL": ctx.R_MID, "ALERT": ctx.R_HIGH}
    rows = ""
    for m in reversed(msgs[-14:]):
        rows += (f'<div style="color:{col.get(m["kind"], ctx.MUTED)};">'
                 f'{html.escape(m["sender"]):<18} {m["kind"]:<6} | {html.escape(m["text"])}</div>')
    return (f'<div class="panel" style="font-family:{ctx.MONO};font-size:0.72rem;'
            f'line-height:1.7;white-space:pre;overflow-x:auto;min-height:150px;">'
            f'{rows or "<span style=color:#55606f>no messages yet</span>"}</div>')


def streaming_tab(ctx, timeline, events):
    ss = st.session_state
    ok, why = streaming.available()
    live = ok and not _offline_forced()
    rec_df, rec_bus = _recorded()

    if not live:
        reason = "Force-offline mode is on" if _offline_forced() else why
        if rec_df is None:
            _banner(ctx, f"Live engine unavailable ({reason}) and no recorded replay found. "
                         f"Run make_backup.py once while the live engine works.")
            return
        _banner(ctx, f"Live engine unavailable ({reason}). Playing the RECORDED replay "
                     f"(same engine, saved earlier). Shock buttons are disabled.")

    ss.setdefault("st_play", False)
    ss.setdefault("st_ready", False)
    ss.setdefault("st_rec_i", 0)

    # ---- session picker + transport (outside the fragment: full rerun is fine) ----
    syms = sorted(timeline.symbol.unique())
    c = st.columns([1.1, 1.1, 1, 1, 1.3])
    sym = c[0].selectbox("Symbol", syms, index=syms.index("HDFCBANK") if "HDFCBANK" in syms else 0,
                         key="st_sym", disabled=not live)
    days = sorted(timeline[timeline.symbol == sym].day.unique())
    day = c[1].selectbox("Session (day)", days, index=min(3, len(days) - 1),
                         key="st_day", disabled=not live)
    speed = c[2].selectbox("Ticks / frame", [1, 3, 10, 30], index=2, key="st_speed")
    if c[3].button("⟲  Start / reset", use_container_width=True):
        ss.st_play = False
        ss.st_rec_i = 0
        if live:
            eng = streaming.StreamEngine(_ticks(), events, ae=_autoencoder(),
                                         event_lm=_event_model()
                                         if os.path.exists(os.path.join(MODELS, "event_meta.json")) else None)
            eng.start(sym, int(day))
            ss.st_engine = eng
        ss.st_ready = True
    label = "⏸  Pause" if ss.st_play else "▶  Play"
    if c[4].button(label, use_container_width=True, type="primary"):
        if not ss.st_ready:
            st.warning("Press Start / reset first.")
        else:
            ss.st_play = not ss.st_play
            st.rerun()

    if not ss.st_ready:
        st.markdown('<div class="subtle" style="margin:14px 0;">Pick a session, press '
                    '<b>Start / reset</b>, then <b>Play</b>.</div>', unsafe_allow_html=True)
        return

    @st.fragment(run_every=0.7 if ss.st_play else None)
    def _live():
        w0 = ctx.CONFIG
        # ---- sliders: composite is re-evaluated on every redraw ---------------
        s = st.columns([1.5, 1, 1, 1, 1])
        thr = s[0].slider("Alert threshold", 0.30, 0.90, float(w0.risk_alert_threshold), 0.01, key="st_thr")
        wa = s[1].slider("w anomaly", 0.0, 1.0, float(w0.w_price_anomaly), 0.05, key="st_wa")
        wl = s[2].slider("w liquidity", 0.0, 1.0, float(w0.w_liquidity), 0.05, key="st_wl")
        we = s[3].slider("w event", 0.0, 1.0, float(w0.w_event), 0.05, key="st_we")
        wv = s[4].slider("w volatility", 0.0, 1.0, float(w0.w_volatility), 0.05, key="st_wv")
        weights = {"anomaly": wa, "liquidity": wl, "event": we, "volatility": wv}

        if live:
            eng = ss.st_engine
            eng.weights, eng.threshold = weights, thr
            # ---- shock controls --------------------------------------------
            b = st.columns([1, 1, 1, 2.2, 1.1])
            done = eng.i >= eng.n - 2
            if b[0].button("💥 Flash crash", disabled=done, use_container_width=True):
                eng.inject("flash_crash")
            if b[1].button("↔ Spread blow-out", disabled=done, use_container_width=True):
                eng.inject("spread_blowout")
            if b[2].button("▮ Volume burst", disabled=done, use_container_width=True):
                eng.inject("volume_burst")
            hl = b[3].text_input("Headline to inject", value="SEBI imposes penalty on HDFC Bank",
                                 label_visibility="collapsed", key="st_hl")
            if b[4].button("📰 Inject headline", disabled=done or eng.event_lm is None,
                           use_container_width=True):
                eng.inject("headline", headline=hl)
            if ss.st_play:
                if eng.step(speed) == 0 or eng.i >= eng.n:
                    ss.st_play = False
                    st.rerun()
            df = eng.frame(weights, thr)
            msgs = [dict(sender=m.sender, kind=m.kind, text=m.payload) for m in eng.bus.history()]
            n_total, ev_note = eng.n, eng.event_note
            inj = eng.injections
        else:
            full = rec_df.copy()
            tot = sum(weights.values()) or 1.0
            full["composite_risk"] = ((weights["anomaly"] * full.anomaly_score +
                                       weights["liquidity"] * full.liq_stress +
                                       weights["event"] * full.event_risk +
                                       weights["volatility"] * full.vol_score) / tot).clip(0, 1)
            full["alert"] = (full.composite_risk > thr).astype(int)
            if ss.st_play:
                ss.st_rec_i = min(ss.st_rec_i + speed, len(full))
                if ss.st_rec_i >= len(full):
                    ss.st_play = False
                    st.rerun()
            df = full.iloc[:max(ss.st_rec_i, 1)]
            msgs = [m for m in rec_bus if m["tick"] < len(df)]
            n_total, ev_note, inj = len(full), "recorded", []

        # ---- KPI strip ---------------------------------------------------------
        last = df.iloc[-1] if len(df) else None
        k = st.columns(5)
        def kp(col, lab, val, sub=""):
            col.markdown(f'<div class="kpi"><div class="lab">{lab}</div><div class="val" '
                         f'style="font-size:1.25rem;">{val}</div><div class="sub">{sub}</div></div>',
                         unsafe_allow_html=True)
        kp(k[0], "Tick", f"{len(df):,} / {n_total:,}", str(last.timestamp)[11:19] if last is not None else "")
        kp(k[1], "Composite", f"{last.composite_risk:.3f}" if last is not None else "—",
           f"alert line {thr:.2f}")
        kp(k[2], "Alerts so far", f"{int(df.alert.sum()):,}" if len(df) else "0",
           f"{df.alert.mean() * 100:.1f}% of ticks" if len(df) else "")
        kp(k[3], "Event channel", f"{last.event_risk:.2f}" if last is not None else "—", ev_note)
        det = [f"{p['kind']}: {p['detected_tick'] - p['at_tick']} ticks"
               for p in inj if "detected_tick" in p]
        kp(k[4], "Detection delay", det[-1].split(": ")[1] if det else "—",
           det[-1].split(": ")[0] if det else ("no shock yet" if live else "recorded"))

        if len(df):
            _stream_chart(ctx, df, thr, n_total)
        _title("Agent message bus (newest first)")
        st.markdown(_bus_html(ctx, msgs), unsafe_allow_html=True)

    _live()


# =========================================================================== #
#  3. WHAT-IF  (threshold / weights on the saved timeline)
# =========================================================================== #
@st.cache_data(show_spinner=False)
def _prep(_tl, key):
    return whatif.prepare(_tl)


def whatif_tab(ctx, timeline):
    P = _prep(timeline, len(timeline))
    syms = sorted(timeline.symbol.unique())
    _title("Re-score the saved run under a different alert policy")
    top = st.columns([1.3, 1.1, 1, 1.4])
    preset = top[0].selectbox("Preset", list(whatif.PRESETS), index=0, key="wi_preset")
    scope = top[1].selectbox("Scope", ["All instruments"] + syms, index=0, key="wi_scope")
    tol = top[2].slider("Match tolerance (ticks)", 0, 30, 10, 1, key="wi_tol")
    thr = top[3].slider("Alert threshold", 0.30, 0.90, float(ctx.CONFIG.risk_alert_threshold),
                        0.01, key="wi_thr")
    p = whatif.PRESETS[preset]
    wcols = st.columns(4)
    w = {}
    for col, (k, lab) in zip(wcols, [("anomaly", "w anomaly"), ("liquidity", "w liquidity"),
                                     ("event", "w event"), ("volatility", "w volatility")]):
        w[k] = col.slider(lab, 0.0, 1.0, float(p[k]), 0.05, key=f"wi_{k}_{preset}")
    symbols = None if scope == "All instruments" else [scope]

    base = whatif.evaluate(P, whatif.PRESETS["As trained"], ctx.CONFIG.risk_alert_threshold, tol, symbols)
    cur = whatif.evaluate(P, w, thr, tol, symbols)

    def card(col, lab, val, base_val, fmt, good_up=True, bar=ctx.BORDER_HI):
        d = ""
        if not (np.isnan(val) or np.isnan(base_val)):
            diff = val - base_val
            c = ctx.R_LOW if (diff >= 0) == good_up else ctx.R_HIGH
            d = f'<span style="color:{c};">{diff:+{fmt[1:]}}</span> vs trained'
        col.markdown(f'<div class="kpi" style="--bar:{bar};"><div class="lab">{lab}</div>'
                     f'<div class="val" style="font-size:1.35rem;">{format(val, fmt) if not np.isnan(val) else "—"}</div>'
                     f'<div class="sub">{d}</div></div>', unsafe_allow_html=True)
    k = st.columns(5)
    card(k[0], "Alerts", cur["n_alerts"], base["n_alerts"], ",.0f", good_up=False, bar=ctx.R_HIGH)
    card(k[1], "Alert rate", cur["alert_rate"] * 100, base["alert_rate"] * 100, ".2f", good_up=False)
    card(k[2], f"Precision (±{tol} ticks)", cur["precision_tol"], base["precision_tol"], ".3f", bar=ctx.ACCENT)
    card(k[3], f"Recall (±{tol} ticks)", cur["recall_tol"], base["recall_tol"], ".3f", bar=ctx.ACCENT)
    card(k[4], "Strict tick precision", cur["precision_strict"], base["precision_strict"], ".3f")

    sw = whatif.sweep(P, w, np.arange(0.30, 0.91, 0.02), tol, symbols)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sw.threshold, y=sw.precision_tol, mode="lines",
                             line=dict(color=ctx.R_LOW, width=1.6), name="Precision"))
    fig.add_trace(go.Scatter(x=sw.threshold, y=sw.recall_tol, mode="lines",
                             line=dict(color=ctx.ACCENT, width=1.6), name="Recall"))
    fig.add_trace(go.Scatter(x=sw.threshold, y=sw.f1_tol, mode="lines",
                             line=dict(color=ctx.R_MID, width=1.2, dash="dot"), name="F1"))
    fig.add_vline(x=thr, line=dict(color=ctx.R_HIGH, dash="dot", width=1),
                  annotation_text=f"threshold {thr:.2f}",
                  annotation_font=dict(color=ctx.R_HIGH, size=10))
    fig.update_xaxes(title_text="alert threshold")
    fig.update_yaxes(range=[0, 1.02], title_text="score")
    _title("Precision / recall across thresholds (current weights)", 14)
    st.plotly_chart(ctx.plotly_base(fig, 330), use_container_width=True,
                    config={"displayModeBar": False})
    st.markdown(
        f'<div class="subtle">Weights are renormalised to sum to 1, so changing one shifts the '
        f'others. Ground truth = {cur["n_gt"]:,} injected anomaly ticks in scope. '
        f'<b>Tolerant</b> metrics count an alert as correct if an anomaly occurred in the previous '
        f'{tol} ticks (the detector\'s rolling features react after a spike); '
        f'<b>strict</b> requires the same tick.</div>', unsafe_allow_html=True)


# =========================================================================== #
#  4. OFFLINE BACKUP
# =========================================================================== #
def backup_tab(ctx, summary):
    _banner(ctx, "Everything on this tab is read from saved files — no model or TensorFlow needed.",
            ctx.R_LOW)
    c1, c2 = st.columns(2)
    with c1:
        _title("Saved run summary")
        st.json(summary or {"note": "outputs/run_summary.json not found"}, expanded=False)
        ev = _load_json(os.path.join(CACHE, "event_eval.json"))
        if ev:
            _title("Headline-model evaluation", 10)
            st.json({k: v for k, v in ev.items() if k != "held_out_errors"}, expanded=False)
        bench = _load_json(os.path.join(CACHE, "stream_benchmark.json"))
        if bench:
            _title("Streaming benchmark", 10)
            st.json(bench, expanded=False)
    with c2:
        _title("Agent message log (batch run)")
        lp = os.path.join(OUT, "agent_messages.log")
        st.code(open(lp).read() if os.path.exists(lp) else "agent_messages.log not found",
                language="text")
    _title("Figures (outputs/figures)", 14)
    figs = sorted(f for f in os.listdir(FIG) if f.lower().endswith(".png")) if os.path.isdir(FIG) else []
    if not figs:
        st.write("No PNGs in outputs/figures — run `python src/main.py`.")
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            with col:
                ctx.exhibit(os.path.join(FIG, f), f)
