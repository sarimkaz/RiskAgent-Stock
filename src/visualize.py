"""
visualize.py
============
Generates every results figure for the report from a completed blackboard.

All figures share one house style (muted palette, no chartjunk) and are written
to outputs/figures/ at 150 dpi.  Figures produced:

  fig_01_price_anomaly.png     - price path with detected anomalies + flash event
  fig_02_ae_training.png       - auto-encoder reconstruction-loss curve
  fig_03_recon_error_hist.png  - error distribution + calibrated threshold
  fig_04_roc.png               - anomaly-detector ROC curve (AUC)
  fig_05_lm_training.png       - micro-LM training curve
  fig_06_confusion.png         - event-classifier confusion matrix
  fig_07_risk_timeline.png     - fused composite-risk timeline with alerts
  fig_08_signal_contrib.png    - stacked signal contribution to composite risk
  fig_09_impact_analysis.png   - baseline vs multi-agent impact (bar panel)
  fig_10_latency.png           - per-agent processing latency
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve, auc as sk_auc

from config import CONFIG, FIG_DIR, EVENT_LABELS

# ------------------------- house style ------------------------------------- #
INK = "#1f2a37"; MUTED = "#6b7280"; GRID = "#e5e7eb"
ACCENT = "#2563eb"; WARN = "#d97706"; BAD = "#dc2626"; GOOD = "#059669"
TEAL = "#0d9488"; VIOLET = "#7c3aed"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.family": "DejaVu Sans",
})


def _save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] {name}")
    return path


# --------------------------------------------------------------------------- #
def fig_price_anomaly(bb):
    tl = bb.timeline
    sym = tl["symbol"].unique()[0]
    g = tl[tl.symbol == sym].reset_index(drop=True)
    # pick the day that contains the most alerts (most interesting session)
    day = int(g.groupby("day")["alert"].sum().idxmax())
    gg = g[g.day == day].reset_index(drop=True)
    truth = bb.ticks[(bb.ticks.symbol == sym) & (bb.ticks.day == day)]\
        .reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(gg.index, gg["price"], color=INK, lw=1.0, label="Price (INR)")
    det = gg[gg.alert == 1]
    tru = truth[truth.is_anomaly == 1]
    ax.scatter(tru.index, truth.loc[tru.index, "price"], s=55,
               facecolors="none", edgecolors=WARN, lw=1.3,
               label="Ground-truth anomaly", zorder=3)
    ax.scatter(det.index, gg.loc[det.index, "price"], s=18, color=BAD,
               label="System alert", zorder=4)
    ax.set_title(f"Detected anomalies on {sym} - session day {day}")
    ax.set_xlabel("Tick (15-second intervals)"); ax.set_ylabel("Price (INR)")
    ax.legend(loc="best", frameon=False, fontsize=8)
    return _save(fig, "fig_01_price_anomaly.png")


def fig_ae_training(bb):
    hist = bb.anomaly["history"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ep = range(1, len(hist["loss"]) + 1)
    ax.plot(ep, hist["loss"], color=ACCENT, marker="o", ms=3, label="Train loss")
    if hist.get("val_loss"):
        ax.plot(ep, hist["val_loss"], color=WARN, marker="s", ms=3,
                label="Validation loss")
    ax.set_title("LSTM auto-encoder - reconstruction loss (MSE)")
    ax.set_xlabel("Epoch / iteration"); ax.set_ylabel("Mean squared error")
    ax.legend(frameon=False)
    return _save(fig, "fig_02_ae_training.png")


def fig_recon_hist(bb):
    err = bb.anomaly["errors"]; y = bb.anomaly["y"]; thr = bb.anomaly["threshold"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(err[y == 0], bins=60, color=ACCENT, alpha=0.7, label="Normal windows")
    ax.hist(err[y == 1], bins=60, color=BAD, alpha=0.7, label="Anomalous windows")
    ax.axvline(thr, color=INK, ls="--", lw=1.4,
               label=f"Threshold (mean+{CONFIG.ae_threshold_sigma:.0f}sigma)")
    ax.set_yscale("log")
    ax.set_title("Reconstruction-error distribution & calibrated threshold")
    ax.set_xlabel("Reconstruction error (MSE)"); ax.set_ylabel("Count (log)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "fig_03_recon_error_hist.png")


def fig_roc(bb):
    err = bb.anomaly["errors"]; y = bb.anomaly["y"]
    fpr, tpr, _ = roc_curve(y, err)
    a = sk_auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot(fpr, tpr, color=TEAL, lw=2, label=f"LSTM-AE (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="Random")
    ax.set_title("Anomaly detector - ROC curve")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right", frameon=False)
    ax.set_aspect("equal")
    return _save(fig, "fig_04_roc.png")


def fig_lm_training(bb):
    hist = bb.event["history"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ep = range(1, len(hist["loss"]) + 1)
    ax.plot(ep, hist["loss"], color=VIOLET, marker="o", ms=3, label="Train loss")
    if hist.get("val_loss"):
        ax.plot(ep, hist["val_loss"], color=WARN, marker="s", ms=3,
                label="Validation loss")
    ax.set_title("Micro language model - training loss (cross-entropy)")
    ax.set_xlabel("Epoch / iteration"); ax.set_ylabel("Loss")
    ax.legend(frameon=False)
    return _save(fig, "fig_05_lm_training.png")


def fig_confusion(bb):
    cm = bb.event["confusion"].astype(float)
    cmn = cm / (cm.sum(axis=1, keepdims=True) + 1e-9)
    cmap = LinearSegmentedColormap.from_list("blues", ["#f8fafc", ACCENT])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(EVENT_LABELS))); ax.set_yticks(range(len(EVENT_LABELS)))
    ax.set_xticklabels(EVENT_LABELS, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(EVENT_LABELS, fontsize=7)
    for i in range(len(EVENT_LABELS)):
        for j in range(len(EVENT_LABELS)):
            v = cmn[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.5 else INK, fontsize=7)
    ax.set_title(f"Event classifier confusion matrix "
                 f"(acc={bb.event['acc']:.2f}, macro-F1={bb.event['macro_f1']:.2f})")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, "fig_06_confusion.png")


def fig_risk_timeline(bb):
    tl = bb.timeline
    sym = tl["symbol"].unique()[0]
    g = tl[tl.symbol == sym].reset_index(drop=True)
    step = max(1, len(g) // 3000)
    gg = g.iloc[::step].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(gg.index, gg["composite_risk"], color=INK, lw=0.8,
            label="Composite risk")
    ax.axhline(CONFIG.risk_alert_threshold, color=BAD, ls="--", lw=1.2,
               label=f"Alert threshold ({CONFIG.risk_alert_threshold})")
    al = gg[gg.composite_risk > CONFIG.risk_alert_threshold]
    ax.scatter(al.index, al["composite_risk"], s=10, color=BAD, zorder=3)
    ax.fill_between(gg.index, 0, gg["composite_risk"],
                    color=ACCENT, alpha=0.08)
    ax.set_ylim(0, 1)
    ax.set_title(f"Fused composite-risk timeline - {sym} "
                 f"({CONFIG.n_days} sessions)")
    ax.set_xlabel("Time (sampled ticks across all sessions)")
    ax.set_ylabel("Composite risk [0-1]")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    return _save(fig, "fig_07_risk_timeline.png")


def fig_signal_contrib(bb):
    tl = bb.timeline
    comp = {
        "Price anomaly": CONFIG.w_price_anomaly * tl["anomaly_score"].mean(),
        "Liquidity stress": CONFIG.w_liquidity * tl["liq_stress"].mean(),
        "Corporate event": CONFIG.w_event * tl["event_risk"].mean(),
        "Volatility": CONFIG.w_volatility * tl["vol_score"].mean(),
    }
    # contribution specifically within alert ticks
    al = tl[tl.alert == 1]
    comp_alert = {
        "Price anomaly": CONFIG.w_price_anomaly * al["anomaly_score"].mean(),
        "Liquidity stress": CONFIG.w_liquidity * al["liq_stress"].mean(),
        "Corporate event": CONFIG.w_event * al["event_risk"].mean(),
        "Volatility": CONFIG.w_volatility * al["vol_score"].mean(),
    }
    labels = list(comp.keys())
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.bar(x - w/2, [comp[k] for k in labels], w, color=ACCENT,
           label="All ticks (avg)")
    ax.bar(x + w/2, [comp_alert[k] for k in labels], w, color=BAD,
           label="Alert ticks (avg)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Signal contribution to composite risk")
    ax.set_ylabel("Weighted contribution")
    ax.legend(frameon=False)
    return _save(fig, "fig_08_signal_contrib.png")


def fig_impact_analysis(bb):
    """Apples-to-apples anomaly detection: naive 3-sigma rule vs LSTM-AE.

    Both detectors are scored on the SAME look-back windows and the SAME
    ground-truth labels used by the Anomaly Agent, so the comparison isolates
    the value added by the learned model over a textbook statistical rule.  A
    fourth bar records a capability the price-only baseline structurally lacks:
    detecting corporate-event-driven risk.
    """
    a = bb.anomaly
    X, y, flags = a["X"], a["y"], a["flags"]
    # baseline: 3-sigma rule on the z-scored log-return feature (index 0),
    # evaluated over the same window tail the AE scores.
    base_score = np.max(np.abs(X[:, -6:, 0]), axis=1)
    base_flag = (base_score > 3.0).astype(int)

    def pr(fl):
        fl = np.asarray(fl).astype(int)
        tp = int(((fl == 1) & (y == 1)).sum())
        fp = int(((fl == 1) & (y == 0)).sum())
        fn = int(((fl == 0) & (y == 1)).sum())
        prec = tp / (tp + fp + 1e-9); rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        return prec, rec, f1

    bp, br, bf = pr(base_flag)
    mp, mr, mf = pr(flags)

    metrics = ["Precision", "Recall", "F1-score", "Event-aware\ndetection"]
    base = [bp, br, bf, 0.0]
    multi = [mp, mr, mf, 1.0]
    x = np.arange(len(metrics)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    b1 = ax.bar(x - w/2, base, w, color=MUTED, label="Baseline (3-sigma price rule)")
    b2 = ax.bar(x + w/2, multi, w, color=GOOD, label="RiskAgent-Stock (multi-agent)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
                    f"{b.get_height():.2f}", ha="center", fontsize=7, color=INK)
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_title("Impact analysis - baseline vs multi-agent system")
    ax.set_ylabel("Score")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "fig_09_impact_analysis.png")


def fig_latency(bb):
    lat = bb.get("latency", {})
    if not lat:
        return None
    names = list(lat.keys()); vals = [lat[k] * 1000 for k in names]  # ms
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names, vals, color=TEAL)
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.01, b.get_y() + b.get_height()/2,
                f"{v:.0f} ms", va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_title("Per-agent processing latency (full batch)")
    ax.set_xlabel("Milliseconds")
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig_10_latency.png")


def generate_all(bb):
    paths = []
    for fn in (fig_price_anomaly, fig_ae_training, fig_recon_hist, fig_roc,
               fig_lm_training, fig_confusion, fig_risk_timeline,
               fig_signal_contrib, fig_impact_analysis, fig_latency):
        try:
            p = fn(bb)
            if p:
                paths.append(p)
        except Exception as e:
            print(f"[fig] {fn.__name__} FAILED: {e}")
    return paths
