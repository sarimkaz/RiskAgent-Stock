"""
diagrams.py
===========
Vector-clean architecture / workflow / model diagrams for the report, drawn with
matplotlib so they render identically on any machine (no Graphviz needed).

Produces (in ../diagrams/):
  diagram_architecture.png   - layered system architecture
  diagram_agent_workflow.png - multi-agent blackboard + message-bus workflow
  diagram_lstm_ae.png        - LSTM auto-encoder model architecture
  diagram_micro_lm.png       - micro language model architecture
  diagram_dataflow.png       - end-to-end data-flow pipeline
"""

from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DIAG_DIR = os.path.join(os.path.dirname(__file__), "..", "diagrams")
os.makedirs(DIAG_DIR, exist_ok=True)

# palette ------------------------------------------------------------------- #
INK = "#1f2a37"; MUTED = "#6b7280"
C_DATA = "#0ea5e9"; C_FEAT = "#14b8a6"; C_MODEL = "#7c3aed"
C_RISK = "#dc2626"; C_OUT = "#059669"; C_INFRA = "#f59e0b"
BG = "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def _box(ax, x, y, w, h, text, color, fc=None, text_color="white",
         fontsize=9, bold=True, alpha=1.0):
    fc = fc or color
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.4, edgecolor=color, facecolor=fc, alpha=alpha, zorder=2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            color=text_color, fontsize=fontsize,
            fontweight="bold" if bold else "normal", zorder=3, wrap=True)


def _arrow(ax, p1, p2, color=MUTED, style="-|>", lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=14, lw=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=1))


def _canvas(w=12, h=7.5):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7.5)
    ax.axis("off"); fig.patch.set_facecolor(BG)
    return fig, ax


def _save(fig, name):
    path = os.path.join(DIAG_DIR, name)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[diagram] {name}")
    return path


# --------------------------------------------------------------------------- #
def architecture():
    fig, ax = _canvas(12, 8); ax.set_ylim(0, 8)
    ax.text(6, 7.7, "RiskAgent-Stock - System Architecture",
            ha="center", fontsize=14, fontweight="bold", color=INK)

    # Layer 0: sources
    _box(ax, 0.6, 6.4, 3.3, 0.8,
         "NSE High-Frequency Tick Feed\n(price / bid / ask / volume / OFI)",
         C_DATA, fontsize=8)
    _box(ax, 8.1, 6.4, 3.3, 0.8,
         "Corporate Announcement Stream\n(headlines / filings)",
         C_DATA, fontsize=8)

    # Layer 1: ingestion
    _box(ax, 4.0, 6.4, 3.3, 0.8, "Agent 1\nData Ingestion & QA", C_DATA,
         fontsize=8)

    # Layer 2: feature + liquidity
    _box(ax, 1.2, 5.0, 3.0, 0.8, "Agent 2\nFeature Engineering", C_FEAT, fontsize=8)
    _box(ax, 7.8, 5.0, 3.0, 0.8, "Agent 3\nLiquidity Logistics", C_FEAT, fontsize=8)

    # Layer 3: models
    _box(ax, 1.2, 3.5, 3.0, 0.9,
         "Agent 4 - Anomaly\nLSTM Auto-Encoder\n(TensorFlow)", C_MODEL, fontsize=8)
    _box(ax, 7.8, 3.5, 3.0, 0.9,
         "Agent 5 - Corporate Event\nMicro Language Model\n(TensorFlow)",
         C_MODEL, fontsize=8)

    # Layer 4: orchestrator
    _box(ax, 3.8, 2.0, 4.4, 0.9,
         "Agent 6 - Risk Orchestrator\nSignal Fusion + Composite Scoring",
         C_RISK, fontsize=9)

    # Layer 5: outputs
    _box(ax, 0.8, 0.5, 3.0, 0.8, "Real-Time Alerts", C_OUT, fontsize=8)
    _box(ax, 4.5, 0.5, 3.0, 0.8, "Risk Dashboard\n& Timeline", C_OUT, fontsize=8)
    _box(ax, 8.2, 0.5, 3.0, 0.8, "Audit / Message Log", C_OUT, fontsize=8)

    # infra side-rail
    _box(ax, 11.0, 2.0, 0.9, 3.8, "Shared Blackboard\n+ Message Bus",
         C_INFRA, fontsize=7, text_color=INK, fc="#fef3c7")

    # arrows
    _arrow(ax, (2.25, 6.4), (2.7, 5.8))
    _arrow(ax, (9.75, 6.4), (9.3, 5.8))
    _arrow(ax, (3.9, 6.8), (4.0, 6.8))
    _arrow(ax, (7.3, 6.8), (8.1, 6.8))
    _arrow(ax, (5.65, 6.4), (3.0, 5.8))
    _arrow(ax, (5.65, 6.4), (9.0, 5.8))
    _arrow(ax, (2.7, 5.0), (2.7, 4.4))
    _arrow(ax, (9.3, 5.0), (9.3, 4.4))
    _arrow(ax, (2.7, 3.5), (5.0, 2.9))
    _arrow(ax, (9.3, 3.5), (7.0, 2.9))
    _arrow(ax, (5.0, 2.0), (2.3, 1.3))
    _arrow(ax, (6.0, 2.0), (6.0, 1.3))
    _arrow(ax, (7.0, 2.0), (9.7, 1.3))

    return _save(fig, "diagram_architecture.png")


# --------------------------------------------------------------------------- #
def agent_workflow():
    fig, ax = _canvas(12, 7)
    ax.set_ylim(0, 7)
    ax.text(6, 6.6, "Multi-Agent Blackboard Workflow",
            ha="center", fontsize=14, fontweight="bold", color=INK)

    # central blackboard
    _box(ax, 4.3, 3.0, 3.4, 1.1, "SHARED BLACKBOARD\n(ticks, features,\nsignals, timeline)",
         C_INFRA, fc="#fde68a", text_color=INK, fontsize=9)
    # message bus line
    ax.plot([1, 11], [1.1, 1.1], color=MUTED, lw=2.5, zorder=0)
    ax.text(6, 0.7, "MESSAGE BUS  (append-only INFO / SIGNAL / ALERT log)",
            ha="center", fontsize=8, color=MUTED, style="italic")

    agents = [
        ("1 Data\nIngestion", C_DATA, 0.8),
        ("2 Feature\nEngineering", C_FEAT, 2.9),
        ("3 Liquidity\nLogistics", C_FEAT, 5.0),
        ("4 Anomaly\nLSTM-AE", C_MODEL, 7.1),
        ("5 Event\nMicro-LM", C_MODEL, 9.2),
    ]
    for label, col, x in agents:
        _box(ax, x, 5.0, 1.7, 0.9, label, col, fontsize=8)
        _arrow(ax, (x + 0.85, 5.0), (5.6, 4.1), color=col, rad=-0.15)  # write bb
        _arrow(ax, (5.9, 4.1), (x + 0.95, 5.0), color="#cbd5e1", rad=0.15)  # read bb
        _arrow(ax, (x + 0.85, 5.0), (x + 0.85, 1.2), color=col, lw=1.0,
               style="-|>", rad=0.0)  # post to bus

    # orchestrator
    _box(ax, 9.0, 3.05, 2.6, 1.0, "6 Risk\nOrchestrator\n(fuse + alert)", C_RISK,
         fontsize=8)
    _arrow(ax, (7.7, 3.55), (9.0, 3.55), color=C_RISK)
    _arrow(ax, (10.3, 3.05), (10.3, 1.2), color=C_RISK)

    ax.text(2.6, 4.25, "read", fontsize=7, color=MUTED)
    ax.text(7.0, 4.25, "write", fontsize=7, color=C_MODEL)
    return _save(fig, "diagram_agent_workflow.png")


# --------------------------------------------------------------------------- #
def lstm_autoencoder():
    fig, ax = _canvas(12, 5.5); ax.set_ylim(0, 5.5); ax.set_xlim(0, 12)
    ax.text(6, 5.1, "Anomaly Model - LSTM Auto-Encoder (TensorFlow/Keras)",
            ha="center", fontsize=13, fontweight="bold", color=INK)

    layers = [
        ("Input\n30 x 5\nwindow", C_DATA, 0.4, 1.9),
        ("LSTM 64\nreturn_seq", C_MODEL, 2.3, 1.9),
        ("LSTM 24\nlatent z", "#5b21b6", 4.2, 1.9),
        ("Repeat\nVector", MUTED, 6.0, 1.5),
        ("LSTM 24\n+ LSTM 64", C_MODEL, 7.4, 1.9),
        ("TimeDist\nDense 5", C_FEAT, 9.3, 1.9),
        ("Recon.\n30 x 5", C_OUT, 11.0, 1.9),
    ]
    xs = []
    for txt, col, x, h in layers:
        _box(ax, x, 2.8 - h/2 + 0.9, 1.5, h, txt, col, fontsize=8)
        xs.append(x + 1.5)
    for i in range(len(layers) - 1):
        _arrow(ax, (xs[i], 3.7), (layers[i+1][2], 3.7))

    ax.text(2.9, 1.35, "ENCODER  (compress to latent)", fontsize=8,
            color="#5b21b6", fontweight="bold")
    ax.text(7.6, 1.35, "DECODER  (reconstruct)", fontsize=8,
            color="#5b21b6", fontweight="bold")
    ax.annotate("", xy=(5.7, 1.7), xytext=(0.4, 1.7),
                arrowprops=dict(arrowstyle="-", color="#5b21b6", lw=1))
    ax.annotate("", xy=(12.5, 1.7), xytext=(6.0, 1.7),
                arrowprops=dict(arrowstyle="-", color="#5b21b6", lw=1))
    ax.text(6, 0.6,
            "Anomaly score = tail reconstruction error (MSE over last 6 ticks) | "
            "flag if error > threshold (mean+2sigma, capped at 96.5th pct)",
            ha="center", fontsize=8, color=MUTED, style="italic")
    return _save(fig, "diagram_lstm_ae.png")


# --------------------------------------------------------------------------- #
def micro_lm():
    fig, ax = _canvas(12, 5.0); ax.set_ylim(0, 5.0); ax.set_xlim(0, 12)
    ax.text(6, 4.6, "Corporate-Event Micro Language Model (TensorFlow/Keras)",
            ha="center", fontsize=13, fontweight="bold", color=INK)
    layers = [
        ("Headline\ntext", C_DATA, 0.5),
        ("Tokenize\n+ pad (24)", MUTED, 2.3),
        ("Embedding\n4000 x 32", C_MODEL, 4.1),
        ("Bi-GRU\n48 units", "#5b21b6", 6.0),
        ("Dense 32\n+ Dropout", C_FEAT, 7.9),
        ("Softmax\n7 classes", C_RISK, 9.7),
    ]
    xs = []
    for txt, col, x in layers:
        _box(ax, x, 2.3, 1.6, 1.0, txt, col, fontsize=8)
        xs.append(x + 1.6)
    for i in range(len(layers) - 1):
        _arrow(ax, (xs[i], 2.8), (layers[i+1][2], 2.8))
    ax.text(6, 1.4,
            "7 event classes -> intrinsic event-risk score (ROUTINE 0.05 ... "
            "FRAUD_PROBE 0.95)",
            ha="center", fontsize=8, color=MUTED, style="italic")
    ax.text(6, 0.9, "~0.2M parameters - trains from scratch on CPU in seconds",
            ha="center", fontsize=8, color=INK)
    return _save(fig, "diagram_micro_lm.png")


# --------------------------------------------------------------------------- #
def dataflow():
    fig, ax = _canvas(12, 4.2); ax.set_ylim(0, 4.2); ax.set_xlim(0, 12)
    ax.text(6, 3.9, "End-to-End Data Flow", ha="center", fontsize=13,
            fontweight="bold", color=INK)
    stages = [
        ("Raw feed\n+ events", C_DATA, 0.3),
        ("Clean &\nvalidate", C_DATA, 2.1),
        ("Engineer\nfeatures", C_FEAT, 3.9),
        ("Train\nmodels", C_MODEL, 5.7),
        ("Score &\nfuse", C_RISK, 7.5),
        ("Alerts +\ndashboard", C_OUT, 9.3),
    ]
    xs = []
    for txt, col, x in stages:
        _box(ax, x, 1.7, 1.6, 1.0, txt, col, fontsize=8)
        xs.append(x + 1.6)
    for i in range(len(stages) - 1):
        _arrow(ax, (xs[i], 2.2), (stages[i+1][2], 2.2))
    ax.text(6, 0.9,
            "150,000 ticks x 5 NSE symbols  +  1,820 headlines  ->  "
            "fused composite risk at tick resolution",
            ha="center", fontsize=8, color=MUTED, style="italic")
    return _save(fig, "diagram_dataflow.png")


def generate_all():
    return [architecture(), agent_workflow(), lstm_autoencoder(),
            micro_lm(), dataflow()]


if __name__ == "__main__":
    generate_all()
