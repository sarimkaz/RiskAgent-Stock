# FIN·TRUST — RiskAgent-Stock

**Real-time multi-agent market-risk and corporate-event anomaly detection for Indian equities**
*(High-frequency liquidity logistics · LSTM auto-encoder · micro language model · explainable risk fusion)*

Six cooperating software agents turn raw high-frequency market ticks and corporate headlines into one
**explainable 0–1 risk score per tick**. A time-series deep model spots abnormal price/volume behaviour,
a liquidity agent measures how expensive trading has become, a small language model reads corporate
announcements, and an orchestrator fuses everything and raises an alert when the composite crosses a threshold.
Every step leaves a time-stamped message in an auditable log.

> **Honest scope:** this is a proof-of-concept on **synthetic** NSE-style data (so anomalies have exact ground-truth
> labels). It demonstrates an architecture, not a validated trading or surveillance product. See
> [Limitations](#10-limitations-read-this-before-you-quote-the-numbers).

---
<img width="1600" height="786" alt="image" src="https://github.com/user-attachments/assets/0a27a035-5459-49e9-b3a9-27997f35bf83" />
<img width="1600" height="784" alt="image" src="https://github.com/user-attachments/assets/98bc3328-59d9-479c-98fc-9ef470c759e0" />
<img width="1600" height="784" alt="image" src="https://github.com/user-attachments/assets/9e5d207e-cb53-447a-9be8-cfe08e8acc99" />
<img width="1600" height="794" alt="image" src="https://github.com/user-attachments/assets/2610a4d7-3781-4fc8-8224-0d008c1e102e" />
<img width="1600" height="794" alt="image" src="https://github.com/user-attachments/assets/f2b15195-881f-46e1-ae75-99bff108282c" />
<img width="1600" height="789" alt="image" src="https://github.com/user-attachments/assets/6b12fb57-a2c1-4e19-bf05-9b45f77da8b2" />
<img width="1600" height="792" alt="image" src="https://github.com/user-attachments/assets/d6fefef8-98d2-4960-b282-389cabc1a96d" />
<img width="1600" height="787" alt="image" src="https://github.com/user-attachments/assets/302f90f7-784e-4446-8028-e3a342ca5519" />
<img width="1133" height="908" alt="image" src="https://github.com/user-attachments/assets/7ec9d584-de3c-435f-b1a0-372837b9933d" />

---

## Table of contents

1. [Why this project exists](#1-why-this-project-exists)
2. [Key features](#2-key-features)
3. [System architecture](#3-system-architecture)
4. [The six agents](#4-the-six-agents)
5. [How the agents communicate](#5-how-the-agents-communicate)
6. [Data](#6-data)
7. [The two models](#7-the-two-models)
8. [Risk fusion and alert logic](#8-risk-fusion-and-alert-logic)
9. [Results](#9-results)
10. [Limitations](#10-limitations-read-this-before-you-quote-the-numbers)
11. [Quick start](#11-quick-start)
12. [The dashboard](#12-the-dashboard)
13. [Live streaming engine](#13-live-streaming-engine)
14. [Configuration](#14-configuration)
15. [Project structure](#15-project-structure)
16. [Finance glossary](#16-finance-glossary)
17. [Troubleshooting](#17-troubleshooting)
18. [Roadmap](#18-roadmap)
19. [Tech stack, license, author](#19-tech-stack-license-author)

---

## 1. Why this project exists

In a live market, risk does not arrive as one clean signal. A sudden price move, drying-up liquidity, an
abnormal volume burst and a bad corporate headline can each be a warning, and they often overlap. A human desk
cannot watch every tick of every instrument, and a model that looks at one data type misses the others.
Rule-based monitors ("alert if price moves > 2 %") are brittle: noisy in volatile periods and silent on subtle patterns.

**FIN·TRUST** combines three complementary views of risk:

| View | Question it answers | Technique |
|---|---|---|
| Price / volume behaviour | "Does this look unusual compared with the last few minutes?" | LSTM auto-encoder (unsupervised) |
| Market quality | "Has it become expensive or fragile to trade?" | Spread, Amihud illiquidity, depth proxy |
| Corporate events | "Is there news that usually moves risk (penalty, fraud probe, M&A)?" | Micro language model (headline classifier) |

Anomalies are rare and look different every time, so labelled data is scarce. The auto-encoder learns what
*normal* looks like and flags what it cannot reconstruct; labels are used only afterwards for scoring.

---

## 2. Key features

- **Six-agent pipeline** on a blackboard + message-bus design (Data → Feature → Liquidity → Anomaly → Event → Orchestrator).
- **Unsupervised anomaly detection** with a TensorFlow LSTM auto-encoder (scikit-learn fallback included).
- **Micro language model** (Embedding → Bi-GRU → Softmax) classifying headlines into 7 event types with risk weights.
- **Explainable fusion:** `composite = 0.35·anomaly + 0.25·liquidity + 0.30·event + 0.10·volatility`, alert above 0.60.
- **Auditable log** of every agent message (`outputs/agent_messages.log`).
- **8-tab Streamlit dashboard** (risk monitor, liquidity, events, diagnostics + four live-demo tabs).
- **Causal streaming engine:** replays a session one tick at a time and reproduces the batch scores exactly.
- **Shock injection:** flash crash, spread blow-out, volume burst, or a typed headline, with detection-delay reporting.
- **What-if analysis:** re-score 150,000 ticks under any threshold / fusion weights; strict and tolerance-based metrics.
- **Offline fallback:** recorded replay and saved figures keep the demo alive if a model fails.

---

## 3. System architecture

```mermaid
flowchart LR
    subgraph Pipeline["Sequential specialist agents"]
        A1["1 DataIngestionAgent<br/>ticks + headlines"] --> A2["2 FeatureAgent<br/>returns, vol, OFI"]
        A1 --> A3["3 LiquidityAgent<br/>stress score"]
        A2 --> A4["4 AnomalyAgent<br/>LSTM auto-encoder"]
        A1 --> A5["5 EventAgent<br/>micro language model"]
    end
    BB[("Blackboard<br/>shared state")]
    BUS[("Message bus<br/>INFO / SIGNAL / ALERT")]
    A2 & A3 & A4 & A5 --> BB
    A1 & A2 & A3 & A4 & A5 --> BUS
    BB --> A6["6 RiskOrchestrator<br/>fusion + threshold"]
    A6 --> OUT["risk_timeline.csv · top_alerts.csv · agent_messages.log · dashboard"]
```

Pre-rendered diagrams are in [`diagrams/`](diagrams): architecture, agent workflow, data flow, LSTM-AE and micro-LM.

![Architecture](diagrams/diagram_architecture.png)

**Blackboard architecture.** Agents never call one another. Each reads the shared state it needs, writes its own
result back and posts a message. The orchestrator sequences the five specialists and then fuses their outputs.
This keeps every agent independently testable and replaceable, and makes the information flow auditable.

---

## 4. The six agents

An *agent* here is a small class with one responsibility, a `run(blackboard)` method and access to the shared
message bus. These are **modular specialist agents coordinated by an orchestrator, not autonomous LLM agents.**

| # | Agent | Reads | What it does | Writes / says |
|---|---|---|---|---|
| 1 | **DataIngestionAgent** | `data/*.csv` (generates them if absent) | Loads and validates the tick feed and the headline corpus | `bb.ticks`, `bb.events` · INFO |
| 2 | **FeatureAgent** | `bb.ticks` | Per symbol: log return, realised volatility (20 ticks), volume z-score (50 ticks), spread (bps), order-flow imbalance; four features are z-scored globally | `bb.features` · INFO |
| 3 | **LiquidityAgent** | `bb.ticks` | Spread, Amihud illiquidity, depth proxy → min-max (1st–99th percentile) → weighted blend → EWM (span 10) | `bb.liquidity` (`liq_stress` 0–1) · SIGNAL when stress > 0.75 |
| 4 | **AnomalyAgent** | `bb.features` | Builds 30-tick windows (stride 3), trains the LSTM auto-encoder without labels, calibrates a threshold, scores against ground truth | `bb.anomaly` (errors, flags, AUC/P/R/F1) · SIGNAL |
| 5 | **EventAgent** | `bb.events` | Trains the micro language model on headlines, classifies them, maps class → risk weight | `bb.event` (accuracy, macro-F1, per-headline class/risk/confidence) · SIGNAL |
| 6 | **RiskOrchestrator** | everything above | Runs agents 1–5 in order, builds the event calendar, fuses four signals, applies the alert threshold, ranks top alerts | `bb.timeline`, `bb.top_alerts` · ALERT |

**Liquidity stress formula**

```
stress = 0.45·minmax(spread_bps) + 0.40·minmax(amihud) + 0.15·(1 − minmax(depth_proxy))
amihud = |log return| / (price × volume)           # price impact per rupee traded
depth_proxy = 1 / (spread_bps × (|OFI| + 0.1))      # thin, one-sided books score low
liq_stress  = EWM(stress, span=10) clipped to [0, 1]
```

---

## 5. How the agents communicate

Two shared structures live in [`src/agents/base.py`](src/agents/base.py):

- **`Blackboard`** — a dict with attribute access: the shared workspace for *data* (ticks, features, scores).
- **`MessageBus`** — an append-only log for *status and signals*. A `Message` has `sender`, `kind`
  (`INFO` · `SIGNAL` · `ALERT`), `payload` and a timestamp. It is dumped to `outputs/agent_messages.log`.

| Kind | Meaning | Example |
|---|---|---|
| `INFO` | Progress / housekeeping | `DataIngestionAgent INFO | ingested 150,000 ticks / 5 symbols …` |
| `SIGNAL` | One agent noticed something notable | `LiquidityAgent SIGNAL | … ticks with liquidity stress > 0.75` |
| `ALERT` | Final fused decision | `RiskOrchestrator ALERT | fused 4 signal streams; raised 1,007 composite risk alerts (threshold=0.6)` |

**Execution order and dependencies:** the orchestrator creates one bus and one blackboard, then runs agents 1 → 5
(Feature needs Data; Anomaly needs Feature; Liquidity needs Data; Event needs the headlines), and finally fuses the
results. No agent decides alone: a reconstruction anomaly by itself typically cannot push the composite above 0.60,
so alerts require **corroboration** across channels.

---

## 6. Data

All data is **synthetic**, produced by [`src/data_generation.py`](src/data_generation.py) with a fixed seed (42), so
every run is reproducible. Real tick data is licensed; synthetic data lets us inject anomalies with exact labels.
An optional `fetch_real_prices()` helper pulls real NSE daily prices via `yfinance`.

### 6.1 Universe

| Symbol | Opening price (INR) | Baseline daily volatility |
|---|---|---|
| RELIANCE | 2,850 | 1.8 % |
| TCS | 3,900 | 1.4 % |
| HDFCBANK | 1,680 | 1.6 % |
| INFY | 1,550 | 1.7 % |
| ICICIBANK | 1,120 | 1.9 % |

20 sessions per symbol; NSE hours 09:15–15:30 = 375 minutes; one tick every 15 s = **1,500 ticks per session**;
5 × 20 × 1,500 = **150,000 ticks**.

### 6.2 Tick table — `data/hf_ticks.csv`

| Column | Meaning |
|---|---|
| `timestamp` | Date-time on a 15-second grid from 09:15 |
| `symbol`, `day` | Instrument; session index 0–19 |
| `price`, `bid`, `ask` | Mid price and quotes (INR) |
| `volume` | Traded volume for the tick |
| `ofi` | Order-flow imbalance in [−1, 1] |
| `is_anomaly` | **Ground truth** (1 = injected anomaly). Never used to train the anomaly model |

### 6.3 Injected anomalies

- **Scattered (1.2 % of ticks):** each randomly a price spike, a volume burst, or a spread blow-out.
- **Flash sessions:** 2 session days are chosen; on each, every symbol has a 0.6 chance of a flash event (deep price
  drop, heavy volume, wide spreads). In the reference run day 15 was a flash session for 4 of 5 symbols.

### 6.4 Corporate-event corpus — `data/corporate_events.csv`

1,820 synthetic headlines, 7 classes, built from 35 templates plus fillers, company names and ~12 % deliberately
ambiguous (randomly labelled) samples.

| Event class | Risk weight | Example |
|---|---|---|
| ROUTINE | 0.05 | company intimates exchange of analyst call schedule |
| EARNINGS_BEAT | 0.20 | reports strong quarterly earnings surprise |
| EARNINGS_MISS | 0.55 | profit falls, misses estimates |
| MNA | 0.60 | in talks to buy majority stake in fintech venture |
| MGMT_EXIT | 0.70 | chief executive resigns |
| REGULATORY | 0.80 | exchange seeks clarification on price movement |
| FRAUD_PROBE | 0.95 | forensic audit finds suspicious transactions |

Risk weights are **hand-assigned priors** (typical market impact), not learned. The orchestrator places 2–3 headlines
per symbol on random days to create the **event calendar**; on those days that symbol's `event_risk` equals the
headline's weight.

---

## 7. The two models

### 7.1 LSTM auto-encoder (price / volume anomalies)

| Item | Value |
|---|---|
| Input | 30-tick window × 5 features (`log_ret`, `rvol`, `vol_z`, `spread_bps`, `ofi`); stride 3 → 49,950 windows |
| Architecture | LSTM(64) → LSTM(24, latent) → RepeatVector(30) → LSTM(24) → LSTM(64) → TimeDistributed Dense(5) |
| Training | 20 epochs, batch 128, MSE, **unsupervised** |
| Anomaly score | MSE over the **last 6 ticks** of the window |
| Threshold | `min(mean + 2σ, 96.5th percentile)` of errors (3.5 % contamination budget) |
| Scoring label | A window is positive if any of its last 3 ticks is a ground-truth anomaly |
| Fusion input | Sigmoid of the z-scored error → anomaly score in (0, 1) |

![LSTM-AE](diagrams/diagram_lstm_ae.png)

### 7.2 Micro language model (corporate-event classifier)

| Item | Value |
|---|---|
| Pre-processing | Lower-case, letters only, 4,000-word vocabulary, padded to 24 tokens |
| Architecture | Embedding(4000, 32) → Bidirectional GRU(48) → Dropout 0.3 → Dense(32, ReLU) → Dense(7, softmax) |
| Training | 12 epochs, batch 32, 80/20 stratified split of 1,820 headlines |
| Output | `(class, risk weight, confidence)` per headline |

"Micro" is deliberate: a compact network trained from scratch in seconds, not a pretrained transformer.

![Micro LM](diagrams/diagram_micro_lm.png)

---

## 8. Risk fusion and alert logic

Per tick the orchestrator computes four component scores in [0, 1]:

| Component | Weight | How it is computed |
|---|---|---|
| Anomaly | 0.35 | Sigmoid of z-scored LSTM-AE reconstruction error |
| Liquidity stress | 0.25 | Formula in [Section 4](#4-the-six-agents) |
| Event risk | 0.30 | Risk weight of the headline scheduled for that (symbol, day); small baseline otherwise |
| Volatility | 0.10 | Sigmoid of z-scored 20-tick realised volatility |

```
composite_risk = 0.35·anomaly + 0.25·liquidity + 0.30·event + 0.10·volatility      (clipped to [0, 1])
ALERT  if  composite_risk > 0.60
```

Weights and threshold are expert-chosen defaults in `src/config.py`; the **What-If** tab lets you change them live.

---

## 9. Results

Reference run (TensorFlow backend, seed 42). Your numbers can differ slightly by machine and library version.

### 9.1 Headline metrics (from `outputs/run_summary.json`)

| Metric | Value | Notes |
|---|---|---|
| Anomaly ROC-AUC | **0.836** | Ranking quality over 49,950 windows |
| Anomaly precision / recall / F1 | 0.417 / 0.382 / **0.399** | Window-level, at the auto-encoder threshold |
| Event accuracy / macro-F1 | **93.4 %** / **0.937** | Pipeline model, 364-headline test split (synthetic text) |
| Composite alerts | **1,007** (0.67 % of 150,000 ticks) | composite > 0.60 |
| Batch wall-clock | 400.4 s | 363.7 s of it is LSTM training (91 %) |

### 9.2 Alert-level audit (computed from `outputs/risk_timeline.csv`)

| Check | Result |
|---|---|
| Strict precision (alert tick = injected tick) | 7.7 % (78 / 1,007) |
| Precision, ±10-tick tolerance | 72.6 % — rolling features keep reacting after a spike |
| Recall, ±10-tick tolerance | 10.1 % at threshold 0.60 (the default threshold is conservative) |
| Event channel vs ground truth | AUC 0.504 — carries no information about injected anomalies |
| Alerts on event-calendar days | 542 of 1,007 (strict precision 2.2 %); price-driven alerts 465 (14.2 %) |

### 9.3 Streaming engine checks

- Reproduces batch liquidity, volatility and anomaly scores **exactly** (max difference 0.0000 on HDFCBANK day 3).
- Flash crash injected mid-session is detected **3 ticks (45 s of market time)** later.
- Spread blow-out and volume burst fire the anomaly agent but raise **no alert** at 0.60 (the fusion needs corroboration);
  lowering the threshold to about 0.50 makes them fire.
- Per-tick latency including LSTM inference: ≈ 120 ms in the development environment (one market tick arrives every 15 s).

Result figures (`outputs/figures/`):

| | |
|---|---|
| ![Price anomaly](outputs/figures/fig_01_price_anomaly.png) | ![ROC](outputs/figures/fig_04_roc.png) |
| ![Risk timeline](outputs/figures/fig_07_risk_timeline.png) | ![Signal contribution](outputs/figures/fig_08_signal_contrib.png) |

---

## 10. Limitations (read this before you quote the numbers)

1. **Synthetic data.** No evidence of real-market performance. Next step: real NSE tick data.
2. **Window-level metrics.** F1 0.399 / AUC 0.836 score windows, not individual alert ticks (see 9.2).
3. **Event channel is not coupled to price anomalies.** Headlines are scheduled on random days, so event risk is a
   prior, not a detector. 54 % of alerts sit on event days.
4. **Spread blow-out anomalies are nearly invisible by construction.** The generator injects 25–80 bps, while normal
   spreads already run ≈ 42–73 bps (5th–95th percentile). This caps recall. Fix: widen them (≈ 100 bps or more).
5. **Templated text.** The 93.4 % is on synthetic, templated headlines with a ~224-word vocabulary. The live-demo
   model is retrained on a broader corpus; on 56 hand-written held-out paraphrases it scores ≈ 80 %, and its softmax
   confidence is **not calibrated** (some wrong answers show 90 %+).
6. **No temporal split for the auto-encoder.** It is unsupervised (labels never touch training), but the threshold is
   calibrated on the same data it scores.
7. **Expert-set weights and risk weights.** Transparent defaults, not learned.
8. **Prototype, not a distributed system.** Agents run sequentially on an in-memory blackboard.

---

## 11. Quick start

### Prerequisites

Python 3.10+, ~2 GB free disk, TensorFlow 2.12+ (on Apple Silicon use `tensorflow-macos`). Without TensorFlow the
project runs on the scikit-learn fallback backend.

```bash
git clone <your-repo-url>
cd riskagent-stock
python -m venv venv
source venv/bin/activate          # Windows PowerShell: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Run every command **from the project root** (the folder that contains `requirements.txt`).

### Path A — fresh start (trains everything, ≈ 7 min)

```bash
python src/main.py                    # data → 6 agents → metrics → 10 figures → exports the LSTM-AE automatically
python src/train_event_model.py       # ~1 min: trains and saves the live headline model
python src/make_backup.py             # ~2 min: records the offline replay + measures latency
streamlit run dashboard.py
```

### Path B — you already have `outputs/_blackboard.pkl` (no LSTM retraining)

```bash
python src/train_event_model.py
python src/export_artifacts.py        # seconds: saves the trained LSTM-AE + scalers from the pickle
python src/make_backup.py
streamlit run dashboard.py
```

### Other commands

```bash
python src/diagrams.py                # regenerate the architecture / model diagrams
python src/refig.py                   # regenerate figures from the cached run, no retraining
```

What each setup script produces:

| Script | Time | Creates |
|---|---|---|
| `src/main.py` | ~7 min | `outputs/*.csv/json/log`, `outputs/figures/*.png`, `outputs/_blackboard.pkl`, models |
| `src/train_event_model.py` | ~1 min | `outputs/models/event_lm.keras` (+ tokenizer), `outputs/demo_cache/event_eval.json`, `headline_samples.json` |
| `src/export_artifacts.py` | seconds | `outputs/models/lstm_ae.keras`, `outputs/models/scalers.json` |
| `src/make_backup.py` | ~2 min | `outputs/demo_cache/replay_recorded.csv`, `replay_bus.json`, `stream_benchmark.json` |

Model files are saved by *your* TensorFlow version, so generate them locally rather than copying someone else's.
See [`DEMO.md`](DEMO.md) for the full live-demo runbook.

---

## 12. The dashboard

`streamlit run dashboard.py` opens an 8-tab dashboard with symbol/session selectors and a **Demo mode** switch
(Auto / Force offline) in the sidebar.

| Tab | What it shows |
|---|---|
| **RISK MONITOR** | KPI strip, composite risk over time, highest-risk alerts for the selected scope |
| **LIQUIDITY & FLOW** | Liquidity-stress, spread and order-flow views for the selected symbol/session |
| **EVENT INTELLIGENCE** | Event calendar with classified headlines, risk weight and confidence; event-model confusion matrix |
| **MODEL DIAGNOSTICS** | ROC curve, reconstruction-error histogram and other model-quality figures |
| **LIVE CLASSIFIER** | Type a headline → event type, risk weight, confidence, composite uplift, reliability flag, measured accuracy |
| **STREAMING REPLAY** | Play/pause tick-by-tick replay, shock injection, threshold and weight sliders, agent message bus, detection delay |
| **WHAT-IF** | Re-score the saved 150k-tick run under any threshold / weights; alert count, strict and tolerant precision, recall, PR curve |
| **OFFLINE BACKUP** | Figures, run summary, batch agent log and saved results — needs no model |

---

## 13. Live streaming engine

[`src/streaming.py`](src/streaming.py) re-implements the pipeline **causally, one tick at a time**:

- **Features** from rolling buffers (20-tick returns, 50-tick volume), using the *same* z-score constants as the batch run.
- **Liquidity** with the saved percentiles and the same EWM smoothing.
- **Anomaly** with the saved LSTM-AE on the last 30 feature vectors (batched forward pass per UI frame).
- **Event** from the calendar for that (symbol, day), or a live headline classified by the micro LM.
- **Composite and alerts** with live-adjustable weights and threshold.
- **Shock injection** into *future* ticks: `flash_crash` (−4 % over ~20 ticks, volume ×6, wider spreads),
  `spread_blowout` (250 bps for 12 ticks), `volume_burst` (×10 for 6 ticks), `headline` (event risk from the micro LM).
- **Edge-triggered bus messages** (liquidity > 0.75, anomaly > 0.90, composite crossing the threshold) and an honest
  verdict per shock: `DETECTED … N ticks after injection` or `no alert within N ticks … composite peaked X`.

[`src/whatif.py`](src/whatif.py) reports both **strict** precision (same tick) and **tolerant** precision/recall
(±*k* ticks, default 10), because the detector's rolling features react a few ticks after a spike.

---

## 14. Configuration

All knobs live in [`src/config.py`](src/config.py).

| Group | Parameter | Default |
|---|---|---|
| Reproducibility | `seed` | 42 |
| Market | `trading_minutes`, `ticks_per_minute`, `n_days` | 375, 4, 20 |
| Anomalies | `anomaly_rate`, `flash_crash_sessions` | 0.012, 2 |
| LSTM-AE | `seq_len`, `ae_latent_dim`, `ae_epochs`, `ae_batch` | 30, 24, 20, 128 |
| AE threshold | `ae_threshold_sigma`, `ae_contamination` | 2.0, 0.035 |
| Micro LM | `vocab_size`, `max_len`, `embed_dim`, `lm_units`, `lm_epochs`, `lm_batch` | 4000, 24, 32, 48, 12, 32 |
| Fusion weights | `w_price_anomaly`, `w_liquidity`, `w_event`, `w_volatility` | 0.35, 0.25, 0.30, 0.10 |
| Alerting | `risk_alert_threshold` | 0.60 |

---

## 15. Project structure

```
riskagent-stock/
├── src/
│   ├── config.py               # all hyper-parameters and thresholds
│   ├── data_generation.py      # synthetic HF ticks + corporate-event corpus
│   ├── models/
│   │   ├── anomaly_model.py    # LSTM auto-encoder (+ sklearn fallback) + windowing
│   │   └── event_model.py      # micro language model (+ fallback), save/load, analyse()
│   ├── agents/
│   │   ├── base.py             # Blackboard + MessageBus + Agent base class
│   │   ├── data_agent.py       # Agent 1
│   │   ├── feature_agent.py    # Agent 2
│   │   ├── liquidity_agent.py  # Agent 3
│   │   ├── anomaly_agent.py    # Agent 4
│   │   ├── event_agent.py      # Agent 5
│   │   └── risk_orchestrator.py# Agent 6
│   ├── main.py                 # end-to-end batch driver (also exports the LSTM-AE)
│   ├── visualize.py            # 10 result figures
│   ├── diagrams.py             # architecture / workflow / model diagrams
│   ├── refig.py                # fast figure regeneration from cached run
│   ├── event_corpus_v2.py      # broader headline corpus + held-out paraphrase test set
│   ├── train_event_model.py    # trains + saves the live headline model, records eval
│   ├── export_artifacts.py     # saves LSTM-AE + scalers for the streaming engine
│   ├── streaming.py            # causal tick-by-tick engine + shock injection
│   ├── whatif.py               # threshold / weight re-scoring metrics
│   ├── dashboard_live.py       # the four live-demo tabs
│   └── make_backup.py          # records offline replay + latency benchmark
├── dashboard.py                # Streamlit app (8 tabs)
├── data/                       # hf_ticks.csv, corporate_events.csv
├── outputs/                    # metrics, alerts, logs, figures/, models/, demo_cache/
├── diagrams/                   # architecture and model diagrams (PNG)
├── report/                     # full project report (.docx / .pdf + build script)
├── requirements.txt
├── README.md
└── DEMO.md
```

---

## 16. Finance glossary

| Term | Meaning |
|---|---|
| Tick | One market update; here one every 15 seconds |
| Bid / Ask | Highest buy price offered / lowest sell price asked |
| Spread (bps) | (ask − bid) / price × 10,000; wide = costly to trade. 1 bp = 0.01 % |
| Log return | ln(pₜ / pₜ₋₁); additive tick-to-tick price change |
| Realised volatility | Rolling standard deviation of returns |
| Volume z-score | How unusual a tick's volume is versus the last 50 ticks |
| Order-flow imbalance (OFI) | Net buy minus sell pressure in [−1, 1] |
| Liquidity | How easily size trades without moving the price |
| Amihud illiquidity | \|return\| / traded value: price impact per rupee traded |
| Market depth | Volume available near the best prices; thin one-sided books are fragile |
| Flash crash | Very fast, deep price drop with heavy volume and wide spreads, often partly reversing |
| SEBI / RBI | Securities-market regulator / central bank; penalties are high-impact news |
| ROC-AUC | Probability a random anomaly scores higher than a random normal point (0.5 = chance) |
| Precision / Recall / F1 | Share of alerts that are real / share of real anomalies caught / their harmonic mean |

---

## 17. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not open requirements file` | You are in the wrong folder. `cd` into the folder containing `requirements.txt` (`dir requirements.txt` / `ls requirements.txt`) |
| `PathNotFound` on `cd` | Typo in the folder name, or already inside it |
| `outputs/_blackboard.pkl not found` | Run `python src/main.py` first (Path A) |
| `recomputed features differ from the batch run` | `FeatureAgent` logic changed since the pickle was made; re-run `python src/main.py` |
| Streaming tab says "Live engine unavailable" | `export_artifacts.py` not run, or TensorFlow not importable. It will play the recorded replay |
| LIVE CLASSIFIER says "Live model unavailable" | Run `python src/train_event_model.py` |
| Keras can't load a `.keras` file | It was saved by a different TensorFlow version; regenerate it locally |
| `use_container_width` deprecation warnings | Harmless; the dashboard still works |
| Anything breaks during a presentation | Sidebar → **Demo mode → Force offline** |

---

## 18. Roadmap

- Real NSE tick data with temporal train / validation / test splits.
- A harder, more realistic anomaly generator (wider spread blow-outs, regime shifts, spoofing-like patterns).
- Learn fusion weights and event risk weights from data; calibrate classifier confidence.
- Replace the micro LM with a pretrained finance language model fine-tuned on real headlines.
- Couple the event channel to price reaction (event-study around headline timestamps).
- Compare against baselines (rolling z-score, Isolation Forest) at fixed alert budgets.
- True streaming deployment (message queue, per-symbol workers) and alert routing.

---

## 19. Tech stack, license, author

**Stack:** Python · TensorFlow/Keras (LSTM auto-encoder, Bi-GRU) · scikit-learn (fallback backend, metrics) ·
NumPy · pandas · Matplotlib · Plotly · Streamlit · joblib (optional `yfinance`, `Pillow`).


**Author:** SARIM KAZMI
Final-year engineering mini-project. Feedback and issues welcome.

> *Disclaimer: for educational and research purposes only. Not investment advice and not a production surveillance system.*
