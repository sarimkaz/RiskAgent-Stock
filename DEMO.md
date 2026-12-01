# FIN·TRUST — Live Demo Runbook

A complete guide to running, presenting and recovering the FIN·TRUST demo: setup, a pre-flight checklist, a timed
script (3-minute and 8-minute versions), exactly what you should see at each step, what to say, how to answer
awkward questions, and what to do if something breaks.

> **The three honest sentences to say early:** (1) the data is synthetic, so anomalies have exact labels;
> (2) the headline F1/AUC are window-level; (3) the event channel is a prior that is not yet coupled to price.
> Panels reward candour. Section 9 has the wording.

---

## Contents

1. [What the demo shows](#1-what-the-demo-shows)
2. [One-time setup](#2-one-time-setup)
3. [Pre-flight checklist (do this before presenting)](#3-pre-flight-checklist)
4. [Dashboard map](#4-dashboard-map)
5. [3-minute demo script](#5-3-minute-demo-script)
6. [8-minute extended script](#6-8-minute-extended-script)
7. [What you should see (reference outputs)](#7-what-you-should-see-reference-outputs)
8. [Offline / recovery plan](#8-offline--recovery-plan)
9. [Saying the limitations well](#9-saying-the-limitations-well)
10. [Likely questions and short answers](#10-likely-questions-and-short-answers)
11. [Troubleshooting](#11-troubleshooting)
12. [Demo day cheat sheet](#12-demo-day-cheat-sheet)

---

## 1. What the demo shows

| # | Feature | Where | Message to the audience |
|---|---|---|---|
| 1 | **Live headline classifier** | LIVE CLASSIFIER tab | A small language model reads a corporate headline and returns event type, risk weight and confidence in milliseconds |
| 2 | **Streaming replay** | STREAMING REPLAY tab | The system scores each tick using only past data — this is where "real-time" is real |
| 3 | **Shock injection** | STREAMING REPLAY tab | Inject a flash crash, spread blow-out, volume burst or headline and watch the agents react on the message bus |
| 4 | **Threshold / weight sliders** | STREAMING REPLAY and WHAT-IF tabs | Alert policy is a trade-off between precision and recall, and the audience can move it |
| 5 | **Offline fallback** | OFFLINE BACKUP tab + sidebar switch | The demo survives a model or laptop failure |

---

## 2. One-time setup

Run every command **from the project root** (the folder that contains `requirements.txt`). Do this once, *before*
the day, on the laptop you will present from.

```bash
# from the project root
python -m venv venv
venv\Scripts\Activate.ps1          # Windows PowerShell   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python src/train_event_model.py     # ~1 min   trains + saves the headline model
python src/export_artifacts.py      # seconds  saves the trained LSTM-AE + scalers (no retraining)
python src/make_backup.py           # ~2 min   records the offline replay + measures latency
streamlit run dashboard.py
```

`export_artifacts.py` reads `outputs/_blackboard.pkl` from your earlier `python src/main.py` run. If you do not have
that file, run `python src/main.py` first (≈ 7 minutes); it now exports the LSTM-AE automatically.

**What each step should print**

| Step | Expect |
|---|---|
| `train_event_model.py` | Three accuracy lines (original test split ≈ 0.96, fresh draw ≈ 1.00, held-out paraphrases ≈ 0.80), then sample headline answers and `Saved model -> outputs/models` |
| `export_artifacts.py` | `[export] saved lstm_ae.keras + scalers.json -> …/outputs/models` |
| `make_backup.py` | `recorded 1500 ticks, ~31 bus messages, ~135 alerts (HDFCBANK session 3)`, `latency p50≈… ms`, `figures available offline: 10/10` |
| `streamlit run dashboard.py` | A browser tab at `http://localhost:8501` with 8 tabs |

> Model files depend on your TensorFlow version. **Generate them on the presenting laptop**; do not copy them from
> another machine.

---

## 3. Pre-flight checklist

Do this 30 minutes before presenting and again 5 minutes before.

- [ ] Virtual environment active; `streamlit run dashboard.py` opens without a red error box.
- [ ] `outputs/models/` contains `event_lm.keras`, `lstm_ae.keras`, `scalers.json`.
- [ ] `outputs/demo_cache/` contains `replay_recorded.csv`, `replay_bus.json`, `stream_benchmark.json`, `event_eval.json`, `headline_samples.json`.
- [ ] `outputs/figures/` has all 10 PNGs.
- [ ] RISK MONITOR shows **1,007 alerts** and the sixth KPI card reads **Stream latency**.
- [ ] LIVE CLASSIFIER: "SEBI imposes penalty on HDFC Bank" → **REGULATORY**.
- [ ] STREAMING REPLAY: Start / reset → Play → bus fills; press Flash crash → a `DETECTED` line appears.
- [ ] Sidebar → Demo mode → **Force offline** → every tab still renders → switch back to Auto.
- [ ] Laptop on power, notifications off, browser zoom ≈ 100–110 %, one spare browser tab open on the OFFLINE BACKUP tab.
- [ ] The report PDF and `README.md` open in another window in case of questions.

---

## 4. Dashboard map

| Tab | Use it to say |
|---|---|
| RISK MONITOR | "Here is what the system produced over 150,000 ticks: composite risk and the highest-risk alerts." |
| LIQUIDITY & FLOW | "Liquidity stress and order flow explain *why* a moment is risky." |
| EVENT INTELLIGENCE | "Headlines are classified into 7 event types, each with a risk weight." |
| MODEL DIAGNOSTICS | "ROC and error-distribution figures for the anomaly model." |
| **LIVE CLASSIFIER** | "Type any headline; the micro language model answers instantly." |
| **STREAMING REPLAY** | "Replay one session tick by tick, inject shocks, change thresholds." |
| **WHAT-IF** | "Re-score the full run under any alert policy." |
| **OFFLINE BACKUP** | "Everything here works with no model loaded." |

The sidebar has the symbol/session selectors, backend status, and **Demo mode** (Auto / Force offline).

---

## 5. 3-minute demo script

| Time | Action | What you say |
|---|---|---|
| 0:00 | Open RISK MONITOR. Point at the KPI strip | "Five simulated NSE stocks, 150,000 ticks. Six agents produce one explainable risk score per tick. 1,007 alerts, about 0.67 % of ticks." |
| 0:25 | **LIVE CLASSIFIER** — keep "SEBI imposes penalty on HDFC Bank" | "A micro language model reads this headline: REGULATORY, risk weight 0.80, and it would add about +0.24 to the composite score." |
| 0:45 | Type **"Infosys CEO resigns"** | "Management exit, 0.70. Different wording, same pipeline. It also shows a reliability flag and the measured accuracy underneath." |
| 1:05 | **STREAMING REPLAY** — HDFCBANK, session 3, **Start / reset → Play** | "Now the real-time part. Each tick is scored using only past data: features, liquidity stress and the LSTM anomaly score." |
| 1:30 | Click **Flash crash** while playing | "I inject a flash crash into the live stream. Watch the price drop, the risk line jump and the message bus." |
| 1:50 | Point at the bus: `DETECTED 'flash_crash' … 3 ticks` | "Detected about three ticks, 45 seconds of market time, after injection. Each agent leaves a message, so the decision is auditable." |
| 2:10 | Click **Spread blow-out** or **Volume burst** | "This one fires the anomaly agent but raises no alert, because the orchestrator wants corroboration from several channels." |
| 2:25 | Drag **Alert threshold** to ≈ 0.50 | "The threshold is a policy choice: lower it and it fires. That is the precision/recall trade-off." |
| 2:45 | Close | "Everything also runs offline from saved results, so the demo never depends on live models." |

---

## 6. 8-minute extended script

Use the 3-minute flow, adding the sections below.

**A. Problem and architecture (1 min, before the dashboard).** Show `diagrams/diagram_architecture.png`.
"Three views of risk — price behaviour, market quality, corporate events — each handled by a specialist agent.
Agents never call each other: they share a blackboard and post INFO / SIGNAL / ALERT messages to a bus."

**B. Agents tour (1.5 min).** Walk down the pipeline: Data → Feature → Liquidity → Anomaly → Event → Orchestrator, one
sentence each (see Section 12 for the one-liners). Show `outputs/agent_messages.log` or the OFFLINE BACKUP tab.

**C. Models (1 min).** LSTM auto-encoder: "trained only on mostly-normal windows, no labels; high reconstruction
error means unusual." Micro LM: "Embedding, Bi-GRU, softmax over 7 event types, trained from scratch in seconds."

**D. Headline-injection combo (1 min).** In STREAMING REPLAY, first **Inject headline** with
"SEBI imposes penalty on HDFC Bank" → bus shows `headline classified REGULATORY … event_risk=0.80`; on its own it
does *not* trip the alert (composite peaks ≈ 0.55). Then press **Flash crash**: price *and* event risk together cross
the line. "Alerts need corroboration, which is why a headline alone is not enough."

**E. WHAT-IF (1.5 min).** Open WHAT-IF. Keep the default preset: alerts 1,007. Choose **No event channel**, then move
the threshold. "Strict precision means the alert tick is itself an injected anomaly; tolerant precision allows ±10
ticks because the detector's rolling features react after a spike. This tab lets you pick an operating point."

**F. Limitations and next steps (1 min).** Use Section 9.

---

## 7. What you should see (reference outputs)

These come from the reference run; small differences across machines are normal.

### Live classifier

| Headline | Expected class | Notes |
|---|---|---|
| SEBI imposes penalty on HDFC Bank | REGULATORY (risk 0.80) | Confirmed in testing |
| Infosys CEO resigns | MGMT_EXIT (risk 0.70) | Confirmed in testing |
| RBI fines ICICI Bank for KYC violations | REGULATORY | Intended; verify during rehearsal |
| TCS Q2 profit rises 12% beating estimates | EARNINGS_BEAT | Intended; verify during rehearsal |
| Reliance to buy stake in retail startup | MNA | Intended; verify during rehearsal |
| Unrelated text ("Weather is nice today") | Low-reliability flag | The model must pick *a* class; the badge warns you |

The held-out accuracy on unseen wording is ≈ 80 % and confidence is uncalibrated: **rehearse any headline you plan to
type**, and prefer the "Quick examples" list on stage.

### Streaming replay (HDFCBANK, session 3)

| Event | Expected |
|---|---|
| Play | KPIs update every ~0.7 s: tick count, composite, alerts so far, event channel |
| Flash crash | Alerts within a few ticks; bus: `DETECTED 'flash_crash' 3 ticks (45s market time) after injection` |
| Spread blow-out (250 bps) | AnomalyAgent SIGNAL ≈ 1.0; composite peaks ≈ 0.56; bus later says "no alert within … lower the threshold to see it fire" |
| Volume burst | AnomalyAgent SIGNAL; no alert at 0.60 |
| Inject headline alone | Event channel jumps (e.g. 0.80); composite peaks ≈ 0.53–0.55; no alert at 0.60 |
| Threshold → 0.50 | Spread blow-out and headline-only cases start alerting |

### Recorded replay (offline mode)

`make_backup.py` records the same session with a scripted sequence: **spread blow-out at tick 500, flash crash at tick
800, headline at tick 1100**. In offline mode the shock buttons are disabled; the threshold and weight sliders still work.

### What-if

At the default preset (0.35 / 0.25 / 0.30 / 0.10, threshold 0.60) the tab must reproduce **1,007 alerts**. Tolerant
precision ≈ 72.6 %, tolerant recall ≈ 10.1 % at ±10 ticks, strict precision ≈ 7.7 %.

---

## 8. Offline / recovery plan

| Failure | Do this |
|---|---|
| Live engine unavailable (banner on the STREAMING tab) | It automatically plays the recorded replay; carry on and say "this is the recorded run from the same engine" |
| Classifier model not loading | The tab answers the saved sample headlines only; pick from "Quick examples" |
| Any odd behaviour | Sidebar → **Demo mode → Force offline** |
| Streamlit won't start | Open `outputs/figures/*.png` and `outputs/agent_messages.log` directly; open the report PDF |
| Laptop dies | Use `diagrams/` and `outputs/figures/` screenshots on a phone/USB; walk through the architecture verbally |

Keep a USB copy of `outputs/figures/`, `diagrams/`, `report/*.pdf` and `README.md`.

---

## 9. Saying the limitations well

Say these *before* a panelist finds them.

1. **Synthetic data.** "We used synthetic NSE-style data so every anomaly has an exact label. This is a proof-of-concept
   of the architecture; the next step is real tick data."
2. **Window-level metrics.** "F1 0.399 and AUC 0.836 score windows. At alert level, strict precision is 7.7 % and
   72.6 % with a ±10-tick tolerance, because the detector reacts after a spike. The default threshold is conservative,
   so recall is low; the threshold slider shows the trade-off."
3. **Event channel.** "Headlines are scheduled on random days, so the event channel is a prior, not a detector. The
   inject-headline demo shows how it should combine with price; learning that coupling from data is future work."
4. **Spread anomalies.** "Our generator's spread blow-outs overlap the normal spread range, which caps recall;
   widening them is a one-line fix."
5. **Language model.** "93.4 % is on synthetic templated text. On hand-written paraphrases it scores about 80 %,
   and confidence is not calibrated. In production we would fine-tune a pretrained finance model."
6. **Throughput.** "The old 375 ticks/s figure was batch time including training; the dashboard now shows measured
   per-tick streaming latency (roughly 120 ms in our tests; ticks arrive every 15 s)."

---

## 10. Likely questions and short answers

| Question | Answer |
|---|---|
| Why multi-agent? | Each risk dimension needs a different technique; specialists are simpler, testable, replaceable and auditable |
| Are these LLM agents? | No. They are modular software agents coordinated by an orchestrator over a blackboard; the language component is a small classifier |
| How do agents communicate? | Data via the blackboard; status/signals via an append-only message bus (INFO, SIGNAL, ALERT) |
| Why an LSTM auto-encoder? | Unsupervised (anomalies are rare and shifting) and sequence-aware; reconstruction error is the anomaly score |
| How is the anomaly threshold set? | `min(mean + 2σ, 96.5th percentile)` of reconstruction errors |
| Why is F1 only 0.40? | Window-level, hard unsupervised task, a third of injected anomalies (spread blow-outs) overlap normal spreads, and the detector lags the spike; AUC 0.84 shows good ranking |
| What does "real-time" mean here? | The batch pipeline is offline; the streaming engine scores each tick with only past data, matches batch scores exactly, and takes ≈ 120 ms per tick vs a 15 s tick interval |
| Why did the spread blow-out not alert? | By design: the fusion needs corroboration. Lower the threshold to ≈ 0.50 and it fires |
| How would you validate on real data? | NSE tick data, temporal splits, event labels from exchange circulars/halts, baselines (z-score, Isolation Forest), precision at fixed alert budgets |
| Where do risk weights come from? | Hand-set priors reflecting typical market impact; learning them is future work |

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open requirements file` | Wrong folder. `cd` into the folder containing `requirements.txt` |
| `PathNotFound` after `cd` | Typo in the folder name, or you are already inside it |
| `ModuleNotFoundError: streamlit` | Virtual environment not active, or `pip install -r requirements.txt` not run |
| `outputs/_blackboard.pkl not found` | Run `python src/main.py` first |
| STREAMING tab says engine unavailable | Run `export_artifacts.py` and `make_backup.py`; check TensorFlow imports |
| LIVE CLASSIFIER says model unavailable | Run `train_event_model.py` |
| Keras load error | Regenerate models on this machine/TensorFlow version |
| Port 8501 busy | `streamlit run dashboard.py --server.port 8502` |
| Plot looks empty at start | Press **Start / reset** then **Play** |
| Deprecation warnings in terminal | Harmless |

---

## 12. Demo day cheat sheet

**One-liner per agent**

1. **DataIngestionAgent** — loads and validates ticks and headlines.
2. **FeatureAgent** — turns prices into returns, volatility, volume z-score, spread and order-flow imbalance.
3. **LiquidityAgent** — scores how expensive and fragile trading has become (0–1).
4. **AnomalyAgent** — LSTM auto-encoder; high reconstruction error means unusual behaviour.
5. **EventAgent** — micro language model; headline → event type → risk weight.
6. **RiskOrchestrator** — fuses four signals into one score and raises the alert.

**Numbers**

| Item | Value |
|---|---|
| Instruments / ticks | 5 / 150,000 (20 sessions × 1,500 ticks each) |
| Tick interval | 15 s (NSE 09:15–15:30) |
| Anomaly ROC-AUC / F1 | 0.836 / 0.399 (window-level) |
| Event accuracy / macro-F1 | 93.4 % / 0.937 (synthetic text) |
| Fusion | 0.35 anomaly + 0.25 liquidity + 0.30 event + 0.10 volatility |
| Alert threshold / count | > 0.60 / 1,007 (0.67 %) |
| LSTM window | 30 ticks, stride 3, 5 features, latent 24 |
| Event model | Embedding 32 → Bi-GRU 48 → Dense 32 → softmax 7 |
| Batch time | 400.4 s, of which LSTM training 363.7 s (91 %) |
| Flash crash detection | ≈ 3 ticks (45 s market time) |

**If you only remember one thing:** the system turns three weak signals into one explainable alert, every agent leaves
an audit trail, and the threshold is a policy you can move live.