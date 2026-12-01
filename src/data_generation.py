"""
data_generation.py
==================
Synthetic-but-realistic market-data factory for RiskAgent-Stock.

Two datasets are produced:

1.  High-frequency tick data for a basket of NSE equities.  Each session is an
    intraday Geometric-Brownian-Motion price path with a volatility smile,
    volume that co-moves with volatility, a stochastic bid-ask spread and
    injected micro-structure anomalies (price spikes, volume bursts, spread
    blow-outs and whole-session "flash events").  Every tick carries a
    ground-truth `is_anomaly` label so the unsupervised model can be scored.

2.  A corporate-event text corpus: short announcement-style headlines mapped to
    one of seven event classes (ROUTINE, EARNINGS_BEAT/MISS, MNA, MGMT_EXIT,
    REGULATORY, FRAUD_PROBE).  This feeds the micro language model.

No external data source is required, so the whole project is fully reproducible
offline.  Real NSE data can be dropped in later via the optional
`fetch_real_prices()` helper (needs the `yfinance` package + internet).
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

from config import CONFIG, DATA_DIR, EVENT_LABELS, ticks_per_day


# --------------------------------------------------------------------------- #
#  1.  High-frequency tick simulation
# --------------------------------------------------------------------------- #
def _simulate_session(rng, symbol, open_px, base_vol, day_idx, make_flash):
    """Return a DataFrame of one trading session for one symbol."""
    n = ticks_per_day()
    dt = 1.0 / n

    # --- intraday volatility smile: higher at open & close ----------------- #
    t = np.linspace(0, 1, n)
    smile = 1.0 + 0.8 * (np.exp(-((t - 0.0) ** 2) / 0.01) +
                         np.exp(-((t - 1.0) ** 2) / 0.01))
    sigma = base_vol * smile

    # --- GBM log-returns --------------------------------------------------- #
    drift = rng.normal(0.00002, 0.00005)          # tiny session drift
    shocks = rng.normal(0, 1, n) * sigma * np.sqrt(dt)
    log_ret = drift * dt + shocks
    price = open_px * np.exp(np.cumsum(log_ret))

    # --- volume co-moves with |return| + baseline Poisson ------------------ #
    base_vol_shares = rng.poisson(1200, n).astype(float)
    volume = base_vol_shares * (1 + 6 * np.abs(log_ret) / (sigma * np.sqrt(dt) + 1e-9))

    # --- bid/ask spread (bps) widens with volatility ----------------------- #
    spread_bps = 2.0 + 40.0 * sigma / base_vol + rng.gamma(2.0, 0.5, n)
    spread = price * spread_bps / 1e4
    bid = price - spread / 2
    ask = price + spread / 2

    # --- order-flow imbalance in [-1, 1] ----------------------------------- #
    ofi = np.tanh(rng.normal(0, 1, n) + 3 * np.sign(log_ret) * np.abs(log_ret) / (sigma * np.sqrt(dt) + 1e-9))

    is_anom = np.zeros(n, dtype=int)

    # --- inject scattered micro-structure anomalies ------------------------ #
    n_anom = int(CONFIG.anomaly_rate * n)
    idx = rng.choice(np.arange(5, n - 5), size=n_anom, replace=False)
    for i in idx:
        kind = rng.integers(0, 3)
        if kind == 0:                     # price spike
            price[i] *= 1 + rng.choice([-1, 1]) * rng.uniform(0.004, 0.012)
        elif kind == 1:                   # volume burst
            volume[i] *= rng.uniform(6, 15)
        else:                             # spread blow-out
            s = price[i] * rng.uniform(25, 80) / 1e4
            bid[i] = price[i] - s / 2
            ask[i] = price[i] + s / 2
        is_anom[i] = 1

    # --- optional whole-session flash event -------------------------------- #
    if make_flash:
        c = rng.integers(int(0.3 * n), int(0.7 * n))      # crash centre
        w = rng.integers(8, 20)                           # crash width
        lo, hi = max(0, c - w), min(n, c + 3 * w)
        depth = rng.uniform(0.03, 0.06)
        shape = -depth * np.exp(-((np.arange(lo, hi) - c) ** 2) / (2 * (w ** 2)))
        price[lo:hi] *= (1 + shape)
        volume[lo:hi] *= rng.uniform(4, 9)
        bid[lo:hi] = price[lo:hi] * (1 - spread_bps[lo:hi] * 3 / 1e4)
        ask[lo:hi] = price[lo:hi] * (1 + spread_bps[lo:hi] * 3 / 1e4)
        ofi[lo:hi] = -np.abs(ofi[lo:hi])
        is_anom[lo:hi] = 1

    ts = pd.date_range(
        start=pd.Timestamp("2026-01-01 09:15") + pd.Timedelta(days=day_idx),
        periods=n, freq="15s",
    )
    return pd.DataFrame({
        "timestamp": ts,
        "symbol": symbol,
        "day": day_idx,
        "price": np.round(price, 2),
        "bid": np.round(bid, 2),
        "ask": np.round(ask, 2),
        "volume": np.round(volume).astype(int),
        "ofi": np.round(ofi, 4),
        "is_anomaly": is_anom,
    })


def generate_tick_data(save=True) -> pd.DataFrame:
    """Full multi-day, multi-symbol tick panel."""
    rng = np.random.default_rng(CONFIG.seed)
    flash_days = set(rng.choice(
        np.arange(CONFIG.n_days),
        size=min(CONFIG.flash_crash_sessions, CONFIG.n_days),
        replace=False,
    ).tolist())

    frames = []
    for symbol, open_px, base_vol in CONFIG.tickers:
        px = open_px
        for d in range(CONFIG.n_days):
            make_flash = (d in flash_days) and (rng.random() < 0.6)
            sess = _simulate_session(rng, symbol, px, base_vol, d, make_flash)
            px = float(sess["price"].iloc[-1])          # carry close -> next open
            frames.append(sess)

    df = pd.concat(frames, ignore_index=True)
    if save:
        path = os.path.join(DATA_DIR, "hf_ticks.csv")
        df.to_csv(path, index=False)
        print(f"[data] tick panel: {len(df):,} rows across "
              f"{len(CONFIG.tickers)} symbols x {CONFIG.n_days} days -> {path}")
    return df


# --------------------------------------------------------------------------- #
#  2.  Corporate-event text corpus
# --------------------------------------------------------------------------- #
_TEMPLATES = {
    "ROUTINE": [
        "{co} files quarterly compliance report with the exchange",
        "{co} board to meet for routine agenda next week",
        "{co} announces record date for scheduled general meeting",
        "{co} updates investor presentation on its website",
        "{co} intimates exchange of analyst call schedule",
    ],
    "EARNINGS_BEAT": [
        "{co} q{q} profit jumps {n} percent beating street estimates",
        "{co} posts better than expected quarterly revenue growth",
        "{co} margins expand as {co} tops analyst forecasts",
        "{co} reports strong {q}q earnings surprise on higher volumes",
        "{co} raises guidance after upbeat quarterly numbers",
    ],
    "EARNINGS_MISS": [
        "{co} q{q} profit falls {n} percent missing estimates",
        "{co} disappoints as quarterly revenue lags expectations",
        "{co} shares slip after weak earnings and soft guidance",
        "{co} reports margin squeeze and lower than expected profit",
        "{co} cuts outlook following disappointing quarterly results",
    ],
    "MNA": [
        "{co} to acquire rival firm in {n} billion rupee deal",
        "{co} announces merger with {co2} to expand footprint",
        "{co} board approves acquisition of digital lending startup",
        "{co} in talks to buy majority stake in fintech venture",
        "{co} completes takeover of regional banking unit",
    ],
    "MGMT_EXIT": [
        "{co} chief executive resigns with immediate effect",
        "{co} cfo steps down citing personal reasons",
        "{co} managing director quits amid boardroom rift",
        "{co} independent director resigns from the board",
        "{co} promoter to exit executive role after {n} years",
    ],
    "REGULATORY": [
        "sebi penalises {co} for disclosure lapses",
        "rbi imposes monetary penalty on {co} over compliance gaps",
        "{co} receives show cause notice from market regulator",
        "exchange seeks clarification from {co} on price movement",
        "{co} under regulatory lens for related party transactions",
    ],
    "FRAUD_PROBE": [
        "auditor flags accounting irregularities at {co}",
        "{co} shares crash as fraud probe widens",
        "investigators raid {co} offices in alleged fund diversion case",
        "{co} promoter booked for financial misstatement and forgery",
        "forensic audit uncovers suspicious transactions at {co}",
    ],
}

_COMPANIES = ["the company", "the lender", "the firm", "the group", "the bank",
              "reliance", "tcs", "hdfc bank", "infosys", "icici bank",
              "the nbfc", "the issuer", "the conglomerate"]

# Shared boilerplate that appears across every class -> lexical overlap that
# makes the classes non-trivially separable (as in real newswire text).
_FILLERS = ["in an exchange filing", "according to sources", "the stock reacted",
            "analysts said", "as per the intimation", "in early trade",
            "amid heavy volumes", "", "", ""]

# Genuinely ambiguous headlines that sit on a class boundary.  Each is given a
# RANDOM label from its two plausible classes, creating irreducible (Bayes)
# error so the model cannot reach a trivial 100% accuracy - as in real newswire.
_HARD = [
    ("{co} shares slide after surprise announcement from management",
        ["EARNINGS_MISS", "MGMT_EXIT"]),
    ("{co} under scrutiny following unusual price movement",
        ["REGULATORY", "FRAUD_PROBE"]),
    ("{co} confirms major reshuffle and strategic overhaul",
        ["MGMT_EXIT", "MNA"]),
    ("{co} responds to speculation over its books and filings",
        ["FRAUD_PROBE", "REGULATORY"]),
    ("{co} clarifies report on possible transaction talks",
        ["MNA", "EARNINGS_BEAT"]),
    ("{co} issues statement on recent developments at the firm",
        ["ROUTINE", "REGULATORY"]),
]


def _corrupt(text, rng):
    """Light token-level noise: random drop / duplicate to blur the classes."""
    toks = text.split()
    if len(toks) > 6 and rng.random() < 0.30:        # drop a token
        del toks[rng.integers(0, len(toks))]
    if rng.random() < 0.20:                          # duplicate a token
        j = rng.integers(0, len(toks)); toks.insert(j, toks[j])
    return " ".join(toks)


def generate_event_corpus(n_per_class=260, save=True) -> pd.DataFrame:
    """Balanced synthetic corpus of corporate-announcement headlines."""
    rng = np.random.default_rng(CONFIG.seed + 7)
    rows = []
    for label in EVENT_LABELS:
        for _ in range(n_per_class):
            # 12% of samples drawn from the hard, boundary-case pool; these get
            # a randomly chosen label from their two plausible classes.
            if rng.random() < 0.12:
                tmpl, lbl_opts = _HARD[rng.integers(0, len(_HARD))]
                lbl = str(rng.choice(lbl_opts))
            else:
                tmpl, lbl = rng.choice(_TEMPLATES[label]), label
            text = tmpl.format(
                co=rng.choice(_COMPANIES),
                co2=rng.choice(_COMPANIES),
                q=rng.integers(1, 5),
                n=rng.integers(3, 40),
            )
            filler = rng.choice(_FILLERS)
            if filler:
                text = f"{text} {filler}"
            text = _corrupt(text, rng)
            rows.append({"text": text, "label": lbl,
                         "label_id": EVENT_LABELS.index(lbl)})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=CONFIG.seed).reset_index(drop=True)
    if save:
        path = os.path.join(DATA_DIR, "corporate_events.csv")
        df.to_csv(path, index=False)
        print(f"[data] event corpus: {len(df):,} headlines x "
              f"{len(EVENT_LABELS)} classes -> {path}")
    return df


# --------------------------------------------------------------------------- #
#  Optional: real NSE prices (needs internet + yfinance)
# --------------------------------------------------------------------------- #
def fetch_real_prices(symbols=("RELIANCE.NS", "TCS.NS"), period="6mo"):
    """Best-effort real-data hook; silently no-ops if yfinance is unavailable."""
    try:
        import yfinance as yf
    except Exception:
        print("[data] yfinance not installed - skipping real-price fetch.")
        return None
    data = yf.download(list(symbols), period=period, interval="1d", progress=False)
    path = os.path.join(DATA_DIR, "nse_real_daily.csv")
    data.to_csv(path)
    print(f"[data] real NSE daily prices -> {path}")
    return data


if __name__ == "__main__":
    generate_tick_data()
    generate_event_corpus()
