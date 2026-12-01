"""
config.py
=========
Central configuration for the RiskAgent-Stock system.

All tunable knobs (paths, random seeds, market-simulation parameters, model
hyper-parameters and risk thresholds) live here so that the rest of the code
base never hard-codes a magic number.  A single `CONFIG` object is imported
everywhere else.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


# --------------------------------------------------------------------------- #
#  Filesystem layout
# --------------------------------------------------------------------------- #
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")

for _d in (DATA_DIR, OUTPUT_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)


# --------------------------------------------------------------------------- #
#  Global configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    # Reproducibility ------------------------------------------------------- #
    seed: int = 42

    # Universe of NSE instruments we simulate ------------------------------- #
    # (symbol, opening_price_INR, baseline_daily_volatility)
    tickers: List[tuple] = field(default_factory=lambda: [
        ("RELIANCE", 2850.0, 0.018),
        ("TCS",      3900.0, 0.014),
        ("HDFCBANK", 1680.0, 0.016),
        ("INFY",     1550.0, 0.017),
        ("ICICIBANK",1120.0, 0.019),
    ])

    # High-frequency tick simulation --------------------------------------- #
    trading_minutes: int = 375          # NSE: 09:15 -> 15:30  = 375 minutes
    ticks_per_minute: int = 4           # one tick every 15 seconds
    n_days: int = 20                    # number of trading sessions to simulate

    # Anomaly injection ----------------------------------------------------- #
    anomaly_rate: float = 0.012         # fraction of ticks that are anomalous
    flash_crash_sessions: int = 2       # sessions that contain a flash event

    # LSTM auto-encoder (time-series anomaly model) ------------------------- #
    seq_len: int = 30                   # look-back window (ticks)
    ae_latent_dim: int = 24
    ae_epochs: int = 20                 # TF epochs (sklearn uses 5x internally)
    ae_batch: int = 128
    ae_threshold_sigma: float = 2.0     # anomaly if error > mean + k*sigma
    ae_contamination: float = 0.035     # expected anomaly budget for threshold

    # Micro language model (corporate-event classifier) -------------------- #
    vocab_size: int = 4000
    max_len: int = 24
    embed_dim: int = 32
    lm_units: int = 48
    lm_epochs: int = 12
    lm_batch: int = 32

    # Risk fusion weights (Data->Feature->Liquidity->Anomaly->Event) -------- #
    w_price_anomaly: float = 0.35
    w_liquidity:     float = 0.25
    w_event:         float = 0.30
    w_volatility:    float = 0.10
    risk_alert_threshold: float = 0.60  # composite score that triggers an ALERT


CONFIG = Config()


# Convenience ---------------------------------------------------------------- #
def ticks_per_day() -> int:
    return CONFIG.trading_minutes * CONFIG.ticks_per_minute


EVENT_LABELS = [
    "ROUTINE",        # 0  - business-as-usual filing
    "EARNINGS_BEAT",  # 1  - positive surprise
    "EARNINGS_MISS",  # 2  - negative surprise
    "MNA",            # 3  - merger / acquisition
    "MGMT_EXIT",      # 4  - CxO / board resignation
    "REGULATORY",     # 5  - SEBI / RBI action, penalty
    "FRAUD_PROBE",    # 6  - fraud / accounting probe
]

# Each event type carries an intrinsic risk weight in [0, 1].
EVENT_RISK = {
    "ROUTINE":       0.05,
    "EARNINGS_BEAT": 0.20,
    "EARNINGS_MISS": 0.55,
    "MNA":           0.60,
    "MGMT_EXIT":     0.70,
    "REGULATORY":    0.80,
    "FRAUD_PROBE":   0.95,
}
