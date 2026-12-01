"""
event_corpus_v2.py
==================
A broader headline corpus for the *live* headline classifier, plus a small
HELD-OUT set of hand-written headlines that share no template with training.

Why this exists
---------------
The original corpus (data_generation.py) has only 35 templates, so the micro LM
learns template phrases, not event semantics: "SEBI imposes penalty on HDFC
Bank" is classified EARNINGS_BEAT because "imposes penalty" never appears in
training (the RBI template says "imposes monetary penalty").  A panelist typing
a free-form headline would hit exactly that failure.

This file widens the phrasing (verbs, synonyms, company names) and provides
`HELD_OUT`, a paraphrase test set used ONLY for evaluation, so we can report an
honest out-of-template number next to the in-template one.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from config import CONFIG, EVENT_LABELS

COMPANIES = [
    "hdfc bank", "icici bank", "infosys", "tcs", "reliance", "reliance industries",
    "sbi", "axis bank", "wipro", "kotak bank", "bajaj finance", "tata motors",
    "hcl tech", "larsen and toubro", "itc", "maruti suzuki", "adani ports",
    "the company", "the lender", "the firm", "the group", "the bank", "the nbfc",
    "the issuer", "the conglomerate",
]

TRAIN_TEMPLATES = {
    "ROUTINE": [
        "{co} files quarterly compliance report with the exchange",
        "{co} announces date of annual general meeting",
        "{co} schedules board meeting to consider routine business",
        "{co} informs exchange about analyst and investor meet",
        "{co} submits shareholding pattern for the quarter",
        "{co} declares record date for dividend payment",
        "{co} publishes newspaper notice for postal ballot",
        "{co} updates investor presentation on its website",
        "{co} intimates exchange of change in registrar address",
        "{co} announces closure of trading window",
        "{co} releases sustainability report for the year",
        "{co} to hold earnings call on thursday",
        "{co} announces final dividend of {n} rupees per share",
        "{co} reappoints statutory auditor for next term",
    ],
    "EARNINGS_BEAT": [
        "{co} q{q} profit jumps {n} percent beating street estimates",
        "{co} posts better than expected quarterly revenue growth",
        "{co} net profit rises {n} percent ahead of expectations",
        "{co} reports record quarterly profit on strong demand",
        "{co} raises full year guidance after strong results",
        "{co} margins expand as earnings top analyst forecasts",
        "{co} q{q} earnings surprise to the upside on loan growth",
        "{co} reports upbeat results with profit above estimates",
        "{co} shares rally after robust quarterly earnings",
        "{co} beats profit estimates as revenue climbs {n} percent",
        "{co} delivers stellar quarter with record revenue",
        "{co} reports strong earnings and lifts outlook",
        "{co} quarterly profit surges past forecasts",
    ],
    "EARNINGS_MISS": [
        "{co} q{q} profit falls {n} percent missing estimates",
        "{co} disappoints as quarterly revenue lags expectations",
        "{co} shares slip after weak earnings and soft guidance",
        "{co} reports lower than expected quarterly profit",
        "{co} cuts outlook after disappointing quarterly results",
        "{co} net profit declines {n} percent below street estimates",
        "{co} shares tumble after weak quarterly results",
        "{co} posts earnings miss as margins shrink",
        "{co} reports profit decline and lowers full year guidance",
        "{co} revenue falls short of analyst forecasts",
        "{co} slumps on poor quarterly numbers and rising provisions",
        "{co} warns of weaker earnings ahead after profit drop",
        "{co} reports quarterly loss against expectations of profit",
    ],
    "MNA": [
        "{co} to acquire rival firm in {n} billion rupee deal",
        "{co} announces merger with {co2} to expand footprint",
        "{co} board approves acquisition of digital lending startup",
        "{co} in talks to buy majority stake in fintech venture",
        "{co} completes takeover of regional unit",
        "{co} agrees to buy stake in {co2} for {n} billion rupees",
        "{co} and {co2} announce merger plan",
        "{co} makes open offer to acquire additional shares",
        "{co} signs binding agreement to take over insurance business",
        "{co} to divest non core subsidiary in {n} billion rupee sale",
        "{co} board clears amalgamation scheme with {co2}",
        "{co} bids for controlling stake in {co2}",
        "{co} exploring sale of business unit to private equity buyer",
    ],
    "MGMT_EXIT": [
        "{co} chief executive resigns with immediate effect",
        "{co} cfo steps down citing personal reasons",
        "{co} managing director quits amid boardroom rift",
        "{co} independent director resigns from the board",
        "{co} promoter to exit executive role after {n} years",
        "{co} ceo to step down at end of the term",
        "{co} chairman resigns suddenly",
        "{co} announces departure of chief risk officer",
        "{co} company secretary and compliance officer resigns",
        "{co} top management exits as senior executive quits",
        "{co} cto leaves the company after {n} years",
        "{co} board accepts resignation of whole time director",
        "{co} chief financial officer to retire next month",
    ],
    "REGULATORY": [
        "sebi penalises {co} for disclosure lapses",
        "rbi imposes monetary penalty on {co} over compliance gaps",
        "{co} receives show cause notice from market regulator",
        "exchange seeks clarification from {co} on price movement",
        "{co} under regulatory lens for related party transactions",
        "rbi restricts {co} from onboarding new customers",
        "sebi fines {co} for violating listing norms",
        "regulator slaps penalty on {co} for kyc violations",
        "{co} gets notice from sebi over insider trading norms",
        "rbi bars {co} from issuing new credit cards",
        "{co} faces regulatory action over breach of norms",
        "sebi bans {co} from accessing capital markets for a year",
        "{co} fined {n} crore by regulator for reporting violations",
        "tax department issues notice to {co} over assessment",
    ],
    "FRAUD_PROBE": [
        "auditor flags accounting irregularities at {co}",
        "{co} shares crash as fraud probe widens",
        "investigators raid {co} offices in alleged fund diversion case",
        "{co} promoter booked for financial misstatement and forgery",
        "forensic audit uncovers suspicious transactions at {co}",
        "{co} accused of siphoning funds in alleged scam",
        "enforcement agency opens money laundering probe against {co}",
        "whistleblower alleges accounting fraud at {co}",
        "{co} auditor resigns citing inability to verify accounts",
        "{co} cbi registers case over alleged loan fraud",
        "short seller alleges {co} inflated its revenues",
        "{co} faces investigation for cooking the books",
        "serious fraud investigation office summons {co} directors",
    ],
}

FILLERS = ["", "", "", " according to sources", " in an exchange filing",
           " in early trade", " analysts said", " as per the intimation",
           " amid heavy volumes", " on monday", " says report"]


# --------------------------------------------------------------------------- #
#  HELD-OUT paraphrases: evaluation only, never used for training.
#  Written independently of the templates above (different verbs/structure,
#  some company names never seen in training).
# --------------------------------------------------------------------------- #
HELD_OUT = {
    "ROUTINE": [
        "SBI to publish results of postal ballot on friday",
        "Wipro sends notice of upcoming shareholders meeting",
        "Bajaj Finance informs bourses about a conference call with investors",
        "Axis Bank lists new series of non convertible debentures",
        "ITC announces book closure for dividend",
        "Zomato shares details of its annual report with stock exchanges",
        "Maruti Suzuki files disclosure on change in registered office",
        "Paytm will hold an investor day in the city next month",
    ],
    "EARNINGS_BEAT": [
        "TCS clocks highest ever quarterly profit, topping estimates",
        "Infosys lifts revenue forecast as deal wins surge",
        "ICICI Bank earnings come in well above Street expectations",
        "HDFC Bank reports bumper quarter with profit up 18 percent",
        "Sun Pharma outperforms forecasts on strong US sales",
        "Reliance quarterly earnings beat analyst consensus comfortably",
        "Kotak Bank bottom line grows faster than anticipated",
        "Tata Motors profit surprises positively on luxury car demand",
    ],
    "EARNINGS_MISS": [
        "Wipro profit comes in below analyst expectations",
        "HDFC Bank shares drop as earnings disappoint the Street",
        "Infosys trims revenue guidance on weak client spending",
        "Ola Electric posts wider than expected quarterly loss",
        "ICICI Bank net income falls short of consensus",
        "TCS quarterly numbers underwhelm, margins contract",
        "Reliance profit slumps as refining margins weaken",
        "Vedanta earnings miss estimates on lower commodity prices",
    ],
    "MNA": [
        "Reliance set to buy controlling interest in media company",
        "HDFC Bank and a smaller lender agree to combine operations",
        "Infosys acquires european consulting firm for 500 million dollars",
        "Tata group in advanced talks to purchase electronics maker",
        "ICICI Bank approves plan to absorb its subsidiary",
        "TCS signs deal to take over analytics startup",
        "Axis Bank weighs offer for rival insurer's stake",
        "Adani Ports completes purchase of overseas terminal operator",
    ],
    "MGMT_EXIT": [
        "Infosys CEO resigns",
        "HDFC Bank's managing director to leave post ahead of schedule",
        "Yes Bank chief financial officer quits with immediate effect",
        "TCS head of human resources steps down",
        "ICICI Bank director tenders resignation to board",
        "Reliance chief operating officer moves on after a decade",
        "Wipro chairman announces he will retire",
        "Paytm group president exits the company",
    ],
    "REGULATORY": [
        "SEBI imposes penalty on HDFC Bank",
        "RBI fines ICICI Bank for violations of lending rules",
        "Market regulator issues notice to Infosys over delayed disclosures",
        "SEBI orders probe into trading in shares of Reliance ahead of announcement",
        "Central bank puts business restrictions on Kotak Bank's digital channels",
        "Regulator raps Axis Bank for breach of norms",
        "Stock exchange asks TCS to explain sharp jump in share price",
        "SEBI bars Wipro insiders from trading for six months",
    ],
    "FRAUD_PROBE": [
        "Forensic report finds fund diversion at a mid sized lender",
        "ED searches offices of finance company in alleged money laundering case",
        "Auditors raise red flags over doubtful related party loans at the company",
        "Police book promoters of NBFC for cheating depositors",
        "Short seller report alleges accounting manipulation at the conglomerate",
        "Probe agency alleges misappropriation of funds at the bank",
        "Company's books under scanner as auditors find fake invoices",
        "Investigators trace siphoned money through shell companies linked to the firm",
    ],
}


def _render(rng, label):
    tmpl = TRAIN_TEMPLATES[label][rng.integers(0, len(TRAIN_TEMPLATES[label]))]
    text = tmpl.format(
        co=COMPANIES[rng.integers(0, len(COMPANIES))],
        co2=COMPANIES[rng.integers(0, len(COMPANIES))],
        q=int(rng.integers(1, 5)), n=int(rng.integers(3, 40)))
    return text + FILLERS[rng.integers(0, len(FILLERS))]


def generate_v2(n_per_class=420, seed=None) -> pd.DataFrame:
    """Clean (no label noise) broad-phrasing corpus used to augment training."""
    rng = np.random.default_rng((seed if seed is not None else CONFIG.seed) + 31)
    rows = []
    for label in EVENT_LABELS:
        for _ in range(n_per_class):
            rows.append({"text": _render(rng, label), "label": label,
                         "label_id": EVENT_LABELS.index(label)})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=CONFIG.seed).reset_index(drop=True)


def held_out_df() -> pd.DataFrame:
    rows = [{"text": t, "label": lab, "label_id": EVENT_LABELS.index(lab)}
            for lab, items in HELD_OUT.items() for t in items]
    return pd.DataFrame(rows)
