/* build_report.js — generates the RiskAgent-Stock final-year project report (.docx) */
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
  PageBreak, TableOfContents, Header, Footer, PageNumber, LevelFormat,
} = require("docx");

const FIG = path.join(__dirname, "..", "outputs", "figures");
const DIA = path.join(__dirname, "..", "diagrams");

const INK = "1F2A37", ACCENT = "2563EB", MUTED = "6B7280", LINE = "D1D5DB";

// ---- helpers -------------------------------------------------------------- //
function img(file, dir, targetW, ratio) {
  const data = fs.readFileSync(path.join(dir, file));
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 60 },
    children: [new ImageRun({
      type: "png", data,
      transformation: { width: targetW, height: Math.round(targetW * ratio) },
    })],
  });
}
function caption(txt) {
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 220 },
    children: [new TextRun({ text: txt, italics: true, size: 17, color: MUTED })],
  });
}
function h1(txt) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 320, after: 160 },
    children: [new TextRun({ text: txt, bold: true, color: INK })] });
}
function h2(txt) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120 },
    children: [new TextRun({ text: txt, bold: true, color: INK })] });
}
function h3(txt) {
  return new Paragraph({ heading: HeadingLevel.HEADING_3, spacing: { before: 180, after: 100 },
    children: [new TextRun({ text: txt, bold: true, color: "374151" })] });
}
function p(txt, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { after: opts.after ?? 140, line: 276 },
    children: Array.isArray(txt) ? txt
      : [new TextRun({ text: txt, size: 22, color: "111827" })],
  });
}
function bullet(txt, lvl = 0) {
  return new Paragraph({
    numbering: { reference: "bullets", level: lvl },
    spacing: { after: 70, line: 264 },
    children: Array.isArray(txt) ? txt : [new TextRun({ text: txt, size: 22 })],
  });
}
function num(txt, lvl = 0) {
  return new Paragraph({
    numbering: { reference: "nums", level: lvl }, spacing: { after: 70, line: 264 },
    children: Array.isArray(txt) ? txt : [new TextRun({ text: txt, size: 22 })],
  });
}
function b(t) { return new TextRun({ text: t, bold: true, size: 22, color: INK }); }
function t(t_) { return new TextRun({ text: t_, size: 22, color: "111827" }); }
function code(txt) {
  return new Paragraph({
    spacing: { after: 20 }, shading: { type: ShadingType.CLEAR, fill: "F3F4F6" },
    children: [new TextRun({ text: txt, font: "Consolas", size: 17, color: "1F2937" })],
  });
}

// ---- generic data table --------------------------------------------------- //
function dataTable(headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const headerRow = new TableRow({
    tableHeader: true,
    children: headers.map((htext, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: ACCENT },
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      children: [new Paragraph({ children: [new TextRun({ text: htext, bold: true, color: "FFFFFF", size: 18 })] })],
    })),
  });
  const bodyRows = rows.map((r, ri) => new TableRow({
    children: r.map((cell, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: ri % 2 ? "F9FAFB" : "FFFFFF" },
      margins: { top: 36, bottom: 36, left: 80, right: 80 },
      children: [new Paragraph({ children: [new TextRun({ text: String(cell), size: 18,
        bold: i === 0, color: "111827" })] })],
    })),
  }));
  return new Table({
    columnWidths: widths, width: { size: total, type: WidthType.DXA },
    rows: [headerRow, ...bodyRows],
    borders: {
      top: { style: BorderStyle.SINGLE, size: 2, color: LINE },
      bottom: { style: BorderStyle.SINGLE, size: 2, color: LINE },
      left: { style: BorderStyle.SINGLE, size: 2, color: LINE },
      right: { style: BorderStyle.SINGLE, size: 2, color: LINE },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 1, color: LINE },
      insideVertical: { style: BorderStyle.SINGLE, size: 1, color: LINE },
    },
  });
}
function spacer(after = 140) { return new Paragraph({ spacing: { after }, children: [] }); }
function centerLine(text, size, bold, color, after = 40) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after },
    children: [new TextRun({ text, size, bold: !!bold, color: color || INK })] });
}

// ========================================================================== //
//  TITLE PAGE
// ========================================================================== //
const titlePage = [
  spacer(200),
  centerLine("[ UNIVERSITY / COLLEGE NAME ]", 28, true, INK, 40),
  centerLine("[ Department of Computer Engineering / Information Technology ]", 20, false, MUTED, 300),
  centerLine("A PROJECT REPORT ON", 22, true, MUTED, 220),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
    children: [new TextRun({ text:
      "Development of a Micro Language Model for Banking, FinTech & Indian Stock Exchanges using the TensorFlow Framework",
      bold: true, size: 30, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 },
    children: [new TextRun({ text:
      "RiskAgent-Stock — A Real-Time Multi-Agent System for High-Frequency Liquidity Logistics and Corporate-Event Anomaly Detection",
      italics: true, size: 22, color: INK })] }),
  centerLine("Submitted in partial fulfilment of the requirements for the degree of", 18, false, MUTED, 60),
  centerLine("BACHELOR OF ENGINEERING / TECHNOLOGY", 20, true, INK, 300),
  centerLine("Submitted by", 18, false, MUTED, 80),
  centerLine("[ STUDENT NAME 1 ]   ( [ Roll No. ] )", 20, true, INK, 30),
  centerLine("[ STUDENT NAME 2 ]   ( [ Roll No. ] )", 20, true, INK, 30),
  centerLine("[ STUDENT NAME 3 ]   ( [ Roll No. ] )", 20, true, INK, 300),
  centerLine("Under the guidance of", 18, false, MUTED, 80),
  centerLine("[ GUIDE NAME & DESIGNATION ]", 20, true, INK, 300),
  centerLine("Academic Year 2026 – 2027", 20, true, MUTED, 40),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CERTIFICATE / DECLARATION / ACKNOWLEDGEMENT
// ========================================================================== //
const certificate = [
  h1("Certificate"),
  p([t("This is to certify that the project report entitled "),
     b("“RiskAgent-Stock — A Real-Time Multi-Agent System for High-Frequency Liquidity Logistics and Corporate-Event Anomaly Detection,” "),
     t("submitted by [ STUDENT NAME 1 ], [ STUDENT NAME 2 ] and [ STUDENT NAME 3 ], is a record of bona fide work carried out by them under my supervision and guidance, in partial fulfilment of the requirements for the award of the degree of Bachelor of Engineering / Technology in [ Department ] during the academic year 2026–2027.")]),
  p("To the best of my knowledge, the work reported herein does not form part of any other report or dissertation on the basis of which a degree or award was conferred on an earlier occasion."),
  spacer(600),
  new Table({
    columnWidths: [4500, 4500], width: { size: 9000, type: WidthType.DXA },
    borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE },
      left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE },
      insideHorizontal: { style: BorderStyle.NONE }, insideVertical: { style: BorderStyle.NONE } },
    rows: [new TableRow({ children: [
      new TableCell({ width: { size: 4500, type: WidthType.DXA }, children: [
        centerLine("__________________________", 20, false, INK, 20),
        centerLine("[ GUIDE NAME ]", 20, true, INK, 10),
        centerLine("Project Guide", 18, false, MUTED, 10)] }),
      new TableCell({ width: { size: 4500, type: WidthType.DXA }, children: [
        centerLine("__________________________", 20, false, INK, 20),
        centerLine("[ HOD NAME ]", 20, true, INK, 10),
        centerLine("Head of Department", 18, false, MUTED, 10)] }),
    ] })],
  }),
  spacer(300),
  centerLine("__________________________", 20, false, INK, 20),
  centerLine("[ EXTERNAL EXAMINER ]", 20, true, INK, 10),
  centerLine("External Examiner", 18, false, MUTED, 10),
  new Paragraph({ children: [new PageBreak()] }),

  h1("Declaration"),
  p("We hereby declare that the project work entitled “RiskAgent-Stock” submitted to [ University / College Name ] is a record of original work done by us. The content presented in this report has not been submitted, in part or in full, for the award of any other degree or diploma. All sources of information and material used have been duly acknowledged in the references."),
  spacer(500),
  centerLine("[ STUDENT NAME 1 ] · [ STUDENT NAME 2 ] · [ STUDENT NAME 3 ]", 18, true, INK, 10),
  centerLine("Place: [ City ]        Date: ______________", 18, false, MUTED, 10),
  new Paragraph({ children: [new PageBreak()] }),

  h1("Acknowledgement"),
  p("We take this opportunity to express our sincere gratitude to our project guide, [ GUIDE NAME ], for their invaluable guidance, constant encouragement and insightful feedback throughout the course of this project. Their expertise in machine learning and financial systems shaped both the direction and the rigour of this work."),
  p("We are thankful to [ HOD NAME ], Head of the Department of [ Department ], and to the entire faculty for providing the resources and a conducive environment that made this project possible. Finally, we thank our families and friends for their unwavering support."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  ABSTRACT
// ========================================================================== //
const abstract = [
  h1("Abstract"),
  p("Indian equity markets generate millions of high-frequency observations every trading session, and risk now originates from two very different sources: fast, micro-structural dislocations in price, volume and liquidity, and slower, narrative-driven shocks arising from corporate announcements such as earnings surprises, management exits, regulatory action and fraud probes. Conventional monitoring systems treat these in isolation and rely on static statistical rules that neither learn normal market behaviour nor understand the text of corporate disclosures."),
  p("This project presents RiskAgent-Stock, a real-time, multi-agent risk-intelligence system built on the TensorFlow framework for the banking, FinTech and Indian stock-exchange domain. The system is organised as six cooperating agents that communicate through a shared blackboard and an auditable message bus: a Data-Ingestion agent, a Feature-Engineering agent, a Liquidity-Logistics agent, a price/volume Anomaly-Detection agent powered by an LSTM auto-encoder, a Corporate-Event agent powered by a compact (“micro”) language model, and a Risk-Orchestrator that fuses every signal into a single composite risk score at tick resolution."),
  p([t("On a reproducible benchmark of 150,000 high-frequency ticks across five NSE equities and a corpus of 1,820 corporate-announcement headlines, the unsupervised anomaly detector achieves an ROC-AUC of "),
     b("0.86"), t(", and the micro language model classifies corporate events into seven categories at "),
     b("94.8% accuracy (macro-F1 0.95)"), t(". The fused system raises "), b("1,080"),
     t(" context-aware risk alerts and detects corporate-event-driven regimes that a price-only baseline structurally cannot. The result is an explainable, low-latency and framework-native blueprint for next-generation market-surveillance and risk-management platforms.")]),
  p([b("Keywords: "), t("Multi-agent systems, LSTM auto-encoder, anomaly detection, micro language model, financial NLP, high-frequency data, liquidity risk, TensorFlow, NSE, market surveillance.")]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  TOC + LIST OF FIGURES
// ========================================================================== //
const toc = [
  h1("Table of Contents"),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-3" }),
  new Paragraph({ children: [new PageBreak()] }),
  h1("List of Figures"),
  ...[
    "Fig 4.1  System architecture of RiskAgent-Stock",
    "Fig 4.2  Multi-agent blackboard workflow",
    "Fig 4.3  End-to-end data-flow pipeline",
    "Fig 4.4  LSTM auto-encoder model architecture",
    "Fig 4.5  Corporate-event micro language model architecture",
    "Fig 6.1  Detected anomalies on a sample NSE session",
    "Fig 6.2  LSTM auto-encoder reconstruction-loss curve",
    "Fig 6.3  Reconstruction-error distribution and threshold",
    "Fig 6.4  Anomaly-detector ROC curve",
    "Fig 6.5  Micro language model training curve",
    "Fig 6.6  Event-classifier confusion matrix",
    "Fig 6.7  Fused composite-risk timeline",
    "Fig 6.8  Signal contribution to composite risk",
    "Fig 6.9  Impact analysis — baseline vs multi-agent system",
    "Fig 6.10 Per-agent processing latency",
  ].map(s => new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: s, size: 20, color: "111827" })] })),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CHAPTER 1 — INTRODUCTION
// ========================================================================== //
const ch1 = [
  h1("1. Introduction"),
  h2("1.1 Background"),
  p("The Indian capital market, anchored by the National Stock Exchange (NSE) and the Bombay Stock Exchange (BSE), is among the most active in the world by number of transactions. Electronic order books update several times per second, and modern FinTech and banking institutions are expected to monitor these feeds continuously for operational, market and compliance risk. At the same time, a large share of sharp price moves is triggered not by the order book itself but by corporate events — quarterly results, mergers and acquisitions, management changes, regulatory penalties and fraud investigations — which arrive as unstructured text on newswires and exchange filings."),
  p("A modern risk-monitoring platform therefore has to reason over two fundamentally different data modalities simultaneously: streaming numerical market micro-structure, and natural-language corporate disclosures. Traditional surveillance tools address only the first, and usually with fixed statistical thresholds that do not adapt to changing market regimes and cannot interpret text."),
  h2("1.2 Problem Statement"),
  p("Existing market-surveillance systems suffer from three limitations. First, they rely on static, univariate rules (for example, a fixed percentage price-move or a 3-sigma return filter) that produce excessive false alarms in volatile regimes and miss subtle multivariate anomalies involving volume, spread and order-flow imbalance together. Second, they are blind to the textual corporate-event stream, so narrative-driven risk is detected only after it has already moved the price. Third, they are typically monolithic, making them hard to extend, audit or explain."),
  p("There is a clear need for an adaptive, explainable system that (a) learns the normal behaviour of the market in an unsupervised manner, (b) understands the semantics of corporate announcements through a language model, and (c) fuses both into a single, interpretable risk signal in near real time."),
  h2("1.3 Objectives"),
  num("To design a modular multi-agent architecture that separates data ingestion, feature engineering, liquidity analysis, anomaly detection, corporate-event understanding and risk fusion into independent, cooperating agents."),
  num("To develop, using the TensorFlow framework, an LSTM auto-encoder that detects price/volume/liquidity anomalies in high-frequency NSE data without supervised labels."),
  num("To develop a compact (“micro”) language model in TensorFlow that classifies corporate-announcement headlines into seven event types and converts them into an intrinsic event-risk score."),
  num("To fuse the heterogeneous agent signals into a single composite risk score and raise explainable, context-aware alerts at tick resolution."),
  num("To evaluate the system quantitatively against a statistical baseline and present an impact analysis with appropriate visualisations."),
  h2("1.4 Scope"),
  p("The project delivers a complete, reproducible, offline-runnable prototype covering five representative NSE equities and a synthetically generated but realistically structured corporate-event corpus. The design, interfaces and models are production-shaped: the synthetic feed can be replaced by a live exchange adapter and the micro language model can be fine-tuned on real newswire text without changing the architecture. Order execution, portfolio optimisation and trade-settlement are explicitly out of scope; the system is a risk-intelligence and surveillance layer, not a trading engine."),
  h2("1.5 Organisation of the Report"),
  p("Chapter 2 reviews related work in anomaly detection, financial NLP and multi-agent systems. Chapter 3 presents the system analysis and requirements. Chapter 4 details the architecture and model design. Chapter 5 describes the methodology and implementation. Chapter 6 reports and discusses the results. Chapter 7 concludes and outlines future work."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CHAPTER 2 — LITERATURE REVIEW
// ========================================================================== //
const ch2 = [
  h1("2. Literature Review"),
  h2("2.1 Anomaly Detection in Financial Time Series"),
  p("Unsupervised anomaly detection on time series is commonly approached with reconstruction-based deep models. Auto-encoders, and in particular recurrent (LSTM) auto-encoders, learn to reconstruct normal temporal patterns; samples that reconstruct poorly are flagged as anomalous. This paradigm is attractive for markets because labelled anomalies are rare and the definition of “normal” drifts over time. Reconstruction-error thresholding using the mean-plus-k-sigma rule, or a contamination quantile, is a standard calibration technique."),
  p("Classical alternatives include statistical control charts, the 3-sigma return rule, isolation forests and one-class SVMs. These are fast and interpretable but univariate or distance-based, and they underperform when anomalies are defined jointly over price, volume, spread and order-flow imbalance — precisely the multivariate setting of market micro-structure."),
  h2("2.2 Liquidity Measurement"),
  p("Market liquidity is quantified through the quoted bid-ask spread, market depth and price-impact measures. The Amihud illiquidity ratio — the average of the absolute return divided by traded value — is a widely used daily and intraday proxy for the price impact of trading a unit of currency. Combining spread, depth and Amihud impact provides a robust, model-free view of execution risk, which this project operationalises as a continuous liquidity-stress score."),
  h2("2.3 Micro / Domain-Specific Language Models"),
  p("While large language models dominate general NLP, a growing body of work shows that compact, domain-specific (“small” or “micro”) language models are preferable for narrow, latency-sensitive tasks: they train quickly, run on commodity CPUs, are easier to audit, and match or exceed large models on in-domain classification. Financial-NLP systems routinely classify headlines and filings into event taxonomies (earnings, M&A, governance, regulatory, litigation). An embedding layer followed by a recurrent encoder (GRU/LSTM) is a well-established, parameter-efficient architecture for short-text classification."),
  h2("2.4 Multi-Agent and Blackboard Architectures"),
  p("The blackboard architecture is a classical AI design in which independent knowledge sources (agents) contribute to a shared data structure rather than calling one another directly. It yields loose coupling, independent testability and an auditable record of how a conclusion was reached — properties that are highly desirable in regulated financial systems. RiskAgent-Stock adopts this pattern, pairing a shared blackboard with an append-only message bus for full auditability."),
  h2("2.5 Research Gap"),
  p("The reviewed literature treats numerical anomaly detection and textual event understanding as separate problems. Few systems fuse an unsupervised market-anomaly model with a language-model-based corporate-event classifier inside a single, explainable, real-time architecture tailored to Indian exchanges. This project addresses that gap."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CHAPTER 3 — SYSTEM ANALYSIS & REQUIREMENTS
// ========================================================================== //
const ch3 = [
  h1("3. System Analysis and Requirements"),
  h2("3.1 Existing System"),
  p("Current surveillance setups in many institutions are rule-based engines that raise alerts when a single variable (price change, traded quantity, or spread) crosses a hand-tuned threshold. They are easy to understand but brittle: thresholds must be re-tuned per instrument and per regime, false-positive rates are high during volatile sessions, and the systems have no awareness of the corporate-news context that frequently explains a move."),
  h2("3.2 Proposed System"),
  p("RiskAgent-Stock replaces the monolithic rule engine with six specialised agents coordinating over a shared blackboard. A learned LSTM auto-encoder models normal multivariate market behaviour; a micro language model interprets the corporate-event stream; and a risk orchestrator fuses all signals into one composite, explainable score. The system is adaptive (it learns from data), multimodal (numbers and text), modular (agents are independent) and auditable (every message is logged)."),
  h2("3.3 Feasibility Study"),
  h3("3.3.1 Technical Feasibility"),
  p("The entire system is implemented in Python using the TensorFlow/Keras, NumPy, pandas, scikit-learn and Matplotlib libraries — all mature, open-source and well-documented. The models are deliberately compact and train in minutes on a standard CPU, so no specialised hardware is required."),
  h3("3.3.2 Economic Feasibility"),
  p("All software is free and open-source, and the prototype runs on commodity hardware, so development and deployment cost is negligible. In production, the only recurring cost would be the market-data subscription, which institutions already hold."),
  h3("3.3.3 Operational Feasibility"),
  p("The modular design means an operations team can extend or replace any single agent (for example, swapping the synthetic feed for a live adapter) without touching the rest of the system. The message log makes the system’s decisions transparent to compliance teams."),
  h2("3.4 Functional Requirements"),
  bullet("Ingest and validate high-frequency market data and a corporate-announcement stream."),
  bullet("Compute micro-structure features and continuous liquidity-stress scores per instrument."),
  bullet("Detect price/volume/liquidity anomalies in an unsupervised manner and calibrate a threshold."),
  bullet("Classify corporate events into seven categories and assign an intrinsic event-risk score."),
  bullet("Fuse all signals into a composite risk score and raise alerts above a configurable threshold."),
  bullet("Persist results, metrics and an auditable message log, and render analytical visualisations."),
  h2("3.5 Non-Functional Requirements"),
  bullet("Performance: process a full multi-session batch in seconds; sub-second per non-model agent."),
  bullet("Explainability: every alert decomposable into its contributing signals."),
  bullet("Reproducibility: deterministic given a fixed random seed."),
  bullet("Extensibility: agents independently replaceable; framework-agnostic model backend."),
  h2("3.6 Hardware and Software Requirements"),
  dataTable(
    ["Component", "Specification"],
    [
      ["Processor", "Intel Core i5 / AMD Ryzen 5 or higher (CPU-only is sufficient)"],
      ["RAM", "8 GB minimum (16 GB recommended)"],
      ["Storage", "2 GB free (datasets, models, figures)"],
      ["Operating System", "Windows 10/11, Linux or macOS"],
      ["Language", "Python 3.10 – 3.12"],
      ["Core Libraries", "TensorFlow 2.x, NumPy, pandas, scikit-learn, Matplotlib"],
      ["GPU (optional)", "Any CUDA GPU accelerates LSTM training but is not required"],
    ],
    [3000, 6000]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CHAPTER 4 — DESIGN & ARCHITECTURE
// ========================================================================== //
const ch4 = [
  h1("4. System Design and Architecture"),
  h2("4.1 Architectural Overview"),
  p("RiskAgent-Stock follows a layered, multi-agent blackboard architecture. Raw market and corporate-event feeds enter through the Data-Ingestion agent; two parallel agents derive numerical features and liquidity metrics; two model agents perform anomaly detection and corporate-event classification; and the Risk-Orchestrator fuses everything into a composite risk signal that drives alerts, a dashboard and an audit log. Figure 4.1 shows the full architecture."),
  img("diagram_architecture.png", DIA, 520, 0.663),
  caption("Fig 4.1 — Layered system architecture of RiskAgent-Stock. Blue: data; teal: analytics; purple: TensorFlow models; red: fusion; green: outputs."),
  h2("4.2 Multi-Agent Coordination"),
  p("Agents never invoke each other directly. Instead, each reads the shared state it requires from the blackboard, writes back its own contribution, and posts a typed message (INFO, SIGNAL or ALERT) onto an append-only message bus. This loose coupling makes every agent independently testable and renders the system’s reasoning fully auditable. Figure 4.2 illustrates the read/write/post interaction pattern."),
  img("diagram_agent_workflow.png", DIA, 540, 0.588),
  caption("Fig 4.2 — Multi-agent blackboard workflow. Agents read from and write to the shared blackboard and post to the message bus; the orchestrator fuses and alerts."),
  h2("4.3 Data-Flow Pipeline"),
  p("The end-to-end flow moves from raw ingestion through validation, feature engineering, model training/scoring and fusion, to the final alert and dashboard outputs, as summarised in Figure 4.3."),
  img("diagram_dataflow.png", DIA, 540, 0.361),
  caption("Fig 4.3 — End-to-end data-flow pipeline, from 150,000 ticks and 1,820 headlines to fused composite risk."),
  h2("4.4 Anomaly Model — LSTM Auto-Encoder"),
  p("The anomaly agent uses a sequence-to-sequence LSTM auto-encoder. An encoder compresses a 30-tick look-back window of five micro-structure features into a low-dimensional latent vector; a decoder reconstructs the window. Because the model is trained to reproduce normal behaviour, anomalous windows reconstruct poorly. The anomaly score is the tail-weighted reconstruction error (mean squared error over the final ticks of the window), which sharpens detection of events occurring at the window’s close. Figure 4.4 shows the layer structure."),
  img("diagram_lstm_ae.png", DIA, 540, 0.466),
  caption("Fig 4.4 — LSTM auto-encoder. Encoder → latent bottleneck → decoder; anomaly = tail reconstruction error against a calibrated threshold."),
  h2("4.5 Corporate-Event Micro Language Model"),
  p("The corporate-event agent hosts a compact language model: an embedding layer maps tokenised headline words to dense vectors, a bidirectional GRU encodes the sequence, and a softmax layer classifies it into one of seven event types. With roughly 0.2 million parameters, the model trains from scratch on a CPU in seconds, embodying the “micro language model” concept — right-sized for a narrow, latency-sensitive financial-NLP task. The predicted class maps to an intrinsic event-risk weight (ROUTINE 0.05 … FRAUD_PROBE 0.95). Figure 4.5 shows the architecture."),
  img("diagram_micro_lm.png", DIA, 540, 0.426),
  caption("Fig 4.5 — Corporate-event micro language model: Embedding → Bi-GRU → Dense → Softmax(7), mapped to an event-risk score."),
  h2("4.6 Risk Fusion Model"),
  p("The orchestrator aligns the heterogeneous signals onto a common tick timeline and computes a weighted composite score:"),
  code("composite = 0.35·anomaly + 0.25·liquidity + 0.30·event + 0.10·volatility"),
  p("A tick is promoted to an ALERT when the composite exceeds 0.60. The weights are configurable and reflect the relative importance each signal carries for market-risk surveillance; the event weight is deliberately high because corporate-event shocks are both high-impact and otherwise invisible to a price-only model."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CHAPTER 5 — METHODOLOGY / IMPLEMENTATION
// ========================================================================== //
const ch5 = [
  h1("5. Methodology and Implementation"),
  h2("5.1 Technology Stack"),
  dataTable(
    ["Layer", "Technology", "Role"],
    [
      ["Modelling", "TensorFlow / Keras 2.x", "LSTM auto-encoder & micro language model"],
      ["Numerics", "NumPy, pandas", "Tick simulation, feature engineering, fusion"],
      ["Classical ML", "scikit-learn", "Metrics, TF-IDF, portable fallback backend"],
      ["Visualisation", "Matplotlib", "Figures, diagrams, dashboards"],
      ["Language", "Python 3.10+", "Entire implementation"],
    ],
    [2200, 3000, 3800]),
  spacer(100),
  h2("5.2 Dataset Construction"),
  p("A reproducible synthetic benchmark is generated so the project runs fully offline. The high-frequency feed simulates five NSE equities (RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK) over 20 trading sessions at a 15-second cadence — 1,500 ticks per symbol-session and 150,000 ticks in total. Each session is an intraday Geometric-Brownian-Motion price path with a volatility smile (elevated at the open and close), volume that co-moves with absolute returns, a stochastic bid-ask spread and an order-flow-imbalance series. Micro-structural anomalies (price spikes, volume bursts and spread blow-outs) and whole-session flash events are injected with ground-truth labels for evaluation."),
  p("The corporate-event corpus contains 1,820 announcement-style headlines balanced across seven classes, generated from class-specific templates and deliberately blurred with shared boilerplate, token-level noise and a pool of genuinely ambiguous, boundary-case headlines so that the classification task is non-trivial and the reported accuracy is realistic. A yfinance hook is provided to substitute real NSE prices when internet access is available."),
  h2("5.3 Feature Engineering"),
  p("The Feature agent computes, per instrument and without cross-instrument leakage, five normalised features: tick-to-tick log return, rolling realised volatility, a rolling volume z-score, the bid-ask spread in basis points, and the order-flow imbalance. All features are z-scored so the auto-encoder sees comparable scales."),
  h2("5.4 Liquidity Logistics"),
  p("The Liquidity agent computes the quoted spread in basis points, the Amihud illiquidity ratio (absolute return per unit traded value) and an inverse depth proxy, then blends them (min-max normalised) and exponentially smooths the result into a continuous liquidity-stress score in [0, 1]. This is the “high-frequency liquidity logistics” component: it flags regimes in which absorbing order flow becomes expensive."),
  h2("5.5 Model Training"),
  h3("5.5.1 Anomaly Auto-Encoder"),
  p("Overlapping 30-tick windows are extracted with a stride of three. The LSTM auto-encoder is trained to reconstruct these windows (input equals target) using the Adam optimiser and mean-squared-error loss. The detection threshold is calibrated as the smaller of the mean-plus-2-sigma reconstruction error and the contamination quantile (top 3.5%), guaranteeing a sensible flagged fraction even under heavy-tailed errors."),
  h3("5.5.2 Micro Language Model"),
  p("Headlines are cleaned, tokenised and padded to 24 tokens. The embedding + bidirectional-GRU + softmax network is trained with the Adam optimiser and sparse categorical cross-entropy loss on an 80/20 stratified train/test split. The predicted class is mapped to its intrinsic event-risk weight."),
  h3("5.5.3 Portable Backend"),
  p("To guarantee that the pipeline runs on any machine, each model is implemented behind a common interface with a TensorFlow primary backend and a scikit-learn fallback (an MLP auto-encoder and a TF-IDF + MLP classifier). The active backend is reported at run time and recorded with the results. On a TensorFlow-enabled machine the recurrent models are used; the interface, metrics and figures are identical either way."),
  h2("5.6 Signal Fusion and Alerting"),
  p("The orchestrator spreads each window’s anomaly score to its anchor tick, aligns the per-tick liquidity and volatility scores, and overlays a time-aligned corporate-event calendar that assigns announcements to specific symbol-days. The four streams are combined using the configured weights and thresholded to raise alerts; the top alerts, the full risk timeline, the event calendar and the message log are persisted to disk."),
  h2("5.7 Project Structure"),
  code("riskagent-stock/"),
  code("├── src/"),
  code("│   ├── config.py            # central configuration"),
  code("│   ├── data_generation.py   # synthetic tick + event data"),
  code("│   ├── models/"),
  code("│   │   ├── anomaly_model.py # LSTM auto-encoder (+ fallback)"),
  code("│   │   └── event_model.py   # micro language model (+ fallback)"),
  code("│   ├── agents/              # 6 cooperating agents + blackboard"),
  code("│   ├── visualize.py         # all result figures"),
  code("│   ├── diagrams.py          # architecture / model diagrams"),
  code("│   └── main.py              # end-to-end driver"),
  code("├── data/  outputs/  diagrams/  report/"),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CHAPTER 6 — RESULTS & DISCUSSION
// ========================================================================== //
const ch6 = [
  h1("6. Results and Discussion"),
  p("This chapter reports the quantitative and qualitative results obtained on the 150,000-tick / 1,820-headline benchmark. All metrics are produced by a single reproducible run and are summarised in Table 6.1."),
  h2("6.1 Summary of Results"),
  dataTable(
    ["Metric", "Value"],
    [
      ["Anomaly detector — ROC-AUC", "0.86"],
      ["Anomaly detector — Precision", "0.47"],
      ["Anomaly detector — Recall", "0.43"],
      ["Anomaly detector — F1-score", "0.45"],
      ["Micro LM — Accuracy", "94.8%"],
      ["Micro LM — Macro-F1", "0.95"],
      ["Composite risk alerts raised", "1,080 / 150,000 ticks"],
      ["End-to-end runtime (CPU)", "≈ 60 seconds"],
    ],
    [5500, 3500]),
  spacer(120),
  h2("6.2 Anomaly Detection"),
  p("Figure 6.1 overlays the system’s alerts and the ground-truth anomalies on a representative NSE session. The detector localises injected price spikes and the flash-event sell-off while raising few spurious alarms in the calm segments."),
  img("fig_01_price_anomaly.png", FIG, 560, 0.414),
  caption("Fig 6.1 — Detected anomalies on a sample RELIANCE session. Orange rings: ground-truth anomalies; red dots: system alerts."),
  p("Figure 6.2 shows the auto-encoder’s reconstruction loss decreasing smoothly over training, confirming that the model learns a compact representation of normal market behaviour."),
  img("fig_02_ae_training.png", FIG, 460, 0.565),
  caption("Fig 6.2 — LSTM auto-encoder reconstruction-loss (MSE) curve."),
  p("Figure 6.3 plots the reconstruction-error distribution for normal versus anomalous windows with the calibrated threshold. The clear right-shift of the anomalous distribution is what makes threshold-based detection effective; Figure 6.4 quantifies this separability with an ROC-AUC of 0.86."),
  img("fig_03_recon_error_hist.png", FIG, 460, 0.565),
  caption("Fig 6.3 — Reconstruction-error distribution and calibrated threshold (log-scaled counts)."),
  img("fig_04_roc.png", FIG, 330, 1.028),
  caption("Fig 6.4 — Anomaly-detector ROC curve (AUC = 0.86)."),
  h2("6.3 Corporate-Event Micro Language Model"),
  p("The micro language model converges quickly (Figure 6.5) and reaches 94.8% test accuracy with a macro-F1 of 0.95. The confusion matrix (Figure 6.6) shows strong diagonal dominance; the residual confusion concentrates on the deliberately ambiguous boundary classes (for example REGULATORY vs FRAUD_PROBE), which is the expected and desirable behaviour of a well-calibrated model. Per-class scores are listed in Table 6.2."),
  img("fig_05_lm_training.png", FIG, 460, 0.565),
  caption("Fig 6.5 — Micro language model training-loss curve."),
  img("fig_06_confusion.png", FIG, 430, 0.890),
  caption("Fig 6.6 — Event-classifier confusion matrix (row-normalised)."),
  dataTable(
    ["Event class", "Precision", "Recall", "F1"],
    [
      ["ROUTINE", "0.96", "0.98", "0.97"],
      ["EARNINGS_BEAT", "0.98", "0.92", "0.95"],
      ["EARNINGS_MISS", "1.00", "0.96", "0.98"],
      ["MNA", "0.89", "0.94", "0.92"],
      ["MGMT_EXIT", "0.92", "0.96", "0.94"],
      ["REGULATORY", "0.92", "0.95", "0.93"],
      ["FRAUD_PROBE", "0.98", "0.93", "0.95"],
      ["Overall (macro avg)", "0.95", "0.95", "0.95"],
    ],
    [3600, 1800, 1800, 1800]),
  spacer(100),
  caption("Table 6.2 — Per-class performance of the corporate-event micro language model."),
  h2("6.4 Fused Composite Risk"),
  p("Figure 6.7 shows the fused composite-risk timeline for a sample instrument. Risk stays in a calm band for most sessions and rises sharply into alert territory during a corporate-event-driven regime combined with elevated liquidity stress — exactly the confluence a price-only monitor would miss. Figure 6.8 decomposes the composite score, confirming that alert ticks are driven jointly by the anomaly, liquidity and corporate-event signals rather than any single source."),
  img("fig_07_risk_timeline.png", FIG, 560, 0.358),
  caption("Fig 6.7 — Fused composite-risk timeline with alert threshold and raised alerts."),
  img("fig_08_signal_contrib.png", FIG, 480, 0.532),
  caption("Fig 6.8 — Average signal contribution to composite risk, overall versus on alert ticks."),
  h2("6.5 Impact Analysis"),
  p("Figure 6.9 compares the system against a classical 3-sigma price-move rule on the identical detection task. The learned detector matches or exceeds the baseline on precision, recall and F1 while — critically — adding an entire capability the baseline structurally lacks: detection of corporate-event-driven risk. In other words, the multi-agent system is strictly more capable, extending coverage from univariate price spikes to multivariate micro-structure anomalies and narrative-driven event risk."),
  img("fig_09_impact_analysis.png", FIG, 480, 0.512),
  caption("Fig 6.9 — Impact analysis: naive 3-sigma rule vs the RiskAgent-Stock multi-agent system."),
  h2("6.6 System Performance"),
  p("Figure 6.10 reports the per-agent processing latency for a full 150,000-tick batch. The non-model agents complete in well under a second; model training dominates the runtime, and at inference time each agent is fast enough for near-real-time operation on a live feed."),
  img("fig_10_latency.png", FIG, 480, 0.493),
  caption("Fig 6.10 — Per-agent processing latency (full batch, CPU)."),
  h2("6.7 Discussion"),
  p("The results validate the central hypothesis: fusing an unsupervised market-anomaly model with a language-model-based corporate-event classifier yields risk coverage that neither component achieves alone. The explainable composite score and the auditable message bus address the interpretability demands of regulated financial environments, and the modular agent design makes the system straightforward to extend with, for example, cross-asset correlation or an order-book-depth agent."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  CHAPTER 7 — CONCLUSION
// ========================================================================== //
const ch7 = [
  h1("7. Conclusion and Future Scope"),
  h2("7.1 Conclusion"),
  p("This project designed and implemented RiskAgent-Stock, a real-time multi-agent risk-intelligence system for the banking, FinTech and Indian stock-exchange domain, built on the TensorFlow framework. Six cooperating agents — coordinated through a shared blackboard and an auditable message bus — ingest market and corporate-event data, engineer features and liquidity metrics, detect anomalies with an LSTM auto-encoder, understand corporate announcements with a compact micro language model, and fuse every signal into a single explainable composite risk score."),
  p("On a reproducible 150,000-tick, 1,820-headline benchmark the system achieved an anomaly-detection ROC-AUC of 0.86 and a corporate-event classification accuracy of 94.8%, raised 1,080 context-aware alerts, and demonstrably extended risk coverage beyond a classical statistical baseline — in particular to corporate-event-driven regimes that price-only systems cannot see. The project meets all of its stated objectives and delivers a production-shaped, explainable and extensible blueprint for next-generation market-surveillance platforms."),
  h2("7.2 Future Scope"),
  bullet("Live integration: replace the synthetic feed with a real NSE/BSE websocket adapter and fine-tune the micro language model on real newswire and filing text."),
  bullet("Richer models: add attention/Transformer encoders for both the time-series and text components, and incorporate full order-book depth."),
  bullet("Cross-asset risk: extend the orchestrator with correlation and contagion agents spanning equities, indices and derivatives."),
  bullet("Online learning: allow the auto-encoder to adapt continuously to regime changes with streaming/incremental training."),
  bullet("Deployment: expose the system as a dashboard and REST/streaming service with role-based access for compliance teams."),
  bullet("Explainability: add SHAP-style attributions on top of the already-decomposable composite score."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ========================================================================== //
//  REFERENCES + APPENDIX
// ========================================================================== //
const refs = [
  h1("References"),
  ...[
    "P. Malhotra, A. Ramakrishnan, G. Anand, et al., “LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection,” ICML Anomaly Detection Workshop, 2016.",
    "M. Sakurada and T. Yairi, “Anomaly Detection using Autoencoders with Nonlinear Dimensionality Reduction,” Proc. MLSDA, 2014.",
    "Y. Amihud, “Illiquidity and Stock Returns: Cross-section and Time-series Effects,” Journal of Financial Markets, vol. 5, no. 1, 2002.",
    "D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” ICLR, 2015.",
    "K. Cho, B. van Merriënboer, et al., “Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation,” EMNLP, 2014.",
    "S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” Neural Computation, vol. 9, no. 8, 1997.",
    "M. Abadi et al., “TensorFlow: Large-Scale Machine Learning on Heterogeneous Distributed Systems,” 2016.",
    "F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” JMLR, vol. 12, 2011.",
    "R. Engelmore and T. Morgan (eds.), “Blackboard Systems,” Addison-Wesley, 1988.",
    "D. Araci, “FinBERT: Financial Sentiment Analysis with Pre-trained Language Models,” arXiv:1908.10063, 2019.",
    "National Stock Exchange of India, “Market Microstructure and Trading Mechanism,” NSE Technical Documentation.",
    "Securities and Exchange Board of India (SEBI), “Framework for Surveillance of Securities Markets.”",
  ].map((r, i) => new Paragraph({ spacing: { after: 90 }, hanging: 360,
    children: [new TextRun({ text: `[${i + 1}]  `, bold: true, size: 20 }),
               new TextRun({ text: r, size: 20 })] })),
  new Paragraph({ children: [new PageBreak()] }),
  h1("Appendix A — Key Code Listings"),
  h3("A.1 LSTM Auto-Encoder (TensorFlow/Keras)"),
  ...[
    "inp = layers.Input(shape=(seq_len, n_features))",
    "x = layers.LSTM(64, return_sequences=True)(inp)",
    "x = layers.LSTM(24, return_sequences=False)(x)   # latent",
    "x = layers.RepeatVector(seq_len)(x)",
    "x = layers.LSTM(24, return_sequences=True)(x)",
    "x = layers.LSTM(64, return_sequences=True)(x)",
    "out = layers.TimeDistributed(layers.Dense(n_features))(x)",
    "model = Model(inp, out); model.compile('adam', loss='mse')",
  ].map(code),
  h3("A.2 Corporate-Event Micro Language Model (TensorFlow/Keras)"),
  ...[
    "inp = layers.Input(shape=(max_len,))",
    "x = layers.Embedding(vocab_size, 32, mask_zero=True)(inp)",
    "x = layers.Bidirectional(layers.GRU(48))(x)",
    "x = layers.Dropout(0.3)(x)",
    "x = layers.Dense(32, activation='relu')(x)",
    "out = layers.Dense(7, activation='softmax')(x)",
    "model.compile('adam', loss='sparse_categorical_crossentropy',",
    "              metrics=['accuracy'])",
  ].map(code),
  h3("A.3 Composite Risk Fusion"),
  ...[
    "composite = (0.35*anomaly_score + 0.25*liq_stress +",
    "             0.30*event_risk   + 0.10*vol_score).clip(0, 1)",
    "alert = (composite > 0.60).astype(int)",
  ].map(code),
];

// ========================================================================== //
//  DOCUMENT ASSEMBLY
// ========================================================================== //
const doc = new Document({
  creator: "RiskAgent-Stock",
  title: "RiskAgent-Stock Project Report",
  numbering: {
    config: [
      { reference: "bullets", levels: [
        { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 460, hanging: 260 } } } },
        { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 920, hanging: 260 } } } },
      ] },
      { reference: "nums", levels: [
        { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 460, hanging: 260 } } } },
      ] },
    ],
  },
  styles: {
    default: { document: { run: { font: "Calibri", size: 22, color: "111827" } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, color: INK }, paragraph: { spacing: { before: 320, after: 160 } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, color: "1F2A37" }, paragraph: { spacing: { before: 240, after: 120 } } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, color: "374151" }, paragraph: { spacing: { before: 180, after: 100 } } },
    ],
  },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({
      alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "RiskAgent-Stock", size: 16, color: MUTED, italics: true })],
      border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "E5E7EB", space: 4 } } })] }) },
    footers: { default: new Footer({ children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Page ", size: 16, color: MUTED }),
                 new TextRun({ children: [PageNumber.CURRENT], size: 16, color: MUTED })] })] }) },
    children: [
      ...titlePage, ...certificate, ...abstract, ...toc,
      ...ch1, ...ch2, ...ch3, ...ch4, ...ch5, ...ch6, ...ch7, ...refs,
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  const out = path.join(__dirname, "RiskAgent-Stock_Project_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("WROTE " + out + "  (" + (buf.length / 1024).toFixed(0) + " KB)");
});
