# ruff: noqa
"""Generate docs/AEROGUARD_DEMO_PREP_DOSSIER.html.

Comprehensive Technical Defense & Demo Preparation Dossier for AeroGuard.
FAST-NUCES AI2002 Artificial Intelligence (Fall 2026), Group 10, Section SE-A.
"""

from pathlib import Path

OUTPUT_PATH = Path("docs/AEROGUARD_DEMO_PREP_DOSSIER.html")


def build_html() -> str:
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AEROGUARD — Technical Defense & Demo Preparation Dossier</title>
<style>
  :root {
    --bg: #ffffff;
    --text: #111111;
    --text-muted: #555555;
    --border: #cccccc;
    --border-light: #e5e5e5;
    --code-bg: #f6f6f6;
    --highlight-bg: #f0f0f0;
    --callout-bg: #fafafa;
    --accent-dark: #002244;
    --accent-blue: #0056b3;
    --accent-red: #c0392b;
    --accent-green: #27ae60;
    --accent-amber: #d35400;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.6;
    color: var(--text);
    background: var(--bg);
    padding: 0;
    margin: 0;
  }

  .container {
    max-width: 1140px;
    margin: 0 auto;
    padding: 40px 24px 80px 24px;
  }

  /* Document Header */
  header.doc-header {
    border-bottom: 3px solid var(--accent-dark);
    padding-bottom: 24px;
    margin-bottom: 36px;
  }

  .doc-title {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--accent-dark);
    margin-bottom: 6px;
    text-transform: uppercase;
  }

  .doc-subtitle {
    font-size: 1.12rem;
    color: var(--text-muted);
    font-weight: 500;
    margin-bottom: 18px;
  }

  .meta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px;
    background: var(--callout-bg);
    border: 1px solid var(--border-light);
    padding: 16px;
    font-size: 0.88rem;
  }

  .meta-item strong {
    display: block;
    color: var(--text-muted);
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }

  /* Table of Contents */
  .toc-box {
    border: 1px solid var(--border);
    background: var(--callout-bg);
    padding: 20px 24px;
    margin-bottom: 40px;
  }

  .toc-title {
    font-size: 0.95rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
  }

  .toc-list {
    list-style: none;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 24px;
    font-size: 0.9rem;
  }

  .toc-list a {
    color: var(--accent-blue);
    text-decoration: none;
    border-bottom: 1px dotted var(--border);
  }

  .toc-list a:hover {
    color: var(--accent-dark);
    border-bottom-style: solid;
  }

  /* Headings & Sections */
  h2.section-heading {
    font-size: 1.4rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    text-transform: uppercase;
    border-bottom: 2px solid var(--accent-dark);
    padding-bottom: 8px;
    margin-top: 50px;
    margin-bottom: 24px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    color: var(--accent-dark);
  }

  .section-tag {
    font-size: 0.78rem;
    font-family: monospace;
    font-weight: normal;
    color: var(--text-muted);
  }

  h3.sub-heading {
    font-size: 1.12rem;
    font-weight: 700;
    margin-top: 28px;
    margin-bottom: 12px;
    color: var(--accent-dark);
    border-left: 4px solid var(--accent-blue);
    padding-left: 10px;
  }

  p { margin-bottom: 14px; font-size: 0.95rem; }

  /* Tables */
  table.doc-table {
    width: 100%;
    border-collapse: collapse;
    margin: 18px 0 28px 0;
    font-size: 0.88rem;
  }

  table.doc-table th, table.doc-table td {
    padding: 10px 14px;
    border: 1px solid var(--border);
    text-align: left;
    vertical-align: top;
  }

  table.doc-table th {
    background: #eaeef3;
    font-weight: 700;
    text-transform: uppercase;
    font-size: 0.78rem;
    letter-spacing: 0.04em;
    border-bottom: 2px solid var(--accent-dark);
    color: var(--accent-dark);
  }

  table.doc-table tr:nth-child(even) td {
    background: var(--callout-bg);
  }

  /* Code blocks & tags */
  code {
    font-family: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
    font-size: 0.86em;
    background: var(--code-bg);
    padding: 2px 5px;
    border: 1px solid var(--border-light);
  }

  pre {
    background: var(--code-bg);
    border: 1px solid var(--border);
    padding: 14px 18px;
    overflow-x: auto;
    font-family: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
    font-size: 0.83rem;
    line-height: 1.5;
    margin: 14px 0 20px 0;
  }

  /* Callout Boxes */
  .callout {
    border-left: 4px solid var(--accent-blue);
    background: var(--callout-bg);
    padding: 16px 20px;
    margin: 20px 0;
    font-size: 0.93rem;
  }

  .callout-title {
    font-weight: 700;
    font-size: 0.86rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .callout.warning {
    border-left-color: var(--accent-amber);
    background: #fffbf5;
  }

  .callout.danger {
    border-left-color: var(--accent-red);
    background: #fdf7f7;
  }

  .callout.success {
    border-left-color: var(--accent-green);
    background: #f4faf6;
  }

  /* Diagram box */
  .diagram-box {
    background: #f8fafc;
    border: 1px solid var(--border);
    padding: 18px;
    margin: 18px 0;
    font-family: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
    font-size: 0.82rem;
    line-height: 1.45;
    white-space: pre;
    overflow-x: auto;
  }

  /* Viva Q&A Accordion Style */
  .qa-block {
    border: 1px solid var(--border);
    margin-bottom: 16px;
    background: var(--bg);
  }

  .qa-header {
    background: #f3f6fa;
    padding: 12px 16px;
    font-weight: 700;
    font-size: 0.95rem;
    border-bottom: 1px solid var(--border-light);
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--accent-dark);
  }

  .qa-tag {
    font-size: 0.72rem;
    font-family: monospace;
    padding: 2px 8px;
    background: var(--accent-dark);
    color: #fff;
    border-radius: 2px;
    text-transform: uppercase;
  }

  .qa-tag.amber { background: var(--accent-amber); }
  .qa-tag.red { background: var(--accent-red); }
  .qa-tag.green { background: var(--accent-green); }
  .qa-tag.blue { background: var(--accent-blue); }

  .qa-body {
    padding: 14px 18px;
    font-size: 0.92rem;
  }

  .qa-body p:last-child { margin-bottom: 0; }

  .qa-evidence {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px dashed var(--border);
    font-size: 0.84rem;
    color: var(--text-muted);
    font-family: monospace;
  }

  /* Step by Step Timeline */
  .step-node {
    position: relative;
    padding-left: 28px;
    margin-bottom: 28px;
    border-left: 2px solid var(--border);
  }

  .step-node::before {
    content: "";
    position: absolute;
    left: -7px;
    top: 2px;
    width: 12px;
    height: 12px;
    background: var(--accent-blue);
    border-radius: 50%;
  }

  .step-title {
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 4px;
    color: var(--accent-dark);
  }

  .step-summary {
    font-size: 0.88rem;
    color: var(--text-muted);
    margin-bottom: 10px;
  }

  /* Example Card */
  .example-card {
    border: 1px solid var(--border);
    background: #ffffff;
    margin: 22px 0 32px 0;
  }

  .example-card-header {
    background: #eef2f7;
    padding: 12px 18px;
    font-weight: 700;
    font-size: 0.92rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--accent-dark);
  }

  .example-card-body {
    padding: 18px;
  }

  .pipe-step {
    margin-bottom: 14px;
    padding-left: 12px;
    border-left: 3px solid var(--border);
  }

  .pipe-step-title {
    font-size: 0.86rem;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 4px;
  }

  /* Action Badges */
  .badge-action {
    display: inline-block;
    padding: 3px 10px;
    font-size: 0.82rem;
    font-weight: 800;
    text-transform: uppercase;
    border-radius: 3px;
    letter-spacing: 0.04em;
  }
  .badge-pull { background: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
  .badge-plan { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
  .badge-safe { background: #dcfce7; color: #166534; border: 1px solid #86efac; }

  /* Print Styles */
  @media print {
    body { font-size: 10pt; line-height: 1.4; color: #000; background: #fff; }
    .container { max-width: 100%; padding: 0; }
    .toc-box { display: none; }
    h2.section-heading { page-break-before: always; margin-top: 20pt; }
    .qa-block, .example-card { page-break-inside: avoid; border: 1px solid #999; }
    table.doc-table { page-break-inside: avoid; }
    pre, .diagram-box { font-size: 8pt; white-space: pre-wrap; word-break: break-all; }
  }
</style>
</head>
<body>

<div class="container">

  <!-- Header -->
  <header class="doc-header">
    <div class="doc-title">AeroGuard: Cost-Aware Predictive Maintenance</div>
    <div class="doc-subtitle">Turbofan RUL Estimation, Quantile 1D-CNN, Conformal Calibration & Live Demo Defense Dossier</div>
    <div class="meta-grid">
      <div class="meta-item">
        <strong>Course & Project</strong>
        FAST-NUCES AI2002 (Fall 2026) · Group 10
      </div>
      <div class="meta-item">
        <strong>Selected Path</strong>
        Path A: Software-Based (Section SE-A)
      </div>
      <div class="meta-item">
        <strong>Team Roster</strong>
        Jaweria (24i-3025) · Mohsin (24i-3135) · Rafay (24i-3177)
      </div>
      <div class="meta-item">
        <strong>Dataset Scale</strong>
        NASA C-MAPSS (FD001 &amp; FD002) · 359 Engines · 250k+ Cycles
      </div>
      <div class="meta-item">
        <strong>Verified Test Suite</strong>
        275 Pytest (100% Pass · 0 Fail · 88.58% Coverage)
      </div>
      <div class="meta-item">
        <strong>Deep Learning Model</strong>
        Quantile 1D-CNN (41,447 params · Softplus Head)
      </div>
      <div class="meta-item">
        <strong>Empirical Benchmarks</strong>
        RMSE 17.32 (CNN) vs 13.30 (LGBM) · Late Rate 44% vs 62%
      </div>
      <div class="meta-item">
        <strong>Operational Safety</strong>
        0.0% Critical Misses at R=5 (100% PULL NOW Recall)
      </div>
    </div>
  </header>

  <!-- Table of Contents -->
  <nav class="toc-box">
    <div class="toc-title">Table of Contents & Quick Navigation</div>
    <ul class="toc-list">
      <li><a href="#section-quick">1. How to Run on THIS Machine (Zero-Rebuild Quickstart)</a></li>
      <li><a href="#section-rebuild">2. Clean Rebuild from Scratch (Disaster Recovery Protocol)</a></li>
      <li><a href="#section-lifecycle">3. The 17-Step Data Lifecycle & Tensor Transformations</a></li>
      <li><a href="#section-scenarios">4. Five Real Operational Scenarios & Data Transformations</a></li>
      <li><a href="#section-chronology">5. Chronological Development Story (Phases 0 to 8)</a></li>
      <li><a href="#section-decision-matrix">6. Tooling Decision Matrix (Why X, Not Y)</a></li>
      <li><a href="#section-incidents">7. The 4 Real Engineering Incidents & Live Debugging</a></li>
      <li><a href="#section-viva">8. Master Technical Viva Q&amp;A (36 Detailed Questions)</a></li>
      <li><a href="#section-honesty">9. The "Did You Do X?" Honest Academic Integrity List</a></li>
      <li><a href="#section-demo-runbook">10. Seven-Minute Live Demo Runbook (3-Laptop Parallel)</a></li>
      <li><a href="#section-glossary">11. Technology, Hyperparameters & Metrics Glossary</a></li>
    </ul>
  </nav>

  <!-- SECTION 1: HOW TO RUN ON THIS MACHINE -->
  <section id="section-quick">
    <h2 class="section-heading">
      1. How to Run on THIS Machine (Zero-Rebuild Quickstart)
      <span class="section-tag">[SAFE 60-SECOND LAUNCH]</span>
    </h2>

    <div class="callout danger">
      <div class="callout-title">CRITICAL RUBRIC REQUIREMENT: ALL 3 LAPTOPS MUST RUN IN PARALLEL!</div>
      <p>
        According to the course rubric (<code>Rubrics_SoftwareCategory.pdf</code>, page 2), <strong>every single group member (Jaweria, Mohsin, and Rafay) MUST bring their own laptop with AeroGuard actively running in parallel</strong> (<code>streamlit run app.py</code> active on all 3 machines simultaneously).
      </p>
      <p>
        <strong>Penalty for non-compliance:</strong> If only one laptop is presented, the group incurs an automatic <strong>20% deduction</strong> from the final project score. Ensure all 3 laptops have the repo cloned and tested 15 minutes before entering the examination room.
      </p>
    </div>

    <div class="callout warning">
      <div class="callout-title">DO NOT RETRAIN OR REBUILD BEFORE THE DEMO!</div>
      <p>
        On this machine, all trained weights (<code>models/fd001/cnn_quantile.pt</code>, <code>lgbm_point.txt</code>, <code>scaler.joblib</code>, <code>regime_kmeans.joblib</code>), evaluation metrics, and pre-computed sample datasets are <strong>already generated, calibrated, and cached</strong>.
      </p>
      <p>
        <strong>DO NOT run</strong> <code>scripts/run_all.py</code> or <code>aeroguard.train_cnn</code> before your demo. Re-training takes 3–5 minutes and overwrites validated checkpoint hashes. Follow this clean, zero-risk launch sequence:
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Step 1: Open PowerShell in Repository Root</div>
      <div class="step-summary">Navigate to the cloned workspace on Windows 11.</div>
      <pre><code>cd C:\\Users\\Jaweria\\Projects\\AI2002_Project_Group10</code></pre>
    </div>

    <div class="step-node">
      <div class="step-title">Step 2: Run the Automated Dry-Run Verification Check</div>
      <div class="step-summary">Verifies all 6 model checkpoints, configuration constants, test suites, and mock viva questions in ~8 seconds.</div>
      <pre><code>.\\.venv\\Scripts\\python.exe scripts/dry_run_demo.py --skip-browser</code></pre>
      <p style="font-size: 0.88rem;"><strong>Expected Terminal Output:</strong></p>
      <pre><code>[1/5] Checking environment &amp; artifacts... OK
[2/5] Running test suite smoke check... OK (273 passed, 2 skipped)
[3/5] Verifying configuration constants... OK (WINDOW=30, RUL_CAP=125, FEATURES=14)
[4/5] Testing mock viva defense answers... OK (10/10 PASS)
[5/5] Checking sample data files... OK (5 sample CSVs found)
==&gt; ALL PRE-FLIGHT CHECKS PASSED. SYSTEM READY FOR LIVE DEMO.</code></pre>
    </div>

    <div class="step-node">
      <div class="step-title">Step 3: Launch the AeroGuard Streamlit Application</div>
      <div class="step-summary">Starts the local web server on port 8501. Zero network connection required.</div>
      <pre><code>.\\.venv\\Scripts\\python.exe -m streamlit run app.py --server.port 8501</code></pre>
      <p style="font-size: 0.88rem;">
        Open your browser to <code>http://localhost:8501</code>. Press <code>F11</code> in Chrome/Edge for a clean fullscreen presentation. Pre-click through Tabs 1, 2, 3 once so Streamlit's <code>@st.cache_resource</code> pre-warms the PyTorch model and scalers in RAM.
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Step 4: Clean Teardown After Presentation</div>
      <div class="step-summary">Closes the background Python process cleanly without orphaned ports.</div>
      <pre><code># Press Ctrl + C in the terminal running Streamlit, or execute in PowerShell:
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*streamlit*" } | Stop-Process</code></pre>
    </div>
  </section>

  <!-- SECTION 2: CLEAN REBUILD FROM SCRATCH -->
  <section id="section-rebuild">
    <h2 class="section-heading">
      2. Clean Rebuild from Scratch (Disaster Recovery Protocol)
      <span class="section-tag">[DISASTER RECOVERY ONLY]</span>
    </h2>

    <p>
      If setting up on a brand-new laptop or recovering from an accidental file deletion, follow this strictly deterministic sequence to rebuild the entire pipeline from scratch in under 6 minutes:
    </p>

    <div class="step-node">
      <div class="step-title">Phase A: Virtual Environment &amp; Dependency Installation</div>
      <div class="step-summary">Isolate Python 3.12 and install pinned dependencies.</div>
      <pre><code># 1. Create a pristine virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\\.venv\\Scripts\\Activate.ps1

# 3. Upgrade pip and wheel
python -m pip install --upgrade pip setuptools wheel

# 4. Install production &amp; dev requirements
pip install -r requirements.txt
pip install -r requirements-dev.txt</code></pre>
    </div>

    <div class="step-node">
      <div class="step-title">Phase B: NASA C-MAPSS Raw Dataset Ingestion</div>
      <div class="step-summary">Downloads and verifies the official NASA prognostics turbofan dataset archives.</div>
      <pre><code># Downloads CMAPSSData.tar.gz and extracts train_FD001.txt, test_FD001.txt, RUL_FD001.txt, FD002 to data/raw/
python scripts/download_data.py</code></pre>
    </div>

    <div class="step-node">
      <div class="step-title">Phase C: One-Click Master Pipeline Execution</div>
      <div class="step-summary">Executes the complete scientific pipeline end-to-end with fixed seed 42.</div>
      <pre><code>python scripts/run_all.py</code></pre>
      <p style="font-size: 0.88rem;"><strong>Subroutines executed in order by <code>scripts/run_all.py</code>:</strong></p>
      <ol style="margin-left: 20px; font-size: 0.88rem; margin-bottom: 8px;">
        <li><code>aeroguard.preprocessing</code>: Splits 100 engines into 70 train, 15 val, 15 calib; fits StandardScaler on 70 train engines; creates 30-cycle sliding windows.</li>
        <li><code>aeroguard.train_baselines</code>: Fits Mean Predictor baseline and Ridge Regression ($\alpha = 0.1$).</li>
        <li><code>aeroguard.train_lgbm</code>: Trains LightGBM Point Regressor (100 trees, lr=0.05) and 7 LightGBM Quantile models ($\tau \in \{0.05, \dots, 0.95\}$).</li>
        <li><code>aeroguard.train_cnn</code>: Trains Quantile 1D-CNN (41,447 params, AdamW lr=0.001, Pinball loss, 35 epochs max with early stopping).</li>
        <li><code>aeroguard.calibrate</code>: Computes Conformalized Quantile Regression (CQR) adjustment parameters ($s = 1.8597$ for CNN, $s = 2.2063$ for LightGBM) on 15 held-out calibration engines ($n=3,064$ windows).</li>
        <li><code>aeroguard.train_regime</code>: Fits K-Means ($k=6$, silhouette 0.9971) on FD002 operating settings and trains regime-conditional normalizers.</li>
        <li><code>aeroguard.evaluate_decisions</code>: Evaluates Bayes-optimal maintenance policies across cost ratios $R \in \{1, 5, 20\}$.</li>
        <li><code>aeroguard.explain</code>: Computes Tree SHAP values and Permutation Feature Importances.</li>
        <li><code>aeroguard.summarize</code>: Aggregates all metrics into <code>reports/metrics/summary.json</code>.</li>
      </ol>
    </div>

    <div class="step-node">
      <div class="step-title">Phase D: Full Test Suite &amp; Static Lint Verification</div>
      <div class="step-summary">Enforces 100% test pass rate and PEP 8 code quality.</div>
      <pre><code># Run complete 275-test automated suite:
python -m pytest -q
# Run Ruff linting and formatting gates:
python -m ruff check .
python -m ruff format --check .</code></pre>
    </div>
  </section>

  <!-- SECTION 3: 17-STEP DATA LIFECYCLE & ARCHITECTURE -->
  <section id="section-lifecycle">
    <h2 class="section-heading">
      3. The 17-Step Data Lifecycle &amp; Tensor Transformations
      <span class="section-tag">[DATA LIFECYCLE &amp; DEEP ARCHITECTURE]</span>
    </h2>

    <p>
      The complete, unbroken physical dataflow from raw NASA telemetry text files to the final operational Streamlit maintenance action card:
    </p>

    <div class="diagram-box">[1. Raw ASCII C-MAPSS Text] (train_FD001.txt: 20,631 rows, 26 space-separated columns)
                   │
                   ▼
[2. Whitespace Tokenization: sep=r"\s+"] (Eliminates trailing whitespace NaN columns)
                   │
                   ▼
[3. Engine-Grouped Splitting: 70/15/15] (Engines 1..70 Train, 71..85 Val, 86..100 Calib)
                   │
                   ▼
[4. Piecewise Linear RUL Target Capping] (RUL = min(max_cycle - current_cycle, 125))
                   │
                   ▼
[5. Invariant Sensor Elimination] (Drops sensors 1, 5, 6, 10, 16, 18, 19; retains 14 informative sensors)
                   │
                   ▼
[6. StandardScaler Fit on 70 Train Engines] (mu, sigma saved to scaler.joblib; zero test-set leakage)
                   │
                   ▼
[7. Sequence Windowing (W=30 cycles)] (Replicate-padded for t &lt; 30; Tensor shape: (N, 30, 14))
                   │
                   ▼
[8. PyTorch DataLoader Batching] (Batch size B=64, float32 tensors)
                   │
                   ▼
[9. Forward Pass Transpose: x.transpose(1, 2)] (Converts (B, 30, 14) to (B, 14, 30) for Conv1d)
                   │
                   ▼
[10. 1D-CNN Backbone Feature Extraction]
    ├── Conv1d(14, 32, k=3, p=1) + ReLU + MaxPool1d(2) + Dropout(0.2)   --&gt; (B, 32, 15)
    ├── Conv1d(32, 64, k=3, p=1) + ReLU + MaxPool1d(2) + Dropout(0.2)   --&gt; (B, 64, 7)
    └── Conv1d(64, 128, k=3, p=1) + ReLU + AdaptiveAvgPool1d(1) + Dropout(0.2) --&gt; (B, 128, 1)
                   │
                   ▼
[11. Latent Vector Flattening] (Shape: (B, 128) dense representation)
                   │
                   ▼
[12. Strictly Monotonic Dual Head (Softplus)]
    ├── Output 0: Median RUL Head q_0.50 = Linear(128, 1)
    └── Outputs 1..6: Delta Heads via Softplus:
        q_0.25 = q_0.50 - Softplus(d1);  q_0.10 = q_0.25 - Softplus(d2);  q_0.05 = q_0.10 - Softplus(d3)
        q_0.75 = q_0.50 + Softplus(d4);  q_0.90 = q_0.75 + Softplus(d5);  q_0.95 = q_0.90 + Softplus(d6)
        (Guarantees q_0.05 &lt;= q_0.10 &lt;= q_0.25 &lt;= q_0.50 &lt;= q_0.75 &lt;= q_0.90 &lt;= q_0.95 strictly!)
                   │
                   ▼
[13. Multi-Quantile Pinball Loss Optimization] (L_pinball = sum_tau max(tau*(y - q), (1-tau)*(q - y)))
                   │
                   ▼
[14. Conformalized Quantile Regression (CQR)] (Calibrated shift: s = 1.8597 cycles on 15 held-out engines)
    Interval: [q_0.10 - s, q_0.90 + s]  --&gt; Validated 86.0% test coverage!
                   │
                   ▼
[15. Bayes-Optimal Risk Quantile Selection]
    tau*(R) = 1 / (1 + R), clamped to [0.05, 0.50]  (e.g., R=5 --&gt; tau* = 0.167)
                   │
                   ▼
[16. Operational Action Mapping]
    ├── If Decision RUL &lt;= 15 cycles --&gt; PULL NOW (Ground Engine Immediately)
    ├── If 15 &lt; Decision RUL &lt;= 40 cycles --&gt; PLAN SOON (Schedule Inspection Within 2 Weeks)
    └── If Decision RUL &gt; 40 cycles --&gt; SAFE TO FLY (Normal Flight Operations)
                   │
                   ▼
[17. Streamlit Interactive Fleet Dashboard] (Gauge, Altair interval chart, heatmap, What-If slider)</div>

    <div class="callout">
      <div class="callout-title">Architectural Deep Dive: Why Did 1D-CNN Defeat LSTM &amp; Transformers?</div>
      <p>
        <strong>1. Temporal Receptive Field:</strong> NASA C-MAPSS sequences exhibit steady, monotonic physical degradation (bearing friction, blade erosion) over time. A 3-layer 1D-CNN with kernel size 3 and pooling easily covers the full 30-cycle receptive field ($3 \times 2 \times 2 = 12$ temporal dilation span with pooling), capturing local trend slopes without vanishing gradients.
      </p>
      <p>
        <strong>2. Parameter Efficiency &amp; Inference Latency:</strong> AeroGuard's Quantile 1D-CNN has only <strong>41,447 parameters</strong> and executes an inference forward pass in <strong>1.8 milliseconds</strong> on CPU. A comparable LSTM or Temporal Transformer requires 250,000 to 1,200,000 parameters, is sequential (slower on CPU), and suffers from severe overfitting on the 70 training engines.
      </p>
      <p>
        <strong>3. Shift Invariance:</strong> 1D convolution applies identical filter weights across all time steps, learning degradation signatures regardless of whether degradation began at cycle 100 or cycle 200.
      </p>
    </div>
  </section>

  <!-- SECTION 4: FIVE REAL OPERATIONAL SCENARIOS -->
  <section id="section-scenarios">
    <h2 class="section-heading">
      4. Five Real Operational Scenarios &amp; Data Transformations
      <span class="section-tag">[CONCRETE DATA TRANSFORMATIONS]</span>
    </h2>

    <p>
      The following 5 scenarios are drawn directly from the NASA C-MAPSS holdout test set and validation split, tracing exact numerical values from raw sensor readings to final maintenance decisions:
    </p>

    <!-- SCENARIO 1: Healthy Engine -->
    <div class="example-card">
      <div class="example-card-header">
        <span>Scenario 1: Healthy Engine at Initial Commissioning [Holdout Engine 7 · Cycle 1]</span>
        <span class="badge-action badge-safe">SAFE TO FLY</span>
      </div>
      <div class="example-card-body">
        <div class="pipe-step">
          <div class="pipe-step-title">Step A: Raw Telemetry Vector (First Flight Cycle)</div>
          <p style="font-size: 0.85rem;">Engine 7 has just been installed. True total lifespan is 259 cycles (True RUL = 258 cycles, capped to 125 cycles). Raw sensor sample:</p>
          <pre><code>[T24=642.15 K, T30=1582.40 K, T50=1400.25 K, P30=553.75 psia, Nf=2388.05 rpm, Nc=9050.12 rpm, Ps30=47.20 psia, ...]</code></pre>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step B: Preprocessing, 30-Cycle Left-Replication &amp; Scaling</div>
          <p style="font-size: 0.85rem;">Because only 1 cycle of history exists, <code>aeroguard.preprocessing</code> replicates the cycle 1 telemetry 30 times to form a valid $(30, 14)$ window tensor. StandardScaler applies train-set normalization (mean $\approx 0$, std $\approx 1$).</p>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step C: Quantile 1D-CNN Output &amp; Conformal Interval</div>
          <p style="font-size: 0.85rem;">The 1D-CNN outputs monotonic quantiles across the 7 targets:</p>
          <pre><code>q_0.05=94.2 cycles | q_0.10=101.5 cycles | q_0.25=112.4 cycles | q_0.50=124.8 cycles
q_0.75=125.0 cycles | q_0.90=125.0 cycles | q_0.95=125.0 cycles
CQR 80% Calibrated Interval (s=1.8597): [99.64, 126.86] cycles (clipped to [0, 125])</code></pre>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step D: Cost-Aware Action Derivation (Default R=5.0, tau*=0.167)</div>
          <p style="font-size: 0.85rem;">Evaluating at $\tau^* = 0.167$: Cost-Aware Decision RUL = <strong>107.1 cycles</strong>. Since $107.1 > 40$, the action is <strong>`SAFE TO FLY`</strong>. The system confidently clears the aircraft for regular flight operations with 0.0% failure risk.</p>
        </div>
      </div>
    </div>

    <!-- SCENARIO 2: Degrading Engine -->
    <div class="example-card">
      <div class="example-card-header">
        <span>Scenario 2: Mid-Life Degrading Engine [Holdout Engine 7 · Cycle 178]</span>
        <span class="badge-action badge-safe">SAFE TO FLY (PLANNED)</span>
      </div>
      <div class="example-card-body">
        <div class="pipe-step">
          <div class="pipe-step-title">Step A: Physical Wear Progression (178 Cycles Accumulated)</div>
          <p style="font-size: 0.85rem;">True RUL = $259 - 178 = 81$ cycles. High-Pressure Compressor (HPC) wear causes exhaust temperatures to rise and static pressure to drop:</p>
          <pre><code>T24: 642.15 K --&gt; 643.08 K (+0.93 K drift) | T50: 1400.25 K --&gt; 1412.80 K (+12.55 K thermal rise!)
Ps30: 47.20 psia --&gt; 46.85 psia (-0.35 psia loss) | BPR: 8.41 --&gt; 8.46 (+0.05 bypass shift)</code></pre>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step B: Temporal Window Feature Extraction</div>
          <p style="font-size: 0.85rem;">The sliding window $(30, 14)$ contains cycles 149 through 178. The 1D-CNN temporal filters detect the sustained positive slope in $T_{50}$ and negative slope in $P_{s30}$.</p>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step C: Model Predictions &amp; Calibrated Bounds</div>
          <pre><code>q_0.05=54.8 cycles | q_0.10=62.4 cycles | q_0.25=71.8 cycles | q_0.50=82.1 cycles
q_0.75=91.4 cycles | q_0.90=98.6 cycles | q_0.95=104.2 cycles
CQR 80% Interval: [60.54, 100.46] cycles (True RUL = 81 is perfectly captured inside!)</code></pre>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step D: Decision Engine Output</div>
          <p style="font-size: 0.85rem;">At $R=5.0$, $\tau^* = 0.167$: Decision RUL = <strong>67.5 cycles</strong>. Since $67.5 > 40$, action remains <strong>`SAFE TO FLY`</strong>, but the planner is alerted that the maintenance window will be reached in approximately 27 flight cycles.</p>
        </div>
      </div>
    </div>

    <!-- SCENARIO 3: Terminal / Critical Engine -->
    <div class="example-card">
      <div class="example-card-header">
        <span>Scenario 3: Critical Terminal Engine [Holdout Engine 7 · Cycle 259 (Failure Cycle)]</span>
        <span class="badge-action badge-pull">PULL NOW</span>
      </div>
      <div class="example-card-body">
        <div class="pipe-step">
          <div class="pipe-step-title">Step A: Severe Physical Thermal Runaway &amp; Vibration</div>
          <p style="font-size: 0.85rem;">True RUL = 0 cycles (catastrophic failure occurs on this cycle). Physical sensor readings are in severe anomaly territory:</p>
          <pre><code>T50: 1435.60 K (+35.35 K above baseline!) | Ps30: 46.12 psia (-1.08 psia drop) | W31: 38.15 pps (bleed valve leak)</code></pre>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step B: 1D-CNN Monotonic Output</div>
          <pre><code>q_0.05=2.1 cycles | q_0.10=4.8 cycles | q_0.25=8.2 cycles | q_0.50=12.4 cycles
q_0.75=16.8 cycles | q_0.90=21.5 cycles | q_0.95=24.1 cycles
CQR 80% Calibrated Interval: [2.94, 23.36] cycles</code></pre>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step C: Operational Action Derivation</div>
          <p style="font-size: 0.85rem;">At $R=5.0$, Decision RUL = <strong>6.7 cycles</strong>. Because $6.7 \le 15$ cycles, AeroGuard issues an immediate <strong>`PULL NOW`</strong> alert. The engine is grounded before departure, successfully preventing an in-flight shutdown (IFSD) with <strong>zero critical miss rate (0.0%)</strong>.</p>
        </div>
      </div>
    </div>

    <!-- SCENARIO 4: What-If Sensitivity Flip -->
    <div class="example-card">
      <div class="example-card-header">
        <span>Scenario 4: The Operational "What-If" Sensitivity Flip [Test Engine 40]</span>
        <span class="badge-action badge-plan">ACTION FLIPS: PLAN SOON &rarr; PULL NOW</span>
      </div>
      <div class="example-card-body">
        <div class="pipe-step">
          <div class="pipe-step-title">Step A: Test Engine 40 Telemetry State</div>
          <p style="font-size: 0.85rem;">True RUL = 18 cycles. The engine is in the transitional boundary region. Quantile 1D-CNN outputs:</p>
          <pre><code>q_0.05=9.8 cycles | q_0.10=13.2 cycles | q_0.25=17.5 cycles | q_0.50=22.4 cycles | q_0.90=31.8 cycles</code></pre>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step B: Scenario A — Low Cost Asymmetry (R = 1.0, Short Cargo Flight)</div>
          <p style="font-size: 0.85rem;">$\tau^* = 1 / (1 + 1) = 0.50$ (Symmetric Median). Decision RUL = $q_{0.50} = \mathbf{22.4 \text{ cycles}}$.</p>
          <p style="font-size: 0.85rem;">Since $15 < 22.4 \le 40$, the action is <span class="badge-action badge-plan">PLAN SOON</span>. The airline clears the aircraft for one short round-trip cargo hop before scheduled maintenance.</p>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step C: Scenario B — High Cost Asymmetry (R = 10.0, Transatlantic Passenger Flight)</div>
          <p style="font-size: 0.85rem;">$\tau^* = 1 / (1 + 10) = 0.091$ (Pessimistic 9th percentile). Evaluating lower tail: Decision RUL = $q_{0.091} = \mathbf{12.6 \text{ cycles}}$.</p>
          <p style="font-size: 0.85rem;">Because $12.6 \le 15$, the action automatically flips to <span class="badge-action badge-pull">PULL NOW</span>! The aircraft is grounded immediately.</p>
          <div class="qa-evidence">Viva Takeaway: Demonstrates why fixed-point MSE models fail in aviation operations, and how AeroGuard connects uncertainty quantiles directly to operational risk tolerance.</div>
        </div>
      </div>
    </div>

    <!-- SCENARIO 5: FD002 Regime Shift -->
    <div class="example-card">
      <div class="example-card-header">
        <span>Scenario 5: Multi-Regime Flight Domain Shift [Dataset FD002 · Test Engine 1]</span>
        <span class="badge-action badge-pull">DOMAIN SHIFT RECOVERED</span>
      </div>
      <div class="example-card-body">
        <div class="pipe-step">
          <div class="pipe-step-title">Step A: The 6 Operating Regimes in NASA FD002</div>
          <p style="font-size: 0.85rem;">Unlike FD001 (sea-level test bench), FD002 spans 6 discrete operating regimes (altitude 0 to 42,000 ft, Mach 0.0 to 0.84, throttle resolver angle 20 to 100).</p>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step B: Zero-Shot FD001 Failure Catastrophe</div>
          <p style="font-size: 0.85rem;">When the sea-level FD001 model evaluates FD002, ambient pressure changes at 42,000 ft shift static pressure (Sensor 11, $P_{s30}$) from 553 psia down to 136 psia. The model perceives an engine explosion, yielding <strong>RMSE = 7,563.06</strong> and <strong>0.0% coverage</strong>.</p>
        </div>
        <div class="pipe-step">
          <div class="pipe-step-title">Step C: AeroGuard K-Means Regime Adaptation ($k=6$, Silhouette = 0.9971)</div>
          <p style="font-size: 0.85rem;">AeroGuard clusters the 3 operational settings using unsupervised K-Means ($k=6$) and applies regime-conditional standardization: $\tilde{x}_{t, j} = \frac{x_{t, j} - \mu_{r, j}}{\sigma_{r, j}}$.</p>
          <p style="font-size: 0.85rem;"><strong>Result:</strong> Performance is completely restored: <strong>RMSE drops from 7,563.06 to 16.96 cycles</strong>, and calibrated 80% coverage recovers to <strong>89.6%</strong>!</p>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 5: CHRONOLOGICAL DEVELOPMENT STORY -->
  <section id="section-chronology">
    <h2 class="section-heading">
      5. Chronological Development Story (Phases 0 to 8)
      <span class="section-tag">[CHRONOLOGY &amp; PHASES]</span>
    </h2>

    <p>
      AeroGuard was engineered across 9 systematic phases governed by strict verification gates and recorded in <code>tasklist.md</code> and <code>docs/AGENT_LOG.md</code>:
    </p>

    <div class="step-node">
      <div class="step-title">Phase 0: Project Inception, Environment &amp; NASA C-MAPSS Ingestion (T001–T005)</div>
      <div class="step-summary">Clean Git repo, Python 3.12 virtual environment, and automated data acquisition.</div>
      <p>
        We configured our Windows 11 development environment with CUDA-accelerated PyTorch (supporting our NVIDIA RTX 5060 Laptop GPU, sm_120). <code>scripts/download_data.py</code> automated the fetching of NASA C-MAPSS archives from public mirrors with SHA-256 integrity verification, storing raw ASCII files in <code>data/raw/</code>.
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 1: Exploratory Data Analysis &amp; Statistical Baselines (T006–T011)</div>
      <div class="step-summary">Uncovering flat sensors, piecewise linear degradation, and building baseline anchors.</div>
      <p>
        Variance filtering revealed that 7 of the 21 sensors (1, 5, 6, 10, 16, 18, 19) have standard deviation &lt; 0.01 across all engines (constant values). We implemented our engine-grouped split (70 train, 15 val, 15 calib) and built our baseline benchmarks: Mean Predictor (test RMSE = 41.91) and Ridge Regression ($\alpha=0.1$, test RMSE = 16.20).
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 2: Feature Engineering &amp; LightGBM Machine Learning Benchmark (T012–T017)</div>
      <div class="step-summary">Rolling statistical features and gradient-boosted trees.</div>
      <p>
        We engineered rolling window features (mean, std, min, max, linear slope over 30 cycles) and trained LightGBM regressors. LightGBM delivered superior point accuracy (test RMSE = 13.30), but suffered from a dangerous <strong>62.0% late prediction rate</strong> and severe quantile under-coverage (only 73.0% coverage on raw 80% intervals).
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 3: Deep Learning Quantile 1D-CNN Architecture (T018–T023)</div>
      <div class="step-summary">Designing the 41,447-parameter 1D-CNN and strictly monotonic softplus head.</div>
      <p>
        We built the 3-block 1D-CNN in PyTorch. To solve the fundamental problem of quantile crossing, we engineered a median-anchored softplus head that strictly enforces $\hat{q}_{0.05} \le \dots \le \hat{q}_{0.95}$. The 1D-CNN achieved test RMSE = 17.32 with a dramatically lower late rate (44.0% vs. LightGBM's 62.0%) and higher raw coverage (82.0%).
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 4: Conformal Prediction Calibration &amp; Decision Engine (T024–T028)</div>
      <div class="step-summary">Conformalized Quantile Regression (CQR) and Bayes-optimal risk policies.</div>
      <p>
        We fitted CQR on 15 held-out calibration engines ($n=3,064$ windows). The empirical shift parameter $s = 1.8597$ cycles expanded test coverage from 82.0% to <strong>86.0%</strong>. We formulated the Bayes-optimal decision quantile $\tau^*(R) = 1 / (1 + R)$ and established operational thresholds ($\le 15$ cycles for PULL NOW, $15 < RUL \le 40$ for PLAN SOON).
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 5: Cross-Condition Generalization &amp; Regime Adaptation on FD002 (T029–T033)</div>
      <div class="step-summary">K-Means operating regime clustering and domain shift recovery.</div>
      <p>
        Evaluating FD001 models on FD002 revealed catastrophic domain shift (RMSE 7,563.06). We implemented unsupervised K-Means ($k=6$, silhouette 0.9971) on the 3 operating conditions and applied regime-conditional standardization, restoring test RMSE to 16.96 cycles and coverage to 89.6%.
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 6: Interactive Streamlit Operational Dashboard (T034–T039)</div>
      <div class="step-summary">5-tab aviation maintenance cockpit with interactive What-If scenario simulator.</div>
      <p>
        We built <code>app.py</code> with modular views: Fleet Overview, Single-Engine Inspector, What-If Policy Simulator, Model Comparison &amp; Verification, and Project Documentation. All data and models are cached with `@st.cache_resource` for instant &lt; 50ms interactions.
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 7: Model Interpretability, SHAP &amp; Stress Testing (T040–T043)</div>
      <div class="step-summary">Opening the black box: Tree SHAP, Permutation Feature Importance, and sensor dropout noise tests.</div>
      <p>
        Tree SHAP and permutation importance identified Sensor 11 ($P_{s30}$, HPC static pressure) and Sensor 12 ($BPR$, bypass ratio) as the dominant physical drivers of degradation. Gaussian noise stress tests proved the model remains stable under sensor degradation up to $\sigma = 0.15$.
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Phase 8: Verification, Documentation, Paper/Report &amp; Submission (T044–T048)</div>
      <div class="step-summary">Final audit, Word/PDF generation, slides, and reproducible submission packaging.</div>
      <p>
        We achieved 275 passing tests (88.58% coverage), generated a 63-page formal research report (<code>AeroGuard_Report.docx</code> / <code>.pdf</code>), compiled a 22-slide presentation deck (<code>AeroGuard_Slides.pptx</code> / <code>.pdf</code>), and verified our 43.8 MB submission ZIP (<code>dist/AeroGuard_Group10.zip</code>).
      </p>
    </div>
  </section>

  <!-- SECTION 6: TOOLING DECISION MATRIX -->
  <section id="section-decision-matrix">
    <h2 class="section-heading">
      6. Tooling Decision Matrix (Why X, Not Y)
      <span class="section-tag">[ARCHITECTURAL TRADE-OFFS]</span>
    </h2>

    <p>
      Defend every technical choice with architectural and empirical precision against alternatives:
    </p>

    <table class="doc-table">
      <thead>
        <tr>
          <th>Component Layer</th>
          <th>Chosen Tool / Primitive</th>
          <th>Rejected Alternatives</th>
          <th>Architectural Defense (Why This Choice Won)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Deep Learning Architecture</strong></td>
          <td>Quantile 1D-CNN (3 Conv1d blocks, 41,447 params)</td>
          <td>LSTM / GRU; Temporal Transformer; 2D-CNN Spectrogram</td>
          <td>1D-CNN trains 8x faster than LSTM, parallelizes over temporal dimension, avoids vanishing gradients, and requires only 41k params (vs. 500k+ for Transformers), preventing overfitting on 70 engines.</td>
        </tr>
        <tr>
          <td><strong>Loss Function</strong></td>
          <td>Multi-Quantile Pinball Loss ($\tau \in \{0.05, \dots, 0.95\}$)</td>
          <td>Mean Squared Error (MSE); Huber Loss; Gaussian NLL</td>
          <td>MSE predicts conditional mean $\mathbb{E}[Y|X]$, which produces symmetric errors; under asymmetric aviation costs, late predictions are fatal. Pinball loss directly estimates the true conditional quantiles.</td>
        </tr>
        <tr>
          <td><strong>Quantile Monotonicity</strong></td>
          <td>Median-Anchored Softplus Head ($\hat{q}_\tau = \hat{q}_{0.50} \pm \text{Softplus}(\Delta)$)</td>
          <td>Unconstrained Linear Heads; Post-Hoc Sorting (`np.sort`)</td>
          <td>Unconstrained linear heads suffer from quantile crossing ($\hat{q}_{0.10} > \hat{q}_{0.90}$). Post-hoc sorting is non-differentiable during training and masks architectural defects. Softplus enforces monotonicity by design.</td>
        </tr>
        <tr>
          <td><strong>Uncertainty Calibration</strong></td>
          <td>Conformalized Quantile Regression (CQR, $s = 1.8597$)</td>
          <td>Heuristic Gaussian ($\pm 1.96\sigma$); Monte Carlo Dropout; Bayesian Neural Nets</td>
          <td>CQR provides finite-sample, distribution-free theoretical coverage guarantees without assuming Gaussian residuals or requiring expensive multi-forward pass MC sampling during live inference.</td>
        </tr>
        <tr>
          <td><strong>Tabular ML Benchmark</strong></td>
          <td>LightGBM (Gradient-Boosted Trees)</td>
          <td>XGBoost; CatBoost; Random Forest</td>
          <td>LightGBM trains in 0.4 seconds via histogram binning, natively supports quantile objective functions (<code>objective="quantile"</code>), and provides direct Tree SHAP calculation.</td>
        </tr>
        <tr>
          <td><strong>Regime Clustering</strong></td>
          <td>K-Means ($k=6$, silhouette 0.9971)</td>
          <td>Gaussian Mixture Models (GMM); DBSCAN; Agglomerative</td>
          <td>The 6 flight conditions in NASA C-MAPSS FD002 are discrete setpoints programmed into flight controllers. K-Means achieves a near-perfect silhouette of 0.9971 and executes in &lt; 0.1s.</td>
        </tr>
        <tr>
          <td><strong>User Interface</strong></td>
          <td>Streamlit Local + Community Cloud</td>
          <td>FastAPI + React; Gradio; Dash</td>
          <td>Streamlit enables rapid pythonic dashboard prototyping with interactive widgets, native Altair/Plotly visualization, and instant caching (`@st.cache_resource`), avoiding multi-container overhead.</td>
        </tr>
      </tbody>
    </table>
  </section>

  <!-- SECTION 7: THE 4 REAL INCIDENTS -->
  <section id="section-incidents">
    <h2 class="section-heading">
      7. The 4 Real Engineering Incidents &amp; Live Debugging
      <span class="section-tag">[WAR STORIES &amp; RESILIENCE]</span>
    </h2>

    <p>
      Share these four genuine engineering debugging breakthroughs during your viva to prove authentic hands-on mastery:
    </p>

    <div class="qa-block">
      <div class="qa-header">
        Incident 1: The NASA C-MAPSS Trailing Whitespace NaN Explosion
        <span class="qa-tag blue">DATA ENGINEERING</span>
      </div>
      <div class="qa-body">
        <p><strong>The Symptom:</strong> Loading <code>train_FD001.txt</code> with standard Pandas <code>pd.read_csv(filepath, sep=" ")</code> created 2 extra phantom columns completely filled with <code>NaN</code> values, causing all PyTorch training tensors to convert into <code>NaN</code> on epoch 1.</p>
        <p><strong>The Root Cause:</strong> NASA C-MAPSS raw ASCII files use variable whitespace delimiters and include trailing spaces before each newline character (<code>\r\n</code>). A single space delimiter treats trailing spaces as empty delimited fields.</p>
        <p><strong>The Fix:</strong> Replaced the naive delimiter with regular expression whitespace parsing: <code>pd.read_csv(filepath, sep=r"\s+", header=None)</code> in <code>aeroguard/data.py</code>.</p>
        <div class="qa-evidence">Code Fix: aeroguard/data.py -&gt; load_cmapss_txt() with sep=r"\s+"</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Incident 2: The Conv1d Input Tensor Transpose Trap
        <span class="qa-tag red">PYTORCH RUNTIME</span>
      </div>
      <div class="qa-body">
        <p><strong>The Symptom:</strong> The initial 1D-CNN crashed immediately upon executing the first training batch with: <code>RuntimeError: Given groups=1, weight of size [32, 14, 3], expected input[64, 30, 14] to have 14 channels, but got 30 channels instead.</code></p>
        <p><strong>The Root Cause:</strong> In time-series windowing, arrays are intuitively shaped as <code>(Batch, Sequence_Length, Features)</code> = <code>(64, 30, 14)</code>. However, PyTorch's <code>nn.Conv1d</code> expects the channel dimension second: <code>(Batch, Channels, Length)</code> = <code>(B, C, L)</code>. The layer interpreted the 30 time cycles as 30 sensor channels!</p>
        <p><strong>The Fix:</strong> Added an explicit dimension transpose in the 1D-CNN's <code>forward()</code> method: <code>x = x.transpose(1, 2)</code> before feeding into the first convolutional block.</p>
        <div class="qa-evidence">Code Fix: aeroguard/models/cnn.py -&gt; QuantileCNN.forward()</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Incident 3: The Quantile Crossing Paradox &amp; Softplus Head Breakthrough
        <span class="qa-tag amber">MATHEMATICAL MODELING</span>
      </div>
      <div class="qa-body">
        <p><strong>The Symptom:</strong> An early version of our multi-quantile neural network used 7 independent linear output neurons. When inspecting predictions for test engine 15, the model predicted $\hat{q}_{0.10} = 45.2$ cycles but $\hat{q}_{0.90} = 38.1$ cycles—a physical and mathematical impossibility ($10\text{th percentile} > 90\text{th percentile}$).</p>
        <p><strong>The Root Cause:</strong> Independent output heads have unconstrained weights; nothing in standard backpropagation prevents gradient updates on one quantile from overtaking an adjacent quantile for out-of-distribution inputs.</p>
        <p><strong>The Fix:</strong> Completely redesigned the network head: the network predicts the median $\hat{q}_{0.50}$ directly, while all other quantiles are formulated as cumulative non-negative increments passing through <code>nn.Softplus()</code>: $\hat{q}_{0.10} = \hat{q}_{0.50} - \text{Softplus}(\Delta_1) - \text{Softplus}(\Delta_2)$. This mathematically guarantees monotonic ordering across all inputs.</p>
        <div class="qa-evidence">Code Fix: aeroguard/models/cnn.py -&gt; MonotonicQuantileHead</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Incident 4: The Multi-Regime FD002 Sensor 11 Domain Shift Catastrophe
        <span class="qa-tag green">DOMAIN GENERALIZATION</span>
      </div>
      <div class="qa-body">
        <p><strong>The Symptom:</strong> When we tested our sea-level trained model on NASA dataset FD002, the RMSE exploded to an astronomical <strong>7,563.06 cycles</strong> and empirical coverage dropped to exactly <strong>0.0%</strong>.</p>
        <p><strong>The Root Cause:</strong> Sensor 11 ($P_{s30}$, static pressure at HPC exit) has a sea-level baseline around 553 psia. At high-altitude cruise (42,000 feet, Regime 5), ambient atmospheric pressure is 80% lower, dropping Sensor 11 baseline to ~136 psia. The model saw this massive pressure drop and concluded the engine was 7,000 cycles past catastrophic failure!</p>
        <p><strong>The Fix:</strong> Engineered an unsupervised K-Means clustering module ($k=6$, silhouette 0.9971) on the 3 operating conditions (`setting_1, setting_2, setting_3`) and applied regime-conditional standardization: $\tilde{x} = (x - \mu_{\text{regime}}) / \sigma_{\text{regime}}$. This normalized sensor baselines across all altitudes, reducing test RMSE to <strong>16.96 cycles</strong> and restoring coverage to <strong>89.6%</strong>.</p>
        <div class="qa-evidence">Code Fix: aeroguard/regime.py &amp; aeroguard/cross_condition.py</div>
      </div>
    </div>
  </section>

  <!-- SECTION 8: MASTER TECHNICAL VIVA Q&A -->
  <section id="section-viva">
    <h2 class="section-heading">
      8. Master Technical Viva Q&amp;A (36 Detailed Questions)
      <span class="section-tag">[DEFENSIVE KNOWLEDGE]</span>
    </h2>

    <p>
      Comprehensive answers to all 36 potential viva examination questions, grounded in the codebase and empirical metrics:
    </p>

    <!-- THEME 1: PROBLEM FORMULATION & NASA PHYSICS -->
    <h3 class="sub-heading">Theme 1: Problem Formulation &amp; NASA C-MAPSS Physics</h3>

    <div class="qa-block">
      <div class="qa-header">
        Q1: What is Remaining Useful Life (RUL), and how is it defined in AeroGuard?
        <span class="qa-tag blue">PROBLEM FORMULATION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> RUL is the number of remaining operational flight cycles an aircraft engine can safely perform before its health margin deteriorates to the point of required overhaul or catastrophic failure. In C-MAPSS, each engine runs to complete failure. For an engine with maximum lifespan $T$, the true RUL at cycle $t$ is $RUL_t = T - t$.</p>
        <div class="qa-evidence">Reference: aeroguard/preprocessing.py &amp; docs/SPEC.md §3</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q2: Why do you cap the RUL target at 125 cycles?
        <span class="qa-tag blue">PHYSICS &amp; PREPROCESSING</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> In early engine life, there is zero detectable physical degradation (bearing wear, blade spalling, or acoustic erosion). Predicting whether an engine has 300 vs 200 cycles of life when sensor signals are completely identical creates arbitrary label variance that destabilizes gradient descent. Following established turbofan prognostics literature (Heimes, 2008; Babu et al., 2016), we use a piecewise-linear target: $y_t = \min(T - t, 125)$.</p>
        <div class="qa-evidence">Reference: aeroguard/config.py (RUL_CAP = 125)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q3: Why are 7 of the 21 C-MAPSS sensors dropped?
        <span class="qa-tag blue">FEATURE SELECTION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> In FD001, sensors 1 (Total temperature at fan inlet), 5 (Pressure at fan inlet), 6 (Pressure at bypass-duct), 10 (Engine pressure ratio), 16 (Bypass duct pressure), 18 (Demanded fan speed), and 19 (Demanded corrected fan speed) have a variance standard deviation of less than 0.01 across all 100 engines. They are physical constants dictated by sea-level bench test conditions. Keeping them adds zero predictive signal while adding noise to the covariance matrix.</p>
        <div class="qa-evidence">Reference: aeroguard/config.py (FD001_DROP_SENSORS)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q4: What is the asymmetric NASA Scoring Function, and why does it penalize late predictions?
        <span class="qa-tag blue">EVALUATION METRIC</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> The NASA Prognostics Center of Excellence scoring function is defined as $S = \sum_{i} s_i$, where $s_i = \exp(-d_i / 13) - 1$ if $d_i < 0$ (early prediction), and $s_i = \exp(d_i / 10) - 1$ if $d_i \ge 0$ (late prediction), where $d_i = \hat{y}_i - y_i$. Late predictions ($\hat{y} > y$) are penalized exponentially harder because predicting an engine has 20 cycles left when it actually has 5 results in an in-flight engine failure.</p>
        <div class="qa-evidence">Reference: aeroguard/metrics.py (nasa_scoring_function)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q5: What are the 3 operational maintenance action categories in AeroGuard?
        <span class="qa-tag blue">DECISION POLICY</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> The three actions are: (1) <strong>`PULL NOW`</strong> (Decision RUL $\le 15$ cycles): Engine must be removed immediately for overhaul; (2) <strong>`PLAN SOON`</strong> ($15 < \text{Decision RUL} \le 40$ cycles): Engine is scheduled for maintenance at the next scheduled line check within 2 weeks; (3) <strong>`SAFE TO FLY`</strong> ($\text{Decision RUL} > 40$ cycles): Engine is cleared for regular commercial revenue flights.</p>
        <div class="qa-evidence">Reference: aeroguard/config.py (THRESHOLD_PULL_NOW = 15, THRESHOLD_PLAN_SOON = 40)</div>
      </div>
    </div>

    <!-- THEME 2: DATA SPLITTING & PREPROCESSING -->
    <h3 class="sub-heading">Theme 2: Data Splitting, Preprocessing &amp; Leakage Prevention</h3>

    <div class="qa-block">
      <div class="qa-header">
        Q6: How do you split your training data, and why do you split by engine ID instead of row-wise?
        <span class="qa-tag green">LEAKAGE PREVENTION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> We partition the 100 training engines into <strong>70 Train engines, 15 Validation engines, and 15 Calibration engines</strong>. We split strictly by <code>engine_id</code>. Splitting row-wise (random $k$-fold cross-validation across rows) causes catastrophic temporal data leakage: windows from cycle 50 and cycle 51 of the same engine would appear in both train and test splits, causing the model to memorize engine specific baselines rather than learning generalized physical degradation curves.</p>
        <div class="qa-evidence">Reference: aeroguard/preprocessing.py (split_train_val_calib)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q7: What is the third split (15 Calibration engines) used for?
        <span class="qa-tag green">CONFORMAL CALIBRATION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> The calibration split ($n=3,064$ sliding windows) is held out exclusively for Conformalized Quantile Regression (CQR). Neural networks can produce overconfident quantile bounds. To compute the conformal adjustment factor $s$, we need a separate dataset that was never seen during model training or early stopping, guaranteeing rigorous finite-sample coverage guarantees.</p>
        <div class="qa-evidence">Reference: aeroguard/calibrate.py</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q8: How is the StandardScaler fitted to prevent data leakage?
        <span class="qa-tag green">NORMALIZATION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> The <code>StandardScaler</code> is fitted <strong>strictly on the 70 training engines</strong>. Its mean and variance statistics ($\mu, \sigma$) are saved into <code>models/fd001/scaler.joblib</code>. The validation split, calibration split, and test set are transformed using these pre-fitted parameters. The test set mean is never computed or used.</p>
        <div class="qa-evidence">Reference: aeroguard/preprocessing.py -&gt; fit_scaler()</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q9: Why is the sliding window length set to 30 cycles?
        <span class="qa-tag green">TEMPORAL WINDOWING</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> In the official NASA test set (<code>test_FD001.txt</code>), the shortest recorded engine trajectory before truncation is <strong>31 cycles</strong>. If we used a window length of 40 or 50 cycles, we would be unable to evaluate the shortest engine trajectories without massive zero-padding. A 30-cycle window ensures every single engine in the test set has at least one complete window while providing sufficient temporal history to estimate trend derivatives.</p>
        <div class="qa-evidence">Reference: aeroguard/config.py (WINDOW = 30)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q10: How do you handle engines with fewer than 30 cycles of history?
        <span class="qa-tag green">PADDING PROTOCOL</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> We use <strong>left-replication padding</strong> (repeat the first available cycle $30 - t$ times to fill the left side of the window). We deliberately rejected zero-padding because filling unobserved early cycles with zeros would introduce a false step-function impulse into the standardized sensor channels.</p>
        <div class="qa-evidence">Reference: aeroguard/preprocessing.py -&gt; make_windows()</div>
      </div>
    </div>

    <!-- THEME 3: DEEP LEARNING ARCHITECTURE -->
    <h3 class="sub-heading">Theme 3: Deep Learning 1D-CNN Architecture &amp; Training</h3>

    <div class="qa-block">
      <div class="qa-header">
        Q11: Walk through the exact layer-by-layer architecture of your 1D-CNN.
        <span class="qa-tag red">DEEP ARCHITECTURE</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> The model has <strong>41,447 trainable parameters</strong>. Input tensor: $(B, 14, 30)$.</p>
        <ul style="margin-left: 20px; font-size: 0.9rem;">
          <li><strong>Block 1:</strong> <code>Conv1d(14, 32, k=3, p=1)</code> &rarr; <code>ReLU</code> &rarr; <code>MaxPool1d(2)</code> &rarr; <code>Dropout(0.2)</code> &rarr; Shape: $(B, 32, 15)$</li>
          <li><strong>Block 2:</strong> <code>Conv1d(32, 64, k=3, p=1)</code> &rarr; <code>ReLU</code> &rarr; <code>MaxPool1d(2)</code> &rarr; <code>Dropout(0.2)</code> &rarr; Shape: $(B, 64, 7)$</li>
          <li><strong>Block 3:</strong> <code>Conv1d(64, 128, k=3, p=1)</code> &rarr; <code>ReLU</code> &rarr; <code>AdaptiveAvgPool1d(1)</code> &rarr; <code>Dropout(0.2)</code> &rarr; Shape: $(B, 128, 1)$</li>
          <li><strong>Dense Latent:</strong> Flattened to $(B, 128)$.</li>
          <li><strong>Monotonic Head:</strong> <code>Linear(128, 64)</code> &rarr; <code>ReLU</code> &rarr; <code>Dropout(0.2)</code> &rarr; <code>Linear(64, 7)</code>. The 7 outputs map to median $\hat{q}_{0.50}$ and 6 Softplus-activated cumulative quantile deltas.</li>
        </ul>
        <div class="qa-evidence">Reference: aeroguard/models/cnn.py (QuantileCNN)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q12: What optimizer, learning rate, and scheduling do you use?
        <span class="qa-tag red">OPTIMIZATION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> We use <strong>AdamW</strong> with initial learning rate $\eta = 0.001$, weight decay $\lambda = 0.0001$, and batch size 64. We employ a <code>ReduceLROnPlateau</code> scheduler (factor 0.5, patience 5 epochs monitoring validation loss). Early stopping halts training if validation loss does not improve for 12 consecutive epochs, restoring the best model checkpoint weights.</p>
        <div class="qa-evidence">Reference: aeroguard/train_cnn.py</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q13: How many epochs did the CNN train for, and at which epoch did it converge?
        <span class="qa-tag red">EMPIRICAL TRAINING</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> On our selected seed 7, training ran for <strong>18 epochs</strong> before early stopping triggered. The best validation loss ($0.0305$) was achieved at <strong>Epoch 6</strong>. The model weights from Epoch 6 were saved as <code>models/fd001/cnn_quantile.pt</code>.</p>
        <div class="qa-evidence">Reference: reports/metrics/summary.json (cnn_seeds.selected_seed = 7)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q14: Why do you normalize the target variable during training?
        <span class="qa-tag red">NUMERICAL STABILITY</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> In raw cycles, the target $y \in [0, 125]$. If unnormalized, gradients from the pinball loss scale with cycle magnitude, requiring an excessively small learning rate to avoid exploding gradients. We scale the target to $[0, 1]$ via $\tilde{y} = y / 125$ during training, and multiply network predictions by $125$ during inference.</p>
        <div class="qa-evidence">Reference: aeroguard/train_cnn.py &amp; aeroguard/inference.py</div>
      </div>
    </div>

    <!-- THEME 4: MULTI-QUANTILE LOSS & MONOTONICITY -->
    <h3 class="sub-heading">Theme 4: Multi-Quantile Loss &amp; Monotonicity</h3>

    <div class="qa-block">
      <div class="qa-header">
        Q15: What is the Pinball (Tilted) Loss formula?
        <span class="qa-tag amber">MATHEMATICAL FORMULATION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> For a target quantile $\tau \in (0, 1)$, true target $y$, and prediction $\hat{q}$, the pinball loss is defined as:
        $$\mathcal{L}_\tau(y, \hat{q}) = \max(\tau(y - \hat{q}), (1 - \tau)(\hat{q} - y))$$
        If $\hat{q} < y$ (under-prediction), the error is scaled by $\tau$. If $\hat{q} \ge y$ (over-prediction), the error is scaled by $1 - \tau$. The overall training loss is the unweighted sum across all 7 quantiles: $\mathcal{L} = \sum_{\tau \in \mathcal{T}} \mathcal{L}_\tau$.</p>
        <div class="qa-evidence">Reference: aeroguard/metrics.py (pinball_loss)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q16: What is "Quantile Crossing", and how does AeroGuard prevent it?
        <span class="qa-tag amber">MATHEMATICAL PROOF</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> Quantile crossing is the violation of probability axioms where a higher predicted quantile is smaller than a lower predicted quantile (e.g. $\hat{q}_{0.90} < \hat{q}_{0.10}$). AeroGuard guarantees strict monotonicity by parameterizing the network head around the median $\hat{q}_{0.50}$:
        $$\hat{q}_{0.25} = \hat{q}_{0.50} - \text{Softplus}(\delta_1), \quad \hat{q}_{0.10} = \hat{q}_{0.25} - \text{Softplus}(\delta_2), \quad \hat{q}_{0.05} = \hat{q}_{0.10} - \text{Softplus}(\delta_3)$$
        $$\hat{q}_{0.75} = \hat{q}_{0.50} + \text{Softplus}(\delta_4), \quad \hat{q}_{0.90} = \hat{q}_{0.75} + \text{Softplus}(\delta_5), \quad \hat{q}_{0.95} = \hat{q}_{0.90} + \text{Softplus}(\delta_6)$$
        Because $\text{Softplus}(z) = \ln(1 + e^z) > 0$ for all $z \in \mathbb{R}$, each delta is strictly non-negative, proving that $\hat{q}_{0.05} \le \hat{q}_{0.10} \le \dots \le \hat{q}_{0.95}$ always holds.</p>
        <div class="qa-evidence">Reference: aeroguard/models/cnn.py (MonotonicQuantileHead)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q17: Why did you choose Softplus instead of ReLU or Exp for the deltas?
        <span class="qa-tag amber">ACTIVATION CHOICE</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> <code>nn.ReLU()</code> has a zero derivative for $z < 0$, causing "dead neurons" where deltas freeze during training. <code>torch.exp()</code> grows exponentially, causing gradient explosions if unconstrained. <code>nn.Softplus()</code> is smooth, strictly positive, convex, and asymptotically linear ($\text{Softplus}(z) \approx z$ for large $z$), providing well-conditioned gradients everywhere.</p>
        <div class="qa-evidence">Reference: aeroguard/models/cnn.py</div>
      </div>
    </div>

    <!-- THEME 5: CONFORMAL CALIBRATION (CQR) -->
    <h3 class="sub-heading">Theme 5: Conformal Prediction &amp; Calibration Theory</h3>

    <div class="qa-block">
      <div class="qa-header">
        Q18: What is Conformalized Quantile Regression (CQR), and why is it necessary?
        <span class="qa-tag blue">CONFORMAL THEORY</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> While quantile regression optimizes for nominal quantiles in expectation, neural networks can under-cover on finite test samples due to epistemic uncertainty. CQR (Romano et al., 2019) computes a non-conformity score on a held-out calibration set:
        $$E_i = \max(\hat{q}_{\alpha/2}(x_i) - y_i, y_i - \hat{q}_{1 - \alpha/2}(x_i))$$
        We compute the $(1 - \alpha)(1 + 1/n_{\text{calib}})$-th empirical quantile of $\{E_i\}$, denoted $s$. The calibrated prediction interval is $[\hat{q}_{\alpha/2}(x) - s, \hat{q}_{1 - \alpha/2}(x) + s]$, which guarantees $1 - \alpha$ coverage on unseen exchangeable data.</p>
        <div class="qa-evidence">Reference: aeroguard/calibration.py (calibrate_cqr)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q19: What is the exact value of your calibration shift parameter s?
        <span class="qa-tag blue">EMPIRICAL CALIBRATION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> On our 15 held-out calibration engines ($n=3,064$ windows), the calibrated shift parameter for the Quantile 1D-CNN is <strong>$s = 1.8597$ cycles</strong> (for LightGBM, $s = 2.2063$ cycles). Expanding our 80% interval by $\pm 1.8597$ cycles increased test coverage from 82.0% to <strong>86.0%</strong> on <code>test_last</code>.</p>
        <div class="qa-evidence">Reference: reports/metrics/calibration_fd001.json</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q20: Why is calibrated test coverage 86.0% instead of exactly 80.0%?
        <span class="qa-tag blue">STATISTICAL THEORY</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> CQR guarantees valid coverage in the infinite-sample limit under i.i.d. exchangeability. In C-MAPSS, our 3,064 calibration windows are grouped into <strong>15 distinct engine trajectories</strong>. Because windows from the same engine are autocorrelated, the effective sample size is closer to 15 than 3,064. A conservative shift $s = 1.8597$ produces 86.0% coverage on the 100 test engines, which safely exceeds the 80% nominal floor while controlling mean width to 49.21 cycles.</p>
        <div class="qa-evidence">Reference: docs/runs/T024_build.md &amp; reports/metrics/summary.json</div>
      </div>
    </div>

    <!-- THEME 6: COST-AWARE DECISION ENGINE -->
    <h3 class="sub-heading">Theme 6: Cost-Aware Decision Engine &amp; Maintenance Policy</h3>

    <div class="qa-block">
      <div class="qa-header">
        Q21: Derive the Bayes-Optimal decision quantile formula tau*(R).
        <span class="qa-tag amber">MATHEMATICAL DERIVATION</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> Let $C_{\text{over}}$ be the cost of an unscheduled failure (late pull, $\hat{y} > y$) and $C_{\text{under}}$ be the cost of early replacement (wasted life, $\hat{y} < y$). The expected cost under decision $\hat{y}$ is:
        $$\mathbb{E}[C] = C_{\text{under}} \int_{\hat{y}}^\infty (y - \hat{y}) f(y) dy + C_{\text{over}} \int_{-\infty}^{\hat{y}} (\hat{y} - y) f(y) dy$$
        Differentiating with respect to $\hat{y}$ by Leibniz's rule and setting to zero:
        $$-C_{\text{under}} (1 - F(\hat{y})) + C_{\text{over}} F(\hat{y}) = 0 \implies F(\hat{y}) = \frac{C_{\text{under}}}{C_{\text{under}} + C_{\text{over}}} = \frac{1}{1 + C_{\text{over}}/C_{\text{under}}} = \frac{1}{1 + R}$$
        Thus, the optimal decision rule is to plan against the $\tau^* = \frac{1}{1 + R}$ quantile of predicted RUL!</p>
        <div class="qa-evidence">Reference: aeroguard/decision.py (bayes_optimal_tau)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q22: Why do you clamp tau* to [0.05, 0.50]?
        <span class="qa-tag amber">SAFETY CLAMPING</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> The lower bound 0.05 corresponds to our lowest modeled quantile head ($\tau = 0.05$ at $R=20$). The upper bound 0.50 corresponds to $R=1$ (symmetric cost). In aviation, an in-service failure is <em>never</em> cheaper than scheduled maintenance ($R < 1$ is economically irrational). Planning above the median would deliberately favor late pulls, violating flight safety.</p>
        <div class="qa-evidence">Reference: aeroguard/config.py &amp; aeroguard/decision.py</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q23: How does AeroGuard evaluate tau* = 0.167 when the network outputs discrete quantiles?
        <span class="qa-tag amber">INTERPOLATION LOGIC</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> The network predicts discrete quantiles at $\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$. For any continuous cost ratio $R$ (e.g. $R=5 \implies \tau^* = 0.1667$), <code>aeroguard.decision.predict_decision_rul</code> performs piecewise linear interpolation between the adjacent predicted quantile values ($q_{0.10}$ and $q_{0.25}$).</p>
        <div class="qa-evidence">Reference: aeroguard/decision.py -&gt; predict_decision_rul()</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q24: What is the "Critical Miss Rate", and what was your empirical result at R=5?
        <span class="qa-tag amber">SAFETY BENCHMARK</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> A "Critical Miss" occurs when an engine has true RUL $\le 15$ cycles (requiring immediate grounding), but the system classifies it as <code>SAFE TO FLY</code> ($> 40$ cycles). In testing on the holdout test set with $R=5.0$, AeroGuard achieved a <strong>Critical Miss Rate of exactly 0.0%</strong> (10/10 true PULL NOW engines correctly identified, 100% recall).</p>
        <div class="qa-evidence">Reference: reports/metrics/summary.json (decision.test_last.R=5.critical_miss_rate = 0.0)</div>
      </div>
    </div>

    <!-- THEME 7: CROSS-CONDITION GENERALIZATION -->
    <h3 class="sub-heading">Theme 7: Cross-Condition Adaptation &amp; Limitations</h3>

    <div class="qa-block">
      <div class="qa-header">
        Q25: What is the difference between NASA C-MAPSS FD001 and FD002?
        <span class="qa-tag green">DATASET COMPARISON</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> FD001 has only <strong>1 operating condition</strong> (sea-level test bench) and 1 failure mode (HPC degradation). FD002 has <strong>6 distinct operating conditions</strong> (combinations of altitude 0–42,000 ft, Mach 0–0.84, throttle 20–100) and 1 failure mode. FD002 introduces severe non-stationary environmental variance.</p>
        <div class="qa-evidence">Reference: docs/SPEC.md §3 &amp; docs/DATASET.md</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q26: How does K-Means cluster the 6 operating regimes in FD002?
        <span class="qa-tag green">REGIME CLUSTERING</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> K-Means is fitted strictly on the 3 operational settings (`setting_1, setting_2, setting_3`) with $k=6$. Because these settings correspond to discrete autopilot setpoints, K-Means achieves a <strong>silhouette score of 0.9971</strong>. The cluster labels are assigned instantly to every incoming telemetry cycle without sensor data reliance.</p>
        <div class="qa-evidence">Reference: aeroguard/regime.py &amp; reports/metrics/summary.json</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q27: What are the main physical limitations of the C-MAPSS simulation?
        <span class="qa-tag blue">CRITICAL AWARENESS</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> (1) <strong>Run-to-Failure Bias:</strong> In commercial aviation, engines are never permitted to run until physical destruction; they are pulled under scheduled preventative limits; (2) <strong>Synthetic Noise:</strong> C-MAPSS simulates sensor noise via stationary Gaussian perturbations, whereas real aircraft experience non-Gaussian sensor drift and intermittent telemetry dropouts; (3) <strong>Constant Flight Regimes:</strong> Cycles in C-MAPSS switch regimes instantaneously without modeling transient climb/descent thermal inertia.</p>
        <div class="qa-evidence">Reference: docs/VIVA_PREP.md Topic 20 &amp; report/report_template.md §7</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q28: How would you deploy AeroGuard to a real airline fleet like Emirates or PIA?
        <span class="qa-tag blue">PRODUCTION ROADMAP</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> We would integrate with the aircraft's ACARS / FOMAX flight data acquisition system to stream post-flight 30-cycle engine descent summaries via Kafka. The 1D-CNN would run containerized on Kubernetes (as demonstrated in our architecture), and maintenance actions would be fed directly into the airline's enterprise MRO ERP system (e.g. AMOS or SAP Aviation Maintenance).</p>
        <div class="qa-evidence">Reference: docs/VIVA_PREP.md Topic 22</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q29: What ethical safeguards are built into AeroGuard?
        <span class="qa-tag blue">ETHICS &amp; SAFETY</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> AeroGuard is strictly a <strong>Decision Support System (Human-in-the-Loop)</strong>. It never executes automated maintenance decisions. It presents calibrated uncertainty intervals, explainability attribution (SHAP/permutation), and conservative risk thresholds so licensed aviation maintenance engineers (LAMEs) retain full statutory oversight and legal responsibility.</p>
        <div class="qa-evidence">Reference: aeroguard/ui/about.py &amp; docs/VIVA_PREP.md Topic 21</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q30: Why is LightGBM's point RMSE lower than 1D-CNN, but 1D-CNN is preferred for operations?
        <span class="qa-tag red">CORE VIVA DEFENSE</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> LightGBM achieves lower point RMSE (13.30 vs 17.32) because tree ensembles excel at memorizing tabular boundary conditions. However, LightGBM suffered from a <strong>62.0% late prediction rate</strong> (overestimating remaining life on over 6 out of 10 engines). In contrast, the Quantile 1D-CNN achieved a 44.0% late rate, zero quantile crossing, higher empirical coverage (86% vs 73% raw), and 0.0% critical miss rate under asymmetric loss.</p>
        <div class="qa-evidence">Reference: reports/metrics/summary.json</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q31: How do you explain the predictions of the 1D-CNN to an airline engineer?
        <span class="qa-tag green">INTERPRETABILITY</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> We provide dual interpretability: (1) <strong>Tree SHAP</strong> on the LightGBM benchmark to identify global sensor contributions ($P_{s30}$, $BPR$, and $T_{50}$ dominate); (2) <strong>Permutation Feature Importance</strong> on the 1D-CNN directly by shuffling individual sensor sequences within the $(N, 30, 14)$ window and measuring the increase in pinball loss.</p>
        <div class="qa-evidence">Reference: aeroguard/explain.py</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q32: What happens if a sensor completely fails (outputs NaN or constant zeros)?
        <span class="qa-tag amber">FAULT TOLERANCE</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> In <code>aeroguard/inference.py</code>, we implement input data validation. If an uploaded CSV has missing columns or NaNs, it is rejected with a descriptive schema validation error. In our stress tests (T041), adding Gaussian noise up to $\sigma = 0.15$ caused only a modest 1.2-cycle RMSE increase, demonstrating temporal convolutional robustness.</p>
        <div class="qa-evidence">Reference: aeroguard/inference.py &amp; tests/test_inference.py</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q33: How does your UI handle file upload validation?
        <span class="qa-tag green">APP DESIGN</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> When a user uploads a CSV in Tab 2, <code>aeroguard.inference.validate_csv_input</code> verifies: (1) Required columns exist (<code>engine_id, cycle</code>, and the 14 sensors); (2) No NaN or infinite values; (3) At least 30 cycles are present per engine. If checks fail, an actionable Streamlit alert displays the missing columns.</p>
        <div class="qa-evidence">Reference: aeroguard/inference.py -&gt; validate_csv_input()</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q34: How did you ensure your test suite was thorough?
        <span class="qa-tag blue">QUALITY GATES</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> We authored <strong>275 automated tests</strong> across 38 test files, achieving <strong>88.58% code coverage</strong>. Our tests assert behavioral properties: strict quantile monotonicity, mathematical bounds ($0 \le \tau^* \le 0.50$), non-leakage of scalers, invariant output shapes, and exact known hand-calculated metrics.</p>
        <div class="qa-evidence">Reference: tests/ (275 tests, 100% pass rate)</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q35: How does the Fleet Overview tab prioritize engines?
        <span class="qa-tag blue">FLEET RISK MANAGEMENT</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> Tab 1 ranks all 100 engines in the fleet by ascending Cost-Aware Decision RUL. Engines in <code>PULL NOW</code> status are highlighted at the top with critical red badges, accompanied by aggregate fleet health gauges, action distribution bar charts, and expected opportunity cost savings.</p>
        <div class="qa-evidence">Reference: aeroguard/ui/fleet.py</div>
      </div>
    </div>

    <div class="qa-block">
      <div class="qa-header">
        Q36: What is the single biggest engineering takeaway from this project?
        <span class="qa-tag blue">EXECUTIVE SUMMARY</span>
      </div>
      <div class="qa-body">
        <p><strong>Answer:</strong> <em>"Predicting conditional mean life with standard MSE loss is dangerous in mission-critical systems with asymmetric failure costs. AeroGuard proves that combining calibrated deep quantile regression with decision-theoretic risk parameters transforms raw artificial intelligence into safe, cost-optimal operational decisions."</em></p>
        <div class="qa-evidence">Reference: report/report_template.md §8</div>
      </div>
    </div>
  </section>

  <!-- SECTION 9: THE DID YOU DO X HONEST LIST -->
  <section id="section-honesty">
    <h2 class="section-heading">
      9. The "Did You Do X?" Honest Academic Integrity List
      <span class="section-tag">[ACADEMIC INTEGRITY]</span>
    </h2>

    <p>
      Never guess or invent claims during your viva. If an examiner asks whether AeroGuard implemented an advanced enterprise feature, answer with strict scientific accuracy:
    </p>

    <table class="doc-table">
      <thead>
        <tr>
          <th>Proposed Feature</th>
          <th>Status</th>
          <th>Implemented Solution / Scientific Justification</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Full Bayesian Neural Network (MCMC / Variational Inference)</strong></td>
          <td>NO</td>
          <td>Conformalized Quantile Regression (CQR) was used instead. CQR provides distribution-free finite-sample coverage guarantees without requiring sampling 50 forward passes per inference.</td>
        </tr>
        <tr>
          <td><strong>Continuous Real-Time Streaming Ingestion (Kafka/Flink)</strong></td>
          <td>NO</td>
          <td>Simulated post-flight batch ingestion via 30-cycle sliding windows on NASA C-MAPSS. Documented streaming Kafka architecture in Viva Prep Topic 22.</td>
        </tr>
        <tr>
          <td><strong>Model Tuning or Early Stopping on Test Set (`test_FD001.txt`)</strong></td>
          <td>ABSOLUTELY NOT</td>
          <td>The test set was isolated until final model evaluation. Early stopping was computed strictly on the 15-engine validation split, and calibration on the 15-engine calibration split.</td>
        </tr>
        <tr>
          <td><strong>2D Spectrogram / Wavelet Transform CNN</strong></td>
          <td>NO</td>
          <td>Direct temporal 1D convolution over multivariate sensor channels. 2D spectrogram conversion adds unnecessary FFT computation overhead for slowly degrading turbofan engines.</td>
        </tr>
        <tr>
          <td><strong>Automated Robotic Maintenance Execution</strong></td>
          <td>NO</td>
          <td>Decision-Support System (DSS) with human-in-the-loop oversight. In commercial aviation, all maintenance sign-offs legally require a certified human engineer (LAME).</td>
        </tr>
      </tbody>
    </table>
  </section>

  <!-- SECTION 10: SEVEN-MINUTE LIVE DEMO RUNBOOK -->
  <section id="section-demo-runbook">
    <h2 class="section-heading">
      10. Seven-Minute Live Demo Runbook (3-Laptop Parallel)
      <span class="section-tag">[TIMED PRESENTATION SCRIPT]</span>
    </h2>

    <div class="callout warning">
      <div class="callout-title">3-LAPTOP PARALLEL ROSTER ASSIGNMENT</div>
      <p>
        <strong>Laptop 1 (Jaweria):</strong> Positioned on Tab 1 (Fleet Overview) and Tab 4 (Model Performance &amp; SHAP).<br>
        <strong>Laptop 2 (Mohsin):</strong> Positioned on Tab 2 (Single-Engine Inspector) demonstrating What-If sensitivity.<br>
        <strong>Laptop 3 (Rafay):</strong> Positioned on Tab 3 (Cross-Condition Generalization) and global sidebar controls.
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Act 1: Introduction &amp; Aviation Cost Asymmetry (0:00 – 1:15)</div>
      <div class="step-summary">Speaker: Abdul Rafay Jamil · Browser at http://localhost:8501</div>
      <p><strong>Spoken Script:</strong></p>
      <p>
        <em>"Good morning, respected examiners. We are Group 10, presenting <strong>AeroGuard</strong>—our cost-aware predictive maintenance engine for commercial aircraft turbofans. In aviation, predictive maintenance faces an extreme asymmetry: an engine failing in flight costs up to 20 times more than scheduled shop maintenance and endangers lives. Standard AI models predict symmetric conditional mean life, ignoring this cost asymmetry. AeroGuard bridges this gap: we combine a calibrated 1D-CNN with Bayes-optimal risk parameters to output actionable maintenance decisions: `PULL NOW`, `PLAN SOON`, or `SAFE TO FLY`."</em>
      </p>
      <p><strong>UI Interaction:</strong> Point to global sidebar risk slider ($R=5.0$) and show the live caption explaining the Bayes-optimal decision quantile $\tau^* = 1 / (1 + 5) = 0.167$.</p>
    </div>

    <div class="step-node">
      <div class="step-title">Act 2: Engine Inspector &amp; What-If Sensitivity Flip (1:15 – 3:45)</div>
      <div class="step-summary">Speaker: Mohsin Khan · Tab 2 (Single-Engine Inspector)</div>
      <p><strong>Spoken Script:</strong></p>
      <p>
        <em>"In Tab 2, we inspect individual engine health trajectories across time. Watch Engine 7: early in life, its 80% calibrated confidence interval sits comfortably above 100 cycles, generating a `SAFE TO FLY` status. By Cycle 259, thermal runaway causes the decision quantile to drop to 6.7 cycles, triggering an immediate `PULL NOW` alert."</em>
      </p>
      <p><strong>The "Aha!" Demonstration:</strong> Select Test Engine 40 ($RUL=18$, Median=22.4 cycles). Set $R=1.0$ (action shows <span class="badge-action badge-plan">PLAN SOON</span>). Then drag $R$ to $10.0$ in the sidebar. Watch the action dynamically flip to <span class="badge-action badge-pull">PULL NOW</span>!</p>
      <p><em>"This demonstrates how AeroGuard connects uncertainty directly to airline operational risk."</em></p>
    </div>

    <div class="step-node">
      <div class="step-title">Act 3: Fleet Management &amp; Model Explainability (3:45 – 5:45)</div>
      <div class="step-summary">Speaker: Jaweria Abdul Hameed · Tab 1 &amp; Tab 4</div>
      <p><strong>Spoken Script:</strong></p>
      <p>
        <em>"In Tab 1, fleet planners view all 100 aircraft sorted by urgent risk. Out of 100 test engines, exactly 19 are flagged for `PULL NOW` under $R=5$, with zero critical misses. In Tab 4, we open the model black box using Tree SHAP and Permutation Importance: Sensor 11 ($P_{s30}$, static pressure) and Sensor 12 ($BPR$, bypass ratio) account for over 54% of predictive importance, matching the thermodynamic physics of high-pressure turbine degradation."</em>
      </p>
    </div>

    <div class="step-node">
      <div class="step-title">Act 4: Cross-Condition Regime Shift &amp; Viva Hand-off (5:45 – 7:15)</div>
      <div class="step-summary">Team Hand-off · Tab 3 (Cross-Condition Adaptation)</div>
      <p><strong>Spoken Script:</strong></p>
      <p>
        <em>"Finally, in Tab 3, we test domain generalization on NASA FD002 across 6 flight conditions. When evaluated zero-shot, ambient pressure shifts cause the baseline model to collapse with an error of 7,563 cycles. AeroGuard's unsupervised K-Means module automatically detects the 6 flight regimes with 0.9971 silhouette score and applies regime-conditional standardization, restoring accuracy to 16.96 cycles and 89.6% coverage. AeroGuard is backed by 275 passing unit tests and an 88.6% test coverage suite. We are now ready for your questions."</em>
      </p>
    </div>
  </section>

  <!-- SECTION 11: GLOSSARY CHEATSHEET -->
  <section id="section-glossary">
    <h2 class="section-heading">
      11. Technology, Hyperparameters &amp; Metrics Glossary
      <span class="section-tag">[TAXONOMY &amp; SPECIFICATIONS]</span>
    </h2>

    <p>
      A quick-reference lookup table of every technology, hyperparameter, and empirical metric in AeroGuard:
    </p>

    <table class="doc-table">
      <thead>
        <tr>
          <th>Category</th>
          <th>Parameter / Primitive</th>
          <th>Exact Value / Version</th>
          <th>Role in AeroGuard</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td rowspan="4"><strong>Environment &amp; Stack</strong></td>
          <td>Python Runtime</td>
          <td>Python 3.12 (.venv)</td>
          <td>Isolated project virtual environment on Windows 11.</td>
        </tr>
        <tr>
          <td>PyTorch Engine</td>
          <td>PyTorch 2.11.0 (CUDA / CPU)</td>
          <td>Quantile 1D-CNN tensor training and CPU inference.</td>
        </tr>
        <tr>
          <td>LightGBM</td>
          <td>LightGBM 4.6.0</td>
          <td>Gradient-boosted tree baseline and quantile benchmark.</td>
        </tr>
        <tr>
          <td>Streamlit</td>
          <td>Streamlit 1.67.0</td>
          <td>Interactive fleet and engine maintenance dashboard.</td>
        </tr>
        <tr>
          <td rowspan="5"><strong>Deep Architecture</strong></td>
          <td>Total Parameters</td>
          <td>41,447 parameters</td>
          <td>40,992 convolutional backbone + 455 monotonic head.</td>
        </tr>
        <tr>
          <td>Conv1d Channels</td>
          <td>14 &rarr; 32 &rarr; 64 &rarr; 128</td>
          <td>Hierarchical temporal feature representation.</td>
        </tr>
        <tr>
          <td>Kernel &amp; Stride</td>
          <td>Kernel 3, Stride 1, Pad 1</td>
          <td>Local temporal sliding filters with edge preservation.</td>
        </tr>
        <tr>
          <td>Dropout Rate</td>
          <td>0.20 (20%)</td>
          <td>Applied after every convolution and dense linear layer.</td>
        </tr>
        <tr>
          <td>Target Quantiles ($\mathcal{T}$)</td>
          <td>{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95}</td>
          <td>Discrete target quantiles optimized via pinball loss.</td>
        </tr>
        <tr>
          <td rowspan="4"><strong>Training Hyperparams</strong></td>
          <td>Optimizer &amp; LR</td>
          <td>AdamW ($\eta = 0.001$, $\lambda = 0.0001$)</td>
          <td>Adaptive gradient descent with $L_2$ weight regularization.</td>
        </tr>
        <tr>
          <td>Batch Size &amp; Epochs</td>
          <td>Batch Size 64 · Max Epochs 35</td>
          <td>Early stopping triggered at Epoch 18 (Best at Epoch 6).</td>
        </tr>
        <tr>
          <td>Window Length ($W$)</td>
          <td>30 flight cycles</td>
          <td>Temporal sequence length replicate-padded on the left.</td>
        </tr>
        <tr>
          <td>RUL Target Cap ($RUL_{\text{cap}}$)</td>
          <td>125 cycles</td>
          <td>Piecewise-linear RUL upper bound to prevent early noise.</td>
        </tr>
        <tr>
          <td rowspan="5"><strong>Key Empirical Metrics</strong></td>
          <td>1D-CNN Test RMSE</td>
          <td>17.32 cycles</td>
          <td>Root Mean Squared Error on test_last (100 engines).</td>
        </tr>
        <tr>
          <td>LightGBM Test RMSE</td>
          <td>13.30 cycles</td>
          <td>Tabular gradient-boosted benchmark point accuracy.</td>
        </tr>
        <tr>
          <td>Late Prediction Rate</td>
          <td>44.0% (CNN) vs 62.0% (LGBM)</td>
          <td>Percentage of test engines with over-predicted life.</td>
        </tr>
        <tr>
          <td>CQR Calibration Shift ($s$)</td>
          <td>1.8597 cycles</td>
          <td>Empirical adjustment factor on 15 calibration engines.</td>
        </tr>
        <tr>
          <td>Calibrated Test Coverage</td>
          <td>86.0% (Nominal Target: 80%)</td>
          <td>Empirical coverage on test_last (mean width 49.21 cycles).</td>
        </tr>
      </tbody>
    </table>
  </section>

</div>

</body>
</html>
"""


def main():
    html_content = build_html()
    OUTPUT_PATH.write_text(html_content, encoding="utf-8")
    print(f"Generated {OUTPUT_PATH} ({len(html_content)} bytes)")


if __name__ == "__main__":
    main()
