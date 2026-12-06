# AeroGuard — Final Hand-Off & Submission Summary

**Course:** AI2002 Artificial Intelligence (Fall 2026)  
**Institution:** National University of Computer & Emerging Sciences (FAST-NUCES), Islamabad Campus  
**Project:** AeroGuard: Cost-Aware Predictive Maintenance System for Turbofan Jet Engines  
**Group:** 10 (Section SE-A)  
**Team Members:**  
1. **Abdul Rafay Jamil (24i-3177)** — UI Architecture, Fleet Manager & Presentation Lead  
2. **Mohsin Khan (24i-3135)** — Deep Learning & Uncertainty Lead (1D-CNN, CQR, Risk Sensitivity)  
3. **Jaweria Abdul Hameed (24i-3025)** — Data Engineering & Tabular Benchmarks Lead (LightGBM, SHAP, Fleet)  

---

## 1. Final Submission Archive

- **Archive File Path:** `dist/AeroGuard_Group10.zip`
- **File Inventory Manifest:** `dist/CONTENTS.txt` (complete file table, relative paths, and uncompressed byte sizes)
- **Archive File Size:** `74,311,391` bytes (~`70.87 MB`, well under the `200 MB` course ceiling; `242` files, including the evaluation notebook and both exhibition videos)
- **Archive SHA-256 Hash:** printed at the end of `python scripts/make_submission.py` and stored next to the archive in `AeroGuard_Group10.zip.sha256` (a file inside the ZIP cannot contain the ZIP's own hash)

*(Verified via `Get-FileHash -Algorithm SHA256 dist/AeroGuard_Group10.zip` on Windows 11 PowerShell.)*

---

## 2. Deliverables Status Matrix

| Deliverable | Formats / Primary Path | Verified Status | Key Metrics / Artifacts |
|---|---|:---:|---|
| **Source Code & Package** | `aeroguard/`, `app.py`, `pyproject.toml`, `requirements.txt` | **COMPLETE** | Production-ready package, 296 passing tests, 0 lint warnings |
| **Comprehensive Report** | `report/AeroGuard_Report.docx`, `report/AeroGuard_Report.pdf` | **COMPLETE** | 63 pages, 39 figures, 5 tables, Path A declared, zero placeholder tags |
| **Presentation Deck** | `slides/AeroGuard_Slides.pptx`, `slides/AeroGuard_Slides.pdf` | **COMPLETE** | 22 widescreen slides with full speaker notes and dynamic metrics |
| **Live Web Application** | `app.py` (Local Port `8501` / `8502`) & GitHub Remote | **COMPLETE** | 4 operational tabs, sub-second latency (<0.6s), offline ready |
| **Empirical Evidence** | `reports/metrics/summary.json`, `docs/TEST_EVIDENCE.md` | **COMPLETE** | CNN RMSE 17.32, CQR 86.0%, Miss Rate 0.0%, 11 screenshots |

---

## 3. Demo-Day Launch & Execution Commands

Run from the repository root (or inside the extracted ZIP folder) using Windows PowerShell:

```powershell
# 1. Verify virtual environment Python version
.\.venv\Scripts\python.exe --version

# 2. Launch the live Streamlit interactive dashboard (default port 8501)
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501

# 3. Fallback launch if port 8501 is occupied
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502

# 4. Run automated end-to-end dry-run demo & mock viva verification
.\.venv\Scripts\python.exe scripts/dry_run_demo.py
```

---

## 4. Immediate Student Action Items (Human-Only Required Steps)

Only registered Group 10 students can perform the following final milestones:

1. **Deploy on Streamlit Community Cloud (Worth 5 Marks on Rubric #6):**
   - Sign in at [https://share.streamlit.io](https://share.streamlit.io) with GitHub OAuth (private repo `mohsinkhandevs/aeroguard-ai2002-group10`, branch `main`, main file `app.py`, Advanced Settings → **Python 3.12**) per `docs/DEPLOYMENT.md` §4.
   - Record the live `https://...streamlit.app` URL in `docs/TEAM.md` and `README.md`, then re-run `report/build_report.py`, `scripts/export_pdfs.py`, and `scripts/make_submission.py` so the final report and ZIP include the live URL.

2. **Submit Archive to Google Classroom:**
   - **Who:** Exactly **one** team member (Abdul Rafay Jamil, Mohsin Khan, or Jaweria Abdul Hameed).
   - **What:** Upload the pre-verified submission archive `dist/AeroGuard_Group10.zip`.
   - **Deadline:** **Sunday 06 December 2026, 23:59 PKT** (strictly enforced by FAST-NUCES portal).
   - **Verification:** Confirm that Google Classroom confirms receipt of `AeroGuard_Group10.zip` (~48.3 MB).

3. **Conduct In-Person Demonstration & Viva Examination (All 3 Laptops Required!):**
   - **When:** **07–09 December 2026** during Group 10's assigned viva evaluation slot.
   - **Mandatory Rubric Rule (-20% Deduction if Violated):** **All 3 group members MUST bring their own laptop with AeroGuard running in parallel (`streamlit run app.py`)** during the demonstration.
   - **Duration:** 6 to 8 minutes live presentation, followed by 3 to 5 minutes viva Q&A.
   - **Demo Protocol:** Follow `docs/DEMO_SCRIPT.md` step by step (timed 7 min 15 sec rehearsal).
   - **Viva Preparation:** Study the corrected `docs/VIVA_PREP.md` (44 comprehensive questions & answers across 22 topics aligned with `aeroguard/models/cnn.py`).
   - **Contingency:** Keep `slides/AeroGuard_Slides.pptx` minimized as an offline visual fallback.
