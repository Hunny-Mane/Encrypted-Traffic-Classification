# Encrypted Traffic Classification with SHAP, Tree-Path Attribution, and Confidence-Gated LLM Policy Triage

**Course:** SENG 5070 – Applied Machine Learning  
**Author:** Hunny Mane  
**Date:** December 14, 2026

## Overview
This project investigates encrypted network traffic categorization on **CIC-Darknet2020** (`Darknet.CSV`) using flow-level transport metadata without payload decryption. Beyond baseline classification (`Random Forest`), the repository addresses five critical methodological evaluations:

1. **TCP Initial Window & OS-Configuration Ablation:** Quantifies classification stability when removing `FWD Init Win Bytes`, `Bwd Init Win Bytes`, port/protocol/header/flag metadata, and rate/volume counters (`Tier 0` → `Tier 3`).
2. **Dual-Use Policy Framing (Traffic Type vs. Threat Detection):** Distinguishes protocol encapsulation detection (`VPN`, `Tor`, `Regular`) from malicious threat attribution.
3. **Label Taxonomy Reformulation:** Evaluates both the standard 4-class benchmark (`Non-Tor`, `NonVPN`, `VPN`, `Tor`), a semantically mutually exclusive 3-class taxonomy (`Regular`, `VPN`, `Tor`), and binary tunnel detection (`Regular` vs. `Tunneled`).
4. **Confidence Calibration, Abstention Gating & Error-Propagation Audit:** Measures ECE/Brier calibration and implements a probability + margin gate ($P \ge 0.85$, $\Delta \ge 0.30$) so uncertain or misclassified flows abstain rather than triggering misleading LLM triage recommendations.
5. **Generalization Stress Tests:** Evaluates 5-fold Stratified CV, 5-seed sensitivity, **Host-Disjoint (`Src IP`)** 5-fold CV, and **Date-Disjoint** campaign-tail splits alongside learning curves and hyperparameter sensitivity.

---

## Repository Structure

| File / Directory | Purpose |
| :--- | :--- |
| `run_experiments.py` | End-to-end reproducible experiment suite (dataset forensics, 5-fold CV baselines, 3-class/binary reformulation, 4-tier feature ablation, host-disjoint & date-disjoint stress tests, calibration audit, and figure generation) |
| `Project.ipynb` | Exploratory notebook: EDA, preprocessing, SHAP global/beeswarm/waterfall analysis, and confidence-gated multi-LLM explainer |
| `app.py` / `start_app.bat` | Interactive Streamlit localhost web application with single-flow inspection, exact per-flow tree-path contributions, batch CSV classification, and calibrated policy triage |
| `model_artifacts/` | Saved Random Forest bundle (`rf_model_bundle.joblib`) and stratified test samples (`sample_flows.csv`) for the web UI |
| `report_assets/` | Machine-readable experiment results (`experiment_results.json`) and 300-DPI report figures (`fig1_*.png` – `fig6_*.png`) |
| `Darknet.CSV` | CIC-Darknet2020 raw flow dataset (~73.3 MB, 158,616 rows × 85 columns) included for direct reproduction |
| `Final_Project_Report.pdf` | Graduate final project report (IEEE citations, methodology, experimental results, and critical discussion) |
| `requirements.txt` | Python package dependencies |
| `.gitignore` | Excludes Python/Jupyter caches, local `.env`/secrets, and OS files from Git |

---

## Dataset Access
The experiments use **CIC-Darknet2020** (`Darknet.CSV`) published by the Canadian Institute for Cybersecurity, University of New Brunswick:
- Download link: https://www.unb.ca/cic/datasets/darknet2020.html
- `Darknet.CSV` is included directly in the repository root for immediate reproduction of `run_experiments.py` and `Project.ipynb` (`app.py` also runs directly out-of-the-box from `model_artifacts/`).

---

## Setup & Reproduction Instructions

1. **Install dependencies (Python 3.10+):**
   ```bash
   pip install -r requirements.txt
   ```

2. **Reproduce all experiments and report figures:**
   ```bash
   python run_experiments.py
   ```
   This script runs all cross-validation benchmarks, feature ablations, host-disjoint and date-disjoint generalization splits, calibration audits, and outputs `report_assets/experiment_results.json` plus `report_assets/fig1_*.png` through `fig6_*.png`.

3. **Run the Jupyter Notebook (`Project.ipynb`):**
   ```bash
   jupyter notebook Project.ipynb
   ```
   Execute cells sequentially top-to-bottom (`random_state=42` fixed throughout).

4. **Launch the interactive localhost web application:**
   ```bash
   streamlit run app.py
   ```
   *(Or double-click `start_app.bat` on Windows, then open `http://localhost:8501`.)*

---

## API Key & Security Policy
No API keys or credentials are stored in source files. Both `Project.ipynb` (via `getpass`) and `app.py` (via masked sidebar input or `GEMINI_API_KEY` / `OPENAI_API_KEY` environment variables) request optional LLM keys strictly at runtime in memory. When no key is supplied or a provider request fails, the explainer falls back cleanly to the deterministic calibrated offline synthesizer.

---

## Code Provenance, Reused Models, and External Resources
- **Author-Written Code (Original Implementation):** `run_experiments.py`, `app.py`, `Project.ipynb`, and `start_app.bat` were authored for this project.
- **Reused ML Algorithms, Frameworks & Trained Artifacts:** Classical classifiers and preprocessing/evaluation utilities from `scikit-learn` (`RandomForestClassifier`, `HistGradientBoostingClassifier`, `ExtraTreesClassifier`, `LogisticRegression`, `DummyClassifier`, `SimpleImputer`, `StandardScaler`, `StratifiedKFold`, `StratifiedGroupKFold`, `permutation_importance`) are trained from scratch on CIC-Darknet2020. No externally pretrained tabular classifier weights are used; `model_artifacts/rf_model_bundle.joblib` is the author's trained Random Forest bundle.
- **Explainability Methods:** `shap.TreeExplainer` (Lundberg et al., *Nature Machine Intelligence*, 2020) in `Project.ipynb`, and exact Saabas tree-path probability decomposition (Palczewska et al., *Springer*, 2014) implemented over `scikit-learn` decision tree arrays in `run_experiments.py` and `app.py`.
- **External Pretrained LLMs (Optional Runtime APIs Only):** Google Gemini (`gemini-2.5-flash`, `gemini-2.0-flash` via `google-genai`) and OpenAI (`gpt-4o-mini` via `openai`) accessed strictly via user-supplied runtime keys; no API keys or external model weights are stored in the repository, and a deterministic calibrated offline explainer is included as fallback.
- **External Dataset:** CIC-Darknet2020 (`Darknet.CSV`), Canadian Institute for Cybersecurity, University of New Brunswick (`https://www.unb.ca/cic/datasets/darknet2020.html`, A. H. Lashkari, G. Kaur, and A. Rahali, "DIDarknet: A Contemporary Approach to Detect and Characterize the Darknet Traffic using Deep Image Learning," *ICCNS 2020*), combining ISCX-VPN2016 and ISCX-Tor2017.
- **Third-Party Python Packages:** Listed in `requirements.txt` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `streamlit`, `shap`, `google-genai`, `openai`).
