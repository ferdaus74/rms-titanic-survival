# 🚢 RMS Titanic Survival Intelligence Dashboard

A maritime glassmorphism **Machine Learning & Interactive Data Visualization** dashboard built with **Streamlit**, **Plotly**, and **Scikit-Learn** for the **CIS313L Lab Project**.

## ✨ Highlights
- **Cinematic Maritime UI:** Custom RMS Titanic moonlit ocean backdrop with frosted-glass KPI cards and tabs.
- **Interactive Plotly Visuals:** Hoverable Donut, Grouped Bar, Overlay Histogram, ROC-AUC Curves, and Confusion Matrices.
- **Model Benchmarking:** Decision Tree vs. Baseline Random Forest (200) vs. Tuned Random Forest (500).
- **Fairness & Feature Drivers:** Subgroup accuracy/precision/recall across Gender & Ticket Class plus feature importance rankings.
- **Live Survival Simulator:** Real-time passenger survival probability predictor in the sidebar.

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Repository Files
- `app.py` — Main Streamlit dashboard application
- `titanic_bg.png` — Custom RMS Titanic background visual
- `requirements.txt` — Python dependencies
- `train.csv`, `test.csv`, `gender_submission.csv` — Titanic datasets
- `242-16-074-cis313l-labproject-passenger-survival.ipynb` — Lab notebook
