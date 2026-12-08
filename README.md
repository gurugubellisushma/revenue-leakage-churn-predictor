# Automated Revenue Leakage & Customer Churn Command Center
[![Open in Streamlit](https://streamlit.io)](https://streamlit.app)


An end-to-end Python, XGBoost, and Streamlit application that audits SaaS/subscription billing records for revenue leakage, predicts customer churn risk, and prioritizes accounts by **Annual Revenue at Risk**.

## Key Features
* **Automated Billing & Leakage Audit (`src/detect_leakage.py`):** Recalculates expected invoices against actual billed and collected amounts to flag expired discounts, unbilled usage overages, and failed/pending payments.
* **Tuned Churn Prediction & Explainability (`src/predict_churn.py`):** Uses a class-balanced `XGBClassifier` (`ROC-AUC: 0.920`, `Recall: 0.71`) paired with plain-English risk drivers (e.g., high support tickets, failed payments, heavy overages).
* **Interactive Command Center (`src/app.py`):** A Streamlit web dashboard featuring executive KPIs, root-cause charts, risk filtering, live CSV/Excel file uploads, and one-click action plan exports.

## Project Structure
```text
├── data/                   # Raw billing datasets and generated audit/action reports
├── notebooks/              # Exploratory data analysis notebooks
├── src/
│   ├── generate_data.py    # Generates synthetic SaaS customer & billing data
│   ├── detect_leakage.py   # Rule-based billing auditor
│   ├── predict_churn.py    # Tuned XGBoost churn model & risk prioritizer
│   └── app.py              # Interactive Streamlit dashboard with CSV/Excel upload
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Quick Start (Windows)
1. **Create and activate a virtual environment:**
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Generate sample data & run the pipeline:**
   ```powershell
   python src/generate_data.py
   python src/detect_leakage.py
   python src/predict_churn.py
   ```
4. **Launch the dashboard:**
   ```powershell
   streamlit run src/app.py
   ```
