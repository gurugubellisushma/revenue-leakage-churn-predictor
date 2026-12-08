import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb

st.set_page_config(page_title="Revenue Leakage & Churn Command Center", layout="wide")
[![Open in Streamlit](https://streamlit.io)](https://streamlit.app)

# Core Audit & Prediction Pipeline Function
def run_audit_and_churn_pipeline(raw_df):
    df = raw_df.copy()

    # 1. Automated Revenue Leakage Audit
    plan_price = {"Basic": 50, "Pro": 150, "Enterprise": 500}
    plan_limit = {"Basic": 200, "Pro": 600, "Enterprise": 1000}

    df["audit_base_price"] = df["plan"].map(plan_price).fillna(50)
    df["audit_overage_units"] = (df["usage_units"] - df["plan"].map(plan_limit).fillna(200)).clip(lower=0)
    df["audit_overage_fee"] = df["audit_overage_units"] * 0.20

    valid_discount = np.where(df["discount_expired"] == 0, df["discount_pct"] / 100.0, 0.0)
    df["audit_expected_bill"] = (df["audit_base_price"] * (1 - valid_discount)) + df["audit_overage_fee"]
    df["total_leakage"] = (df["audit_expected_bill"] - df["collected_amount"]).round(2).clip(lower=0)

    def identify_leakage_reason(row):
        if row["total_leakage"] <= 0.01:
            return "No Leakage"
        reasons = []
        if row["discount_expired"] == 1 and row["discount_pct"] > 0:
            reasons.append("Expired Discount Applied")
        if row["audit_overage_fee"] > 0 and row["actual_billed"] < (row["audit_expected_bill"] - 0.01):
            reasons.append("Unbilled Usage Overage")
        if row["payment_status"] != "Paid":
            reasons.append(f"Uncollected ({row['payment_status']} Payment)")
        return " + ".join(reasons) if reasons else "Billing Discrepancy"

    df["leakage_reason"] = df.apply(identify_leakage_reason, axis=1)

    # 2. Churn Risk Scoring
    features = [
        "plan", "tenure_months", "usage_units", "support_tickets",
        "discount_pct", "discount_expired", "payment_status",
        "audit_overage_units", "total_leakage"
    ]

    base_df = pd.read_csv("data/customer_billing.csv")
    base_df["audit_overage_units"] = (base_df["usage_units"] - base_df["plan"].map(plan_limit)).clip(lower=0)
    base_df["total_leakage"] = (base_df["expected_bill"] - base_df["collected_amount"]).clip(lower=0)

    if "churned" in df.columns and df["churned"].nunique() > 1:
        train_df = df
    else:
        train_df = base_df

    X_train = pd.get_dummies(train_df[features], drop_first=True)
    y_train = train_df["churned"]

    X_target = pd.get_dummies(df[features], drop_first=True).reindex(columns=X_train.columns, fill_value=0)

    imbalance_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        scale_pos_weight=imbalance_ratio,
        random_state=42,
        eval_metric="logloss"
    )
    model.fit(X_train, y_train)

    # 3. Plain-English Explainability & Financial Risk
    def explain_churn_risk(row):
        drivers = []
        if row["support_tickets"] >= 3:
            drivers.append(f"High Support Tickets ({row['support_tickets']})")
        if row["payment_status"] != "Paid":
            drivers.append(f"Payment {row['payment_status']}")
        if row["tenure_months"] < 6:
            drivers.append(f"New Account ({row['tenure_months']} mo)")
        if row["audit_overage_units"] > 150:
            drivers.append(f"Heavy Overage (+{int(row['audit_overage_units'])} units)")
        return " + ".join(drivers) if drivers else "General Usage Pattern"

    df["churn_probability"] = model.predict_proba(X_target)[:, 1].round(3)
    df["churn_drivers"] = df.apply(explain_churn_risk, axis=1)
    df["annual_expected_value"] = df["audit_expected_bill"] * 12
    df["annual_revenue_at_risk"] = (df["churn_probability"] * df["annual_expected_value"] + (df["total_leakage"] * 12)).round(2)

    df["risk_tier"] = pd.cut(
        df["churn_probability"],
        bins=[-0.01, 0.30, 0.65, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )
    return df

# --- SIDEBAR: DATA UPLOAD & FILTERS ---
st.sidebar.header("1. Data Source")
uploaded_file = st.sidebar.file_uploader("Upload Billing CSV or Excel", type=["csv", "xlsx"])

sample_template = pd.read_csv("data/customer_billing.csv").drop(columns=["expected_bill", "churned"], errors="ignore").head(10)
st.sidebar.download_button(
    label="Download Input Template (CSV)",
    data=sample_template.to_csv(index=False).encode("utf-8"),
    file_name="billing_upload_template.csv",
    mime="text/csv"
)

if uploaded_file is not None:
    raw_input = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
    required_cols = {"customer_id", "plan", "tenure_months", "usage_units", "support_tickets", "discount_pct", "discount_expired", "payment_status", "actual_billed", "collected_amount"}
    missing = required_cols - set(raw_input.columns)
    if missing:
        st.error(f"Uploaded file is missing required columns: {', '.join(missing)}")
        st.stop()
    df = run_audit_and_churn_pipeline(raw_input)
    st.sidebar.success(f"Analyzed {len(df):,} uploaded records!")
else:
    df = pd.read_csv("data/churn_and_leakage_action_plan.csv")
    st.sidebar.info("Showing default dataset (1,000 accounts). Upload a file above to analyze custom data.")

st.sidebar.divider()
st.sidebar.header("2. Filter Accounts")
selected_plans = st.sidebar.multiselect("Subscription Plan", options=df["plan"].unique(), default=df["plan"].unique())
selected_tiers = st.sidebar.multiselect("Churn Risk Tier", options=["High Risk", "Medium Risk", "Low Risk"], default=["High Risk", "Medium Risk", "Low Risk"])
only_leaking = st.sidebar.checkbox("Show Only Accounts with Revenue Leakage", value=False)

filtered_df = df[(df["plan"].isin(selected_plans)) & (df["risk_tier"].isin(selected_tiers))]
if only_leaking:
    filtered_df = filtered_df[filtered_df["total_leakage"] > 0]

# --- MAIN DASHBOARD ---
st.title("Revenue Leakage & Customer Churn Command Center")
st.markdown("Automated billing audit, XGBoost churn risk scoring, and financial recovery prioritization.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accounts Shown", f"{len(filtered_df):,}")
col2.metric("Monthly Revenue Leaked", f"${filtered_df['total_leakage'].sum():,.2f}")
col3.metric("High-Risk Accounts", f"{(filtered_df['risk_tier'] == 'High Risk').sum():,}")
col4.metric("Annual Revenue at Risk", f"${filtered_df['annual_revenue_at_risk'].sum():,.2f}")

st.divider()

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    st.subheader("Monthly Revenue Leaked by Root Cause")
    leak_summary = filtered_df[filtered_df["total_leakage"] > 0].groupby("leakage_reason")["total_leakage"].sum().sort_values(ascending=False)
    if not leak_summary.empty:
        st.bar_chart(leak_summary)
    else:
        st.info("No revenue leakage in the current filter selection.")

with chart_col2:
    st.subheader("Annual Revenue at Risk by Plan")
    plan_risk = filtered_df.groupby("plan")["annual_revenue_at_risk"].sum().sort_values(ascending=False)
    st.bar_chart(plan_risk)

st.divider()

st.subheader("Prioritized Retention & Billing Recovery Queue")
display_cols = ["customer_id", "plan", "risk_tier", "churn_probability", "total_leakage", "annual_revenue_at_risk", "churn_drivers", "leakage_reason"]
st.dataframe(filtered_df[display_cols].sort_values(by="annual_revenue_at_risk", ascending=False), width="stretch", hide_index=True)

st.download_button(
    label="Download Filtered Action Plan (CSV)",
    data=filtered_df[display_cols].to_csv(index=False).encode("utf-8"),
    file_name="filtered_retention_action_plan.csv",
    mime="text/csv"
)
