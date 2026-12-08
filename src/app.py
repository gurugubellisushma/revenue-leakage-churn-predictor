import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb

# SEO-friendly page title, icon, and description
st.set_page_config(
    page_title="Revenue Leakage & Customer Churn Command Center | SaaS Billing Audit AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

def recommend_next_action(row):
    actions = []
    if row["payment_status"] != "Paid":
        actions.append("Retry Payment + Finance Outreach")
    if row["discount_expired"] == 1 and row["discount_pct"] > 0:
        actions.append("Remove Expired Discount & Re-issue Invoice")
    if row["audit_overage_fee"] > 0 and row["actual_billed"] < (row["audit_expected_bill"] - 0.01):
        actions.append("Bill Uncaptured Usage Overage")
    if row["support_tickets"] >= 3:
        actions.append("Assign Senior CSM + Escalate Support Tickets")
    elif row["churn_probability"] >= 0.65:
        actions.append("Executive Check-In + Loyalty Offer")
    elif row["tenure_months"] < 6 and row["churn_probability"] >= 0.30:
        actions.append("Trigger Guided Onboarding Call")
    return " | ".join(actions) if actions else "Standard Automated Nurture"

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

    train_df = df if ("churned" in df.columns and df["churned"].nunique() > 1) else base_df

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
    df["churn_score_100"] = (df["churn_probability"] * 100).round(1)
    df["churn_drivers"] = df.apply(explain_churn_risk, axis=1)
    df["recommended_action"] = df.apply(recommend_next_action, axis=1)
    df["annual_expected_value"] = df["audit_expected_bill"] * 12
    df["annual_revenue_at_risk"] = (df["churn_probability"] * df["annual_expected_value"] + (df["total_leakage"] * 12)).round(2)

    df["health_tier"] = pd.cut(
        df["churn_score_100"],
        bins=[-1, 20, 40, 60, 80, 101],
        labels=["Healthy", "Watch", "At Risk", "High Risk", "Critical"]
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
    base_raw = pd.read_csv("data/customer_billing.csv")
    df = run_audit_and_churn_pipeline(base_raw)
    st.sidebar.info("Showing live scored default dataset (1,000 accounts).")

st.sidebar.divider()
st.sidebar.header("2. Filter Accounts")
selected_plans = st.sidebar.multiselect("Subscription Plan", options=df["plan"].unique(), default=df["plan"].unique())
selected_tiers = st.sidebar.multiselect("Customer Health Tier", options=["Critical", "High Risk", "At Risk", "Watch", "Healthy"], default=["Critical", "High Risk", "At Risk", "Watch", "Healthy"])
only_leaking = st.sidebar.checkbox("Show Only Accounts with Revenue Leakage", value=False)

filtered_df = df[(df["plan"].isin(selected_plans)) & (df["health_tier"].isin(selected_tiers))]
if only_leaking:
    filtered_df = filtered_df[filtered_df["total_leakage"] > 0]

# --- MAIN DASHBOARD ---
st.title("📊 Revenue Leakage & Customer Churn Command Center")
st.markdown("AI-powered SaaS billing auditor, XGBoost churn risk scoring, and automated retention playbooks.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accounts Audited", f"{len(filtered_df):,}")
col2.metric("Monthly Revenue Leaked", f"${filtered_df['total_leakage'].sum():,.2f}")
col3.metric("Critical & High-Risk Accounts", f"{filtered_df['health_tier'].isin(['Critical', 'High Risk']).sum():,}")
col4.metric("Annual Revenue at Risk", f"${filtered_df['annual_revenue_at_risk'].sum():,.2f}")

st.divider()

# Two-Tab Layout inspired by Enterprise RevOps Platforms
tab1, tab2 = st.tabs(["💰 Revenue & Billing Audit", "🩺 Customer Health & Retention Playbook"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Monthly Revenue Leaked by Root Cause")
        leak_summary = filtered_df[filtered_df["total_leakage"] > 0].groupby("leakage_reason")["total_leakage"].sum().sort_values(ascending=False)
        if not leak_summary.empty:
            st.bar_chart(leak_summary)
        else:
            st.info("No revenue leakage in the current filter selection.")
    with c2:
        st.subheader("Annual Revenue at Risk by Subscription Plan")
        plan_risk = filtered_df.groupby("plan")["annual_revenue_at_risk"].sum().sort_values(ascending=False)
        st.bar_chart(plan_risk)

with tab2:
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Customer Distribution by 5-Tier Health Score")
        tier_counts = filtered_df["health_tier"].value_counts().reindex(["Critical", "High Risk", "At Risk", "Watch", "Healthy"]).fillna(0)
        st.bar_chart(tier_counts)
    with c4:
        st.subheader("Top Recommended Interventions")
        action_counts = filtered_df["recommended_action"].value_counts().head(6)
        st.bar_chart(action_counts)

st.divider()

st.subheader("Prioritized Retention & Billing Recovery Queue")
display_cols = [
    "customer_id", "plan", "health_tier", "churn_score_100",
    "total_leakage", "annual_revenue_at_risk", "churn_drivers",
    "leakage_reason", "recommended_action"
]
st.dataframe(
    filtered_df[display_cols].sort_values(by="annual_revenue_at_risk", ascending=False),
    width="stretch",
    hide_index=True
)

st.download_button(
    label="Download Full Action & Intervention Plan (CSV)",
    data=filtered_df[display_cols].to_csv(index=False).encode("utf-8"),
    file_name="revops_action_playbook.csv",
    mime="text/csv"
)
