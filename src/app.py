import streamlit as st
import pandas as pd

st.set_page_config(page_title="Revenue Leakage & Churn Command Center", layout="wide")

# Load the processed action plan
@st.cache_data
def load_data():
    return pd.read_csv("data/churn_and_leakage_action_plan.csv")

df = load_data()

# Header
st.title("Revenue Leakage & Customer Churn Command Center")
st.markdown("Automated billing audit and XGBoost churn risk prioritization.")

# Sidebar Filters
st.sidebar.header("Filter Accounts")
selected_plans = st.sidebar.multiselect(
    "Subscription Plan",
    options=df["plan"].unique(),
    default=df["plan"].unique()
)
selected_tiers = st.sidebar.multiselect(
    "Churn Risk Tier",
    options=["High Risk", "Medium Risk", "Low Risk"],
    default=["High Risk", "Medium Risk", "Low Risk"]
)
only_leaking = st.sidebar.checkbox("Show Only Accounts with Revenue Leakage", value=False)

# Apply Filters
filtered_df = df[
    (df["plan"].isin(selected_plans)) &
    (df["risk_tier"].isin(selected_tiers))
]
if only_leaking:
    filtered_df = filtered_df[filtered_df["total_leakage"] > 0]

# Top Executive KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accounts Shown", f"{len(filtered_df):,}")
col2.metric("Monthly Revenue Leaked", f"${filtered_df['total_leakage'].sum():,.2f}")
col3.metric("High-Risk Accounts", f"{(filtered_df['risk_tier'] == 'High Risk').sum():,}")
col4.metric("Annual Revenue at Risk", f"${filtered_df['annual_revenue_at_risk'].sum():,.2f}")

st.divider()

# Charts Row
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Monthly Revenue Leaked by Root Cause")
    leak_summary = (
        filtered_df[filtered_df["total_leakage"] > 0]
        .groupby("leakage_reason")["total_leakage"]
        .sum()
        .sort_values(ascending=False)
    )
    if not leak_summary.empty:
        st.bar_chart(leak_summary)
    else:
        st.info("No revenue leakage in the current filter selection.")

with chart_col2:
    st.subheader("Annual Revenue at Risk by Plan")
    plan_risk = (
        filtered_df.groupby("plan")["annual_revenue_at_risk"]
        .sum()
        .sort_values(ascending=False)
    )
    st.bar_chart(plan_risk)

st.divider()

# Priority Action Table
st.subheader("Prioritized Retention & Billing Recovery Queue")
display_cols = [
    "customer_id", "plan", "risk_tier", "churn_probability",
    "total_leakage", "annual_revenue_at_risk", "churn_drivers", "leakage_reason"
]
st.dataframe(
    filtered_df[display_cols].sort_values(by="annual_revenue_at_risk", ascending=False),
    use_container_width=True,
    hide_index=True
)

# One-click CSV export
csv_data = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Action Plan (CSV)",
    data=csv_data,
    file_name="filtered_retention_action_plan.csv",
    mime="text/csv"
)
