import pandas as pd
import numpy as np

np.random.seed(42)
n_customers = 1000

# Base customer & subscription data
df = pd.DataFrame({
    "customer_id": [f"CUST_{i:04d}" for i in range(1, n_customers + 1)],
    "plan": np.random.choice(["Basic", "Pro", "Enterprise"], n_customers, p=[0.5, 0.35, 0.15]),
    "tenure_months": np.random.randint(1, 48, n_customers),
    "usage_units": np.random.randint(50, 1200, n_customers),
    "support_tickets": np.random.poisson(1.5, n_customers),
    "discount_pct": np.random.choice([0, 10, 20, 50], n_customers, p=[0.6, 0.2, 0.15, 0.05]),
    "discount_expired": np.random.choice([0, 1], n_customers, p=[0.85, 0.15]),
    "payment_status": np.random.choice(["Paid", "Failed", "Pending"], n_customers, p=[0.90, 0.06, 0.04])
})

# Standard plan pricing & included usage limits
plan_price = {"Basic": 50, "Pro": 150, "Enterprise": 500}
plan_limit = {"Basic": 200, "Pro": 600, "Enterprise": 1000}

df["base_price"] = df["plan"].map(plan_price)
df["included_limit"] = df["plan"].map(plan_limit)

# Calculate expected overage ($0.20 per extra unit)
df["overage_units"] = (df["usage_units"] - df["included_limit"]).clip(lower=0)
df["expected_overage_fee"] = df["overage_units"] * 0.20

# True expected invoice (ignoring expired discounts)
valid_discount = np.where(df["discount_expired"] == 0, df["discount_pct"] / 100.0, 0.0)
df["expected_bill"] = (df["base_price"] * (1 - valid_discount)) + df["expected_overage_fee"]

# Inject realistic revenue leakage into actual_billed
df["actual_billed"] = df["expected_bill"].copy()

# Leakage Type 1: Expired discounts still accidentally applied
leak_discount = (df["discount_expired"] == 1) & (df["discount_pct"] > 0)
df.loc[leak_discount, "actual_billed"] = (
    df.loc[leak_discount, "base_price"] * (1 - df.loc[leak_discount, "discount_pct"] / 100.0)
) + df.loc[leak_discount, "expected_overage_fee"]

# Leakage Type 2: Unbilled usage overages
leak_overage = (df["overage_units"] > 0) & (np.random.rand(n_customers) < 0.25)
df.loc[leak_overage, "actual_billed"] -= df.loc[leak_overage, "expected_overage_fee"]

# Leakage Type 3: Failed/pending payments with $0 collected
df["collected_amount"] = np.where(df["payment_status"] == "Paid", df["actual_billed"], 0.0)

# Simulate Churn
churn_score = (
    0.35 * (df["support_tickets"] >= 3).astype(int) +
    0.30 * (df["payment_status"] != "Paid").astype(int) +
    0.20 * (df["tenure_months"] < 6).astype(int) +
    0.15 * (df["overage_units"] > 150).astype(int) +
    np.random.normal(0, 0.15, n_customers)
)
df["churned"] = (churn_score > 0.45).astype(int)

df.to_csv("data/customer_billing.csv", index=False)
print(f"Saved {len(df)} records to data/customer_billing.csv")
