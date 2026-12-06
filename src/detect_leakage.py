import pandas as pd
import numpy as np

# 1. Load the customer billing dataset
df = pd.read_csv("data/customer_billing.csv")

# 2. Recalculate what SHOULD have been billed based on business rules
plan_price = {"Basic": 50, "Pro": 150, "Enterprise": 500}
plan_limit = {"Basic": 200, "Pro": 600, "Enterprise": 1000}

df["audit_base_price"] = df["plan"].map(plan_price)
df["audit_overage_units"] = (df["usage_units"] - df["plan"].map(plan_limit)).clip(lower=0)
df["audit_overage_fee"] = df["audit_overage_units"] * 0.20

# Only apply discount if it has NOT expired
valid_discount = np.where(df["discount_expired"] == 0, df["discount_pct"] / 100.0, 0.0)
df["audit_expected_bill"] = (df["audit_base_price"] * (1 - valid_discount)) + df["audit_overage_fee"]

# 3. Calculate total revenue leakage per customer (Expected vs. Collected)
df["total_leakage"] = (df["audit_expected_bill"] - df["collected_amount"]).round(2)

# 4. Categorize the exact root cause of the leakage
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

# 5. Filter only accounts with revenue leakage & save report
leaked_accounts = df[df["total_leakage"] > 0.01].sort_values(by="total_leakage", ascending=False)
leaked_accounts.to_csv("data/revenue_leakage_report.csv", index=False)

# 6. Print executive summary to terminal
print("\n--- AUTOMATED REVENUE LEAKAGE AUDIT SUMMARY ---")
print(f"Total Accounts Audited:  {len(df)}")
print(f"Accounts with Leakage:   {len(leaked_accounts)} ({len(leaked_accounts)/len(df)*100:.1f}%)")
print(f"Total Revenue Leaked:    ${leaked_accounts['total_leakage'].sum():,.2f}\n")

print("Breakdown by Root Cause:")
summary = leaked_accounts.groupby("leakage_reason")["total_leakage"].agg(["count", "sum"])
summary["sum"] = summary["sum"].map("${:,.2f}".format)
print(summary)
print("\nSaved detailed report to: data/revenue_leakage_report.csv")
