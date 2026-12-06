import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# 1. Load the dataset and merge leakage audit results
df = pd.read_csv("data/customer_billing.csv")
leakage_df = pd.read_csv("data/revenue_leakage_report.csv")[["customer_id", "total_leakage", "leakage_reason"]]

df = df.merge(leakage_df, on="customer_id", how="left")
df["total_leakage"] = df["total_leakage"].fillna(0.0)
df["leakage_reason"] = df["leakage_reason"].fillna("No Leakage")

# 2. Prepare features for Machine Learning
features = [
    "plan", "tenure_months", "usage_units", "support_tickets",
    "discount_pct", "discount_expired", "payment_status",
    "overage_units", "total_leakage"
]

X = pd.get_dummies(df[features], drop_first=True)
y = df["churned"]

# 3. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Calculate class imbalance weight to boost Churn Recall
imbalance_ratio = (y_train == 0).sum() / (y_train == 1).sum()

model = xgb.XGBClassifier(
    n_estimators=120,
    max_depth=4,
    learning_rate=0.06,
    scale_pos_weight=imbalance_ratio,  # Boosts recall on minority churn class
    random_state=42,
    eval_metric="logloss"
)
model.fit(X_train, y_train)

# 5. Evaluate tuned model performance
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n--- TUNED CUSTOMER CHURN MODEL PERFORMANCE ---")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.3f}\n")
print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

# 6. Show Global Feature Importance (What drives churn overall?)
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("--- TOP CHURN DRIVERS (FEATURE IMPORTANCE) ---")
for feat, score in importances.head(5).items():
    print(f"  {feat:<25}: {score:.3f}")

# 7. Generate Per-Customer Plain-English Churn Reasons
def explain_churn_risk(row):
    drivers = []
    if row["support_tickets"] >= 3:
        drivers.append(f"High Support Tickets ({row['support_tickets']})")
    if row["payment_status"] != "Paid":
        drivers.append(f"Payment {row['payment_status']}")
    if row["tenure_months"] < 6:
        drivers.append(f"New Account ({row['tenure_months']} mo)")
    if row["overage_units"] > 150:
        drivers.append(f"Heavy Overage (+{row['overage_units']} units)")
    return " + ".join(drivers) if drivers else "General Usage Pattern"

df["churn_probability"] = model.predict_proba(X)[:, 1].round(3)
df["churn_drivers"] = df.apply(explain_churn_risk, axis=1)
df["annual_expected_value"] = df["expected_bill"] * 12
df["annual_revenue_at_risk"] = (df["churn_probability"] * df["annual_expected_value"] + (df["total_leakage"] * 12)).round(2)

df["risk_tier"] = pd.cut(
    df["churn_probability"],
    bins=[-0.01, 0.30, 0.65, 1.01],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

# 8. Save upgraded action plan
action_list = df.sort_values(by="annual_revenue_at_risk", ascending=False)
action_list.to_csv("data/churn_and_leakage_action_plan.csv", index=False)

print("\n--- TOP 5 PRIORITY ACCOUNTS WITH EXPLAINABILITY ---")
cols = ["customer_id", "plan", "churn_probability", "annual_revenue_at_risk", "churn_drivers", "leakage_reason"]
print(action_list[cols].head(5).to_string(index=False))
