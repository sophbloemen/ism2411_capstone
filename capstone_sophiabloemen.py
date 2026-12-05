"""
ISM2411 Capstone — Accounting Data Analysis
Author: Sophia Bloemen
Date: 12/1/2026
Business Question 1: Which department has the highest average invoice amount, and what is driving it — more invoices or bigger invoices?
Business Question 2:  Are there expense categories with a disproportionately high share of credit memos (negative amount rows)?
Business Question 3: What share of total spending comes from invoices above the 90th percentile?
AI Usage: I used Gemini to change the phrasing of the original business questions so they used the accounting terms, to double check that I caught all issues in the data, and to help fix terminal errors when running my script.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "capstone_accounting.csv"
(BASE / "charts").mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# DATA QUALITY ISSUES OBSERVED (Milestone 13: edit this list in your own words)
#  - Column names have spaces and capitals
#  - Invoice dates in mixed formats, some junk (TBD, pending), some blank
#  - Amount stored as text with "$" and ","; negatives written "-$45.00"
#  - Expense categories have wrong capitals, extra spaces, 2 misspellings
#  - Blank cells in department and days_to_pay
#  - Exact duplicate rows
#  - days_to_pay contains 9999 (impossible placeholder)

# ── 2. CLEAN ──────────────────────────────────────────────────
# Reason: Standardize column names make code easier to read
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Reason: Remove whitespace in text columns
for col in ["vendor", "department", "payment_terms"]:
    df[col] = df[col].str.strip()
df["payment_terms"] = df["payment_terms"].str.replace(
    r"(?i)net\s*(\d+)", r"Net \1", regex=True
)

# Reason: Fix category typos, split one category into several
df["expense_category"] = df["expense_category"].str.strip().str.title()
print(df["expense_category"].value_counts())  # spot the misspellings
df["expense_category"] = df["expense_category"].replace(
    {"Office Suplies": "Office Supplies", "Sofware": "Software"}
)

# Reason: Remove duplicate rows, to prevent the same invoice being entered twice
before = len(df)
df = df.drop_duplicates()
print("Exact duplicate rows removed:", before - len(df))

# Reason: An invoice can't be placed in a month without a date
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce", format="mixed"
)
before = len(df)
df = df.dropna(subset=["invoice_date"])
print("Rows dropped for missing/invalid date:", before - len(df))

# Reason: Convert to float since money stored as text cannot be averaged
df["amount"] = (
    df["amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Reason: Seperate credit memos, negatives are vendor credits, and not spending
credit_memos = df[df["amount"] < 0].copy()
df = df[df["amount"] >= 0].copy()

# Reason: Put 9999 as a placeholder for missing values, then fill with the median for that payment

df["days_to_pay"] = df["days_to_pay"].replace(9999, np.nan)
df["days_to_pay_was_missing"] = df["days_to_pay"].isna()
df["days_to_pay"] = df["days_to_pay"].fillna(
    df.groupby("payment_terms")["days_to_pay"].transform("median")
)

# Reason: Fill missing departments as "Unknown" to keep invoices in the totals
df["department"] = df["department"].fillna("Unknown")

print("Clean shape:", df.shape)
print("Credit memos set aside:", len(credit_memos))

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter
df["allowed_days"] = df["payment_terms"].str.extract(r"(\d+)")[0].astype(float)
df["is_late"] = df["days_to_pay"] > df["allowed_days"]

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nSpending by department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))

# 5. BUSINESS QUESTION 1:Which department has the highest average invoice amount, and what is driving it — more invoices or bigger invoices?

q1 = (
    df.groupby("department")["amount"]
    .agg(invoices="count", avg_per_invoice="mean", total="sum")
    .sort_values("avg_per_invoice", ascending=False)
)
q1["share_of_total_pct"] = (q1["total"] / q1["total"].sum() * 100).round(1)
print(q1.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.barplot(x=q1.index, y=q1["avg_per_invoice"], ax=axes[0])
axes[0].set_title("Average Invoice Amount by Department")
axes[0].set_xlabel("Department")
axes[0].set_ylabel("Average Invoice Amount ($)")
axes[0].tick_params(axis="x", rotation=45)

sns.barplot(x=q1.index, y=q1["invoices"], ax=axes[1])
axes[1].set_title("Number of Invoices by Department")
axes[1].set_xlabel("Department")
axes[1].set_ylabel("Number of Invoices")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(BASE / "charts" / "q1.png", dpi=150, bbox_inches="tight")  # save BEFORE show
plt.show()
# Findings:The department with the highest average invoice amount is ‘Information Technology’ at $6644.40. It is being driven by bigger invoices rather than more invoices.
# 6. BUSINESS QUESTION 2:Are there expense categories with a disproportionately high share of credit memos (negative amount rows)?

all_invoices = pd.concat([df, credit_memos])
q2 = pd.DataFrame({
    "total_invoices": all_invoices.groupby("expense_category").size(),
    "credit_memos": credit_memos.groupby("expense_category").size(),
    "credit_memo_dollars": credit_memos.groupby("expense_category")["amount"].sum(),
}).fillna(0)
q2["credit_memo_rate_pct"] = (q2["credit_memos"] / q2["total_invoices"] * 100).round(1)
q2["share_of_credit_memos_pct"] = (q2["credit_memos"] / q2["credit_memos"].sum() * 100).round(1)
q2["share_of_invoices_pct"] = (q2["total_invoices"] / q2["total_invoices"].sum() * 100).round(1)
q2 = q2.sort_values("credit_memo_rate_pct", ascending=False)
print(q2.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

compare = q2[["share_of_invoices_pct", "share_of_credit_memos_pct"]]
compare.plot(kind="bar", ax=axes[0])
axes[0].set_title("Share of Invoices vs. Share of Credit Memos by Category")
axes[0].set_xlabel("Expense Category")
axes[0].set_ylabel("Share of Total (%)")
axes[0].legend(["Share of all invoices", "Share of credit memos"])
axes[0].tick_params(axis="x", rotation=45)

sns.barplot(x=q2.index, y=q2["credit_memo_rate_pct"], ax=axes[1])
axes[1].set_title("Credit Memo Rate by Expense Category")
axes[1].set_xlabel("Expense Category")
axes[1].set_ylabel("Credit Memos as % of Category Invoices")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(BASE / "charts" / "q2.png", dpi=150, bbox_inches="tight")  # save BEFORE show
plt.show()

# Findings: Both ‘Equipment’ and ‘Travel’ have unusually high shares of credit memos compared to other expense categories.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# What share of total spending comes from invoices above the 90th percentile? (the "top tier" concentration question)

p90 = df["amount"].quantile(0.90)
top_tier = df[df["amount"] > p90]
rest = df[df["amount"] <= p90]

total_spend = df["amount"].sum()
q3 = pd.DataFrame({
    "invoices": [len(top_tier), len(rest)],
    "dollars": [top_tier["amount"].sum(), rest["amount"].sum()],
}, index=["Top 10% (above 90th pct)", "Other 90%"])
q3["share_of_invoices_pct"] = (q3["invoices"] / q3["invoices"].sum() * 100).round(1)
q3["share_of_spending_pct"] = (q3["dollars"] / total_spend * 100).round(1)
print(f"90th percentile invoice amount: ${p90:,.2f}")
print(q3.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

q3[["share_of_invoices_pct", "share_of_spending_pct"]].plot(kind="bar", ax=axes[0])
axes[0].set_title("Share of Invoices vs. Share of Spending: Top Tier vs. Rest")
axes[0].set_xlabel("Invoice Group")
axes[0].set_ylabel("Share of Total (%)")
axes[0].legend(["Share of invoices", "Share of spending"])
axes[0].tick_params(axis="x", rotation=0)

sns.histplot(df["amount"], bins=50, log_scale=(True, False), ax=axes[1])
axes[1].axvline(p90, color="red", linestyle="--", label=f"90th percentile (${p90:,.0f})")
axes[1].set_title("Distribution of Invoice Amounts")
axes[1].set_xlabel("Invoice Amount ($, log scale)")
axes[1].set_ylabel("Number of Invoices")
axes[1].legend()

plt.tight_layout()
plt.savefig(BASE / "charts" / "q3.png", dpi=150, bbox_inches="tight")  # save BEFORE show
plt.show()

# Findings: Invoices above the 90th percentile ($12,724.31) make up 10% of invoices and 50.7% of spending. This is 479 of the 4,786 invoices. .

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(BASE / "data" / "clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")