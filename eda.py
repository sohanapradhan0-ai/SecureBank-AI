import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folder for graphs
os.makedirs("graphs", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Set graph style
sns.set_theme(style="whitegrid")

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Basic dataset information
print("\nDataset shape:")
print(df.shape)

print("\nFirst five transactions:")
print(df.head())

print("\nFraud distribution:")
print(df["fraud"].value_counts())

# 2. Normal vs Fraudulent Transactions
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="fraud")

plt.title("Normal vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.savefig("graphs/fraud_distribution.png")
plt.show()
plt.close()

# 3. Transaction Amount Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="amount",
    bins=50,
    kde=True
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount (₹)")
plt.ylabel("Number of Transactions")

plt.savefig("graphs/amount_distribution.png")
plt.show()
plt.close()

# 4. Fraud by Transaction Type
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="transaction_type",
    hue="fraud"
)

plt.title("Fraud by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.legend(title="Fraud (0 = Normal, 1 = Fraud)")

plt.savefig("graphs/fraud_by_type.png")
plt.show()
plt.close()

# 5. Fraud by Transaction Hour
fraud_by_hour = (
    df.groupby("transaction_hour")["fraud"]
    .mean()
    .reset_index()
)

fraud_by_hour["fraud_percentage"] = (
    fraud_by_hour["fraud"] * 100
)

plt.figure(figsize=(10, 5))

sns.lineplot(
    data=fraud_by_hour,
    x="transaction_hour",
    y="fraud_percentage",
    marker="o"
)

plt.title("Fraud Percentage by Transaction Hour")
plt.xlabel("Hour (0 = Midnight, 23 = 11 PM)")
plt.ylabel("Fraudulent Transactions (%)")
plt.xticks(range(0, 24))

plt.savefig("graphs/fraud_by_hour.png")
plt.show()
plt.close()

# 6. Fraud based on New Device
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="is_new_device",
    hue="fraud"
)

plt.title("Fraud Based on New Device")
plt.xlabel("New Device (0 = No, 1 = Yes)")
plt.ylabel("Number of Transactions")

plt.savefig("graphs/fraud_by_device.png")
plt.show()
plt.close()

# 7. Correlation Heatmap
numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Banking Transaction Correlation Heatmap")

plt.savefig("graphs/correlation_heatmap.png")
plt.show()
plt.close()

# 8. Fraud percentage by transaction type
fraud_type = (
    df.groupby("transaction_type")["fraud"]
    .mean()
    .mul(100)
    .round(2)
)

print("\nFraud percentage by transaction type:")
print(fraud_type)

print("\n========== EDA COMPLETED ==========")
print("All graphs saved in the graphs folder.")

