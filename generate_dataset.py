
import os
import numpy as np
import pandas as pd

from config import DATASET_DIR

np.random.seed(42)

TOTAL_RECORDS = 10000

transaction_types = ["UPI", "ATM", "NEFT", "IMPS", "CARD"]
device_types = ["Mobile", "Desktop", "ATM"]
locations = [
    "Bhubaneswar",
    "Cuttack",
    "Puri",
    "Delhi",
    "Mumbai",
    "Kolkata",
    "Hyderabad",
    "Bangalore"
]

records = []

for i in range(TOTAL_RECORDS):

    amount = round(float(np.random.lognormal(7.5, 1.0)), 2)
    amount = min(amount, 250000)

    transaction_type = np.random.choice(
        transaction_types,
        p=[0.35, 0.15, 0.15, 0.15, 0.20]
    )

    device_type = np.random.choice(device_types)
    location = np.random.choice(locations)

    transaction_hour = int(np.random.randint(0, 24))

    account_balance = round(
        float(np.random.uniform(500, 300000)), 2
    )

    previous_amount = round(
        float(np.random.uniform(100, 50000)), 2
    )

    transaction_frequency = int(
        np.random.randint(1, 15)
    )

    is_new_device = int(np.random.choice([0, 1], p=[0.85, 0.15]))
    is_new_location = int(np.random.choice([0, 1], p=[0.80, 0.20]))

    risk_score = 0

    if amount > 100000:
        risk_score += 2

    if amount > account_balance:
        risk_score += 2

    if transaction_hour <= 4:
        risk_score += 2

    if transaction_frequency >= 10:
        risk_score += 2

    if is_new_device:
        risk_score += 2

    if is_new_location:
        risk_score += 2

    if amount > previous_amount * 3:
        risk_score += 2

    fraud_probability = min(
        0.03 + risk_score * 0.065,
        0.90
    )

    fraud = int(np.random.random() < fraud_probability)

    records.append({
        "transaction_id": f"TXN{i + 100001}",
        "customer_id": f"CUST{np.random.randint(1000, 9999)}",
        "amount": amount,
        "transaction_type": transaction_type,
        "device_type": device_type,
        "location": location,
        "transaction_hour": transaction_hour,
        "account_balance": account_balance,
        "previous_amount": previous_amount,
        "transaction_frequency": transaction_frequency,
        "is_new_device": is_new_device,
        "is_new_location": is_new_location,
        "fraud": fraud
    })

df = pd.DataFrame(records)

output_path = os.path.join(
    DATASET_DIR,
    "cleaned_transactions.csv"
)

df.to_csv(output_path, index=False)

print("======================================")
print(" SECUREBANK AI DATASET GENERATED")
print("======================================")
print("Total transactions:", len(df))
print("Fraud transactions:", int(df["fraud"].sum()))
print("Legitimate transactions:", int((df["fraud"] == 0).sum()))
print("Fraud percentage:", round(df["fraud"].mean() * 100, 2), "%")
print("Saved at:", output_path)