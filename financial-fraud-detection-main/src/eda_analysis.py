import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "fraud_dataset.csv")

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

print("\nColumns:")
print(df.columns)

print("\nFraud Distribution:")
print(df["Fraud_Label"].value_counts())

# -----------------------------
# 1 Fraud vs Normal
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Fraud_Label", data=df)
plt.title("Fraud vs Normal Transactions")
plt.savefig("fraud_distribution.png")
plt.show()

# -----------------------------
# 2 Transaction Amount
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["Transaction_Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.savefig("amount_distribution.png")
plt.show()

# -----------------------------
# 3 Fraud by Device
# -----------------------------
plt.figure(figsize=(8,5))
sns.countplot(x="Device_Type", hue="Fraud_Label", data=df)
plt.title("Fraud by Device Type")
plt.xticks(rotation=45)
plt.savefig("device_fraud.png")
plt.show()

# -----------------------------
# 4 Fraud by Card Type
# -----------------------------
plt.figure(figsize=(8,5))
sns.countplot(x="Card_Type", hue="Fraud_Label", data=df)
plt.title("Fraud by Card Type")
plt.xticks(rotation=45)
plt.savefig("card_fraud.png")
plt.show()

# -----------------------------
# 5 Fraud by Merchant
# -----------------------------
plt.figure(figsize=(8,5))
sns.countplot(x="Merchant_Category", hue="Fraud_Label", data=df)
plt.title("Fraud by Merchant Category")
plt.xticks(rotation=45)
plt.savefig("merchant_fraud.png")
plt.show()

# -----------------------------
# 6 Correlation Heatmap
# -----------------------------
plt.figure(figsize=(12,8))
sns.heatmap(df.select_dtypes(include=['int64','float64']).corr(), cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nEDA Completed")