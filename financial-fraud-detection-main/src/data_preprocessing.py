import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "fraud_dataset.csv")

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

# Drop ID columns
df = df.drop(columns=["Transaction_ID", "User_ID"], errors="ignore")

# Convert Date into useful features
df["Date"] = pd.to_datetime(df["Date"])

df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year
df["DayOfWeek"] = df["Date"].dt.dayofweek

df = df.drop(columns=["Date"])

# Encode categorical columns
cat_cols = df.select_dtypes(include="object").columns

encoder = LabelEncoder()

for col in cat_cols:
    df[col] = encoder.fit_transform(df[col])

# Scale numerical features
scaler = StandardScaler()

num_cols = df.select_dtypes(include=["int64", "float64"]).columns
num_cols = num_cols.drop("Fraud_Label")

df[num_cols] = scaler.fit_transform(df[num_cols])

print("\nProcessed Dataset Preview:\n")
print(df.head())

print("\nFraud Distribution:")
print(df["Fraud_Label"].value_counts())

# Save cleaned dataset
CLEAN_PATH = os.path.join(BASE_DIR, "data", "cleaned_data.csv")

df.to_csv(CLEAN_PATH, index=False)

print("\nCleaned dataset saved to:", CLEAN_PATH)