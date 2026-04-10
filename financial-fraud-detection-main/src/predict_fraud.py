import pandas as pd
import os
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned_data.csv")

model = joblib.load(MODEL_PATH)

# Load training columns
train_df = pd.read_csv(DATA_PATH)
feature_columns = train_df.drop("Fraud_Label", axis=1).columns


def predict_transaction(user_input):

    # Create empty dataframe with correct columns
    input_df = pd.DataFrame(columns=feature_columns)

    # Initialize row with zeros
    input_df.loc[0] = 0

    # Fill numeric columns that exist
    for col in user_input:
        if col in input_df.columns:
            input_df.at[0, col] = user_input[col]

    # Ensure correct column order
    input_df = input_df[feature_columns]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    return prediction, probability