import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned_data.csv")

def get_feature_importance():

    df = pd.read_csv(DATA_PATH)

    X = df.drop("Fraud_Label", axis=1)
    y = df["Fraud_Label"]

    model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)

    model.fit(X, y)

    importance = model.feature_importances_

    features = pd.Series(importance, index=X.columns)

    top_features = features.sort_values(ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(8,5))

    top_features.plot(kind="barh", ax=ax)

    ax.set_title("Top 10 Important Features for Fraud Detection")
    ax.set_xlabel("Importance Score")

    ax.invert_yaxis()

    plt.tight_layout()

    return fig, top_features