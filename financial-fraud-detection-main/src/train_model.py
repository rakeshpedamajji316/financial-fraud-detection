import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from imblearn.over_sampling import SMOTE

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned_data.csv")

print("Loading cleaned data...")

df = pd.read_csv(DATA_PATH)

X = df.drop("Fraud_Label", axis=1)
y = df["Fraud_Label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nBefore SMOTE")
print(y_train.value_counts())

# Apply SMOTE
smote = SMOTE(sampling_strategy=0.8, random_state=42)

X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE")
print(y_train_res.value_counts())

# Train Model
model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5
)

model.fit(X_train_res, y_train_res)

# Predictions
pred = model.predict(X_test)

print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))

print("\nClassification Report")
print(classification_report(y_test, pred))

# ROC AUC
probs = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, probs)

print("\nROC AUC Score:", auc)

# Save model
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel saved to:", MODEL_PATH)