import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from imblearn.over_sampling import SMOTE

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned_data.csv")

df = pd.read_csv(DATA_PATH)

X = df.drop("Fraud_Label", axis=1)
y = df["Fraud_Label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nBefore SMOTE")
print(y_train.value_counts())

# Balance
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE")
print(pd.Series(y_train).value_counts())

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300),
    "Gradient Boosting": GradientBoostingClassifier()
}

for name, model in models.items():

    print("\n====================")
    print(name)
    print("====================")

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    probs = model.predict_proba(X_test)[:,1]

    auc = roc_auc_score(y_test, probs)

    print("ROC AUC:", auc)

    print(classification_report(y_test, pred))