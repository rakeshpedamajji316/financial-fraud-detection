# 💳 Financial Fraud Detection System

An end-to-end **Machine Learning & Data Analytics project** designed to detect fraudulent financial transactions using advanced classification models and an interactive Streamlit dashboard.

---

## 🚀 Project Overview

The **Financial Fraud Detection System** leverages Machine Learning techniques to identify suspicious transactions and prevent financial fraud.

The system analyzes transaction attributes such as:

- Transaction Amount
- Device Type
- Card Type
- Merchant Category
- Account Balance
- Transaction History

An interactive **Streamlit dashboard** provides:

- Data visualization
- Model comparison
- Feature importance insights
- Real-time fraud prediction tool

---

## 🎯 Objectives

- Detect fraudulent transactions using ML models
- Handle imbalanced data using SMOTE
- Compare multiple models using evaluation metrics
- Visualize insights through an interactive dashboard
- Build a real-time fraud prediction tool

---

## 🧠 Machine Learning Models Used

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest

---

## 🏗️ Project Workflow

```text
Data Collection
      ↓
Data Preprocessing (Cleaning, Encoding, Scaling)
      ↓
Handling Imbalance (SMOTE)
      ↓
Exploratory Data Analysis (EDA)
      ↓
Model Training
      ↓
Model Evaluation
      ↓
Feature Importance Analysis
      ↓
Streamlit Dashboard Deployment
```

---

## 📊 Features of the Dashboard

### 🏠 Home

- Project description and overview

### 📁 Dataset Overview

- Total transactions
- Fraud vs normal distribution
- Dataset preview

### 📊 Exploratory Data Analysis (EDA)

- Fraud distribution
- Transaction amount analysis
- Device / Card / Merchant insights
- Correlation heatmap

### 🤖 Model Performance

- Accuracy, Precision, Recall, F1 Score
- ROC AUC comparison
- ROC Curve visualization

### 📌 Feature Importance

- Top features influencing fraud detection

### 📉 Confusion Matrix Analysis

- Model-wise confusion matrices

### 💳 Fraud Detection Tool

- Real-time transaction prediction
- Risk score output

---

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Libraries:**
  - Pandas, NumPy
  - Scikit-learn
  - Imbalanced-learn (SMOTE)
  - Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **Model Deployment:** Joblib

---

## 📂 Project Structure

```text
Financial-Fraud-Detection/
│
├── data/
│   ├── fraud_dataset.csv
│   └── cleaned_data.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── model_metrics.py
│   ├── roc_curve.py
│   ├── feature_importance.py
│   ├── confusion_matrix_analysis.py
│   └── predict_fraud.py
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── fraud_pipeline.pkl
│
├── assets/
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/fraud-detection.git
cd fraud-detection
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Train Model

```bash
python src/train_model.py
```

### 5️⃣ Run Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📈 Model Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC Score

These metrics ensure reliable fraud detection performance.

---

## 🔍 Key Insights

- Fraud detection is a **highly imbalanced problem**
- SMOTE significantly improves model learning
- Ensemble models (Random Forest) perform better
- Transaction amount and merchant category are key indicators

---

## 📌 Results

- Successfully built a fraud detection system
- Achieved improved detection using balanced data
- Developed a fully interactive dashboard
- Enabled real-time fraud prediction

---

## 🔮 Future Enhancements

- Use Deep Learning (LSTM / Neural Networks)
- Real-time fraud detection with streaming data
- Deployment using Flask / FastAPI
- Integration with banking systems
- Explainable AI (SHAP values)

---

## 👨‍💻 Author

**Harsh Chauhan**  
Internship Project – Data Science & Analytics

---

## ⭐ Acknowledgment

This project was developed as part of a **Data Science Internship**, focusing on real-world applications of Machine Learning in financial security.
