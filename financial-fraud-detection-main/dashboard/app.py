import streamlit as st
import pandas as pd
import joblib
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Financial Fraud Detection System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# GLOBAL STYLE
# --------------------------------------------------
st.markdown("""
<style>

[data-testid="stSidebarNav"] {display:none;}

[data-testid="stAppViewContainer"] {
    background-color: rgb(14,17,23);
}

[data-testid="stSidebar"] {
    background-color: #2b2f33;
}

h1, h2, h3 {
    color: #ffcc00 !important;
}

p, li {
    color: #e5e7eb;
}

footer {visibility:hidden;}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# PATHS
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "fraud_dataset.csv")
CLEAN_DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

# Raw dataset for visualization
df = pd.read_csv(RAW_DATA_PATH)

# Clean dataset for ML
clean_df = pd.read_csv(CLEAN_DATA_PATH)

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"

with st.sidebar:

    st.markdown(
        "<h2 style='color:#ffcc00; text-align:center;'>Financial Fraud Detection System</h2>",
        unsafe_allow_html=True
    )

    menu_items = [
        "Home",
        "Data Overview",
        "Exploratory Data Analysis (EDA)",
        "Model Performance",
        "Feature Importance",
        "Confusion Matrix Analysis"
    ]

    for item in menu_items:
        if st.button(item):
            st.session_state.active_page = item

page = st.session_state.active_page

# --------------------------------------------------
# HOME
# --------------------------------------------------
if page == "Home":

    st.markdown("# 💳 Financial Fraud Detection System")

    col1, col2 = st.columns([0.65, 0.35])

    # LEFT SIDE
    with col1:

        st.markdown("### Project Description")

        st.write("""
The **Financial Fraud Detection Model** utilizes **Machine Learning (ML)** and **Data Analytics**
to identify suspicious transactions, detect fraudulent activities, and provide **real-time insights**
through an interactive dashboard.

Financial fraud is a major concern for **banks, fintech companies, and digital payment platforms**.
This system helps institutions:

- Detect suspicious transactions
- Reduce financial losses
- Improve transaction monitoring
- Support fraud investigation teams

By analyzing historical transaction patterns, the system learns how fraudulent behavior differs
from legitimate activity and flags potential risks automatically.
""")

        st.markdown("### Project Workflow")

        st.markdown("""
1️⃣ Data Collection  
2️⃣ Data Cleaning & Preprocessing  
3️⃣ Exploratory Data Analysis (EDA)  
4️⃣ Feature Engineering  
5️⃣ Handling Imbalanced Data using **SMOTE**  
6️⃣ Model Training & Comparison  
7️⃣ Model Evaluation using ROC & Confusion Matrix
""")

        st.markdown("### Machine Learning Models Used")

        st.markdown("""
- Logistic Regression  
- K-Nearest Neighbors (KNN)  
- Decision Tree  
- Random Forest
""")

        st.markdown("### Technologies Used")

        st.markdown("""
- Python  
- Pandas & NumPy  
- Scikit-learn  
- Imbalanced-learn (SMOTE)  
- Matplotlib & Seaborn  
- Streamlit Dashboard
""")

    # RIGHT SIDE IMAGE
    with col2:

        st.image(
            "https://cdn.corporatefinanceinstitute.com/assets/frauds-in-audit-1024x681.jpeg",
            
            use_container_width=True
        )

# --------------------------------------------------
# EXECUTIVE OVERVIEW
# --------------------------------------------------

elif page == "Data Overview":

    st.markdown("# 📊 Dataset Overview")

    st.write("""
    This section provides an overview of the financial transaction dataset used to train
    the fraud detection model.
    """)

    st.divider()

    
    # ---------------- DATASET BASIC INFO ----------------

    total_transactions = len(df)
    total_rows = df.shape[0]
    fraud_transactions = int(df["Fraud_Label"].sum())
    normal_transactions = total_transactions - fraud_transactions
    fraud_rate = (fraud_transactions / total_transactions) * 100

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Transactions", total_transactions)
    col2.metric("Total Rows", total_rows)
    col3.metric("Normal Transactions", normal_transactions)
    col4.metric("Fraud Transactions", fraud_transactions)
    col5.metric("Fraud Rate", f"{fraud_rate:.2f}%")

    st.divider()

    # ---------------- DATA PREVIEW ----------------
    st.subheader("Dataset Preview")

    st.write(f"Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    rows = st.slider("Rows to display", 10, 500, 50)

    columns = st.multiselect(
        "Select Columns",
        df.columns,
        default=list(df.columns)
    )

    st.dataframe(df[columns].head(rows), use_container_width=True)

    # ---------------- COLUMN INFORMATION ----------------
    st.subheader("Column Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(info_df, use_container_width=True)

    st.divider()

    # ---------------- MISSING VALUES ----------------
    st.subheader("Missing Values")

    missing = df.isnull().sum()
    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    st.dataframe(missing_df, use_container_width=True)

    st.divider()

    # ---------------- FRAUD DISTRIBUTION ----------------
    st.subheader("Fraud vs Legitimate Transactions")

    fig, ax = plt.subplots()

    df["Fraud_Label"].value_counts().plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Fraud Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")

    st.pyplot(fig)

    st.divider()

    # ---------------- TRANSACTION STATISTICS ----------------
    st.subheader("Transaction Statistics")

    st.dataframe(df.describe(), use_container_width=True)


# --------------------------------------------------
# EDA
# --------------------------------------------------

elif page == "Exploratory Data Analysis (EDA)":

    st.markdown("# 📊 Exploratory Data Analysis (EDA)")

    st.write("""
        This section explores patterns in financial transactions to understand
        how fraudulent transactions differ from legitimate ones.
        """)

    tabs = st.tabs([
        "Fraud Distribution",
        "Transaction Amount",
        "Fraud by Device",
        "Fraud by Card",
        "Fraud by Merchant",
        "Correlation Heatmap"
    ])

    # ---------------- TAB 1 ----------------
    with tabs[0]:

        st.subheader("Fraud vs Normal Transactions")

        fig, ax = plt.subplots(figsize=(6,4))

        sns.countplot(x="Fraud_Label", data=df, ax=ax)

        ax.set_title("Fraud vs Normal Transactions")

        st.pyplot(fig)

        st.info("""
        This chart shows the distribution of fraudulent and legitimate transactions.
        Fraud detection datasets are usually highly imbalanced.
        """)

    # ---------------- TAB 2 ----------------
    with tabs[1]:

        st.subheader("Transaction Amount Distribution")

        fig, ax = plt.subplots(figsize=(8,5))

        sns.histplot(df["Transaction_Amount"], bins=50, ax=ax)

        ax.set_title("Transaction Amount Distribution")

        st.pyplot(fig)

        st.info("""
        This histogram displays how transaction amounts are distributed.
        Fraudulent transactions may cluster around unusual amounts.
        """)

    # ---------------- TAB 3 ----------------
    with tabs[2]:

        st.subheader("Fraud by Device Type")

        fig, ax = plt.subplots(figsize=(8,5))

        sns.countplot(x="Device_Type", hue="Fraud_Label", data=df, ax=ax)

        plt.xticks(rotation=45)

        st.pyplot(fig)

        st.info("""
        This chart compares fraud occurrence across different device types.
        Some devices may show higher fraud risk.
        """)

    # ---------------- TAB 4 ----------------
    with tabs[3]:

        st.subheader("Fraud by Card Type")

        fig, ax = plt.subplots(figsize=(8,5))

        sns.countplot(x="Card_Type", hue="Fraud_Label", data=df, ax=ax)

        plt.xticks(rotation=45)

        st.pyplot(fig)

        st.info("""
        Different card types may have different fraud patterns.
        This visualization helps identify high-risk card categories.
        """)

    # ---------------- TAB 5 ----------------
    with tabs[4]:

        st.subheader("Fraud by Merchant Category")

        fig, ax = plt.subplots(figsize=(10,5))

        sns.countplot(x="Merchant_Category", hue="Fraud_Label", data=df, ax=ax)

        plt.xticks(rotation=45)

        st.pyplot(fig)

        st.info("""
        Merchant categories can influence fraud probability.
        Online merchants usually show higher fraud rates.
        """)

    # ---------------- TAB 6 ----------------
    with tabs[5]:

        st.subheader("Feature Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(12,8))

        sns.heatmap(
            df.select_dtypes(include=['int64','float64']).corr(),
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(fig)

        st.info("""
        Correlation heatmap helps identify relationships between numerical features.
        Highly correlated variables may influence model predictions.
        """)
        
# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
elif page == "Model Performance":

    from src.model_metrics import evaluate_models
    from src.roc_curve import generate_roc_curve

    st.markdown("# 📊 Model Performance & Evaluation")

    st.write("""
This section compares different machine learning models used
for detecting fraudulent financial transactions.
""")

    results = evaluate_models()

    st.divider()

    # ---------------- TABLE ----------------
    st.subheader("Model Performance Summary")

    st.dataframe(results, use_container_width=True)

    st.divider()

    # ---------------- ACCURACY ----------------
    st.subheader("Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(9,4))

    ax.bar(results["Model"], results["Accuracy"])

    ax.set_ylabel("Accuracy")

    st.pyplot(fig, use_container_width=True)

    st.divider()

    # ---------------- PRECISION RECALL F1 ----------------
    st.subheader("Precision / Recall / F1 Score")

    metrics = results.set_index("Model")[["Precision","Recall","F1 Score"]]

    fig, ax = plt.subplots(figsize=(9,4))

    metrics.plot(kind="bar", ax=ax)

    ax.set_ylabel("Score")

    st.pyplot(fig, use_container_width=True)

    st.divider()

    # ---------------- ROC AUC ----------------
    st.subheader("ROC AUC Comparison")

    fig, ax = plt.subplots(figsize=(9,4))

    ax.bar(results["Model"], results["ROC AUC"])

    ax.set_ylabel("ROC AUC")

    st.pyplot(fig, use_container_width=True)

    st.divider()

    # ---------------- ROC CURVE ----------------
    st.subheader("ROC Curve Comparison")

    roc_fig = generate_roc_curve()

    st.pyplot(roc_fig, use_container_width=True)

    st.divider()

    # ---------------- BEST MODEL ----------------
    best = results.sort_values("ROC AUC", ascending=False).iloc[0]

    st.success(
        f"Best Performing Model: **{best['Model']}**  (ROC AUC = {best['ROC AUC']:.3f})"
    )
#---------------------------------------------------
# Feature Importance
#---------------------------------------------------
elif page == "Feature Importance":

    st.markdown("# Feature Importance")

    st.write(
        """
        This section identifies the **most influential variables**
        used by the Random Forest model to detect fraudulent transactions.
        Higher importance means the feature contributes more to predictions.
        """
    )

    from src.feature_importance import get_feature_importance

    fig, features = get_feature_importance()

    st.pyplot(fig, use_container_width=True)

    st.subheader("Top Features Table")

    st.dataframe(
        features.reset_index().rename(
            columns={"index": "Feature", 0: "Importance"}
        ),
        use_container_width=True
    )
    
#--------------------------------------------------
# Confusion Matrix Analysis
#--------------------------------------------------
elif page == "Confusion Matrix Analysis":

    st.markdown("# Confusion Matrix Analysis")

    st.write(
        """
        A confusion matrix evaluates how well each machine learning model
        distinguishes between **fraudulent** and **legitimate** transactions.
        """
    )

    from src.confusion_matrix_analysis import generate_confusion_matrices

    matrices = generate_confusion_matrices()

    cols = st.columns(2)

    for i, (name, fig) in enumerate(matrices.items()):
        with cols[i % 2]:
            st.subheader(name)
            st.pyplot(fig, use_container_width=True)
