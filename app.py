
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# Load model
# --------------------------------------------------

model = joblib.load("final_fraud_detection_model.pkl")
threshold = joblib.load("fraud_detection_threshold.pkl")
feature_names = joblib.load("fraud_detection_features.pkl")

# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "Machine learning system for detecting potentially "
    "fraudulent credit card transactions."
)

st.divider()

# --------------------------------------------------
# Model information
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", "Random Forest")

with col2:
    st.metric("Decision Threshold", threshold)

with col3:
    st.metric("Test PR-AUC", "92.13%")

st.divider()

# --------------------------------------------------
# Upload CSV
# --------------------------------------------------

st.subheader("📁 Upload Transaction Data")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing transaction data",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        st.write("### Uploaded Data")
        st.dataframe(data.head())

        # --------------------------------------------------
        # Check required columns
        # --------------------------------------------------

        missing_features = [
            feature
            for feature in feature_names
            if feature not in data.columns
        ]

        if missing_features:

            st.error(
                "The uploaded file is missing these required features:"
            )

            st.write(missing_features)

        else:

            # --------------------------------------------------
            # Prepare input
            # --------------------------------------------------

            X_input = data[feature_names].copy()

            # --------------------------------------------------
            # Generate probabilities
            # --------------------------------------------------

            probabilities = model.predict_proba(X_input)[:, 1]

            # --------------------------------------------------
            # Apply threshold
            # --------------------------------------------------

            predictions = (
                probabilities >= threshold
            ).astype(int)

            # --------------------------------------------------
            # Add results
            # --------------------------------------------------

            results = data.copy()

            results["Fraud Probability"] = probabilities

            results["Prediction"] = np.where(
                predictions == 1,
                "FRAUD",
                "LEGITIMATE"
            )

            # --------------------------------------------------
            # Display results
            # --------------------------------------------------

            st.subheader("🔍 Prediction Results")

            st.dataframe(results)

            # --------------------------------------------------
            # Summary
            # --------------------------------------------------

            total_transactions = len(results)

            fraud_count = int(predictions.sum())

            legitimate_count = (
                total_transactions - fraud_count
            )

            st.divider()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Transactions",
                    total_transactions
                )

            with col2:
                st.metric(
                    "Potential Fraud",
                    fraud_count
                )

            with col3:
                st.metric(
                    "Legitimate",
                    legitimate_count
                )

            # --------------------------------------------------
            # Fraud alerts
            # --------------------------------------------------

            if fraud_count > 0:

                st.warning(
                    f"⚠️ {fraud_count} transaction(s) "
                    "have been flagged as potentially fraudulent."
                )

            else:

                st.success(
                    "✅ No transactions were flagged as fraudulent."
                )

    except Exception as e:

        st.error(
            f"An error occurred while processing the file: {e}"
        )

else:

    st.info(
        "Upload a CSV file containing the 30 transaction features "
        "to generate predictions."
    )
