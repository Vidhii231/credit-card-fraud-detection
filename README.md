💳 Credit Card Fraud Detection

End-to-end Machine Learning system for detecting potentially fraudulent credit card transactions.

🚀 Live Demo

👉 [Try the Fraud Detection App](https://credit-card-fraud-detection-zp4lfaxz7dndqrflg23twa.streamlit.app/)

📌 Overview

Credit card fraud detection is a highly imbalanced classification problem where fraudulent transactions represent only a small fraction of total transactions.

This project develops an end-to-end machine learning pipeline to identify fraudulent transactions while minimizing false-positive alerts.

📊 Dataset

- Total original transactions: **79,318**
- Features: **30**
- Target: **Class**
- Legitimate transactions: **78,821**
- Fraudulent transactions: **191**
- Fraud rate: **~0.24%**
- Duplicate rows identified: **305**
- Missing values handled during preprocessing

The dataset contains anonymized features (`V1`–`V28`) along with `Time` and `Amount`.

🔍 Exploratory Data Analysis

The analysis included:

- Missing-value analysis
- Duplicate detection
- Class distribution
- Transaction amount analysis
- Transaction time analysis
- Correlation analysis
- Fraud vs legitimate transaction comparison
- Feature importance analysis

Because the dataset is highly imbalanced, accuracy alone was not used as the primary evaluation metric.

🤖 Machine Learning Models

Two classification models were evaluated:

Logistic Regression

Used as the baseline model.

Random Forest

Used as the primary model because of its ability to capture nonlinear relationships between transaction features.

⚙️ Model Optimization

A Stratified 5-Fold Cross-Validation strategy was used to evaluate model robustness.

The fraud classification threshold was selected using out-of-fold predictions from the training data.

Selected threshold:

0.30

This prevented the test set from being used for threshold selection.

📈 Final Model Performance

The final Random Forest model was evaluated on an untouched test set.

| Metric | Score |
|---|---:|
| Precision | **92.11%** |
| Recall | **92.11%** |
| F1-Score | **92.11%** |
| ROC-AUC | **97.27%** |
| PR-AUC | **92.13%** |

Final Confusion Matrix

text
                 Predicted
              Legitimate  Fraud
Actual Legitimate   15762     3
Actual Fraud            3    35
