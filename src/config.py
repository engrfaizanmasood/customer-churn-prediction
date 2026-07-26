"""
Project Configuration

This module contains all project-wide constants and configuration
settings used throughout the Customer Churn Prediction project.
"""

# ============================================================
# Project Paths
# ============================================================

DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

MODEL_DIR = "models"

REPORT_DIR = "reports"

FIGURE_DIR = "reports/figures"

METRICS_DIR = "reports/metrics"

PIPELINE_FILE = f"{MODEL_DIR}/churn_pipeline.pkl"

METRICS_FILE = f"{MODEL_DIR}/metrics.json"

# ============================================================
# Dataset Configuration
# ============================================================

TARGET_COLUMN = "Churn"

ID_COLUMN = "customerID"

# ============================================================
# Feature Groups
# ============================================================

NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    # "TotalCharges" will be added after data cleaning
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

# ============================================================
# Visualization Configuration
# ============================================================

FIGURE_SIZE = (8, 5)

HISTOGRAM_BINS = 30

BOXPLOT_ORIENTATION = "horizontal"

# ============================================================
# Randomness
# ============================================================

RANDOM_STATE = 42