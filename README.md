# 📊 Customer Churn Prediction System

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to churn based on demographic, service, and billing information.

The project demonstrates the complete Machine Learning workflow—from data preprocessing and model training to deployment using Streamlit.

---

## 🚀 Live Demo

**Streamlit App:** *(Add your deployed Streamlit URL here)*

Example:

https://customer-churn-prediction.streamlit.app

---

## 📸 Application Screenshot

![Customer Churn Dashboard](assets/dashboard.png)

## 📂 GitHub Repository

*(Add your GitHub repository URL here)*

---

# 📌 Project Overview

Customer churn is one of the biggest challenges faced by subscription-based businesses such as telecom companies.

This project predicts whether a customer is likely to leave the service using a Logistic Regression model trained on the IBM Telco Customer Churn dataset.

The application allows users to enter customer information through an interactive Streamlit interface and instantly receive a churn prediction along with prediction probabilities.

---

# 🎯 Problem Statement

Customer retention is significantly more cost-effective than acquiring new customers.

The objective of this project is to build a Machine Learning model capable of predicting customer churn so businesses can identify high-risk customers and take proactive retention measures.

---

# 📊 Dataset

**Dataset Name**

IBM Telco Customer Churn Dataset

The dataset contains customer demographic information, subscribed services, contract details, billing information, and churn status.

Target Variable:

```
Churn
```

Classes:

- Yes
- No

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib
- Git
- GitHub

---

# 🤖 Machine Learning Workflow

```
Dataset
    │
    ▼
Data Cleaning
    │
    ▼
Exploratory Data Analysis
    │
    ▼
Feature Engineering
    │
    ▼
Preprocessing Pipeline
    │
    ├── Missing Value Imputation
    ├── One-Hot Encoding
    └── Standard Scaling
    │
    ▼
Logistic Regression
    │
    ▼
Model Evaluation
    │
    ▼
Pipeline Serialization (.pkl)
    │
    ▼
Streamlit Deployment
```

---

# 📈 Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | **79.63%** |
| Precision | **63.55%** |
| Recall | **54.55%** |
| F1 Score | **58.71%** |
| ROC-AUC | **83.91%** |

---

# 📁 Project Structure

```
customer-churn-prediction/

│
├── data/
│
├── models/
│   ├── churn_pipeline.pkl
│   └── metrics.json
│
├── reports/
│   └── figures/
│
├── src/
│   ├── config.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ▶️ Installation

Clone the repository

```bash
git clone <repository-url>
```

Move into the project directory

```bash
cd customer-churn-prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

# 💻 Application Features

- Interactive Streamlit Dashboard
- Customer Information Form
- Real-time Churn Prediction
- Prediction Probabilities
- Risk Assessment
- Business Recommendations
- Model Performance Dashboard

---

# 📸 Application Screenshot

Add a screenshot of your deployed application here.

Example:

```
assets/dashboard.png
```

---

# 📚 Key Learning Outcomes

This project demonstrates practical experience in:

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Machine Learning Pipelines
- Logistic Regression
- Model Evaluation
- Probability Predictions
- Model Serialization
- Streamlit Deployment
- Git & GitHub

---

# 🔮 Future Improvements

Possible future enhancements include:

- Random Forest and XGBoost comparison
- Hyperparameter tuning
- SHAP explainability
- Feature importance visualization
- Docker deployment
- CI/CD pipeline
- Cloud deployment on AWS or Azure

---

# 👨‍💻 Author

**Faizan Masood**

Machine Learning & Data Science Portfolio Project

---

# ⭐ If you found this project useful

Please consider giving the repository a ⭐ on GitHub.