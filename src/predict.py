"""
Prediction Module

This module loads the trained machine learning pipeline
and predicts customer churn for new customer data.
"""

import joblib
import pandas as pd

import config


# ============================================================
# Load Pipeline
# ============================================================

def load_pipeline():
    """
    Load the trained machine learning pipeline.
    """

    return joblib.load(config.PIPELINE_FILE)


# ============================================================
# Prediction Function
# ============================================================

def predict_customer(pipeline, customer_data):
    """
    Predict customer churn.

    Parameters
    ----------
    pipeline : sklearn Pipeline
        Trained machine learning pipeline.

    customer_data : pandas.DataFrame
        Customer information.

    Returns
    -------
    tuple
        Prediction and probability.
    """

    prediction = pipeline.predict(customer_data)

    probability = pipeline.predict_proba(customer_data)

    return prediction[0], probability[0]


# ============================================================
# Main
# ============================================================

def main():

    pipeline = load_pipeline()

    sample_customer = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 89.50,
                "TotalCharges": 1074.00
            }
        ]
    )

    prediction, probability = predict_customer(
        pipeline,
        sample_customer
    )

    print("\n" + "=" * 60)
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 60)

    if prediction == "Yes":
        print("Prediction : Customer is likely to Churn")
    else:
        print("Prediction : Customer is likely to Stay")

    print(f"\nProbability of Staying : {probability[0]:.2%}")
    print(f"Probability of Churning: {probability[1]:.2%}")


if __name__ == "__main__":
    main()