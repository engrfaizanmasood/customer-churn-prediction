import pandas as pd
import joblib
import os
import json

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from preprocessing import (
    load_dataset,
    drop_identifier_column,
    clean_total_charges,
    split_features_target,
    split_train_test,
    build_preprocessing_pipeline,
    print_section
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import config


# ============================================================
# Model Training
# ============================================================

def build_model_pipeline():
    """
    Build the complete machine learning pipeline.
    """

    print_section("BUILDING MACHINE LEARNING PIPELINE")

    preprocessor = build_preprocessing_pipeline()

    model = LogisticRegression(
        random_state=config.RANDOM_STATE,
        max_iter=1000
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    print("Machine learning pipeline created successfully.")

    return pipeline

def train_model(pipeline, X_train, y_train):
    """
    Train the machine learning pipeline.
    """

    print_section("TRAINING MODEL")

    pipeline.fit(X_train, y_train)

    print("Model training completed successfully.")

    return pipeline

# ============================================================
# Model Persistence
# ============================================================

def save_pipeline(pipeline):
    """
    Save the trained machine learning pipeline.
    """

    print_section("SAVING PIPELINE")

    os.makedirs(config.MODEL_DIR, exist_ok=True)

    joblib.dump(
        pipeline,
        config.PIPELINE_FILE
    )

    print(f"Pipeline saved to:")
    print(config.PIPELINE_FILE)

# ============================================================
# Save Evaluation Metrics
# ============================================================

def save_metrics(
    accuracy,
    precision,
    recall,
    f1,
    roc_auc
):
    """
    Save model evaluation metrics to a JSON file.
    """

    print_section("SAVING MODEL METRICS")

    os.makedirs(config.MODEL_DIR, exist_ok=True)

    metrics = {
        "model": "Logistic Regression",
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4)
    }

    with open(config.METRICS_FILE, "w") as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    print(f"Metrics saved to:")
    print(config.METRICS_FILE)

def make_predictions(pipeline, X_test):
    """
    Generate predictions using the trained model.
    """

    print_section("GENERATING PREDICTIONS")

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)

    print(f"Predictions Generated : {len(predictions)}")

    return predictions, probabilities

# ============================================================
# Model Evaluation
# ============================================================

def evaluate_model(y_test, predictions, probabilities):
    """
    Evaluate the trained machine learning model.
    """

    print_section("MODEL EVALUATION")

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions, pos_label="Yes")

    recall = recall_score(y_test, predictions, pos_label="Yes")

    f1 = f1_score(y_test, predictions, pos_label="Yes")

    roc_auc = roc_auc_score(
        y_test.map({"No": 0, "Yes": 1}),
        probabilities[:, 1]
    )

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

    print_section("CONFUSION MATRIX")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["No", "Yes"]
    )

    print(cm)

    print_section("CLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    save_metrics(
    accuracy,
    precision,
    recall,
    f1,
    roc_auc
    )

def main():

    df = load_dataset(config.DATA_PATH)

    df = drop_identifier_column(df)

    df = clean_total_charges(df)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_train_test(X, y)

    pipeline = build_model_pipeline()

    pipeline = train_model(
        pipeline,
        X_train,
        y_train
    )

    predictions, probabilities = make_predictions(
        pipeline,
        X_test
    )

    evaluate_model(
        y_test,
        predictions,
        probabilities
    )

    save_pipeline(pipeline)


if __name__ == "__main__":
    main()