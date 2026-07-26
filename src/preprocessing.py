"""
Data Preprocessing

This module performs data preprocessing for the IBM Telco Customer
Churn dataset.
"""

import pandas as pd

from sklearn.model_selection import train_test_split

import config

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


# ============================================================
# Helper Functions
# ============================================================

def print_section(title):
    """
    Print a formatted section heading.
    """
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def load_dataset(file_path):
    """
    Load dataset from CSV.
    """

    return pd.read_csv(file_path)


# ============================================================
# Preprocessing Functions
# ============================================================

def drop_identifier_column(df):
    """
    Remove the customer identifier column.
    """

    print_section("DROPPING IDENTIFIER COLUMN")

    df = df.drop(columns=[config.ID_COLUMN])

    print(f"Dropped Column : {config.ID_COLUMN}")
    print(f"Dataset Shape  : {df.shape}")

    return df


def clean_total_charges(df):
    """
    Clean the TotalCharges column.
    """

    print_section("CLEANING TOTALCHARGES")

    print(f"Before Cleaning : {df['TotalCharges'].dtype}")

    df["TotalCharges"] = df["TotalCharges"].replace(" ", pd.NA)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    print(f"After Cleaning  : {df['TotalCharges'].dtype}")

    print("\nMissing Values")

    print(df["TotalCharges"].isnull().sum())

    return df


def inspect_missing_total_charges(df):
    """
    Inspect rows where TotalCharges is missing.
    """

    print_section("INSPECTING MISSING TOTALCHARGES")

    missing_rows = df[df["TotalCharges"].isna()]

    print(f"Number of Missing Rows : {len(missing_rows)}\n")

    print(missing_rows)

    print("\nTenure Value Counts")

    print(missing_rows["tenure"].value_counts())


def split_features_target(df):
    """
    Separate features and target variable.
    """

    print_section("SPLITTING FEATURES AND TARGET")

    X = df.drop(columns=[config.TARGET_COLUMN])

    y = df[config.TARGET_COLUMN]

    print(f"Feature Matrix Shape : {X.shape}")
    print(f"Target Vector Shape  : {y.shape}")

    return X, y


def split_train_test(X, y):
    """
    Split the dataset into training and testing sets.
    """

    print_section("TRAIN-TEST SPLIT")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    print(f"Training Samples : {X_train.shape[0]}")
    print(f"Testing Samples  : {X_test.shape[0]}")

    print(f"\nTraining Shape : {X_train.shape}")
    print(f"Testing Shape  : {X_test.shape}")

    print("\nTarget Distribution")

    print("\nTraining Set")
    print(y_train.value_counts(normalize=True) * 100)

    print("\nTesting Set")
    print(y_test.value_counts(normalize=True) * 100)

    return X_train, X_test, y_train, y_test

# ============================================================
# Preprocessing Pipeline
# ============================================================

def build_preprocessing_pipeline():
    """
    Build the preprocessing pipeline.
    """

    print_section("BUILDING PREPROCESSING PIPELINE")

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                config.NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                config.CATEGORICAL_FEATURES
            )
        ]
    )

    print("Preprocessing pipeline created successfully.")

    return preprocessor


# ============================================================
# Main
# ============================================================

def main():
    """
    Main function.
    """

    df = load_dataset(config.DATA_PATH)

    print_section("ORIGINAL DATASET")

    print(f"Dataset Shape : {df.shape}")

    df = drop_identifier_column(df)

    df = clean_total_charges(df)

    inspect_missing_total_charges(df)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_train_test(X, y)

    preprocessor = build_preprocessing_pipeline()

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    print_section("PREPROCESSED DATA")

    print(f"Training Shape : {X_train_processed.shape}")
    print(f"Testing Shape  : {X_test_processed.shape}")

    print_section("FEATURE NAMES")

    feature_names = preprocessor.get_feature_names_out()

    for i, feature in enumerate(feature_names, start=1):
        print(f"{i:2d}. {feature}")


if __name__ == "__main__":
    main()