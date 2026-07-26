"""
Exploratory Data Analysis (EDA)

This module performs exploratory data analysis on the IBM Telco
Customer Churn dataset.
"""

import pandas as pd

import config

from visualization import (
    plot_target_distribution,
    plot_histogram,
    plot_boxplot,
    plot_categorical_distribution,
    plot_categorical_vs_target
)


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

    Parameters
    ----------
    file_path : str
        Path to the dataset.

    Returns
    -------
    pandas.DataFrame
    """
    return pd.read_csv(file_path)


# ============================================================
# Target Variable Analysis
# ============================================================

def analyze_target_variable(df):
    """
    Analyze the target variable.
    """

    print_section("TARGET VARIABLE DISTRIBUTION")

    counts = df[config.TARGET_COLUMN].value_counts()
    percentages = (
        df[config.TARGET_COLUMN]
        .value_counts(normalize=True)
        * 100
    )

    print(f"{'Class':<15}{'Count':<10}{'Percentage'}")
    print("-" * 40)

    for cls in counts.index:
        print(f"{cls:<15}{counts[cls]:<10}{percentages[cls]:.2f}%")

    plot_target_distribution(df, config.TARGET_COLUMN)


# ============================================================
# Numerical Feature Analysis
# ============================================================

def perform_numerical_eda(df, column):
    """
    Perform exploratory data analysis for a numerical feature.
    """

    print_section(f"NUMERICAL FEATURE : {column}")

    statistics = df[column].describe()

    print(statistics)

    plot_histogram(df, column)

    plot_boxplot(df, column)


# ============================================================
# Categorical Feature Analysis
# ============================================================

def perform_categorical_eda(df, column):
    """
    Perform exploratory data analysis for a categorical feature.
    """

    print_section(f"CATEGORICAL FEATURE : {column}")

    counts = df[column].value_counts()

    percentages = (
        df[column]
        .value_counts(normalize=True)
        * 100
    )

    print(f"{'Category':<25}{'Count':<10}{'Percentage'}")
    print("-" * 50)

    for category in counts.index:
        print(
            f"{str(category):<25}"
            f"{counts[category]:<10}"
            f"{percentages[category]:.2f}%"
        )

    plot_categorical_distribution(df, column)

    plot_categorical_vs_target(
        df,
        column,
        config.TARGET_COLUMN
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Main function.
    """

    df = load_dataset(config.DATA_PATH)

    analyze_target_variable(df)

    for column in config.NUMERICAL_FEATURES:
        perform_numerical_eda(df, column)

    for column in config.CATEGORICAL_FEATURES:
        perform_categorical_eda(df, column)


if __name__ == "__main__":
    main()