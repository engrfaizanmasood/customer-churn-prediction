"""
Visualization Module

This module contains reusable visualization functions used during
Exploratory Data Analysis (EDA).
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

import config


# ============================================================
# Create Figure Directory
# ============================================================

os.makedirs(config.FIGURE_DIR, exist_ok=True)


# ============================================================
# Target Variable Plot
# ============================================================

def plot_target_distribution(df, target_column):
    """
    Plot and save the target variable distribution.
    """

    counts = df[target_column].value_counts()

    plt.figure(figsize=config.FIGURE_SIZE)

    bars = plt.bar(counts.index, counts.values)

    plt.title("Target Variable Distribution")
    plt.xlabel(target_column)
    plt.ylabel("Count")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    plt.savefig(
        os.path.join(config.FIGURE_DIR, "target_distribution.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()


# ============================================================
# Histogram
# ============================================================

def plot_histogram(df, column):
    """
    Plot and save histogram of a numerical feature.
    """

    plt.figure(figsize=config.FIGURE_SIZE)

    plt.hist(
        df[column],
        bins=config.HISTOGRAM_BINS
    )

    plt.title(f"Histogram of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            config.FIGURE_DIR,
            f"{column.lower()}_histogram.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()


# ============================================================
# Boxplot
# ============================================================

def plot_boxplot(df, column):
    """
    Plot and save boxplot of a numerical feature.
    """

    plt.figure(figsize=config.FIGURE_SIZE)

    plt.boxplot(
        df[column],
        vert=False
    )

    plt.title(f"Boxplot of {column}")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            config.FIGURE_DIR,
            f"{column.lower()}_boxplot.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

# ============================================================
# Categorical Feature Distribution
# ============================================================

def plot_categorical_distribution(df, column):
    """
    Plot and save the distribution of a categorical feature.
    """

    counts = df[column].value_counts()

    plt.figure(figsize=config.FIGURE_SIZE)

    bars = plt.bar(counts.index.astype(str), counts.values)

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=45)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            config.FIGURE_DIR,
            f"{column.lower()}_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

# ============================================================
# Categorical Feature vs Target
# ============================================================

def plot_categorical_vs_target(df, column, target_column):
    """
    Plot and save the churn percentage for each category.
    """

    cross_tab = pd.crosstab(
        df[column],
        df[target_column],
        normalize="index"
    ) * 100

    ax = cross_tab.plot(
        kind="bar",
        figsize=config.FIGURE_SIZE
    )

    plt.title(f"{column} vs {target_column} (%)")
    plt.xlabel(column)
    plt.ylabel("Percentage")
    plt.xticks(rotation=45)
    plt.legend(title=target_column)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            config.FIGURE_DIR,
            f"{column.lower()}_vs_{target_column.lower()}_percentage.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()