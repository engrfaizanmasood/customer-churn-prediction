import pandas as pd

DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def load_dataset(file_path):
    """Load the dataset from CSV."""
    return pd.read_csv(file_path)


def display_first_rows(df):
    """Display the first five rows."""
    print_section("FIRST FIVE ROWS")
    print(df.head())


def display_shape(df):
    """Display dataset dimensions."""
    print_section("DATASET SHAPE")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")


def display_columns(df):
    """Display all column names."""
    print_section("COLUMN NAMES")

    for column in df.columns:
        print(column)


def display_data_types(df):
    """Display pandas data types."""
    print_section("DATA TYPES")
    print(df.dtypes)


def display_missing_values(df):
    """Display missing value count."""
    print_section("MISSING VALUES")
    print(df.isnull().sum())


def inspect_total_charges(df):
    """Investigate the TotalCharges column."""

    print_section("UNIQUE PYTHON DATA TYPES IN TotalCharges")
    print(df["TotalCharges"].apply(type).value_counts())

    print_section("ROWS WITH BLANK TotalCharges")

    blank_rows = df[df["TotalCharges"].str.strip() == ""]

    print(f"Number of blank rows: {len(blank_rows)}")
    print(blank_rows)

    print_section("TENURE OF BLANK TotalCharges ROWS")
    print(blank_rows["tenure"].value_counts())


def main():
    """Main function."""

    df = load_dataset(DATA_PATH)

    display_first_rows(df)
    display_shape(df)
    display_columns(df)
    display_data_types(df)
    display_missing_values(df)
    inspect_total_charges(df)


if __name__ == "__main__":
    main()