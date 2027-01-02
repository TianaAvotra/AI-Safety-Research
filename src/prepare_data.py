
"""Prepare the dataset for machine learning."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data():
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"

    df = pd.read_csv(data_dir / "breast_cancer.csv")

    # Separate features and target
    X = df.drop(columns="target")
    y = df["target"]

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Save the datasets
    train_df = X_train.copy()
    train_df["target"] = y_train

    test_df = X_test.copy()
    test_df["target"] = y_test

    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)

    print("=== DATA PREPARATION ===")
    print(f"Training observations: {len(train_df)}")
    print(f"Testing observations: {len(test_df)}")

    print("\nTraining class distribution:")
    print(y_train.value_counts(normalize=True).sort_index() * 100)

    print("\nTesting class distribution:")
    print(y_test.value_counts(normalize=True).sort_index() * 100)

    print("\nFiles saved:")
    print(data_dir / "train.csv")
    print(data_dir / "test.csv")


if __name__ == "__main__":
    prepare_data()

