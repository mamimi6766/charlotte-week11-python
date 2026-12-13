
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]

CATEGORICAL_FEATURES = [
    "collection_site",
    "instrument_type",
]

TARGET = "species"
IDENTIFIER = "sample_id"


def preprocess(input_path, output_dir):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the dataset
    data = pd.read_csv(input_path)

    required_columns = (
        [IDENTIFIER]
        + NUMERIC_FEATURES
        + [TARGET]
        + CATEGORICAL_FEATURES
    )

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if data[TARGET].isna().any():
        raise ValueError("Species contains missing values.")

    missing_source_cells = int(data.isna().sum().sum())

    # Separate features and target
    # sample_id is excluded
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]

    # Split before preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Numeric preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    # Fit on training data only
    train_features = preprocessor.fit_transform(X_train)

    # Reuse fitted transformations on test data
    test_features = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    # Convert sparse results to dense arrays if necessary
    if sparse.issparse(train_features):
        train_features = train_features.toarray()

    if sparse.issparse(test_features):
        test_features = test_features.toarray()

    # Verify numerical finiteness
    if not np.isfinite(train_features).all():
        raise ValueError("Training data contains non-finite values.")

    if not np.isfinite(test_features).all():
        raise ValueError("Test data contains non-finite values.")

    # Verify matching columns and feature names
    if train_features.shape[1] != test_features.shape[1]:
        raise ValueError("Train and test columns do not match.")

    # Save transformed features
    train_df = pd.DataFrame(
        train_features,
        columns=feature_names
    )

    test_df = pd.DataFrame(
        test_features,
        columns=feature_names
    )

    train_df.to_csv(
        output_dir / "train_features.csv",
        index=False
    )

    test_df.to_csv(
        output_dir / "test_features.csv",
        index=False
    )

    # Create data quality summary
    summary = pd.DataFrame([{
        "source_rows": len(data),
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "transformed_features": len(feature_names),
        "missing_source_cells": missing_source_cells,
    }])

    summary.to_csv(
        output_dir / "data_quality_summary.csv",
        index=False
    )

    print("Preprocessing completed successfully!")
    print("Source rows:", len(data))
    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Transformed features:", len(feature_names))
    print("Missing source cells:", missing_source_cells)
    print("Output folder:", output_dir.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Leakage-safe Iris preprocessing"
    )

    parser.add_argument(
        "--input",
        default="iris_preprocessing_case_PUBLIC_DERIVED.csv"
    )

    parser.add_argument(
        "--output-dir",
        default="outputs"
    )

    args = parser.parse_args()

    preprocess(args.input, args.output_dir)
