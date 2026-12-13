# Week 11 Class 3 — Iris Data Preprocessing

## Project overview

This project prepares an Iris flower measurement dataset for a downstream machine learning workflow. No prediction model is trained.

## Dataset provenance

The dataset contains 150 records and eight columns.

- Four numeric flower measurements are public-derived Iris data.
- `collection_site` and `instrument_type` are synthetic teaching fields.
- Some values were deliberately removed to demonstrate missing-data handling.
- `species` is the outcome label.
- `sample_id` is an identifier and is excluded from preprocessing.

## Installation

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

## Run the preprocessing script

```bash
python preprocess_iris.py --input iris_preprocessing_case_PUBLIC_DERIVED.csv --output-dir outputs
```

## Run the automated test

```bash
python -m unittest test_student_smoke.py
```

## Preprocessing choices

### Numeric features

Missing numeric values are replaced using the median. StandardScaler then standardises the numeric measurements.

### Categorical features

Missing categorical values are replaced using the most frequent value. OneHotEncoder converts categories into numeric columns and uses `handle_unknown="ignore"` for unseen categories.

## Data splitting and leakage prevention

The dataset is split before preprocessing using:

- Test size: 0.2
- Random state: 42
- Stratification: species

The preprocessing transformations are fitted only on the training records. The fitted transformations are then reused to transform the test records.

This prevents information from the test dataset from influencing the training transformations and helps avoid data leakage.

## Generated outputs

The `outputs` folder contains:

- `train_features.csv` — 120 transformed training records.
- `test_features.csv` — 30 transformed test records.
- `data_quality_summary.csv` — source rows, training rows, test rows, transformed features and missing source cells.

The transformed feature files exclude both `species` and `sample_id`.

## Verification results

- Source rows: 150
- Training rows: 120
- Test rows: 30
- Transformed features: 9
- Missing source cells: 11
- Automated test: Passed

## Limitations

The categorical teaching fields are synthetic and should not be interpreted as real collection or instrument records. The dataset is prepared for downstream ML work only; no classifier is trained in this assignment.
