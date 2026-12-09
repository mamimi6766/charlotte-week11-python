# Week 11 Class 4 – Individual Submission

## 1. Project Description

This project demonstrates a data processing and feature engineering pipeline using synthetic well-log and SCADA data.

The pipeline loads the datasets, validates the input records, merges the data and creates new features for analysis.

## 2. Data Sources

The project uses two synthetic datasets:

- `well_b_synthetic.las` – Well-log data.
- `scada_synthetic.csv` – SCADA sensor data.

No real well or production data was used.

## 3. Data Processing

The Python pipeline performs the following tasks:

1. Loads LAS and SCADA datasets.
2. Checks the required columns.
3. Checks for duplicate records.
4. Merges the datasets using well ID and depth.
5. Calculates pressure changes.
6. Calculates rolling pressure variance.
7. Calculates temperature differences.
8. Calculates cumulative flow.

## 4. Running the Project

Activate the virtual environment:

```bash
source .venv/Scripts/activate
```

Install the dependencies:

```bash
pip install -r lab/requirements.txt
```

Run the pipeline:

```bash
python lab/feature_pipeline.py
```

Run the tests:

```bash
python -m unittest discover -v
```

## 5. Generated Outputs

The pipeline generates:

- `output/engineered_features.csv`
- `output/data_quality_summary.csv`

## 6. Test Results

The project test successfully confirmed that both required input datasets exist.

The pipeline processed 9 LAS records and 9 SCADA records, achieving 100% merge coverage.

One test passed successfully.

## 7. Limitations

The datasets are synthetic and contain only nine depth records from one well. The results are for learning and demonstration purposes only and should not be used for actual reservoir or production decisions.

## 8. Conclusion

The project demonstrates how Python can be used to load, validate, merge and transform well-log and SCADA data into useful features for data analysis.