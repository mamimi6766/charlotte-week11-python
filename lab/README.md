# Week 11 Class 4 — LAS and SCADA Feature Engineering

## 1. Project overview

This project combines synthetic well-log data from a LAS file with synthetic operational sensor data from a SCADA CSV file.

The purpose is to clean, validate, merge and engineer features from both datasets for learning and analysis.

All data used in this assignment is synthetic educational data. It does not represent a real oil or gas field.

## 2. Data sources

The project uses two input files:

- `data/well_b_synthetic.las` — synthetic well-log measurements.
- `data/scada_synthetic.csv` — synthetic SCADA sensor readings.

Both datasets contain records for WELL-B.

The shared merge keys are `well_id` and `depth_m`.

The LAS file contains:
- Depth in metres (m).
- Gamma ray in API units.
- Bulk density in g/cm³.

The SCADA file contains:
- Pressure in psi.
- Temperature in degrees Celsius (°C).
- Flow rate in cubic metres per hour (m³/h).
- Operating mode.

The LAS file uses `-999.25` as its null-value marker. These values are converted to missing values during loading.

## 3. Data validation and merging

The pipeline:

1. Loads the SCADA CSV and LAS file.
2. Checks required columns and numeric values.
3. Preserves missing sensor readings.
4. Checks for duplicate well and depth keys.
5. Merges the datasets using `well_id` and `depth_m`.
6. Checks that all input rows have matching records.

The merge uses one-to-one validation. The current datasets produce 9 merged rows with 100% merge coverage.

## 4. Engineered features

The pipeline creates these features:

| Feature | Description |
|---|---|
| `pressure_missing_flag` | Indicates whether pressure is missing. |
| `flow_missing_flag` | Indicates whether flow rate is missing. |
| `pressure_delta_psi` | Difference between the current and previous pressure reading. |
| `pressure_var_3` | Population variance of the trailing three pressure readings. |
| `temperature_delta_c` | Difference between the current and previous temperature reading. |
| `cumulative_sampled_flow` | Running sum of recorded flow-rate samples. |
| `gamma_density_ratio` | Gamma-ray value divided by bulk density. |

Features are calculated separately for each well and in depth order.

The rolling pressure variance uses three available consecutive readings and population variance (`ddof=0`). Where sufficient readings are unavailable, the result remains missing.

## 5. Missing data policy

Missing pressure and flow readings are not automatically replaced with zero.

Instead:
- Missing pressure and flow values are preserved.
- Missingness indicators are created.
- Calculations that require unavailable previous readings remain missing.
- The pipeline does not use future readings to calculate earlier features.

The cumulative sampled flow is a running sum of observed flow-rate samples. It is not a physically integrated total volume.

## 6. Output files

The pipeline creates the following files in `outputs/`:

- `engineered_features.csv` — merged dataset with engineered features.
- `quality_summary.csv` — row counts, merge coverage, missing-value counts and depth range.

## 7. Limitations

- The datasets are synthetic and intended for educational use.
- The LAS measurements are illustrative, not certified engineering data.
- The SCADA data is aligned by depth for this exercise. Real operational SCADA data may require timestamp and depth reconciliation.
- The engineered features should not be used for real engineering or operational decisions.

## 8. How to run the project

Run these commands from the repository root:

```bash
pip install -r lab/requirements.txt
python lab/feature_pipeline.py
python -m unittest lab.test_student_smoke -v