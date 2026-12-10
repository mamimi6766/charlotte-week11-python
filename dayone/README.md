# Week 11 Class 1 – Missing Data Lab

## Project Overview

This project explores missing data in a 96-row Gapminder instructional dataset. The aim is to identify missing values, report their frequency and percentage, and handle selected missing values using appropriate imputation methods.

## Tools Used

- Python
- Pandas
- CSV dataset

## Missing Data Analysis

The original dataset contained:

| Column | Missing Count | Missing Percentage |
|---|---:|---:|
| country | 0 | 0.00% |
| continent | 3 | 3.12% |
| year | 0 | 0.00% |
| lifeExp | 8 | 8.33% |
| pop | 0 | 0.00% |
| gdpPercap | 6 | 6.25% |

## Imputation Decisions

1. Missing continent labels were filled using other records belonging to the same country.
2. Missing life expectancy values were filled using the median for the corresponding continent.
3. Missing GDP per capita values were filled using the median for the corresponding continent.
4. A global median was used as a fallback if a continent-level median was unavailable.
5. Two Boolean columns, `lifeExp_was_missing` and `gdpPercap_was_missing`, were added to identify values that were originally missing.

Original observed numeric values were preserved.

## Output Files

The program creates two files in the `outputs` folder:

- `missingness_report.csv`
- `imputed_gapminder.csv`

## Validation

The program was tested successfully.

- Original rows: 96
- Completed rows: 96
- No unresolved missing values in continent, lifeExp or gdpPercap.
- Both missingness flags are included.
- The original observed numeric values are preserved.

## Limitation

Using continent-level medians can hide differences between individual countries. Imputed values are estimates and may not represent the true original values. The global median fallback can also reduce accuracy when groups have different characteristics.

## Conclusion

The exercise demonstrates how to identify, report and handle missing data using Python and Pandas while preserving the original observed values.