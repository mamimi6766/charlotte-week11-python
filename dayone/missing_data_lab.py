
"""Week 11 Class 1 — independent missing-data lab.

Run from this folder:
    python missing_data_lab.py
"""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).with_name("gapminder_instructional_missing.csv")
OUTPUT = Path(__file__).with_name("outputs")
REQUIRED = {"country", "continent", "year", "lifeExp", "pop", "gdpPercap"}


def load_and_validate(path: Path) -> pd.DataFrame:
    """Read source and validate columns, keys and population."""
    df = pd.read_csv(path)

    missing_columns = REQUIRED - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df["country"].isna().any() or df["year"].isna().any():
        raise ValueError("Country and year cannot contain missing values.")

    if df.duplicated(subset=["country", "year"]).any():
        raise ValueError("Duplicate country/year records found.")

    if df["pop"].isna().any() or (df["pop"] <= 0).any():
        raise ValueError("Population must be present and positive.")

    return df


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages for every source column."""
    report = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_pct": (
            df.isna().mean().values * 100
        ).round(2)
    })

    return report


def impute_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fill specified missing values and preserve observed values."""
    cleaned = df.copy()

    # Create flags BEFORE filling missing values.
    cleaned["lifeExp_was_missing"] = cleaned["lifeExp"].isna()
    cleaned["gdpPercap_was_missing"] = cleaned["gdpPercap"].isna()

    # Fill missing continent labels using the same country.
    observed = cleaned.dropna(subset=["continent"])

    country_continents = observed.groupby("country")["continent"].agg(
        lambda values: values.unique()
    )

    for country, values in country_continents.items():
        if len(values) > 1:
            raise ValueError(
                f"Conflicting continent labels for country: {country}"
            )

    country_map = {
        country: values[0]
        for country, values in country_continents.items()
    }

    missing_continent = cleaned["continent"].isna()

    cleaned.loc[missing_continent, "continent"] = (
        cleaned.loc[missing_continent, "country"].map(country_map)
    )

    if cleaned["continent"].isna().any():
        raise ValueError(
            "Some missing continent labels could not be matched to the same country."
        )

    # Fill life expectancy using continent medians.
    global_life_median = cleaned["lifeExp"].median()

    continent_life_medians = cleaned.groupby("continent")["lifeExp"].transform(
        "median"
    )

    cleaned["lifeExp"] = cleaned["lifeExp"].fillna(
        continent_life_medians
    )

    cleaned["lifeExp"] = cleaned["lifeExp"].fillna(
        global_life_median
    )

    # Fill GDP per capita using continent medians.
    global_gdp_median = cleaned["gdpPercap"].median()

    continent_gdp_medians = cleaned.groupby("continent")["gdpPercap"].transform(
        "median"
    )

    cleaned["gdpPercap"] = cleaned["gdpPercap"].fillna(
        continent_gdp_medians
    )

    cleaned["gdpPercap"] = cleaned["gdpPercap"].fillna(
        global_gdp_median
    )

    # Confirm originally observed numeric values did not change.
    for column in ["lifeExp", "gdpPercap"]:
        originally_observed = df[column].notna()

        if not cleaned.loc[originally_observed, column].equals(
            df.loc[originally_observed, column]
        ):
            raise ValueError(
                f"Originally observed values changed in {column}."
            )

    return cleaned


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)

    source = load_and_validate(DATA)

    if len(source) != 96:
        raise ValueError(
            f"Expected 96 rows, but found {len(source)}."
        )

    report = missingness_report(source)
    cleaned = impute_data(source)

    # Verify final output.
    if len(cleaned) != len(source):
        raise ValueError("The number of rows has changed.")

    targets = ["continent", "lifeExp", "gdpPercap"]

    if cleaned[targets].isna().any().any():
        raise ValueError("Unresolved missing values remain in target columns.")

    if not cleaned[list(REQUIRED)].shape == source[list(REQUIRED)].shape:
        raise ValueError("The original required columns have changed.")

    # Save both output files.
    report.to_csv(OUTPUT / "missingness_report.csv", index=False)
    cleaned.to_csv(OUTPUT / "imputed_gapminder.csv", index=False)

    print("Created reports in", OUTPUT)
    print("Original rows:", len(source))
    print("Completed rows:", len(cleaned))


if __name__ == "__main__":
    main()
