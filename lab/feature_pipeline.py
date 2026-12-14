
"""Week 11 Class 4: Synthetic LAS and SCADA feature pipeline."""

from pathlib import Path

import lasio
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

LAS_PATH = DATA_DIR / "well_b_synthetic.las"
SCADA_PATH = DATA_DIR / "scada_synthetic.csv"

REQUIRED_SCADA_COLUMNS = [
    "well_id",
    "depth_m",
    "pressure_psi",
    "temperature_c",
    "flow_m3_h",
    "operating_mode",
]

NUMERIC_COLUMNS = [
    "depth_m",
    "pressure_psi",
    "temperature_c",
    "flow_m3_h",
]


def load_scada(path):
    """Load SCADA data, validate its schema and preserve missing values."""

    df = pd.read_csv(path)

    missing_columns = set(REQUIRED_SCADA_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing SCADA columns: {missing_columns}")

    df = df[REQUIRED_SCADA_COLUMNS].copy()

    if df["well_id"].isna().any():
        raise ValueError("SCADA well_id cannot be missing")

    for col in NUMERIC_COLUMNS:
        original = df[col].copy()
        converted = pd.to_numeric(original, errors="coerce")

        invalid = original.notna() & converted.isna()
        if invalid.any():
            raise ValueError(f"Invalid numeric values in {col}")

        df[col] = converted

    if df["depth_m"].isna().any():
        raise ValueError("SCADA depth_m cannot be missing")

    return df


def load_las(path):
    """Read LAS curves and return standardised well-log columns."""

    las = lasio.read(str(path))

    well_id = str(las.well.WELL.value).strip()
    null_value = float(las.well.NULL.value)

    curves = {curve.mnemonic.upper(): curve for curve in las.curves}

    required_curves = {"DEPT", "GR", "RHOB"}
    missing_curves = required_curves - set(curves)

    if missing_curves:
        raise ValueError(f"Missing LAS curves: {missing_curves}")

    # Confirm expected units.
    if curves["DEPT"].unit.upper() != "M":
        raise ValueError("LAS depth must be measured in metres")

    if curves["GR"].unit.upper() != "API":
        raise ValueError("LAS gamma ray must use API units")

    depth = np.asarray(las["DEPT"], dtype=float).copy()
    gamma = np.asarray(las["GR"], dtype=float).copy()
    density = np.asarray(las["RHOB"], dtype=float).copy()

    # Convert the LAS null convention to pandas missing values.
    for values in (depth, gamma, density):
        values[values == null_value] = np.nan

    df = pd.DataFrame({
        "well_id": well_id,
        "depth_m": depth,
        "gamma_api": gamma,
        "density_g_cm3": density,
    })

    if df["depth_m"].isna().any():
        raise ValueError("LAS depth contains missing values")

    return df


def merge_inputs(las_df, scada_df):
    """Merge datasets using unique well/depth keys and validate coverage."""

    keys = ["well_id", "depth_m"]

    las = las_df.copy()
    scada = scada_df.copy()

    for name, frame in [("LAS", las), ("SCADA", scada)]:
        if frame.duplicated(subset=keys).any():
            raise ValueError(f"Duplicate well_id/depth_m keys in {name}")

    # Align depths to the exercise's 0.01 m tolerance.
    las["depth_m"] = las["depth_m"].round(2)
    scada["depth_m"] = scada["depth_m"].round(2)

    # Rounding must not create duplicate keys.
    if las.duplicated(subset=keys).any():
        raise ValueError("Depth rounding created duplicate LAS keys")

    if scada.duplicated(subset=keys).any():
        raise ValueError("Depth rounding created duplicate SCADA keys")

    merged = pd.merge(
        scada,
        las,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"Merge coverage incomplete. Unmatched rows: "
            f"{int(unmatched.sum())}"
        )

    merged = merged.drop(columns="_merge")

    return merged.sort_values(keys).reset_index(drop=True)


def engineer_features(df):
    """Create depth-aligned, per-well features without future leakage."""

    out = df.copy()
    out = out.sort_values(
        ["well_id", "depth_m"]
    ).reset_index(drop=True)

    grouped = out.groupby("well_id", sort=False)

    # Missingness indicators: 1 means the sensor reading is missing.
    out["pressure_missing_flag"] = (
        out["pressure_psi"].isna().astype(int)
    )

    out["flow_missing_flag"] = (
        out["flow_m3_h"].isna().astype(int)
    )

    # Change from the previous depth.
    out["pressure_delta_psi"] = grouped["pressure_psi"].diff()

    out["temperature_delta_c"] = (
        grouped["temperature_c"].diff()
    )

    # Trailing three-row population variance.
    out["pressure_var_3"] = grouped["pressure_psi"].transform(
        lambda s: s.rolling(
            window=3,
            min_periods=3
        ).var(ddof=0)
    )

    # Running sum of recorded flow-rate samples, per well.
    # This is NOT physically integrated total volume.
    out["cumulative_sampled_flow"] = grouped["flow_m3_h"].cumsum()

    # Gamma ray divided by bulk density.
    out["gamma_density_ratio"] = (
        out["gamma_api"] / out["density_g_cm3"]
    ).replace([np.inf, -np.inf], np.nan)

    return out


def create_quality_summary(las_df, scada_df, merged, featured):
    """Create row-count and missingness quality report."""

    records = [
        ("las_input_rows", len(las_df)),
        ("scada_input_rows", len(scada_df)),
        ("merged_rows", len(merged)),
        ("output_rows", len(featured)),
        ("merge_coverage_percent", 100.0 * len(merged) / len(scada_df)),
        ("missing_pressure_count", int(featured["pressure_psi"].isna().sum())),
        ("missing_flow_count", int(featured["flow_m3_h"].isna().sum())),
        ("missing_temperature_count", int(featured["temperature_c"].isna().sum())),
        ("missing_gamma_count", int(featured["gamma_api"].isna().sum())),
        ("missing_density_count", int(featured["density_g_cm3"].isna().sum())),
        ("missing_pressure_delta_count", int(featured["pressure_delta_psi"].isna().sum())),
        ("missing_pressure_var_3_count", int(featured["pressure_var_3"].isna().sum())),
        ("missing_temperature_delta_count", int(featured["temperature_delta_c"].isna().sum())),
        ("missing_gamma_density_ratio_count", int(featured["gamma_density_ratio"].isna().sum())),
        ("depth_min_m", float(featured["depth_m"].min())),
        ("depth_max_m", float(featured["depth_m"].max())),
    ]

    return pd.DataFrame(records, columns=["metric", "value"])


def main():
    """Run the complete LAS/SCADA feature engineering pipeline."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    las_df = load_las(LAS_PATH)
    scada_df = load_scada(SCADA_PATH)

    merged = merge_inputs(las_df, scada_df)
    featured = engineer_features(merged)

    featured.to_csv(
        OUTPUT_DIR / "engineered_features.csv",
        index=False,
    )

    summary = create_quality_summary(
        las_df,
        scada_df,
        merged,
        featured,
    )

    summary.to_csv(
        OUTPUT_DIR / "quality_summary.csv",
        index=False,
    )

    print("Pipeline completed successfully!")
    print(f"LAS input rows: {len(las_df)}")
    print(f"SCADA input rows: {len(scada_df)}")
    print(f"Output rows: {len(featured)}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("\nEngineered features:")
    print(featured.to_string(index=False))
    print("\nQuality summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
