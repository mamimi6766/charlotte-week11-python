
import unittest
from pathlib import Path

import pandas as pd

from lab.feature_pipeline import (
    load_scada,
    load_las,
    merge_inputs,
    engineer_features,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


class FeaturePipelineTests(unittest.TestCase):

    def setUp(self):
        self.scada = load_scada(DATA_DIR / "scada_synthetic.csv")
        self.las = load_las(DATA_DIR / "well_b_synthetic.las")

    def test_datasets_load_nine_rows(self):
        self.assertEqual(len(self.scada), 9)
        self.assertEqual(len(self.las), 9)

    def test_missing_sensor_values_are_preserved(self):
        self.assertEqual(self.scada["pressure_psi"].isna().sum(), 1)
        self.assertEqual(self.scada["flow_m3_h"].isna().sum(), 1)

    def test_merge_and_features(self):
        merged = merge_inputs(self.las, self.scada)
        featured = engineer_features(merged)

        self.assertEqual(len(featured), 9)

        required_features = [
            "pressure_missing_flag",
            "flow_missing_flag",
            "pressure_delta_psi",
            "pressure_var_3",
            "temperature_delta_c",
            "cumulative_sampled_flow",
            "gamma_density_ratio",
        ]

        for column in required_features:
            self.assertIn(column, featured.columns)

        self.assertEqual(featured["pressure_missing_flag"].sum(), 1)
        self.assertEqual(featured["flow_missing_flag"].sum(), 1)

    def test_duplicate_keys_are_rejected(self):
        duplicate_scada = pd.concat(
            [self.scada, self.scada.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            merge_inputs(self.las, duplicate_scada)


if __name__ == "__main__":
    unittest.main()
