
import unittest
import pandas as pd
import numpy as np

from preprocess_iris import preprocess


class TestIrisPreprocessing(unittest.TestCase):

    def test_preprocessing_outputs(self):
        preprocess(
            "iris_preprocessing_case_PUBLIC_DERIVED.csv",
            "test_outputs"
        )

        train = pd.read_csv("test_outputs/train_features.csv")
        test = pd.read_csv("test_outputs/test_features.csv")
        summary = pd.read_csv("test_outputs/data_quality_summary.csv")

        self.assertEqual(len(train), 120)
        self.assertEqual(len(test), 30)

        self.assertTrue(train.columns.equals(test.columns))
        self.assertEqual(train.shape[1], 9)

        self.assertTrue(np.isfinite(train.to_numpy()).all())
        self.assertTrue(np.isfinite(test.to_numpy()).all())

        self.assertEqual(
            summary.loc[0, "source_rows"], 150
        )
        self.assertEqual(
            summary.loc[0, "missing_source_cells"], 11
        )


if __name__ == "__main__":
    unittest.main()
