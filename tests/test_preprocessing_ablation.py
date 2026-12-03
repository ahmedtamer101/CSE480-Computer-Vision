"""Tests for the independent LBP preprocessing ablation configurations."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.preprocessing import (
    contrast_stretching,
    gaussian_filter,
    histogram_equalization,
    intensity_normalization,
    mean_filter,
    median_filter,
)
from cse480.preprocessing_ablation import (
    ABLATION_CONFIGS,
    CONFIG_BY_KEY,
    ablation_metadata,
    extract_lbp_ablation_features,
    preprocess_for_lbp_ablation,
    verify_baseline_accuracy,
    verify_baseline_matrices,
)


class TestPreprocessingAblation(unittest.TestCase):
    def setUp(self):
        rows, columns = np.indices((45, 61))
        self.rgb = np.stack(
            [
                (rows * 5 + columns * 2) % 256,
                (rows * 3 + columns * 7) % 256,
                (rows * 11 + columns) % 256,
            ],
            axis=2,
        ).astype(np.uint8)

    def baseline_128(self):
        grayscale = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(grayscale, (128, 128), interpolation=cv2.INTER_AREA)

    def test_exact_nine_configurations_and_order(self):
        self.assertEqual(
            [configuration["key"] for configuration in ABLATION_CONFIGS],
            [
                "baseline_128",
                "mean_3x3",
                "gaussian_5x5",
                "median_3x3",
                "histogram_equalization",
                "contrast_stretching",
                "intensity_normalization",
                "resize_96",
                "resize_64",
            ],
        )
        self.assertEqual(len(CONFIG_BY_KEY), 9)

    def test_each_operation_matches_existing_implementation(self):
        baseline = self.baseline_128()
        expected = {
            "baseline_128": baseline,
            "mean_3x3": mean_filter(baseline, kernel_size=3),
            "gaussian_5x5": gaussian_filter(baseline, kernel_size=5, sigma=1.0),
            "median_3x3": median_filter(baseline, kernel_size=3),
            "histogram_equalization": histogram_equalization(baseline),
            "contrast_stretching": contrast_stretching(baseline),
            "intensity_normalization": intensity_normalization(baseline),
        }
        for key, expected_image in expected.items():
            actual = preprocess_for_lbp_ablation(self.rgb, key)
            np.testing.assert_array_equal(actual, expected_image, err_msg=key)

    def test_resize_experiments_start_from_original_grayscale(self):
        grayscale = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        for size, key in ((96, "resize_96"), (64, "resize_64")):
            expected = cv2.resize(
                grayscale, (size, size), interpolation=cv2.INTER_AREA
            )
            actual = preprocess_for_lbp_ablation(self.rgb, key)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.shape, (size, size))

    def test_all_configurations_produce_170_finite_features(self):
        for configuration in ABLATION_CONFIGS:
            features = extract_lbp_ablation_features(
                self.rgb, configuration["key"]
            )
            self.assertEqual(features.shape, (170,))
            self.assertEqual(features.dtype, np.float32)
            self.assertTrue(np.isfinite(features).all())

    def test_intensity_normalization_is_per_image(self):
        normalized = preprocess_for_lbp_ablation(
            self.rgb, "intensity_normalization"
        )
        self.assertEqual(normalized.dtype, np.float32)
        self.assertAlmostEqual(float(normalized.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(normalized.std()), 1.0, places=5)

    def test_input_image_is_not_modified(self):
        original = self.rgb.copy()
        for configuration in ABLATION_CONFIGS:
            preprocess_for_lbp_ablation(self.rgb, configuration["key"])
        np.testing.assert_array_equal(self.rgb, original)

    def test_metadata_documents_single_operation_and_fixed_classifier(self):
        metadata = ablation_metadata()
        self.assertEqual(metadata["feature_count"], 170)
        self.assertEqual(metadata["classifier"], "1-NN Euclidean")
        self.assertEqual(metadata["standardization"], "fit on TRAIN only")
        self.assertTrue(metadata["independent_configurations"])
        self.assertEqual(len(metadata["configurations"]), 9)
        for configuration in metadata["configurations"]:
            self.assertIn("processing_order", configuration)
            self.assertIn("operation", configuration)

    def test_baseline_matrix_gate_requires_exact_train_and_val(self):
        train = np.arange(12, dtype=np.float32).reshape(3, 4)
        val = np.arange(8, dtype=np.float32).reshape(2, 4)
        report = verify_baseline_matrices(
            {"train": train.copy(), "val": val.copy()},
            {"train": train, "val": val},
        )
        self.assertTrue(report["train"]["exact_matrix_match"])
        self.assertTrue(report["val"]["exact_matrix_match"])
        changed = val.copy()
        changed[0, 0] += 1
        with self.assertRaisesRegex(RuntimeError, "VAL.*differ"):
            verify_baseline_matrices(
                {"train": train.copy(), "val": changed},
                {"train": train, "val": val},
            )

    def test_baseline_accuracy_gate_requires_12_5000_percent(self):
        self.assertEqual(verify_baseline_accuracy(0.125), 0.125)
        with self.assertRaisesRegex(RuntimeError, "12.4000%.*12.5000%"):
            verify_baseline_accuracy(0.124)


if __name__ == "__main__":
    unittest.main()
