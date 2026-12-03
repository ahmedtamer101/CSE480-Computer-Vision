"""Tests for ordered combined CSE480 feature matrices and dictionaries."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.feature_combination import (
    ALL_FEATURE_ORDER,
    ALL_FEATURES_DIMENSION,
    ALL_HANDCRAFTED_DIMENSION,
    HANDCRAFTED_ORDER,
    build_combined_dictionary,
    concatenate_feature_blocks,
    corrected_sift_dictionary,
    standardize_train_and_val,
    validate_labels_equal,
)


def small_dictionary(key, count):
    return {
        "feature_set": key,
        "number_of_features": count,
        "features": [
            {
                "index": index,
                "name": f"feature_{index}",
                "method": f"method_{key}",
                "how_computed": f"computed {key} feature {index}",
                "preprocessing": f"preprocess {key}",
                "resolution": [128, 128],
            }
            for index in range(count)
        ],
    }


class TestFeatureCombination(unittest.TestCase):
    def test_required_dimensions_and_order(self):
        self.assertEqual(
            HANDCRAFTED_ORDER,
            ("color", "lbp", "glcm", "hog", "hog_pooled"),
        )
        self.assertEqual(
            ALL_FEATURE_ORDER,
            (*HANDCRAFTED_ORDER, "vit", "sift_bovw_200"),
        )
        self.assertEqual(ALL_HANDCRAFTED_DIMENSION, 2208)
        self.assertEqual(ALL_FEATURES_DIMENSION, 3176)

    def test_concatenation_order_and_no_input_modification(self):
        blocks = {
            "first": np.full((3, 2), 1, dtype=np.float32),
            "second": np.full((3, 1), 2, dtype=np.float32),
            "third": np.full((3, 3), 3, dtype=np.float32),
        }
        originals = {key: value.copy() for key, value in blocks.items()}
        combined = concatenate_feature_blocks(
            blocks,
            ("second", "first", "third"),
            expected_counts={"first": 2, "second": 1, "third": 3},
        )
        expected_row = np.array([2, 1, 1, 3, 3, 3], dtype=np.float32)
        np.testing.assert_array_equal(combined[0], expected_row)
        self.assertEqual(combined.shape, (3, 6))
        for key in blocks:
            np.testing.assert_array_equal(blocks[key], originals[key])

    def test_label_alignment_is_exact(self):
        labels = np.array([0, 1, 1, 2], dtype=np.int64)
        result = validate_labels_equal({"a": labels, "b": labels.copy()})
        np.testing.assert_array_equal(result, labels)
        with self.assertRaises(ValueError):
            validate_labels_equal({"a": labels, "b": labels[[3, 1, 2, 0]]})

    def test_non_finite_feature_is_rejected(self):
        bad = np.ones((2, 2), dtype=np.float32)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            concatenate_feature_blocks(
                {"bad": bad}, ("bad",), expected_counts={"bad": 2}
            )

    def test_combined_dictionary_global_indexing(self):
        dictionaries = {
            "color": small_dictionary("color", 2),
            "lbp": small_dictionary("lbp", 3),
        }
        combined = build_combined_dictionary(
            "synthetic", ("color", "lbp"), dictionaries
        )
        self.assertEqual(combined["number_of_features"], 5)
        self.assertEqual(
            [entry["index"] for entry in combined["features"]], list(range(5))
        )
        self.assertEqual(
            [entry["source_descriptor"] for entry in combined["features"]],
            ["color", "color", "lbp", "lbp", "lbp"],
        )
        self.assertEqual(combined["sources"][0]["start_index"], 0)
        self.assertEqual(combined["sources"][0]["stop_index_exclusive"], 2)
        self.assertEqual(combined["sources"][1]["start_index"], 2)
        self.assertEqual(combined["sources"][1]["stop_index_exclusive"], 5)

    def test_corrected_sift_dictionary(self):
        dictionary = corrected_sift_dictionary()
        self.assertEqual(dictionary["number_of_features"], 200)
        self.assertEqual(len(dictionary["features"]), 200)
        self.assertEqual(dictionary["features"][0]["resolution"], [224, 224])
        self.assertEqual(
            dictionary["features"][0]["parameters"][
                "maximum_keypoints_per_image"
            ],
            200,
        )

    def test_standardizer_uses_train_only(self):
        X_train = np.array([[0.0], [2.0]], dtype=np.float32)
        X_val = np.array([[100.0]], dtype=np.float32)
        train_scaled, val_scaled, mean, std = standardize_train_and_val(
            X_train, X_val
        )
        np.testing.assert_allclose(mean, [1.0])
        np.testing.assert_allclose(std, [1.0])
        np.testing.assert_allclose(train_scaled[:, 0], [-1.0, 1.0])
        np.testing.assert_allclose(val_scaled[:, 0], [99.0])


if __name__ == "__main__":
    unittest.main()
