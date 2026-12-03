"""Tests for the real-library TRAIN-only mRMR workflow."""

import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.feature_selection import (
    MRMR_PACKAGE_VERSION,
    count_selected_descriptors,
    map_independent_selected_features,
    map_selected_features,
    select_and_standardize_train_val,
    select_mrmr_ranking,
    select_original_columns,
    validate_ranking,
)


class TestFeatureSelection(unittest.TestCase):
    def test_real_mrmr_ranking_is_reproducible(self):
        generator = np.random.default_rng(42)
        y_train = np.repeat(np.arange(3), 30).astype(np.int64)
        noise = generator.normal(size=(90, 8)).astype(np.float32)
        class_signal = y_train[:, None].astype(np.float32)
        strengths = np.linspace(0.2, 1.6, 8, dtype=np.float32)[None, :]
        X_train = noise + class_signal * strengths

        first, _ = select_mrmr_ranking(
            X_train, y_train, max_features=5, n_jobs=1, show_progress=False
        )
        second, _ = select_mrmr_ranking(
            X_train, y_train, max_features=5, n_jobs=1, show_progress=False
        )
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(np.unique(first)), 5)
        self.assertTrue(MRMR_PACKAGE_VERSION)

    def test_ranking_indices_are_unique_and_valid(self):
        ranking = validate_ranking([4, 1, 3], number_of_columns=5, expected_length=3)
        np.testing.assert_array_equal(ranking, [4, 1, 3])
        with self.assertRaises(ValueError):
            validate_ranking([1, 1], number_of_columns=5, expected_length=2)
        with self.assertRaises(ValueError):
            validate_ranking([1, 5], number_of_columns=5, expected_length=2)

    def test_selected_values_and_shapes(self):
        matrix = np.arange(24, dtype=np.float32).reshape(4, 6)
        original = matrix.copy()
        selected = select_original_columns(matrix, [5, 1, 3])
        self.assertEqual(selected.shape, (4, 3))
        np.testing.assert_array_equal(selected, matrix[:, [5, 1, 3]])
        np.testing.assert_array_equal(matrix, original)

    def test_standardization_is_fitted_on_selected_train_only(self):
        X_train = np.array([[0, 10, 2], [2, 12, 4]], dtype=np.float32)
        X_val = np.array([[100, 1000, 200]], dtype=np.float32)
        (
            train_scaled,
            val_scaled,
            train_selected,
            val_selected,
            mean,
            std,
        ) = select_and_standardize_train_val(X_train, X_val, [0, 2])
        np.testing.assert_array_equal(train_selected, X_train[:, [0, 2]])
        np.testing.assert_array_equal(val_selected, X_val[:, [0, 2]])
        np.testing.assert_allclose(mean, [1, 3])
        np.testing.assert_allclose(std, [1, 1])
        np.testing.assert_allclose(train_scaled, [[-1, -1], [1, 1]])
        np.testing.assert_allclose(val_scaled, [[99, 197]])

    def test_selection_api_cannot_accept_val_or_test_labels(self):
        parameters = inspect.signature(select_mrmr_ranking).parameters
        self.assertEqual(
            set(parameters),
            {"X_train", "y_train", "max_features", "n_jobs", "show_progress"},
        )
        self.assertNotIn("y_val", parameters)
        self.assertNotIn("y_test", parameters)

    def test_dictionary_mapping_preserves_rank_order(self):
        descriptors = ["color", "vit", "vit", "sift_bovw_200"]
        entries = []
        for index, descriptor in enumerate(descriptors):
            entries.append({
                "index": index,
                "name": f"{descriptor}__f{index}",
                "source_descriptor": descriptor,
                "source_descriptor_name": descriptor,
                "source_method": f"method_{descriptor}",
                "source_feature_index": index,
                "source_feature_name": f"f{index}",
            })
        dictionary = {"features": entries}
        mapped = map_selected_features([3, 1, 0], dictionary)
        self.assertEqual([item["global_index"] for item in mapped], [3, 1, 0])
        self.assertEqual([item["rank"] for item in mapped], [1, 2, 3])
        counts = count_selected_descriptors(mapped)
        self.assertEqual(counts["sift_bovw_200"], 1)
        self.assertEqual(counts["vit"], 1)
        self.assertEqual(counts["color"], 1)

    def test_independent_mapping_keeps_local_and_global_indices_distinct(self):
        entries = []
        for global_index in range(12):
            local_index = global_index - 10
            descriptor = "vit" if global_index >= 10 else "other"
            entries.append({
                "index": global_index,
                "name": f"{descriptor}__f{local_index}",
                "source_descriptor": descriptor,
                "source_descriptor_name": descriptor,
                "source_method": descriptor,
                "source_feature_index": local_index,
                "source_feature_name": f"f{local_index}",
            })
        mapped = map_independent_selected_features(
            [1, 0], {"features": entries}, global_offset=10,
            expected_descriptor="vit",
        )
        self.assertEqual([item["local_index"] for item in mapped], [1, 0])
        self.assertEqual(
            [item["global_all_features_index"] for item in mapped], [11, 10]
        )


if __name__ == "__main__":
    unittest.main()
