"""Safety tests for the locked, one-time final TEST workflow."""

import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cse480.final_evaluation import (
    EXPECTED_METHODS,
    apply_saved_mrmr_columns,
    atomic_json,
    confusion_matrix_fixed,
    load_locked_config,
    load_mrmr_indices,
    run_final_evaluation,
    run_preflight,
)
from cse480.knn import fit_standardizer, transform_standardizer


class TestFinalEvaluationSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_locked_config(PROJECT / "results/final_locked_configurations.json")

    def test_all_locked_configurations_are_exact(self):
        self.assertEqual(set(self.config["methods"]), set(EXPECTED_METHODS))
        for name, expected in EXPECTED_METHODS.items():
            item = self.config["methods"][name]
            actual = (item["feature_key"], item["feature_count"], item["distance"], item["K"])
            self.assertEqual(actual, expected)

    def test_test_cannot_be_used_for_hyperparameter_selection(self):
        self.assertEqual(self.config["selection_split"], "VAL")
        self.assertFalse(self.config["test_outcomes_may_change_configuration"])
        source = inspect.getsource(run_preflight)
        self.assertNotIn("predict_knn(", source)
        self.assertNotIn("_predict_batched(", source)

    def test_standardization_is_fit_on_train_only(self):
        train = np.array([[0.0, 10.0], [2.0, 14.0]], dtype=np.float32)
        test = np.array([[100.0, 1000.0]], dtype=np.float32)
        mean, std = fit_standardizer(train)
        np.testing.assert_allclose(mean, [1.0, 12.0])
        np.testing.assert_allclose(std, [1.0, 2.0])
        np.testing.assert_allclose(transform_standardizer(test, mean, std), [[99.0, 494.0]])

    def test_three_saved_mrmr_rankings_are_reused_in_local_rank_order(self):
        selected_items = {
            name: item for name, item in self.config["methods"].items()
            if "selected_indices_source" in item
        }
        self.assertEqual(len(selected_items), 3)
        self.assertEqual(
            {item["feature_key"] for item in selected_items.values()},
            {"all_handcrafted", "vit", "sift_bovw_200"},
        )
        self.assertEqual(
            len({item["selected_indices_source"] for item in selected_items.values()}),
            3,
        )
        for item in selected_items.values():
            indices = load_mrmr_indices(PROJECT, item)
            with (PROJECT / item["selected_indices_source"]).open("r", encoding="utf-8") as stream:
                saved = json.load(stream)["full_ranked_local_indices"][:item["feature_count"]]
            np.testing.assert_array_equal(indices, saved)
            matrix = np.arange(
                2 * item["source_feature_count"], dtype=np.float32
            ).reshape(2, item["source_feature_count"])
            original = matrix.copy()
            selected = apply_saved_mrmr_columns(
                matrix, indices, source_feature_count=item["source_feature_count"]
            )
            np.testing.assert_array_equal(selected, matrix[:, saved])
            np.testing.assert_array_equal(matrix, original)

    def test_confusion_matrix_has_fixed_shape_and_label_order(self):
        truth = np.arange(37, dtype=np.int64)
        predicted = truth.copy()
        matrix = confusion_matrix_fixed(truth, predicted, list(range(37)))
        self.assertEqual(matrix.shape, (37, 37))
        np.testing.assert_array_equal(np.diag(matrix), np.ones(37, dtype=np.int64))
        with self.assertRaises(ValueError):
            confusion_matrix_fixed(truth, predicted, list(reversed(range(37))))

    def test_atomic_writer_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "result.json"
            atomic_json(destination, {"first": True})
            with self.assertRaises(FileExistsError):
                atomic_json(destination, {"second": True})

    def test_final_evaluation_requires_explicit_true(self):
        with self.assertRaises(PermissionError):
            run_final_evaluation(PROJECT, enabled=False)

    def test_command_switch_is_disabled_by_default(self):
        path = PROJECT / "scripts/final_test_evaluation.py"
        specification = importlib.util.spec_from_file_location("final_test_script", path)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        self.assertIs(module.FINAL_EVALUATION_ENABLED, False)


if __name__ == "__main__":
    unittest.main()
