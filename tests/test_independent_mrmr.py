"""Contract tests for the corrected three-ranking official mRMR experiment."""

import csv
import hashlib
import importlib.util
import inspect
import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cse480.feature_selection import select_mrmr_ranking


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class TestIndependentMRMRArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        specification = importlib.util.spec_from_file_location(
            "complete_mrmr_phase", PROJECT / "scripts/complete_mrmr_phase.py"
        )
        cls.runner = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(cls.runner)
        with (PROJECT / "results/mrmr_independent_metadata.json").open(encoding="utf-8") as stream:
            cls.metadata = json.load(stream)

    def test_exactly_three_independent_source_matrices_and_rankings(self):
        expected = {
            "handcrafted": ("all_handcrafted", 2208),
            "vit": ("vit", 768),
            "sift_bovw": ("sift_bovw_200", 200),
        }
        self.assertEqual(set(self.runner.METHODS), set(expected))
        ranking_files = set()
        for method_name, (key, dimension) in expected.items():
            method = self.runner.METHODS[method_name]
            self.assertEqual((method["feature_key"], method["dimension"]), (key, dimension))
            ranking_files.add(method["ranking_name"])
        self.assertEqual(len(ranking_files), 3)

    def test_rankings_have_correct_unique_local_counts_and_mapping(self):
        offsets = {"all_handcrafted": 0, "vit": 2208, "sift_bovw_200": 2976}
        for method in self.runner.METHODS.values():
            with (PROJECT / "results" / method["ranking_name"]).open(encoding="utf-8") as stream:
                saved = json.load(stream)
            local = saved["full_ranked_local_indices"]
            global_indices = saved["full_ranked_global_all_features_indices"]
            self.assertEqual(len(local), 100)
            self.assertEqual(len(set(local)), 100)
            self.assertTrue(all(0 <= index < method["dimension"] for index in local))
            self.assertEqual(
                global_indices,
                [offsets[method["feature_key"]] + index for index in local],
            )
            for count in (20, 50, 100):
                selection = saved["selections"][str(count)]
                self.assertEqual(len(selection["local_indices"]), count)
                self.assertEqual(selection["local_indices"], local[:count])
            self.assertEqual(saved["best_selection"]["selected_features"], 100)

    def test_fixed_method_specific_knn_contracts_and_nine_rows(self):
        expected = {
            "all_handcrafted": (15, "cosine"),
            "vit": (9, "cosine"),
            "sift_bovw_200": (15, "cosine"),
        }
        with (PROJECT / "results/mrmr_independent_summary.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 9)
        self.assertEqual({int(row["selected_features"]) for row in rows}, {20, 50, 100})
        for row in rows:
            self.assertEqual((int(row["K"]), row["distance"]), expected[row["feature_key"]])
            self.assertEqual(row["voting"], "uniform")

    def test_selection_and_standardization_are_train_only(self):
        self.assertEqual(
            set(inspect.signature(select_mrmr_ranking).parameters),
            {"X_train", "y_train", "max_features", "n_jobs", "show_progress"},
        )
        self.assertFalse(self.metadata["val_labels_used_for_selection"])
        self.assertFalse(self.metadata["test_arrays_loaded"])
        self.assertFalse(self.metadata["test_predictions_executed"])
        self.assertIn("TRAIN", self.metadata["standardization"])
        source = inspect.getsource(self.runner.main)
        self.assertNotIn("X_test", source)
        self.assertNotIn("y_test", source)

    def test_inputs_remain_byte_identical_to_recorded_checksums(self):
        self.assertTrue(self.metadata["input_files_unchanged"])
        for relative, expected in self.metadata["input_sha256"].items():
            self.assertEqual(sha256_file(PROJECT / relative), expected)

    def test_reproducibility_settings_are_locked(self):
        self.assertEqual(self.metadata["package"], "mrmr-selection")
        self.assertEqual(self.metadata["package_version"], "0.2.8")
        self.assertEqual(self.metadata["mrmr_n_jobs"], 1)
        self.assertEqual(self.metadata["fit_split"], "TRAIN only")
        self.assertEqual(self.metadata["relevance"], "f")
        self.assertEqual(self.metadata["redundancy"], "c")
        self.assertEqual(self.metadata["denominator"], "mean")


if __name__ == "__main__":
    unittest.main()
