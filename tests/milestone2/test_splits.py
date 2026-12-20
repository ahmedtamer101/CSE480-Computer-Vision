"""Synthetic Oxford annotation, namespace, split, and manifest tests."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from milestone2.files import sha256_file, write_json
from milestone2.splits import (
    FEATURE_INVENTORY_PATH, LOCK_PATH, MANIFEST_COLUMNS, MANIFEST_ROOT, Row, check_image_id_overlap,
    check_indices, check_namespaces, compare_manifest, parse_official, read_manifest,
    verify_frozen_inputs, verify_official_lists, verify_splits,
)


def write_fixture(root):
    (root / "splits").mkdir(parents=True)
    (root / MANIFEST_ROOT).mkdir(parents=True)
    (root / LOCK_PATH).parent.mkdir(parents=True)
    (root / "annotations").mkdir(parents=True)
    config = {
        "class_names": ["Abyssinian", "Beagle"], "split_dtype": "int64", "split_seed": 42,
        "official_rows": {"trainval": 4, "test": 2}, "split_sizes": {"train": 2, "val": 2, "test": 2},
        "split_sha256": {}, "manifest_sha256": {}, "historical_test_exposure": "TEST previously exposed",
        "archives": {"annotations.tar.gz": {"sha256": "a" * 64}, "images.tar.gz": {"sha256": "b" * 64}},
    }
    rows = {
        "trainval": [Row("Abyssinian_1", 0), Row("Beagle_1", 1), Row("Abyssinian_2", 0), Row("Beagle_2", 1)],
        "test": [Row("Abyssinian_3", 0), Row("Beagle_3", 1)],
    }
    for name, table in rows.items():
        text = "".join(f"{row.image_id} {row.class_id + 1} {row.class_id + 1} 1\n" for row in table)
        (root / f"annotations/{name}.txt").write_text(text, encoding="utf-8")
    for name, indexes in {"train": [1, 0], "val": [2, 3], "test": [0, 1]}.items():
        path = root / f"splits/{name}_indices.npy"
        np.save(path, np.array(indexes, dtype=np.int64), allow_pickle=False)
        config["split_sha256"][name] = sha256_file(path)
        manifest = root / MANIFEST_ROOT / f"{name}_row_manifest.csv"
        table = rows["test" if name == "test" else "trainval"]
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(MANIFEST_COLUMNS)
            writer.writerows((i, table[index].image_id, table[index].class_id) for i, index in enumerate(indexes))
        config["manifest_sha256"][name] = sha256_file(manifest)
    feature_inventory = root / FEATURE_INVENTORY_PATH
    write_json(feature_inventory, {
        "annotations_sha256": "a" * 64, "images_sha256": "b" * 64,
        "files_sha256": {f"{name}_row_manifest.csv": value for name, value in config["manifest_sha256"].items()},
    })
    config["feature_manifest_sha256"] = sha256_file(feature_inventory)
    lock = root / LOCK_PATH
    write_json(lock, {
        "class_ids": [0, 1], "class_names": config["class_names"], "shape_rows": config["split_sizes"],
        "annotation_sha256": "a" * 64, "feature_manifest_sha256": config["feature_manifest_sha256"],
        "split_sha256": {f"splits/{name}_indices.npy": value for name, value in config["split_sha256"].items()},
        "protocol": config["historical_test_exposure"],
    })
    config["validation_lock_sha256"] = sha256_file(lock)
    return config


class SplitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = write_fixture(self.root)

    def test_valid_official_parsing_and_size(self):
        tables, report = verify_official_lists(self.root / "annotations", self.config)
        self.assertEqual(tables["test"], [Row("Abyssinian_3", 0), Row("Beagle_3", 1)])
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["tables"]["trainval"]["rows"], 4)

    def test_malformed_row_and_noncanonical_label(self):
        path = self.root / "annotations/test.txt"
        for row in ("malformed", "Beagle_1 0 1 1", "Beagle_1 3 1 1"):
            with self.subTest(row=row):
                path.write_text(row + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "test.txt line 1"):
                    parse_official(path, 2)

    def test_exact_match_in_distinct_namespaces(self):
        frozen = verify_frozen_inputs(self.root, self.config)
        tables, official = verify_official_lists(self.root / "annotations", self.config)
        rows, report = verify_splits(self.root, tables, self.config, frozen)
        self.assertEqual((frozen["status"], official["status"], report["status"]), ("PASS", "PASS", "PASS"))
        self.assertEqual(rows["train"][0].image_id, "Beagle_1")
        self.assertEqual(rows["test"][0].image_id, "Abyssinian_3")
        self.assertTrue(all(table["comparison"]["exact_rows"] for table in report["splits"].values()))

    def test_invalid_index_bounds(self):
        issues = []
        indices = np.array([-1, 4], dtype=np.int64)
        self.assertFalse(check_indices(indices, "train", 4, self.config, issues))
        self.assertEqual(issues[0]["rows_and_indices"], [[0, -1], [1, 4]])

    def test_invalid_index_dtype_and_shape(self):
        for indices in (np.array([1, 2], dtype=np.int32), np.array([[1, 2]], dtype=np.int64)):
            with self.subTest(indices=indices):
                issues = []
                self.assertFalse(check_indices(indices, "train", 4, self.config, issues))
                self.assertEqual(issues[0]["code"], "index_dtype_or_shape")

    def test_duplicate_indices(self):
        issues = []
        check_indices(np.array([1, 1], dtype=np.int64), "train", 4, self.config, issues)
        self.assertEqual(issues, [{"code": "duplicate_indices", "split": "train", "indices": [1]}])

    def test_train_val_overlap_and_incomplete_coverage(self):
        issues = []
        checks = check_namespaces({"train": np.array([0, 1]), "val": np.array([1, 3])}, self.config, issues)
        self.assertEqual(checks["train_val"]["overlap_indices"], [1])
        self.assertEqual(checks["train_val"]["missing_trainval_indices"], [2])
        self.assertEqual({issue["code"] for issue in issues}, {"train_val_index_overlap", "trainval_namespace_coverage"})

    def test_test_requires_original_order(self):
        issues = []
        report = check_namespaces({"test": np.array([1, 0])}, self.config, issues)
        self.assertFalse(report["test"]["covers_test_in_original_order"])
        self.assertEqual(issues[0]["code"], "test_namespace_order")

    def test_manifest_row_number_and_header_are_checked(self):
        path = self.root / MANIFEST_ROOT / "train_row_manifest.csv"
        path.write_text("matrix_row,oxford_image_id,class_id\n1,Beagle_1,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "matrix_row 0"):
            read_manifest(path, 2)
        path.write_text("row,image_id,class_id\n0,Beagle_1,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "schema"):
            read_manifest(path, 2)

    def test_incorrect_row_order(self):
        expected = [Row("Beagle_1", 1), Row("Beagle_2", 1)]
        issues = []
        report = compare_manifest("train", expected[::-1], expected, issues)
        self.assertFalse(report["exact_row_order"])
        self.assertEqual([issue["official_id_historical_position"] for issue in issues], [1, 0])

    def test_incorrect_image_identifier(self):
        issues = []
        report = compare_manifest("test", [Row("Beagle_2", 1)], [Row("Beagle_1", 1)], issues)
        self.assertFalse(report["exact_rows"])
        self.assertEqual(issues[0]["official_image_id"], "Beagle_2")
        self.assertIsNone(issues[0]["official_id_historical_position"])

    def test_incorrect_breed_label(self):
        issues = []
        report = compare_manifest("test", [Row("Beagle_1", 0)], [Row("Beagle_1", 1)], issues)
        self.assertTrue(report["exact_row_order"])
        self.assertFalse(report["exact_rows"])
        self.assertEqual((issues[0]["official_class_id"], issues[0]["historical_class_id"]), (0, 1))

    def test_incorrect_split_hash_blocks_pinned_input(self):
        np.save(self.root / "splits/train_indices.npy", np.array([0, 1], dtype=np.int64))
        frozen = verify_frozen_inputs(self.root, self.config)
        tables, _ = verify_official_lists(self.root / "annotations", self.config)
        _, report = verify_splits(self.root, tables, self.config, frozen)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertFalse(report["splits"]["train"]["split_file"]["match"])

    def test_missing_expected_class_coverage(self):
        (self.root / "annotations/test.txt").write_text("Beagle_3 2 2 1\nBeagle_4 2 2 1\n", encoding="utf-8")
        _, report = verify_official_lists(self.root / "annotations", self.config)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn({"code": "missing_breed_coverage", "table": "test", "class_ids": [0]}, report["anomalies"])

    def test_pairwise_image_id_overlap(self):
        first, second, third = (Row(f"Beagle_{i}", 1) for i in range(1, 4))
        issues = []
        result = check_image_id_overlap({"train": [first, second], "val": [first, third], "test": [second, third]}, issues)
        self.assertEqual([result[key]["image_ids"] for key in ("train_val", "train_test", "val_test")],
                         [["Beagle_1"], ["Beagle_2"], ["Beagle_3"]])
        self.assertEqual(len(issues), 3)
