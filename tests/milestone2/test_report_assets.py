"""Accuracy-versus-cost builder and the K-NN cost row, on a small synthetic results folder (no real file is read)."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:  # Matplotlib must import (an installed but broken one is skipped too).
    from milestone2 import report_assets as ra
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def seal(folder, names):
    write_json(folder / "completion.json", {"schema": 1, "files": {
        name: {"sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(), "size": 0} for name in names}})


CPU = "Synthetic CPU"


def build_source(root):
    """The files read by report_assets, with made-up numbers that are easy to check by hand."""
    root = Path(root)
    comparison = root / "results/milestone2/classification/comparison"
    initial = [("vit-b16-lr1e-4", "vit_b_16", 0.95, 7_000_000, 500.0, 0.0035),
               ("resnet50-lr1e-4", "resnet50", 0.94, 15_000_000, 400.0, 0.0018)]
    rows = [{"trial_id": trial, "architecture": arch, "val_accuracy": acc, "val_macro_f1": acc - 0.001,
             "total_parameters": 2 * params, "trainable_parameters": params, "training_seconds": seconds,
             "validation_forward_seconds_per_image": forward, "training_precision": "fp16",
             "cached_knn_seconds_per_image": ""} for trial, arch, acc, params, seconds, forward in initial]
    rows.append({"trial_id": "milestone1-vit-knn", "architecture": "Frozen ViT + KNN", "val_accuracy": 0.9,
                 "val_macro_f1": 0.89, "total_parameters": "", "trainable_parameters": "", "training_seconds": "",
                 "validation_forward_seconds_per_image": "", "training_precision": "",
                 "cached_knn_seconds_per_image": 0.0002})
    write_csv(comparison / "comparison.csv", rows)
    seal(comparison, ["comparison.csv"])
    for trial, *_ in initial:
        write_json(root / f"results/milestone2/classification/{trial}/run.json",
                   {"identity": {"environment": {"gpu": "Synthetic GPU"}}})
    search = root / "results/milestone2/classification_search"
    trials = [(0, "vit-b16-lr1e-4", 0.95, 7_000_000, 500.0), (1, "search-01", 0.96, 28_000_000, 600.0),
              (2, "search-02", 0.93, 14_000_000, 450.0)]
    write_csv(search / "search_trials.csv", [
        {"trial_index": index, "trial_id": trial, "val_accuracy": acc, "val_macro_f1": acc, "trainable_parameters":
         params, "total_parameters": 85_000_000, "training_seconds": seconds, "training_precision": "fp16"}
        for index, trial, acc, params, seconds in trials])
    seal(search, ["search_trials.csv"])
    write_json(search / "chosen_setting.json", {"trial_id": "search-01"})
    m1 = root / "results/milestone1_comprehensive_v3"
    source_note = {"measurement_source": "synthetic"}
    write_csv(m1 / "one_nn_val.csv", [
        {"feature_key": "vit", "VAL_accuracy": 0.8, "VAL_macro_F1": 0.79, "prediction_s_per_VAL_image": 0.003,
         **source_note}])
    write_csv(m1 / "knn_grid_val.csv", [
        {"feature_key": "vit", "K": "9", "distance": "cosine", "neighbor_setup_s": 0.01, "VAL_accuracy": 0.9,
         "VAL_macro_F1": 0.89, "prediction_s_per_VAL_image": 0.0002, **source_note},
        {"feature_key": "vit", "K": "3", "distance": "euclidean", "neighbor_setup_s": 0.003, "VAL_accuracy": 0.85,
         "VAL_macro_F1": 0.84, "prediction_s_per_VAL_image": 0.003, **source_note}])
    write_csv(m1 / "mrmr_val.csv", [
        {"feature_key": "vit", "selected_features": "20", "K": "9", "distance": "cosine", "VAL_accuracy": 0.7,
         "VAL_macro_F1": 0.69, "prediction_s_per_VAL_image": 0.00015, **source_note}])
    write_csv(m1 / "cost_memory.csv", [{"feature_key": "vit", "peak_process_resident_bytes": 1234}])
    write_json(m1 / "validation_lock.json", {"software": {"numpy": "1.0"}, "batch": 128, "blas_threads": 1})
    evidence = m1 / "submission_evidence"
    write_csv(evidence / "table_1_1_preprocessing.csv", [
        {"configuration": "Baseline 128x128", "VAL_accuracy": 0.12, "VAL_macro_F1": 0.11,
         "prediction_s_per_VAL_image": 0.0005}])
    write_csv(evidence / "table_1_2_feature_sets.csv", [
        {"feature_key": "vit", "tuned_K": "9", "tuned_distance": "cosine", "KNN_VAL_accuracy": 0.9}])
    write_csv(evidence / "table_1_5_cost.csv", [
        {"section": "KNN inference", "split": "val", "device": CPU},
        {"section": "KNN inference", "split": "val", "device": CPU},
        {"section": "historical extraction", "split": "VAL", "device": "Synthetic GPU"}])
    write_json(root / "features/vit_extraction_times.json", {
        "train": {"images": 100, "total_extraction_seconds": 1.0, "device_name": "Synthetic GPU", "batch_size": 16},
        "val": {"images": 50, "total_extraction_seconds": 0.5, "device_name": "Synthetic GPU", "batch_size": 16},
        "test": "must never be read"})
    write_json(root / "features/vit_model_metadata.json", {"torch_version": "0.0"})
    np.save(root / "features/X_train_vit.npy", np.zeros((100, 8), dtype=np.float32))
    return root


@unittest.skipUnless(AVAILABLE, "Matplotlib is required")
class AccuracyVersusCostTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.source = build_source(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def kinds(self, points):
        result = {}
        for row in points:
            result.setdefault(row["configuration_type"], []).append(row)
        return result

    def test_every_configuration_with_a_cost_is_a_point(self):
        kinds = self.kinds(ra.cost_points(self.source))
        self.assertEqual({kind: len(rows) for kind, rows in kinds.items()}, {
            "initial trial": 2, "search trial": 2, "1-NN": 1, "K-NN grid": 2, "mRMR + K-NN": 1,
            "preprocessing (LBP, 1-NN)": 1, "best K-NN, end-to-end": 1, "omitted": 6})
        vit = kinds["initial trial"][0]
        self.assertEqual(vit["panels"], "parameters;training;inference")
        self.assertAlmostEqual(vit["inference_ms_per_image"], 3.5)
        self.assertEqual(vit["hardware"], "Synthetic GPU, FP16")
        # Trial 0 is the initial ViT trial: not plotted twice. The chosen search trial is marked.
        self.assertEqual([row["configuration"] for row in kinds["search trial"]], ["search-01", "search-02"])
        self.assertEqual([row["chosen"] for row in kinds["search trial"]], ["yes", ""])
        self.assertEqual({row["panels"] for row in kinds["search trial"]}, {"parameters;training"})
        # Milestone 1 configurations have no trained parameters: inference panel only.
        for kind in ("1-NN", "K-NN grid", "mRMR + K-NN", "preprocessing (LBP, 1-NN)", "best K-NN, end-to-end"):
            self.assertEqual({row["panels"] for row in kinds[kind]}, {"inference"})
            self.assertTrue(all(row["trainable_parameters"] == "" for row in kinds[kind]))
        self.assertIn(CPU, kinds["K-NN grid"][0]["hardware"])
        # End-to-end = extraction (0.5 s / 50 images = 10 ms) + K-NN search (0.2 ms).
        self.assertAlmostEqual(kinds["best K-NN, end-to-end"][0]["inference_ms_per_image"], 10.2)
        self.assertAlmostEqual(kinds["best K-NN, end-to-end"][0]["val_accuracy"], 0.9)
        self.assertTrue(all(row["note"] for row in kinds["omitted"]))

    def test_csv_and_figure_are_written_without_layout_problems(self):
        output = Path(self.folder.name) / "out"
        output.mkdir()
        points, paths = ra.write_accuracy_vs_cost(self.source, output)
        with (output / "accuracy_vs_cost.csv").open(encoding="utf-8", newline="") as stream:
            saved = list(csv.DictReader(stream))
        self.assertEqual(len(saved), len(points))
        self.assertEqual(saved[0]["configuration"], "vit-b16-lr1e-4")
        self.assertEqual(float(saved[0]["val_accuracy"]), 0.95)
        self.assertTrue(all(path.stat().st_size > 10_000 for path in paths))
        self.assertEqual(ra.figure_problems(ra.plot_accuracy_vs_cost(points)), [])

    def test_a_changed_sealed_file_is_refused(self):
        path = self.source / "results/milestone2/classification_search/search_trials.csv"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ra.cost_points(self.source)

    def test_test_paths_are_refused(self):
        with self.assertRaises(PermissionError):
            ra.read_csv(self.source, "results/milestone1_supplementary_test_v3/table.csv")
        with self.assertRaises(PermissionError):
            ra.read_json(self.source, "results/final_test_evaluation/record.json")
        self.assertEqual(set(ra.vit_extraction(self.source)), {"train", "val"})

    def test_knn_cost_row(self):
        label, rows = ra.knn_cost_row(self.source, backbone_parameters=1000)
        values = {row["quantity"]: row["value"] for row in rows}
        self.assertIn("K = 9", label)
        self.assertAlmostEqual(values["Feature extraction time"], 10.0)
        self.assertAlmostEqual(values["K-NN search time (cached features)"], 0.2)
        self.assertAlmostEqual(values["End-to-end prediction time"], 10.2)
        self.assertEqual(values["TRAIN feature extraction time"], 1.0)
        self.assertEqual(values["Neighbour setup time"], 0.01)
        self.assertEqual(values["Parameters of the frozen backbone"], 1000)
        self.assertEqual(values["Trainable parameters"], 0)
        self.assertEqual(values["Backbone weights in float32"], 4000)
        self.assertEqual(values["Stored TRAIN feature matrix"], 100 * 8 * 4)
        self.assertEqual(values["Peak process memory of the K-NN worker"], 1234)
        self.assertTrue(all(row["scope"] for row in rows))
        with TemporaryDirectory() as folder:
            ra.write_knn_cost(self.source, folder, 1000)
            note = (Path(folder) / "table_2_1_knn_cost_note.md").read_text(encoding="utf-8")
            self.assertIn("synchronized GPU forward", note)
            self.assertIn("10.2000 ms per image", note)

    def test_knn_row_must_be_the_chosen_setting(self):
        path = self.source / "results/milestone1_comprehensive_v3/submission_evidence/table_1_2_feature_sets.csv"
        write_csv(path, [{"feature_key": "vit", "tuned_K": "9", "tuned_distance": "cosine", "KNN_VAL_accuracy": 0.5}])
        with self.assertRaises(ValueError):
            ra.knn_cost_row(self.source, 1000)


if __name__ == "__main__":
    unittest.main()
