"""Tables 2.1 to 2.4 and the TEST figures, built from synthetic TEST records and the saved VAL results.

The TEST values here are invented for the test only; they are never written to the repository.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

import numpy as np

from milestone2.final_test_registry import load_registration
from milestone2.final_test_tables import (EVALUATED, NOT_EVALUATED, build_tables, pet_iou_table,
                                          plot_classification_examples, plot_confusion, plot_per_class_iou,
                                          plot_semantic_examples, write_table)

from final_synthetic import SOURCE, install_tripwire


REGISTRATION = load_registration(SOURCE)


def setUpModule():
    install_tripwire(unittest.addModuleCleanup)


def classification_record(accuracy, macro_f1):
    return {"metrics": {"test_accuracy": accuracy, "test_macro_f1": macro_f1}}


SEGMENT = {"images": 3662, "mean_iou": 0.81, "pixel_accuracy": 0.94, "iou_pet": 0.9, "iou_background": 0.95,
           "iou_border": 0.58}
RECORDS = {
    "resnet50-lr1e-4": classification_record(0.91, 0.905),
    "vit-b16-lr1e-4": None,  # Not evaluated yet.
    "efficientnet-b0-lr3e-4": classification_record(0.89, 0.885),
    "search-13": classification_record(0.93, 0.925),
    "seg-lr1e-4": {"metrics": {"test_eligible": SEGMENT,
                               "test_all_including_excluded": {**SEGMENT, "images": 3669, "mean_iou": 0.8}}},
    "maskrcnn-lr2p5e-3": {"metrics": {"test_box_ap50": 0.98, "test_box_ap": 0.83, "test_mask_ap50": 0.97,
                                      "test_mask_ap": 0.76, "test_images": 3662}},
}


class TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = build_tables(SOURCE, REGISTRATION, RECORDS, None)

    def test_table_2_1(self):
        rows = {row["Trial"]: row for row in self.tables["table_2_1.csv"]}
        self.assertEqual(list(rows), ["resnet50-lr1e-4", "vit-b16-lr1e-4", "efficientnet-b0-lr3e-4", "milestone1-vit-knn"])
        self.assertEqual((rows["resnet50-lr1e-4"]["TEST accuracy"], rows["resnet50-lr1e-4"]["TEST status"]), (0.91, EVALUATED))
        self.assertIsNone(rows["vit-b16-lr1e-4"]["TEST accuracy"])  # Never guessed.
        self.assertEqual(rows["vit-b16-lr1e-4"]["TEST status"], NOT_EVALUATED)
        self.assertEqual(rows["vit-b16-lr1e-4"]["TEST confusion matrix"], "")
        self.assertAlmostEqual(rows["vit-b16-lr1e-4"]["VAL accuracy"], 703 / 736)
        self.assertEqual(rows["efficientnet-b0-lr3e-4"]["Total parameters"], 4054945)
        knn = rows["milestone1-vit-knn"]
        self.assertAlmostEqual(knn["TEST accuracy"], 0.9051512673753066)
        self.assertIsNone(knn["Total parameters"])
        self.assertAlmostEqual(knn["Feature extraction (ms per image)"], 11.614)
        self.assertIn("MAJOR-4", knn["Cost note"])

    def test_table_2_2_has_both_test_populations_only_for_the_chosen_trial(self):
        rows = {row["Trial"]: row for row in self.tables["table_2_2.csv"]}
        chosen = rows["seg-lr1e-4"]
        self.assertEqual(chosen["Chosen setting"], "yes")
        self.assertEqual(chosen["TEST mean IoU (3,662 images)"], 0.81)
        self.assertEqual(chosen["TEST mean IoU incl. 7 excluded (3,669 images)"], 0.8)
        self.assertIsNone(rows["seg-lr3e-4"]["TEST mean IoU (3,662 images)"])
        self.assertAlmostEqual(chosen["VAL mean IoU"], 0.8138811476738904)

    def test_table_2_3_and_2_4(self):
        rows = {row["Trial"]: row for row in self.tables["table_2_3.csv"]}
        self.assertEqual(rows["maskrcnn-lr2p5e-3"]["TEST mask AP (IoU 0.50:0.95)"], 0.76)
        self.assertIsNone(rows["maskrcnn-lr5e-3"]["TEST mask AP (IoU 0.50:0.95)"])
        search = self.tables["table_2_4.csv"]
        self.assertEqual(len(search), 21)
        chosen = [row for row in search if row["Chosen setting"] == "yes"]
        self.assertEqual([row["Trial name"] for row in chosen], ["search-13"])
        self.assertEqual((chosen[0]["TEST accuracy"], chosen[0]["TEST macro-F1"]), (0.93, 0.925))
        self.assertTrue(all(row["TEST accuracy"] is None for row in search if row["Chosen setting"] != "yes"))

    def test_nothing_evaluated_gives_empty_test_cells(self):
        tables = build_tables(SOURCE, REGISTRATION, {model["id"]: None for model in REGISTRATION["models"]}, None)
        for name in ("table_2_2.csv", "table_2_3.csv", "table_2_4.csv"):
            for row in tables[name]:
                self.assertTrue(all(value is None for key, value in row.items()
                                    if key.startswith("TEST") and key != "TEST status"), name)
        self.assertIsNone(pet_iou_table(None)[0]["Mask R-CNN: mean per-image pet IoU"])

    def test_csv_files_are_written_once(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "table_2_1.csv"
            write_table(path, self.tables["table_2_1.csv"])
            with path.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            with self.assertRaises(FileExistsError):
                write_table(path, self.tables["table_2_1.csv"])


class FigureTests(unittest.TestCase):
    def test_figures_from_synthetic_arrays(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rng = np.random.default_rng(0)
        names = [f"breed_{index}" for index in range(37)]
        figures = [
            plot_confusion(np.eye(37, dtype=int).tolist(), names, "TEST confusion matrix"),
            plot_classification_examples({"class_names": np.array(names), "image_ids": np.array(["a", "b", "c"]),
                                          "images": rng.integers(0, 255, (3, 8, 8, 3), dtype=np.uint8),
                                          "true": np.array([0, 1, 2]), "predicted": np.array([0, 2, 2])}, "Examples"),
            plot_per_class_iou({"iou_pet": 0.9, "iou_background": 0.95, "iou_border": 0.6}, SEGMENT,
                               SEGMENT, "Per-class IoU"),
            plot_semantic_examples({"image_ids": np.array(["a"]), "images": rng.integers(0, 255, (1, 8, 8, 3), dtype=np.uint8),
                                    "truth": rng.integers(0, 3, (1, 8, 8)), "predicted": rng.integers(0, 3, (1, 8, 8))},
                                   "Semantic examples"),
        ]
        with TemporaryDirectory() as temporary:
            for index, figure in enumerate(figures):
                path = Path(temporary) / f"figure_{index}.png"
                figure.savefig(path)
                plt.close(figure)
                self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
