"""Helpers, selection rules and file access of the Tables 2.1 to 2.4 demonstration notebook."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from milestone2 import demo_tables as tables


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/milestone2/CSE480_M2_Demo_Tables_2_1_to_2_4.ipynb"

# Every repository data file the notebook may open. Python code under src/ is not listed.
ALLOWED = {
    "configs/milestone2/classification_experiments_v1.json",
    "results/milestone1_comprehensive_v3/knn_grid_val.csv",
    "results/milestone2/classification/comparison/comparison.csv",
    *(f"results/milestone2/classification/{trial}/{name}"
      for trial in ("resnet50-lr1e-4", "resnet50-lr3e-4", "vit-b16-lr1e-4", "vit-b16-lr3e-4",
                    "efficientnet-b0-lr1e-4", "efficientnet-b0-lr3e-4")
      for name in ("confusion_matrix.json", "val_predictions.csv")),
    *(f"results/milestone2/classification_search/{name}"
      for name in ("chosen_confusion_matrix.json", "chosen_setting.json", "search_trials.csv", "table_2_4.csv")),
    "results/milestone2/figures/accuracy_vs_cost.csv",
    "results/milestone2/figures/table_2_1_knn_cost_row.csv",
    *(f"results/milestone2/semantic_segmentation_search/{name}"
      for name in ("chosen_confusion_matrix.json", "chosen_setting.json", "segmentation_trials.csv", "table_2_2.csv")),
    *(f"results/milestone2/instance_segmentation_search/{name}"
      for name in ("chosen_coco_metrics.json", "chosen_setting.json", "instance_trials.csv", "table_2_3.csv")),
    *tables.TEST_FILES.values(),
}

# Runs the code cells in order in a fresh interpreter, with the network disabled, and prints (as JSON on the
# last line) every file inside the repository that was opened. The audit hook sees every open() call,
# including those made by libraries.
RUNNER = r'''
import json, os, socket, sys
from pathlib import Path
root, notebook = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
opened = set()
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0])).resolve()
        if root in path.parents:
            opened.add(path.relative_to(root).as_posix())
def no_network(*args, **kwargs):
    raise OSError("network disabled")
socket.socket.connect = no_network
socket.create_connection = no_network
socket.getaddrinfo = no_network
cells = [cell for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"] if cell["cell_type"] == "code"]
os.chdir(notebook.parent)
sys.addaudithook(hook)
namespace = {"__name__": "__main__"}
for cell in cells:
    exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
print(json.dumps(sorted(opened)))
'''


def row(index, status="completed", **scores):
    return {"trial_index": index, "trial_id": f"trial-{index}", "status": status, **scores}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ClassifierSelectionTests(unittest.TestCase):
    def trial(self, network, index, accuracy, macro_f1, status="completed"):
        return {"trial_id": f"{network}-{index}", "network": network, "plan_index": index, "status": status,
                "val_accuracy": accuracy, "val_macro_f1": macro_f1}

    def test_one_choice_per_network(self):
        trials = [self.trial("A", 0, 0.90, 0.90), self.trial("A", 1, 0.92, 0.80),
                  self.trial("B", 2, 0.85, 0.85), self.trial("B", 3, 0.80, 0.99)]
        chosen = tables.choose_per_network(trials)
        self.assertEqual({name: item["trial_id"] for name, item in chosen.items()}, {"A": "A-1", "B": "B-2"})

    def test_accuracy_tie_is_broken_by_macro_f1_then_plan_order(self):
        trials = [self.trial("A", 0, 0.94, 0.9432), self.trial("A", 1, 0.94, 0.9434)]
        self.assertEqual(tables.choose_per_network(trials)["A"]["trial_id"], "A-1")
        trials = [self.trial("A", 3, 0.94, 0.94), self.trial("A", 1, 0.94, 0.94)]
        self.assertEqual(tables.choose_per_network(trials)["A"]["trial_id"], "A-1")

    def test_failed_trials_are_ignored(self):
        trials = [self.trial("A", 0, 0.80, 0.80), self.trial("A", 1, 0.99, 0.99, status="failed")]
        self.assertEqual(tables.choose_per_network(trials)["A"]["trial_id"], "A-0")

    def test_order_of_the_input_does_not_matter(self):
        trials = [self.trial("AB"[i % 2], i, 0.9 + (i % 3) * 0.01, 0.9 + (i % 4) * 0.01) for i in range(12)]
        expected = {name: item["trial_id"] for name, item in tables.choose_per_network(trials).items()}
        random.Random(3).shuffle(trials)
        self.assertEqual({name: item["trial_id"] for name, item in tables.choose_per_network(trials).items()},
                         expected)


class SegmentationSelectionTests(unittest.TestCase):
    def test_semantic_rule(self):
        rows = [row(1, val_mean_iou=0.80, val_pixel_accuracy=0.99), row(2, val_mean_iou=0.81, val_pixel_accuracy=0.90)]
        self.assertEqual(tables.choose(rows, tables.semantic_key)["trial_index"], 2)
        rows = [row(1, val_mean_iou=0.81, val_pixel_accuracy=0.90), row(2, val_mean_iou=0.81, val_pixel_accuracy=0.91)]
        self.assertEqual(tables.choose(rows, tables.semantic_key)["trial_index"], 2)
        rows = [row(3, val_mean_iou=0.81, val_pixel_accuracy=0.91), row(2, val_mean_iou=0.81, val_pixel_accuracy=0.91)]
        self.assertEqual(tables.choose(rows, tables.semantic_key)["trial_index"], 2)

    def test_instance_rule_uses_mask_ap_first(self):
        rows = [row(1, val_mask_ap=0.776, val_box_ap=0.80, val_box_ap50=0.90),
                row(2, val_mask_ap=0.773, val_box_ap=0.90, val_box_ap50=0.999)]
        self.assertEqual(tables.choose(rows, tables.instance_key)["trial_index"], 1)
        rows = [row(1, val_mask_ap=0.77, val_box_ap=0.80), row(2, val_mask_ap=0.77, val_box_ap=0.81)]
        self.assertEqual(tables.choose(rows, tables.instance_key)["trial_index"], 2)
        rows = [row(2, val_mask_ap=0.77, val_box_ap=0.81), row(1, val_mask_ap=0.77, val_box_ap=0.81)]
        self.assertEqual(tables.choose(rows, tables.instance_key)["trial_index"], 1)

    def test_no_completed_trial_is_an_error(self):
        with self.assertRaises(ValueError):
            tables.choose([row(1, status="failed", val_mask_ap=0.9, val_box_ap=0.9)], tables.instance_key)


class MetricTests(unittest.TestCase):
    def test_segmentation_scores_by_hand(self):
        # 3 classes; class 0: 4 true, 5 predicted, 3 correct -> IoU 3 / 6.
        matrix = [[3, 1, 0], [2, 5, 0], [0, 0, 1]]
        scores = tables.segmentation_scores(matrix)
        self.assertAlmostEqual(scores["iou"][0], 3 / 6)
        self.assertAlmostEqual(scores["iou"][1], 5 / 8)
        self.assertAlmostEqual(scores["iou"][2], 1.0)
        self.assertAlmostEqual(scores["mean_iou"], (3 / 6 + 5 / 8 + 1) / 3)
        self.assertAlmostEqual(scores["pixel_accuracy"], 9 / 12)

    def test_empty_class_gets_iou_zero(self):
        self.assertEqual(tables.segmentation_scores([[2, 0], [0, 0]])["iou"], [1.0, 0.0])

    def test_mean_iou_and_same(self):
        record = {"val_iou_pet": 0.9, "val_iou_background": 0.6, "val_iou_border": 0.3}
        self.assertAlmostEqual(tables.mean_iou(record), 0.6)
        self.assertTrue(tables.same(0.1 + 0.2, 0.3))
        self.assertFalse(tables.same(0.3, 0.3 + 1e-9))
        self.assertTrue(tables.same("0.5", 0.5))

    def test_format_table_is_aligned(self):
        lines = tables.format_table([{"a": "1", "long name": "x"}, {"a": "12345", "long name": ""}]).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(len({len(line) for line in lines}), 1)


class SealedTestColumnTests(unittest.TestCase):
    def test_only_identity_and_test_columns_of_evaluated_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, relative in tables.TEST_FILES.items():
                if name == "Pet IoU comparison":
                    write_csv(root / relative, [{"TEST images": "5", "U-Net pooled": "0.8"}])
                else:
                    write_csv(root / relative, [
                        {"Trial": "a", "VAL accuracy": "0.9", "TEST accuracy": "0.8", "TEST status": "evaluated once on TEST"},
                        {"Trial": "b", "VAL accuracy": "0.7", "TEST accuracy": "", "TEST status": "not evaluated on TEST"}])
            found = tables.sealed_test_columns(root)
        self.assertEqual(list(found), list(tables.TEST_FILES))
        self.assertEqual(found["Table 2.2"], [{"Trial": "a", "TEST accuracy": "0.8", "TEST status": "evaluated once on TEST"}])
        self.assertEqual(found["Pet IoU comparison"], [{"TEST images": "5", "U-Net pooled": "0.8"}])


class RepositoryTests(unittest.TestCase):
    """Real VAL files of the repository (no TEST file is read here)."""

    def test_classification_trials_and_recomputed_scores(self):
        trials = tables.load_classification_trials(ROOT)
        self.assertEqual(len(trials), 6)
        for item in trials:
            scores = tables.scores_from_predictions_file(ROOT, item["trial_id"])
            self.assertEqual(scores["images"], 736)
            self.assertTrue(tables.same(scores["accuracy"], item["val_accuracy"]))
            self.assertTrue(tables.same(scores["macro_f1"], item["val_macro_f1"]))
        chosen = {name: item["trial_id"] for name, item in tables.choose_per_network(trials).items()}
        self.assertEqual(chosen, {"ResNet-50": "resnet50-lr1e-4", "ViT-B/16": "vit-b16-lr1e-4",
                                  "EfficientNet-B0": "efficientnet-b0-lr3e-4"})

    def test_segmentation_choices_match_the_records(self):
        semantic = tables.choose(tables.load_semantic_trials(ROOT), tables.semantic_key)
        self.assertEqual(semantic["trial_id"], tables.read_json(ROOT, tables.SEMANTIC_CHOSEN)["trial_id"])
        self.assertTrue(tables.same(tables.semantic_scores_of_chosen(ROOT)["mean_iou"], semantic["val_mean_iou"]))
        instance = tables.choose(tables.load_instance_trials(ROOT), tables.instance_key)
        self.assertEqual(instance["trial_id"], tables.read_json(ROOT, tables.INSTANCE_CHOSEN)["trial_id"])

    def test_knn_row(self):
        knn = tables.load_knn_row(ROOT)
        self.assertTrue(tables.same(knn["val_accuracy"], knn["cost_val_accuracy"]))
        self.assertEqual(knn["trainable_parameters"], 0)


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def test_notebook_is_clean_and_compiles(self):
        code = [cell for cell in self.notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code)
        for cell in code:
            self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
            compile("".join(cell["source"]), cell["id"], "exec")
        self.assertTrue(self.notebook["cells"][0]["source"][0].startswith("# "))

    def test_no_forbidden_text(self):
        texts = {"notebook": "".join("".join(cell["source"]) for cell in self.notebook["cells"]),
                 "module": (ROOT / "src/milestone2/demo_tables.py").read_text(encoding="utf-8")}
        for name, text in texts.items():
            lower = text.lower()
            for forbidden in ("drive.mount", "import torch", "cuda", "ai assistance",
                              "record individual contributions", "c:\\", "d:\\", "c:/", "d:/", "/home/",
                              "/users/", "/content/"):
                self.assertNotIn(forbidden, lower, f"{forbidden!r} in the {name}")
        self.assertIn("TEST columns: copied from the sealed final evaluation, not recomputed here", texts["notebook"])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is required")
    def test_notebook_runs_offline_and_opens_only_allowed_files(self):
        environment = {**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run([sys.executable, "-B", "-c", RUNNER, str(ROOT), str(NOTEBOOK)], env=environment,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        opened = set(json.loads(result.stdout.strip().splitlines()[-1]))
        data = {path for path in opened if not (path.startswith(("src/", ".venv/")) or "site-packages/" in path
                                                or "__pycache__/" in path)}
        self.assertLessEqual(data, ALLOWED, f"unexpected files: {sorted(data - ALLOWED)}")
        # The only TEST-related files opened are the five sealed summary tables, each once read.
        test_related = {path for path in data if "final_test" in path or "test_v" in path or "/test" in path}
        self.assertEqual(test_related, set(tables.TEST_FILES.values()))
        self.assertIn("Table 2.4 VAL part matches", result.stdout)
        self.assertIn("Total run time", result.stdout)


if __name__ == "__main__":
    unittest.main()
