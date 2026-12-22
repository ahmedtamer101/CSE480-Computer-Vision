"""Selection logic and metrics of the Table 2.4 demonstration notebook, on synthetic tables including ties."""

import json
from pathlib import Path
import random
import unittest

from milestone2 import demo_table_2_4 as demo
from milestone2.training_metrics import classification_scores


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/milestone2/CSE480_M2_Demo_Table_2_4.ipynb"


def trial(index, accuracy, macro_f1, status="completed"):
    return {"trial_index": index, "trial_id": f"search-{index:02d}", "status": status, "val_accuracy": accuracy,
            "val_macro_f1": macro_f1, "learning_rate": 1e-4, "weight_decay": 1e-4, "effective_batch_size": 16,
            "dropout": 0.1, "unfrozen_blocks": 2, "label_smoothing": 0.0}


class SelectionTests(unittest.TestCase):
    def test_highest_accuracy_wins(self):
        rows = [trial(0, 0.90, 0.99), trial(1, 0.95, 0.10), trial(2, 0.93, 0.95)]
        self.assertEqual(demo.choose_setting(rows)["trial_index"], 1)

    def test_accuracy_tie_is_broken_by_macro_f1(self):
        rows = [trial(0, 0.95, 0.90), trial(1, 0.95, 0.94), trial(2, 0.95, 0.92)]
        self.assertEqual(demo.choose_setting(rows)["trial_index"], 1)

    def test_full_tie_goes_to_the_lowest_index(self):
        rows = [trial(3, 0.95, 0.94), trial(1, 0.95, 0.94), trial(2, 0.95, 0.94)]
        self.assertEqual(demo.choose_setting(rows)["trial_index"], 1)

    def test_trial_0_wins_an_exact_tie(self):
        rows = [trial(5, 0.95, 0.94), trial(0, 0.95, 0.94)]
        self.assertEqual(demo.choose_setting(rows)["trial_index"], 0)

    def test_only_completed_trials_count(self):
        rows = [trial(0, 0.90, 0.90), trial(1, 0.99, 0.99, status="failed")]
        self.assertEqual(demo.choose_setting(rows)["trial_index"], 0)
        with self.assertRaises(ValueError):
            demo.choose_setting([trial(1, 0.99, 0.99, status="failed")])

    def test_order_of_the_input_does_not_matter(self):
        rows = [trial(i, 0.9 + (i % 3) * 0.01, 0.9 + (i % 2) * 0.01) for i in range(12)]
        expected = demo.choose_setting(rows)
        shuffled = rows[:]
        random.Random(4).shuffle(shuffled)
        self.assertEqual(demo.choose_setting(shuffled), expected)
        self.assertEqual(expected["trial_index"], 5)  # accuracy 0.92 at 2, 5, 8, 11; macro-F1 0.91 at 5 and 11

    def test_table_labels_the_test_columns(self):
        table = demo.table_rows([trial(0, 0.95, 0.94), trial(13, 0.96, 0.95)], "search-13")
        self.assertEqual(table[0]["Trial"], "0 (initial)")
        self.assertEqual((table[1]["Chosen"], table[1]["TEST accuracy"], table[1]["TEST macro-F1"]),
                         ("yes", "evaluated once at the final gate", "evaluated once at the final gate"))
        self.assertEqual(table[0]["TEST accuracy"], "-")
        lines = demo.format_table(table).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(len({len(line) for line in lines}), 1)  # aligned columns: every line equally long


class MetricTests(unittest.TestCase):
    def test_scores_equal_the_training_metrics(self):
        generator = random.Random(7)
        matrix = [[generator.randint(0, 3) for _ in range(37)] for _ in range(37)]
        matrix[4] = [0] * 37                               # a class that never appears ...
        for row in matrix:
            row[4] = 0                                     # ... and is never predicted: F1 = 0
        expected = classification_scores(matrix)
        found = demo.scores_from_confusion(matrix)
        self.assertEqual(found["correct"], expected["correct"])
        self.assertAlmostEqual(found["accuracy"], expected["accuracy"], places=15)
        self.assertAlmostEqual(found["macro_f1"], expected["macro_f1"], places=15)

    def test_hand_computed_example(self):
        # Two classes padded to three: class 0 has 2 images (1 right), class 1 has 2 images (2 right), class 2 none.
        matrix = demo.confusion_from_predictions([(0, 0), (0, 1), (1, 1), (1, 1)], classes=3)
        self.assertEqual(matrix, [[1, 1, 0], [0, 2, 0], [0, 0, 0]])
        scores = demo.scores_from_confusion(matrix)
        self.assertEqual((scores["correct"], scores["images"]), (3, 4))
        self.assertAlmostEqual(scores["macro_f1"], (2 / 3 + 4 / 5 + 0) / 3)


class NotebookTests(unittest.TestCase):
    def test_notebook_is_clean_and_compiles(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code)
        for cell in code:
            self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
            compile("".join(cell["source"]), cell["id"], "exec")
        text = "".join("".join(cell["source"]) for cell in notebook["cells"])
        for forbidden in ("drive.mount", "import torch", "cuda", "final_test", "phase"):
            self.assertNotIn(forbidden, text.lower())
        self.assertTrue(notebook["cells"][0]["source"][0].startswith("# "))


if __name__ == "__main__":
    unittest.main()
