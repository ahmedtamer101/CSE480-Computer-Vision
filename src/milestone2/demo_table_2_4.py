"""Small helpers for the Table 2.4 demonstration notebook (hyper-parameter tuning of ViT-B/16).

Everything here works on saved result files only: no training, no GPU, no Drive and no TEST data.
Only the Python standard library is used, so each step is easy to read.
"""

import csv
import json
from pathlib import Path


SEARCH = "results/milestone2/classification_search"
TRIALS = f"{SEARCH}/search_trials.csv"
TABLE = f"{SEARCH}/table_2_4.csv"
CHOSEN = f"{SEARCH}/chosen_setting.json"
CHOSEN_CONFUSION = f"{SEARCH}/chosen_confusion_matrix.json"
# Trial 0 is the initial ViT-B/16 trial of the first comparison; its per-image VAL predictions are saved.
INITIAL_PREDICTIONS = "results/milestone2/classification/vit-b16-lr1e-4/val_predictions.csv"

HYPERPARAMETERS = ["learning_rate", "weight_decay", "effective_batch_size", "dropout", "unfrozen_blocks",
                   "label_smoothing"]
NUMBER_OF_CLASSES = 37
TEST_NOTE = "evaluated once at the final gate"


def find_repository_root(start="."):
    """Walk up from `start` until the folder that contains results/milestone2 is found."""
    folder = Path(start).resolve()
    for candidate in (folder, *folder.parents):
        if (candidate / SEARCH).is_dir():
            return candidate
    raise FileNotFoundError("Run the notebook from inside the repository")


def load_trials(root):
    """Read search_trials.csv and convert the columns we need to numbers."""
    with (Path(root) / TRIALS).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["trial_index"] = int(row["trial_index"])
        row["val_accuracy"] = float(row["val_accuracy"])
        row["val_macro_f1"] = float(row["val_macro_f1"])
        for name in ("learning_rate", "weight_decay", "dropout", "label_smoothing"):
            row[name] = float(row[name])
        for name in ("effective_batch_size", "unfrozen_blocks"):
            row[name] = int(row[name])
    return sorted(rows, key=lambda row: row["trial_index"])


def scores_from_confusion(matrix):
    """Accuracy and macro-F1 from a confusion matrix (rows = true breed, columns = predicted breed).

    F1 of one class = 2 * correct / (images of that class + predictions of that class).
    A class that never appears and is never predicted gets F1 = 0. Macro-F1 is the plain average over the
    37 classes, so every breed counts the same.
    """
    classes = len(matrix)
    correct = sum(matrix[i][i] for i in range(classes))
    total = sum(sum(row) for row in matrix)
    f1_values = []
    for i in range(classes):
        true_count = sum(matrix[i])                         # images whose true breed is i
        predicted_count = sum(row[i] for row in matrix)     # images predicted as breed i
        denominator = true_count + predicted_count
        f1_values.append(2 * matrix[i][i] / denominator if denominator else 0.0)
    return {"correct": correct, "images": total, "accuracy": correct / total,
            "macro_f1": sum(f1_values) / classes}


def confusion_from_predictions(pairs, classes=NUMBER_OF_CLASSES):
    """Build a confusion matrix from (true class id, predicted class id) pairs."""
    matrix = [[0] * classes for _ in range(classes)]
    for true, predicted in pairs:
        matrix[true][predicted] += 1
    return matrix


def scores_of_initial_trial(root):
    """Recompute trial 0 from its saved per-image VAL predictions."""
    with (Path(root) / INITIAL_PREDICTIONS).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {row["split"] for row in rows} != {"val"}:
        raise ValueError("The prediction file must hold VAL rows only")
    pairs = [(int(row["class_id"]), int(row["predicted_class_id"])) for row in rows]
    return scores_from_confusion(confusion_from_predictions(pairs))


def scores_of_chosen_trial(root):
    """Recompute the chosen trial from its saved VAL confusion matrix."""
    record = json.loads((Path(root) / CHOSEN_CONFUSION).read_text(encoding="utf-8"))
    if record["orientation"] != "rows=true, columns=predicted":
        raise ValueError("Unexpected confusion-matrix orientation")
    return scores_from_confusion(record["matrix"])


def selection_key(row):
    """The registered rule: highest VAL accuracy, then highest VAL macro-F1, then the lowest trial index.

    Python sorts from small to large, so the two scores are negated: the best trial gets the smallest key.
    """
    return (-row["val_accuracy"], -row["val_macro_f1"], row["trial_index"])


def choose_setting(rows):
    """The completed trial that the selection rule puts first."""
    completed = [row for row in rows if row["status"] == "completed"]
    if not completed:
        raise ValueError("No completed trial")
    return min(completed, key=selection_key)


def table_rows(rows, chosen_id):
    """Rows of Table 2.4. The TEST columns are labels only: TEST is evaluated once, at the final gate."""
    table = []
    for row in rows:
        table.append({
            "Trial": "0 (initial)" if row["trial_index"] == 0 else str(row["trial_index"]),
            "Learning rate": f"{row['learning_rate']:.3g}", "Weight decay": f"{row['weight_decay']:.3g}",
            "Batch": str(row["effective_batch_size"]), "Dropout": f"{row['dropout']:g}",
            "Unfrozen blocks": str(row["unfrozen_blocks"]), "Label smoothing": f"{row['label_smoothing']:g}",
            "VAL accuracy": f"{row['val_accuracy']:.4f}", "VAL macro-F1": f"{row['val_macro_f1']:.4f}",
            "Chosen": "yes" if row["trial_id"] == chosen_id else "",
            "TEST accuracy": TEST_NOTE if row["trial_id"] == chosen_id else "-",
            "TEST macro-F1": TEST_NOTE if row["trial_id"] == chosen_id else "-"})
    return table


def format_table(table):
    """Plain-text table with aligned columns."""
    columns = list(table[0])
    widths = {name: max(len(name), *(len(row[name]) for row in table)) for name in columns}
    lines = ["  ".join(name.ljust(widths[name]) for name in columns),
             "  ".join("-" * widths[name] for name in columns)]
    lines += ["  ".join(row[name].ljust(widths[name]) for name in columns) for row in table]
    return "\n".join(lines)
