"""Fixed-label classification metrics and reusable experiment plots."""

import math


def classification_scores(matrix):
    """Rows are true labels, columns predictions. Classes with zero F1 denominator score zero."""
    size = len(matrix)
    if size != 37 or any(len(row) != size or any(type(value) is not int or value < 0 for value in row)
                         for row in matrix):
        raise ValueError("Expected a 37 by 37 nonnegative integer confusion matrix")
    actual = [sum(row) for row in matrix]
    predicted = [sum(column) for column in zip(*matrix)]
    correct = sum(matrix[index][index] for index in range(size))
    count = sum(actual)
    if not count:
        raise ValueError("No validation samples")
    scores = [2 * matrix[index][index] / denominator if denominator else 0.0
              for index, denominator in enumerate(a + p for a, p in zip(actual, predicted))]
    return {"samples": count, "correct": correct, "accuracy": correct / count,
            "macro_f1": math.fsum(scores) / size, "confusion_matrix": matrix}


def plot_history(history):
    """Return a Matplotlib figure from the epochs array in a generation's history.json."""
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for axis, metric, title in zip(axes, ("loss", "accuracy", "learning_rate"),
                                   ("Cross-entropy", "Accuracy and macro-F1", "Learning rate")):
        if metric == "learning_rate":
            axis.plot(epochs, [row["learning_rate_next"] for row in history], marker="o", label="Next epoch")
            axis.plot(epochs, [row["learning_rate_used"] for row in history], marker=".", label="Used")
        else:
            for split in ("train", "validation"):
                axis.plot(epochs, [row[split][metric] for row in history], marker="o", label=split)
            if metric == "accuracy":
                axis.plot(epochs, [row["validation"]["macro_f1"] for row in history], label="VAL macro-F1")
        axis.set(title=title, xlabel="Epoch")
        axis.legend()
    return fig
