"""Figures of the semantic segmentation trials, drawn only from saved TRAIN and VAL records.

Every function takes plain Python or NumPy data and returns a Matplotlib figure. Nothing is trained.
Colours: the first three slots of a palette checked for colour-blind separation (blue, orange,
aqua). Every colour also has a text label in a legend, so no information is given by colour alone.
"""

import numpy as np

from .segmentation_config import CLASS_NAMES
from .segmentation_metrics import normalized_rows


SLOTS = ("#257de0", "#f47230", "#00b894")  # blue, orange, aqua
CLASS_COLOURS = {"pet": SLOTS[1], "background": SLOTS[0], "border": SLOTS[2]}
INK, SOFT_INK, GRID = "#191919", "#666666", "#e7e7e7"


def _style(axis, title, xlabel="", ylabel=""):
    axis.set_title(title, fontsize=12, color=INK)
    axis.set_xlabel(xlabel, fontsize=11, color=SOFT_INK)
    axis.set_ylabel(ylabel, fontsize=11, color=SOFT_INK)
    axis.tick_params(labelsize=10, colors=SOFT_INK)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def plot_training_curves(histories, best_epochs):
    """Loss, VAL mean IoU, pixel accuracy and VAL IoU of each class for every trial.

    histories: {trial label: list of epoch rows from history.json}. best_epochs: {trial label: epoch}.
    Solid lines are VAL, dashed lines TRAIN. A ring marks the selected epoch of each trial.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="constrained")
    panels = [("loss", "Cross-entropy per pixel", "Loss", True), ("mean_iou", "VAL mean IoU", "Mean IoU", False),
              ("pixel_accuracy", "Pixel accuracy", "Pixel accuracy", True)]
    panels += [(index, f"VAL IoU: {name}", "IoU", False) for index, name in enumerate(CLASS_NAMES)]
    for axis, (metric, title, ylabel, with_train) in zip(axes.flat, panels):
        for colour, (label, rows) in zip(SLOTS, histories.items()):
            epochs = [row["epoch"] for row in rows]

            def value(row, split):
                part = row[split]
                return part["per_class_iou"][metric] if isinstance(metric, int) else part[metric]

            val = [np.nan if value(row, "validation") is None else value(row, "validation") for row in rows]
            axis.plot(epochs, val, color=colour, linewidth=2, marker="o", markersize=4, label=label)
            if with_train:
                axis.plot(epochs, [value(row, "train") for row in rows], color=colour, linewidth=2,
                          linestyle="--", alpha=0.8)
            best = best_epochs.get(label)
            if best is not None and best <= len(rows):
                axis.scatter([best], [val[best - 1]], s=110, facecolors="none", edgecolors=INK, linewidths=1.6,
                             zorder=3)
        _style(axis, title, "Epoch", ylabel)
    handles = [Line2D([], [], color=colour, linewidth=2, label=label) for colour, label in zip(SLOTS, histories)]
    handles += [Line2D([], [], color=SOFT_INK, linewidth=2, label="VAL"),
                Line2D([], [], color=SOFT_INK, linewidth=2, linestyle="--", label="TRAIN (with augmentation)"),
                Line2D([], [], marker="o", markersize=10, markerfacecolor="none", markeredgecolor=INK,
                       linestyle="none", label="Selected epoch")]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=10, frameon=False)
    figure.suptitle("Training and validation curves of the semantic segmentation trials", fontsize=14, color=INK)
    return figure


def plot_per_class_iou(per_class_iou, mean_iou, title):
    """Bar chart of the VAL IoU of each class, with the mean IoU as a dashed line. Values are written on the bars."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    values = [np.nan if value is None else value for value in per_class_iou]
    bars = axis.bar(CLASS_NAMES, values, width=0.6, color=[CLASS_COLOURS[name] for name in CLASS_NAMES],
                    edgecolor="white", linewidth=2)
    for bar, value in zip(bars, per_class_iou):
        text = "undefined" if value is None else f"{value:.3f}"
        axis.text(bar.get_x() + bar.get_width() / 2, (0 if value is None else value) + 0.015, text,
                  ha="center", va="bottom", fontsize=11, color=INK)
    if mean_iou is not None:
        axis.axhline(mean_iou, color=INK, linestyle="--", linewidth=1.5, label=f"Mean IoU {mean_iou:.3f}")
        axis.legend(loc="upper right", fontsize=10, frameon=False)
    axis.set_ylim(0, 1.08)
    _style(axis, title, "Class", "VAL IoU")
    axis.grid(False, axis="x")
    return figure


def colour_mask(mask):
    """Turn a label mask (0 pet, 1 background, 2 border) into an RGB image with the class colours."""
    from matplotlib.colors import to_rgb

    palette = np.array([to_rgb(CLASS_COLOURS[name]) for name in CLASS_NAMES])
    return palette[np.asarray(mask, dtype=np.int64)]


def plot_examples(images, true_masks, predicted_masks, captions, title):
    """One row per VAL example: image, ground-truth mask, predicted mask, and the pixels that differ."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    count = len(images)
    figure, axes = plt.subplots(count, 4, figsize=(12, 3.0 * count + 0.8), squeeze=False, layout="constrained")
    for row, (image, truth, predicted, caption) in enumerate(zip(images, true_masks, predicted_masks, captions)):
        wrong = np.asarray(truth) != np.asarray(predicted)
        panels = (image, colour_mask(truth), colour_mask(predicted), wrong)
        names = (caption, "Ground truth", "Prediction", f"Wrong pixels ({wrong.mean():.1%})")
        for axis, panel, name in zip(axes[row], panels, names):
            axis.imshow(panel, cmap="Greys" if panel is wrong else None, vmin=0, vmax=1, interpolation="nearest")
            axis.set_title(name, fontsize=10, color=INK)
            axis.axis("off")
    legend = [Patch(color=CLASS_COLOURS[name], label=name) for name in CLASS_NAMES]
    legend.append(Patch(facecolor="black", label="wrong pixel (last column)"))
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=11, frameon=False)
    figure.suptitle(title, fontsize=14, color=INK)
    return figure


def plot_confusion(matrix, title):
    """Row-normalised pixel confusion matrix: row = true class, column = predicted class, each row sums to 1."""
    import matplotlib.pyplot as plt

    rows = np.array(normalized_rows(matrix))
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    image = axis.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            axis.text(j, i, f"{rows[i, j]:.3f}", ha="center", va="center", fontsize=12,
                      color="white" if rows[i, j] > 0.6 else INK)
    axis.set_xticks(range(3), CLASS_NAMES)
    axis.set_yticks(range(3), CLASS_NAMES)
    axis.set_title(title, fontsize=12, color=INK)
    axis.set_xlabel("Predicted class", fontsize=11, color=SOFT_INK)
    axis.set_ylabel("True class", fontsize=11, color=SOFT_INK)
    figure.colorbar(image, ax=axis, label="Share of the true class pixels")
    return figure
