"""Figures of the instance segmentation trials, drawn only from saved TRAIN and VAL records.

Every function takes plain Python or NumPy data and returns a Matplotlib figure. Nothing is trained.
Colours: the same validated palette as the semantic segmentation figures (blue, orange, aqua), always
in this order for trials 1, 2, 3. Every colour also has a text label in a legend or a title, so no
information is given by colour alone.
"""

import numpy as np

from .segmentation_figures import INK, SLOTS, SOFT_INK, _style


TRUTH_COLOUR, PREDICTION_COLOUR, SEMANTIC_COLOUR = SLOTS[2], SLOTS[1], SLOTS[0]  # aqua, orange, blue


def plot_training_curves(histories, best_epochs):
    """Loss, mask AP and box AP (0.50:0.95 and 0.50) of every trial, per epoch.

    histories: {trial label: list of epoch rows from history.json}. best_epochs: {trial label: epoch}.
    In the loss panels solid lines are VAL and dashed lines TRAIN. A ring marks the selected epoch.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="constrained")
    panels = [("loss", "val_loss", "Total multi-task loss", "Loss per image"),
              ("mask_ap", None, "VAL mask AP (IoU 0.50:0.95)", "AP"),
              ("box_ap", None, "VAL box AP (IoU 0.50:0.95)", "AP"),
              ("loss_mask", "val_loss_mask", "Mask loss", "Loss per image"),
              ("mask_ap50", None, "VAL mask AP (IoU 0.50)", "AP"),
              ("box_ap50", None, "VAL box AP (IoU 0.50)", "AP")]
    for axis, (train_key, val_key, title, ylabel) in zip(axes.flat, panels):
        is_loss = val_key is not None
        for colour, (label, rows) in zip(SLOTS, histories.items()):
            epochs = [row["epoch"] for row in rows]
            val = [row["validation"][val_key if is_loss else train_key] for row in rows]
            axis.plot(epochs, val, color=colour, linewidth=2, marker="o", markersize=5, label=label)
            if is_loss:
                axis.plot(epochs, [row["train"][train_key] for row in rows], color=colour, linewidth=2,
                          linestyle="--", alpha=0.8)
            best = best_epochs.get(label)
            if best is not None and best <= len(rows):
                axis.scatter([best], [val[best - 1]], s=120, facecolors="none", edgecolors=INK, linewidths=1.6,
                             zorder=3)
        _style(axis, title, "Epoch", ylabel)
    handles = [Line2D([], [], color=colour, linewidth=2, label=label) for colour, label in zip(SLOTS, histories)]
    handles += [Line2D([], [], color=SOFT_INK, linewidth=2, label="VAL"),
                Line2D([], [], color=SOFT_INK, linewidth=2, linestyle="--", label="TRAIN (with flips)"),
                Line2D([], [], marker="o", markersize=10, markerfacecolor="none", markeredgecolor=INK,
                       linestyle="none", label="Selected epoch")]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=10,
                  frameon=False)
    figure.suptitle("Training and validation curves of the Mask R-CNN trials", fontsize=14, color=INK)
    return figure


def plot_ap_bars(rows, chosen_label=None):
    """Grouped bars: box AP50, box AP, mask AP50 and mask AP (VAL, best epoch) for every completed trial.

    rows: list of {"label": str, "box_ap50", "box_ap", "mask_ap50", "mask_ap"}. Values are written on the
    bars of the chosen trial only, to keep the figure readable; the CSV table has every value.
    """
    import matplotlib.pyplot as plt

    metrics = (("box_ap50", "Box AP\nIoU 0.50"), ("box_ap", "Box AP\nIoU 0.50:0.95"),
               ("mask_ap50", "Mask AP\nIoU 0.50"), ("mask_ap", "Mask AP\nIoU 0.50:0.95"))
    figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    width = 0.8 / max(len(rows), 1)
    positions = np.arange(len(metrics))
    for index, (colour, row) in enumerate(zip(SLOTS, rows)):
        values = [row[key] for key, _ in metrics]
        offset = positions - 0.4 + width * (index + 0.5)
        bars = axis.bar(offset, values, width=width * 0.92, color=colour, label=row["label"], edgecolor="white",
                        linewidth=2)
        if row["label"] == chosen_label:
            for bar, value in zip(bars, values):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center",
                          va="bottom", fontsize=9, color=INK)
    axis.set_xticks(positions, [name for _, name in metrics])
    axis.set_ylim(0, 1.08)
    _style(axis, "VAL average precision of each trial (best epoch)", "", "AP")
    axis.grid(False, axis="x")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(rows), fontsize=10, frameon=False)
    return figure


def plot_ap_per_threshold(box, mask, title):
    """AP against the IoU threshold for boxes and masks. box, mask: {"0.50": AP, ..., "0.95": AP}."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for values, colour, label in ((box, SLOTS[0], "Box AP"), (mask, SLOTS[1], "Mask AP")):
        thresholds = [float(key) for key in values]
        axis.plot(thresholds, list(values.values()), color=colour, linewidth=2, marker="o", markersize=6, label=label)
    axis.set_ylim(0, 1.05)
    _style(axis, title, "IoU threshold for a correct detection", "VAL AP")
    axis.legend(loc="lower left", fontsize=10, frameon=False)
    return figure


def _overlay(axis, image, masks, boxes, colour, labels=None):
    """Draw the image, each mask as a translucent colour layer and each box as a rectangle."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle

    shown = np.asarray(image, dtype=np.float32) / 255.0
    rgb = np.array(to_rgb(colour), dtype=np.float32)
    for mask in masks:
        selected = np.asarray(mask, dtype=bool)
        shown[selected] = 0.55 * shown[selected] + 0.45 * rgb
    axis.imshow(shown, interpolation="nearest")
    for index, box in enumerate(boxes):
        x_min, y_min, x_max, y_max = box
        axis.add_patch(Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, fill=False, edgecolor=colour,
                                 linewidth=2))
        if labels is not None:
            axis.text(x_min + 2, y_min + 2, labels[index], fontsize=9, color="white", va="top",
                      bbox={"facecolor": INK, "alpha": 0.7, "pad": 1.5, "linewidth": 0})
    axis.axis("off")


def plot_instance_examples(examples, title):
    """One row per VAL example: ground truth (mask and box) next to the predicted instances with their scores.

    examples: list of {"caption", "image" uint8 [H, W, 3], "true_mask" [H, W], "true_box" [4],
    "masks" [N, H, W], "boxes" [N, 4], "scores" [N]} with the predictions already filtered by score.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    count = len(examples)
    figure, axes = plt.subplots(count, 2, figsize=(9, 3.6 * count + 0.8), squeeze=False, layout="constrained")
    for row, example in enumerate(examples):
        _overlay(axes[row, 0], example["image"], [example["true_mask"]], [example["true_box"]], TRUTH_COLOUR)
        axes[row, 0].set_title(f"{example['caption']}\nGround truth", fontsize=10, color=INK)
        scores = list(example["scores"])
        _overlay(axes[row, 1], example["image"], example["masks"], example["boxes"], PREDICTION_COLOUR,
                 [f"pet {score:.2f}" for score in scores])
        axes[row, 1].set_title(f"Prediction: {len(scores)} instance(s)", fontsize=10, color=INK)
    legend = [Patch(color=TRUTH_COLOUR, label="ground-truth mask and box"),
              Patch(color=PREDICTION_COLOUR, label="predicted mask and box (with score)")]
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=11, frameon=False)
    figure.suptitle(title, fontsize=14, color=INK)
    return figure


def plot_pet_iou_comparison(images, truths, semantic, instance, captions, title):
    """One row per image: image, ground-truth pet, semantic pet prediction and instance pet prediction, with IoU.

    For the final TEST comparison of the two models (built now, tested on synthetic data only).
    """
    import matplotlib.pyplot as plt

    def iou(truth, predicted):
        union = np.logical_or(truth, predicted).sum()
        return np.logical_and(truth, predicted).sum() / union if union else float("nan")

    count = len(images)
    figure, axes = plt.subplots(count, 4, figsize=(13, 3.2 * count + 0.6), squeeze=False, layout="constrained")
    for row, (image, truth, first, second, caption) in enumerate(zip(images, truths, semantic, instance, captions)):
        truth, first, second = (np.asarray(mask, dtype=bool) for mask in (truth, first, second))
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(caption, fontsize=10, color=INK)
        axes[row, 0].axis("off")
        panels = ((truth, TRUTH_COLOUR, "Ground-truth pet"),
                  (first, SEMANTIC_COLOUR, f"Semantic U-Net, pet IoU {iou(truth, first):.3f}"),
                  (second, PREDICTION_COLOUR, f"Mask R-CNN, pet IoU {iou(truth, second):.3f}"))
        for axis, (mask, colour, name) in zip(axes[row, 1:], panels):
            _overlay(axis, image, [mask], [], colour)
            axis.set_title(name, fontsize=10, color=INK)
    figure.suptitle(title, fontsize=14, color=INK)
    return figure

