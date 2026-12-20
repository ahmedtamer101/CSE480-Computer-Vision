"""Figures of the random search, drawn only from saved VAL and TRAIN records.

Every function takes plain Python data and returns a Matplotlib figure. Nothing is trained here.
"""

from .classification_search import TUNED, choose_best
from .experiment_results import per_class


BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c2c2c2"
INK, SOFT_INK, GRID = "#191919", "#666666", "#e7e7e7"
LABELS = {
    "learning_rate": "Learning rate (log scale)", "weight_decay": "Weight decay (log scale)",
    "effective_batch_size": "Effective batch size (images)", "dropout": "Head dropout probability",
    "unfrozen_blocks": "Trainable encoder blocks", "label_smoothing": "Label smoothing",
}
LOG_TICKS = {"learning_rate": (0.00005, 0.0001, 0.0002, 0.0005), "weight_decay": (0.00001, 0.0001, 0.001, 0.01)}


def trial_name(row):
    """Short name for titles and legends. Trial 0 is always marked as the initial trial."""
    return "trial 0, initial trial" if row["trial_index"] == 0 else f"trial {row['trial_index']}"


def _style(axis, xlabel, ylabel, title):
    axis.set_title(title, fontsize=12, color=INK)
    axis.set_xlabel(xlabel, fontsize=11, color=SOFT_INK)
    axis.set_ylabel(ylabel, fontsize=11, color=SOFT_INK)
    axis.tick_params(labelsize=10, colors=SOFT_INK)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _spread(positions, accuracies):
    """Shift points with the same setting and the same accuracy sideways, so none is hidden."""
    seen, shifted = {}, []
    for key in zip(positions, accuracies):
        count = seen[key] = seen.get(key, 0) + 1
        step = (count // 2) * 0.12
        shifted.append(key[0] + (step if count % 2 == 0 else -step))
    return shifted


def plot_hyperparameters(rows, config):
    """VAL accuracy against each tuned hyper-parameter, one panel each, best and initial trials marked."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    completed = [row for row in rows if row["status"] == "completed"]
    best = choose_best(rows)
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True, layout="constrained")
    accuracies = [100 * row["val_accuracy"] for row in completed]
    for axis, name in zip(axes.flat, TUNED):
        space = config["search_space"][name]
        values = [row[name] for row in completed]
        if space["kind"] == "log_uniform":
            axis.set_xscale("log")
            axis.set_xlim(space["low"] / 1.1, space["high"] * 1.1)
            axis.set_xticks(LOG_TICKS[name], [f"{tick:g}" for tick in LOG_TICKS[name]])
            axis.xaxis.set_minor_formatter(NullFormatter())
            positions = values
        else:  # Equal spacing for a short list of allowed values.
            positions = _spread([space["values"].index(value) for value in values], accuracies)
            axis.set_xticks(range(len(space["values"])), [str(value) for value in space["values"]])
            axis.set_xlim(-0.5, len(space["values"]) - 0.5)
        others = [i for i, row in enumerate(completed) if row is not best and row["trial_index"] != 0]
        initial = [i for i, row in enumerate(completed) if row is not best and row["trial_index"] == 0]
        chosen = completed.index(best)
        axis.scatter([positions[i] for i in others], [accuracies[i] for i in others], s=60, color=BLUE,
                     edgecolors="white", linewidths=1.2, label="Completed search trials")
        if initial:
            axis.scatter([positions[i] for i in initial], [accuracies[i] for i in initial], s=95, marker="D",
                         facecolors="white", edgecolors=INK, linewidths=1.8, zorder=2,
                         label="Trial 0, initial trial (not part of the 20 searched trials)")
        axis.scatter([positions[chosen]], [accuracies[chosen]], s=190, marker="*", color=ORANGE,
                     edgecolors="white", linewidths=1.0, zorder=3, label=f"Best ({trial_name(best)})")
        _style(axis, LABELS[name], "VAL accuracy (%)" if axis in axes[:, 0] else "",
               LABELS[name].split(" (")[0])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncols=3, fontsize=11, frameon=False)
    figure.suptitle(f"VAL accuracy of {len(completed) - 1} random search trials and the initial trial", fontsize=14)
    return figure


def plot_trial_curves(history, name, best_epoch):
    """TRAIN and VAL curves of one trial. Both losses are plain cross-entropy."""
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    panels = (("loss", 1, "Cross-entropy loss", "Loss"), ("accuracy", 100, "Accuracy (%)", "Accuracy"),
              ("macro_f1", 1, "Macro-F1", "VAL macro-F1"))
    for axis, (metric, scale, unit, title) in zip(axes, panels):
        if metric != "macro_f1":
            axis.plot(epochs, [scale * row["train"][metric] for row in history], marker="o", linewidth=2,
                      color=BLUE, label="TRAIN (during the epoch, with augmentation)")
        axis.plot(epochs, [scale * row["validation"][metric] for row in history], marker="s", linewidth=2,
                  color=ORANGE, label="VAL (after the epoch)")
        axis.axvline(best_epoch, color=SOFT_INK, linewidth=1.2, linestyle=":", label=f"Best epoch ({best_epoch})")
        axis.locator_params(axis="x", integer=True)
        _style(axis, "Epoch", unit, title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncols=3, fontsize=10, frameon=False)
    figure.suptitle(f"Training and validation curves of the chosen setting ({name})", fontsize=14)
    return figure


def plot_all_trials(rows, histories):
    """VAL accuracy per epoch for every completed trial. The best and the initial trial stand out."""
    import matplotlib.pyplot as plt

    best = choose_best(rows)
    figure, axis = plt.subplots(figsize=(9, 5.2), layout="constrained")
    label = "Other search trials"
    for row in rows:
        if row["status"] != "completed":
            continue
        history = histories[row["trial_id"]]
        if row is best:
            style = {"color": ORANGE, "linewidth": 2.4, "marker": "o", "zorder": 4,
                     "label": f"Best ({trial_name(row)})"}
        elif row["trial_index"] == 0:
            style = {"color": INK, "linewidth": 1.8, "linestyle": "--", "zorder": 3, "label": "Trial 0, initial trial"}
        else:
            style, label = {"color": GREY, "linewidth": 1.4, "label": label}, None
        axis.plot([epoch["epoch"] for epoch in history],
                  [100 * epoch["validation"]["accuracy"] for epoch in history], **style)
    axis.locator_params(axis="x", integer=True)
    _style(axis, "Epoch", "VAL accuracy (%)", "VAL accuracy per epoch for all completed trials")
    axis.legend(loc="lower right", fontsize=10)
    return figure


def plot_confusion(confusion, name):
    """VAL confusion matrix. Rows are true breeds and columns are predicted breeds."""
    import matplotlib.pyplot as plt

    names = [breed.replace("_", " ") for breed in confusion["class_names"]]
    figure, axis = plt.subplots(figsize=(12, 10.5), layout="constrained")
    image = axis.imshow(confusion["matrix"], cmap="Blues")
    axis.set_xticks(range(len(names)), names, rotation=65, ha="right", fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    axis.set_xlabel("Predicted breed", fontsize=12)
    axis.set_ylabel("True breed", fontsize=12)
    axis.set_title(f"VAL confusion matrix of the chosen setting ({name})", fontsize=14)
    figure.colorbar(image, ax=axis, label="Number of VAL images", shrink=0.8)
    return figure


def plot_per_class(confusion, name):
    """VAL F1 score of each breed, lowest at the top, so weak breeds are easy to find."""
    import matplotlib.pyplot as plt

    report = sorted(per_class(confusion["matrix"], confusion["class_names"]), key=lambda row: -row["f1"])
    figure, axis = plt.subplots(figsize=(9, 10), layout="constrained")
    axis.barh([row["breed"].replace("_", " ") for row in report], [row["f1"] for row in report],
              color=BLUE, height=0.72)
    axis.set_xlim(0, 1)
    axis.margins(y=0.01)
    _style(axis, "VAL F1 score (0 to 1)", "Breed", f"VAL F1 score per breed, chosen setting ({name})")
    axis.tick_params(axis="y", labelsize=9)
    axis.grid(False, axis="y")
    return figure


def plot_trial_table(rows):
    """Trial 0 and all planned trials as a table figure. TEST cells are left for the final evaluation."""
    import matplotlib.pyplot as plt

    best = choose_best(rows)
    header = ["Trial", "Learning\nrate", "Weight\ndecay", "Batch", "Dropout", "Unfrozen\nblocks", "Label\nsmoothing",
              "Status", "VAL\naccuracy", "VAL\nmacro-F1", "TEST\naccuracy", "TEST\nmacro-F1"]
    cells = [["0 (initial)" if row["trial_index"] == 0 else row["trial_index"], f"{row['learning_rate']:.2e}", f"{row['weight_decay']:.2e}",
              row["effective_batch_size"], row["dropout"], row["unfrozen_blocks"], row["label_smoothing"], row["status"],
              *("" if row[name] is None else f"{row[name]:.4f}" for name in ("val_accuracy", "val_macro_f1")), "", ""]
             for row in rows]
    figure, axis = plt.subplots(figsize=(14, 1.5 + 0.27 * len(rows)), layout="constrained")
    axis.axis("off")
    table = axis.table(cellText=cells, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.45)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(GREY)
        if row == 0:
            cell.set_height(cell.get_height() * 1.7)
            cell.set_text_props(weight="bold")
        elif rows[row - 1] is best:
            cell.set_facecolor("#fde3d6")
            cell.set_text_props(weight="bold")
    axis.set_title("Random search trials for ViT-B/16 (chosen setting in bold, shaded).\n"
                   "Trial 0 is the initial trial and is not part of the 20 searched trials.\n"
                   "TEST columns are filled once at final evaluation.", fontsize=13)
    return figure


def save_search_figures(directory, rows, histories, confusion, config):
    """Create every figure as a new PNG file in the given folder."""
    import matplotlib.pyplot as plt

    best = choose_best(rows)
    figures = {
        "val_accuracy_vs_hyperparameters.png": lambda: plot_hyperparameters(rows, config),
        "chosen_trial_curves.png": lambda: plot_trial_curves(
            histories[best["trial_id"]], trial_name(best), best["best_epoch"]),
        "all_trials_val_accuracy.png": lambda: plot_all_trials(rows, histories),
        "chosen_confusion_matrix.png": lambda: plot_confusion(confusion, trial_name(best)),
        "chosen_per_class_f1.png": lambda: plot_per_class(confusion, trial_name(best)),
        "trial_table.png": lambda: plot_trial_table(rows),
    }
    for name, draw in figures.items():
        if (directory / name).exists():
            raise FileExistsError(directory / name)
        figure = draw()
        try:
            figure.savefig(directory / name, dpi=160, bbox_inches="tight")
        finally:
            plt.close(figure)
    return sorted(figures)
