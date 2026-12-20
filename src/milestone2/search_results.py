"""Tables, best-trial selection and sealed summaries of the random search (VAL only)."""

from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .classification_search import TUNED, choose_best, ranking_key
from .experiment_results import write_csv
from .experiment_storage import publish_json, record
from .files import copy_new, read_json, sha256_file, write_json
from .training_config import fingerprint


TEST_NOTE = "filled once at final evaluation"
TRIAL_COLUMNS = (
    "rank", "trial_index", "trial_id", "candidate", "status", *TUNED, "trainable_parameters", "total_parameters",
    "best_epoch", "epochs_run", "stop_reason", "val_accuracy", "val_macro_f1", "training_seconds",
    "peak_allocated_bytes", "peak_reserved_bytes", "attempted_steps", "successful_steps", "amp_skipped_steps",
    "final_amp_scale", "training_precision", "best_checkpoint_sha256", "latest_checkpoint_sha256",
    "best_weights_sha256", "completion_sha256", "error_type", "error_text",
)


def _completed_values(result):
    """Collect the reported numbers of one sealed trial."""
    folder = Path(result["directory"])
    last_epoch = read_json(folder / "history.json")["epochs"][-1]
    return {
        "trainable_parameters": result["parameter_counts"]["trainable"],
        "total_parameters": result["parameter_counts"]["total"],
        "epochs_run": result["epochs_completed"],
        "final_amp_scale": last_epoch["amp_scale_after_epoch"],
        "best_checkpoint_sha256": result["best_checkpoint"]["checkpoint"]["sha256"],
        "latest_checkpoint_sha256": result["latest_checkpoint"]["checkpoint"]["sha256"],
        "best_weights_sha256": read_json(folder / "completion.json")["files"]["best_model_state.pt"]["sha256"],
        **{name: result[name] for name in (
            "best_epoch", "stop_reason", "val_accuracy", "val_macro_f1", "training_seconds", "peak_allocated_bytes",
            "peak_reserved_bytes", "attempted_steps", "successful_steps", "amp_skipped_steps", "training_precision",
            "completion_sha256")},
    }


def initial_row(result, selection):
    """Row of trial 0, the initial trial. It is read from its sealed result and never retrained.

    The hash of its completion record must equal the registered hash. Otherwise the search stops.
    """
    registered = selection["initial_trial"]
    marker = Path(result["directory"]) / "completion.json"
    if sha256_file(marker) != registered["completion_sha256"]:
        raise ValueError(f"The completion hash of trial 0 ({registered['trial_id']}) does not match the registered hash")
    configuration = result["identity"]["configuration"]
    model = result["identity"]["experiment_protocol"]["model"]
    settings = registered["settings"]
    if (result["trial_id"] != registered["trial_id"]
            or any(configuration[name] != settings[name]
                   for name in ("learning_rate", "weight_decay", "effective_batch_size"))
            or model["configuration"]["head_dropout"] != settings["dropout"]
            or round(result["val_accuracy"], 6) != registered["val_accuracy_rounded"]):
        raise ValueError("The sealed result of trial 0 does not match its registered settings")
    row = dict.fromkeys(TRIAL_COLUMNS)
    row.update(trial_index=0, trial_id=registered["trial_id"], candidate=registered["label"], status="completed",
               **settings, **_completed_values(result))
    return row


def search_rows(trials, statuses, plan_sha256, initial):
    """Trial 0 first, then one row per planned trial. Missing and failed trials stay visible."""
    rows = [dict(initial)]
    for trial in trials:
        state = statuses[trial.id]
        row = dict.fromkeys(TRIAL_COLUMNS)
        row.update(trial_index=trial.index, trial_id=trial.id, candidate="search trial", status=state["status"],
                   **trial.settings())
        if state["status"] == "completed":
            protocol = state["result"]["identity"]["experiment_protocol"]
            if protocol["trial"] != asdict(trial) or protocol["plan_sha256"] != plan_sha256:
                raise ValueError(f"The sealed result of {trial.id} does not match the pre-registered plan")
            row.update(_completed_values(state["result"]))
        elif state["status"] == "failed":
            failure = state["latest_recorded_failure"]
            row.update(error_type=failure["error_type"], error_text=failure["reason"])
        rows.append(row)
    ranked = sorted((row for row in rows if row["status"] == "completed"), key=ranking_key)
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return rows


def _outcome(best, final):
    """Say in words whether tuning improved on the original setting."""
    if best["trial_index"] != 0:
        return f"Search trial {best['trial_index']} beat the initial trial on VAL."
    if final:
        return "The original setting was kept. Tuning did not beat it."
    return "The original setting is kept so far. No completed search trial has beaten it yet."


def chosen_setting(rows, selection, plan_sha256):
    """Describe the best of the 21 candidates. It is final only when no planned trial is still open."""
    best = choose_best(rows)
    searched = [row for row in rows if row["trial_index"] != 0]
    initial = next(row for row in rows if row["trial_index"] == 0)
    counts = {name: sum(row["status"] == name for row in searched)
              for name in ("completed", "failed", "incomplete", "missing")}
    final = not counts["missing"] + counts["incomplete"]
    return {
        "schema": 1, "choice": "final" if final else "provisional", "outcome": _outcome(best, final),
        "original_setting_kept": best is initial, "candidate": best["candidate"],
        "initial_trial": {name: initial[name] for name in ("trial_id", "val_accuracy", "val_macro_f1",
                                                           "completion_sha256")},
        "candidates": len(rows), "searched_trial_status_counts": counts,
        "selection_rule": selection["selection_rule"], "tie_note": selection["tie_note"], "selection_split": "val",
        "plan_sha256": plan_sha256, "selection_sha256": fingerprint(selection),
        "trial_id": best["trial_id"], "trial_index": best["trial_index"],
        "settings": {name: best[name] for name in TUNED},
        **{name: best[name] for name in (
            "val_accuracy", "val_macro_f1", "best_epoch", "epochs_run", "trainable_parameters", "total_parameters",
            "training_seconds", "best_checkpoint_sha256", "best_weights_sha256", "completion_sha256")},
        "test_accuracy": None, "test_macro_f1": None, "test_note": TEST_NOTE,
    }


def table_2_4(rows):
    """Rows for the course's Table 2.4. The TEST cells stay empty until the final evaluation."""
    best = choose_best(rows)
    table = []
    for row in rows:
        table.append({
            "Trial": row["candidate"] if row["trial_index"] == 0 else row["trial_index"],
            "Learning rate": row["learning_rate"], "Weight decay": row["weight_decay"],
            "Effective batch size": row["effective_batch_size"], "Dropout": row["dropout"],
            "Unfrozen blocks": row["unfrozen_blocks"], "Label smoothing": row["label_smoothing"],
            "Status": row["status"], "VAL accuracy": row["val_accuracy"], "VAL macro-F1": row["val_macro_f1"],
            "Chosen setting": "yes" if row is best else "",
            f"TEST accuracy ({TEST_NOTE})": None, f"TEST macro-F1 ({TEST_NOTE})": None,
        })
    return table


def publish_summary(root, trials, statuses, config, selection, initial_result, plan_sha256, *, figures=False):
    """Write a new sealed summary folder from saved results. Earlier summaries are kept unchanged."""
    rows = search_rows(trials, statuses, plan_sha256, initial_row(initial_result, selection))
    chosen = chosen_setting(rows, selection, plan_sha256)
    folders = {initial_result["trial_id"]: Path(initial_result["directory"])}
    folders.update({trial.id: Path(statuses[trial.id]["result"]["directory"]) for trial in trials
                    if statuses[trial.id]["status"] == "completed"})
    directory = root / "summaries" / f"summary-{uuid4().hex}"
    if directory.resolve() != directory:
        raise ValueError("Use a direct summary output directory")
    directory.mkdir(parents=True)
    write_csv(directory / "search_trials.csv", rows)
    write_csv(directory / "table_2_4.csv", table_2_4(rows))
    write_json(directory / "chosen_setting.json", chosen)
    best = folders[chosen["trial_id"]]
    copy_new(best / "confusion_matrix.json", directory / "chosen_confusion_matrix.json")
    copy_new(best / "per_class.csv", directory / "chosen_per_class.csv")
    if figures:
        from .search_figures import save_search_figures

        histories = {trial_id: read_json(folder / "history.json")["epochs"] for trial_id, folder in folders.items()}
        save_search_figures(directory, rows, histories, read_json(best / "confusion_matrix.json"), config)
    files = {path.name: record(path) for path in sorted(directory.iterdir())}
    publish_json(directory / "completion.json", {"schema": 1, "plan_sha256": plan_sha256,
                                                 "selection_sha256": fingerprint(selection), "files": files})
    return directory


def verify_summary(directory):
    """Recompute every hash in a sealed summary folder."""
    marker = read_json(directory / "completion.json")
    files = {path.name: record(path) for path in directory.iterdir() if path.name != "completion.json"}
    if files != marker["files"]:
        raise ValueError(f"The sealed summary changed: {directory}")
    return marker
