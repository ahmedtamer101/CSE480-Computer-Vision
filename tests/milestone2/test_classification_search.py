"""Plan, selection rule, tables and figures of the random search. PyTorch is not needed here."""

from copy import deepcopy
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from milestone2 import classification_search as search
from milestone2.classification_search import (PLAN_SHA256, SEARCH_PLAN, SELECTION_SHA256, TUNED, SearchTrial,
                                              check_plan, check_selection, choose_best, in_range, load_plan, load_search_config,
                                              load_selection, make_plan, sample_trials, training_config, write_plan)
from milestone2.experiment_protocol import AMP, load_trials
from milestone2.experiment_results import write_csv
from milestone2.files import read_json, sha256_file, write_json
from milestone2.search_figures import plot_all_trials, plot_hyperparameters, plot_trial_table, save_search_figures
from milestone2.search_results import (TEST_NOTE, TRIAL_COLUMNS, chosen_setting, initial_row, publish_summary,
                                       search_rows, table_2_4, verify_summary)
from milestone2.training_config import TrainingConfig, fingerprint


SOURCE = Path(__file__).resolve().parents[2]


def synthetic_rows(trials, scores, initial=(0.5, 0.5)):
    """Trial 0 and the searched trials with invented scores. Trials without a score count as missing."""
    registered = load_selection(SOURCE)["initial_trial"]
    first = {**dict.fromkeys(TRIAL_COLUMNS), "trial_index": 0, "trial_id": registered["trial_id"],
             "candidate": registered["label"], "status": "completed", **registered["settings"],
             "val_accuracy": initial[0], "val_macro_f1": initial[1], "best_epoch": 3}
    rows = search_rows(trials, {trial.id: {"status": "missing"} for trial in trials}, PLAN_SHA256, first)
    for row, score in zip(rows[1:], scores):
        if score is not None:
            row.update(status="completed", val_accuracy=score[0], val_macro_f1=score[1], best_epoch=3)
    return rows


def synthetic_history(accuracy, epochs=8):
    return [{"epoch": epoch, "train": {"loss": 2 / epoch, "accuracy": 1 - 0.4 / epoch},
             "validation": {"loss": 1.5 / epoch, "accuracy": accuracy - 0.1 / epoch, "macro_f1": 0.9},
             "amp_scale_after_epoch": 1.0} for epoch in range(1, epochs + 1)]


def synthetic_confusion():
    matrix = [[18 if i == j else 1 if j == (i + 1) % 37 else 0 for j in range(37)] for i in range(37)]
    return {"class_names": [f"breed_{index}" for index in range(37)], "matrix": matrix}


def synthetic_result(folder, trial_id, accuracy, macro_f1, settings, protocol):
    """A small saved result folder with the fields that the summary reads."""
    folder.mkdir(parents=True)
    write_json(folder / "history.json", {"epochs": synthetic_history(accuracy)})
    write_json(folder / "confusion_matrix.json", synthetic_confusion())
    write_csv(folder / "per_class.csv", [{"breed": "breed_0", "f1": 0.9}])
    write_json(folder / "completion.json", {"trial_id": trial_id, "files": {"best_model_state.pt": {"sha256": "0" * 64}}})
    configuration = {name: settings[name] for name in ("learning_rate", "weight_decay", "effective_batch_size")}
    model = {"configuration": {"head_dropout": settings["dropout"]}}
    return {
        "trial_id": trial_id, "directory": str(folder), "val_accuracy": accuracy, "val_macro_f1": macro_f1,
        "identity": {"configuration": configuration, "experiment_protocol": {"model": model, **protocol}},
        "parameter_counts": {"trainable": 7_117_861, "total": 85_827_109}, "epochs_completed": 8, "best_epoch": 4,
        "stop_reason": "patience", "training_seconds": 1.0, "peak_allocated_bytes": 1, "peak_reserved_bytes": 1,
        "attempted_steps": 8, "successful_steps": 8, "amp_skipped_steps": 0, "training_precision": "fp16",
        "best_checkpoint": {"checkpoint": {"sha256": "1" * 64}}, "latest_checkpoint": {"checkpoint": {"sha256": "2" * 64}},
        "completion_sha256": sha256_file(folder / "completion.json"),
    }


def synthetic_initial(folder, accuracy=703 / 736, macro_f1=0.955914):
    """A saved result for trial 0 and a matching selection configuration with its own hash."""
    selection = deepcopy(load_selection(SOURCE))
    registered = selection["initial_trial"]
    result = synthetic_result(folder / "initial", registered["trial_id"], accuracy, macro_f1, registered["settings"], {})
    registered["completion_sha256"] = result["completion_sha256"]
    registered["val_accuracy_rounded"] = round(accuracy, 6)
    return result, selection


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.config, self.trials = load_plan(SOURCE)

    def test_same_seed_gives_the_same_plan_and_another_seed_differs(self):
        self.assertEqual(make_plan(self.config), make_plan(self.config))
        self.assertEqual(sample_trials(self.config), self.trials)
        self.assertNotEqual(make_plan(self.config, seed=43)["plan_sha256"], PLAN_SHA256)
        self.assertNotEqual(sample_trials(self.config, seed=43), self.trials)

    def test_saved_plan_is_exactly_what_the_sampler_draws(self):
        self.assertEqual(read_json(SOURCE / SEARCH_PLAN), make_plan(self.config))
        self.assertEqual(make_plan(self.config)["plan_sha256"], PLAN_SHA256)

    def test_twenty_unique_trials_inside_the_declared_ranges(self):
        self.assertEqual(len(self.trials), 20)
        self.assertLessEqual(len(self.trials), 30)
        self.assertEqual(len({tuple(trial.settings().values()) for trial in self.trials}), 20)
        self.assertEqual([trial.index for trial in self.trials], list(range(1, 21)))
        self.assertTrue(all(in_range(self.config, trial) for trial in self.trials))
        self.assertFalse(in_range(self.config, replace(self.trials[0], learning_rate=0.1)))
        self.assertFalse(in_range(self.config, replace(self.trials[0], dropout=0.4)))

    def test_exactly_six_tuned_hyperparameters(self):
        self.assertEqual(len(TUNED), 6)
        self.assertEqual(tuple(self.config["search_space"]), TUNED)
        for name in TUNED:
            self.assertGreater(len({getattr(trial, name) for trial in self.trials}), 1, name)

    def test_exact_duplicates_are_drawn_again(self):
        config = deepcopy(self.config)
        for name in TUNED:
            config["search_space"][name] = {"kind": "choice", "values": [1]}
        config["search_space"]["dropout"]["values"] = [0.1, 0.2, 0.3]
        config["trial_count"] = 3
        self.assertEqual({trial.dropout for trial in sample_trials(config)}, {0.1, 0.2, 0.3})

    def test_any_changed_value_changes_the_hash_and_is_detected(self):
        plan = read_json(SOURCE / SEARCH_PLAN)
        for name in TUNED:
            changed = deepcopy(plan)
            changed["trials"][4][name] = changed["trials"][4][name] * 2 + 1
            with self.assertRaisesRegex(ValueError, "pre-registered"):
                check_plan(changed, self.config, PLAN_SHA256)
            body = {key: value for key, value in changed.items() if key != "plan_sha256"}
            changed["plan_sha256"] = search.fingerprint(body)  # A recomputed hash is detected as well.
            self.assertNotEqual(changed["plan_sha256"], PLAN_SHA256)
            with self.assertRaisesRegex(ValueError, "pre-registered"):
                check_plan(changed, self.config, PLAN_SHA256)
        config = deepcopy(self.config)
        config["search_space"]["learning_rate"]["high"] = 0.001
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            check_plan(plan, config, PLAN_SHA256)

    def test_existing_plan_file_is_never_replaced(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / SEARCH_PLAN
            target.parent.mkdir(parents=True)
            (Path(folder) / search.SEARCH_CONFIG).write_bytes((SOURCE / search.SEARCH_CONFIG).read_bytes())
            self.assertEqual(write_plan(folder)["plan_sha256"], PLAN_SHA256)
            with self.assertRaises(FileExistsError):
                write_plan(folder)

    def test_fixed_protocol_and_amp_match_the_six_initial_trials(self):
        self.assertEqual(self.config["amp_grad_scaler"], AMP)
        self.assertEqual(AMP["init_scale"], 1.0)
        base = TrainingConfig.load(SOURCE)
        for trial in self.trials:
            config = training_config(trial)
            self.assertEqual(replace(config, learning_rate=base.learning_rate, weight_decay=base.weight_decay,
                                     effective_batch_size=base.effective_batch_size), base)
            self.assertEqual(config.physical_batch_size, 16)
            self.assertEqual(config.learning_rate, trial.learning_rate)  # Never rescaled for batch 32.
        self.assertFalse({trial.id for trial in self.trials} & {trial.id for trial in load_trials(SOURCE)})

    def test_configuration_rejects_a_changed_protocol(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / search.SEARCH_CONFIG
            path.parent.mkdir(parents=True)
            for section, name, value in (("amp_grad_scaler", "init_scale", 65536.0),
                                         ("fixed_protocol", "max_epochs", 30)):
                changed = deepcopy(self.config)
                changed[section][name] = value
                path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "fixed protocol"):
                    load_search_config(folder)
            changed = {**self.config, "selection_split": "test"}
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(PermissionError):
                load_search_config(folder)


class SelectionConfigurationTests(unittest.TestCase):
    def test_plan_is_unchanged_and_trial_0_makes_21_candidates(self):
        self.assertEqual(PLAN_SHA256, "4cf4c203c416262ea0329595f6e81fa54d0c503322d1ff466a634c23bd9fdca7")
        selection = load_selection(SOURCE)
        self.assertEqual(fingerprint(selection), SELECTION_SHA256)
        self.assertEqual(selection["plan_sha256"], PLAN_SHA256)
        self.assertEqual((selection["searched_trials"], selection["total_candidates"]), (20, 21))
        self.assertLessEqual(selection["total_candidates"], 30)
        initial = selection["initial_trial"]
        self.assertEqual(initial["label"], "trial 0 (initial trial, not part of the 20 searched trials)")
        self.assertEqual(initial["completion_sha256"], "a3428d5491db62fd70e6416bea130ddc739d3f64f47f6e1c31a577e22f7248a8")
        self.assertIs(initial["retrained"], False)
        config, trials = load_plan(SOURCE)
        self.assertNotIn(initial["trial_id"], [trial.id for trial in trials])
        self.assertTrue(in_range(config, SearchTrial(0, **initial["settings"])))

    def test_any_change_to_the_selection_is_detected(self):
        for name, value in (("selection_split", "test"), ("total_candidates", 20), ("tie_note", "")):
            with self.assertRaisesRegex(ValueError, "selection configuration differs"):
                check_selection({**load_selection(SOURCE), name: value}, SELECTION_SHA256)
        for name, value in (("selection_split", "test"), ("plan_sha256", "0" * 64), ("total_candidates", 31)):
            changed = {**load_selection(SOURCE), name: value}
            with self.assertRaises(ValueError):
                check_selection(changed, fingerprint(changed))


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.config, self.trials = load_plan(SOURCE)
        self.selection = load_selection(SOURCE)

    def best(self, *scores, **options):
        return choose_best(synthetic_rows(self.trials, scores, **options))

    def chosen(self, *scores, **options):
        rows = synthetic_rows(self.trials, scores, **options)
        for row in rows:
            if row["status"] == "missing":
                row["status"] = "failed"
        return chosen_setting(rows, self.selection, PLAN_SHA256)

    def test_trial_0_wins_exact_ties(self):
        initial = (0.955163, 0.955914)
        self.assertEqual(self.best(initial, initial, initial=initial)["trial_index"], 0)
        self.assertEqual(self.best((0.955163, 0.955), initial=initial)["trial_index"], 0)
        chosen = self.chosen(initial, (0.95, 0.99), initial=initial)
        self.assertEqual(chosen["choice"], "final")
        self.assertEqual((chosen["trial_index"], chosen["trial_id"]), (0, "vit-b16-lr1e-4"))
        self.assertIs(chosen["original_setting_kept"], True)
        self.assertEqual(chosen["outcome"], "The original setting was kept. Tuning did not beat it.")
        self.assertEqual(chosen["settings"], self.selection["initial_trial"]["settings"])

    def test_a_better_search_trial_replaces_trial_0(self):
        initial = (0.955163, 0.955914)
        for better in ((0.956522, 0.90), (0.955163, 0.955915)):  # Higher accuracy, or equal accuracy and higher F1.
            chosen = self.chosen((0.95, 0.95), better, initial=initial)
            self.assertEqual(chosen["trial_index"], 2)
            self.assertIs(chosen["original_setting_kept"], False)
            self.assertEqual(chosen["outcome"], "Search trial 2 beat the initial trial on VAL.")
            self.assertEqual(chosen["initial_trial"]["val_accuracy"], initial[0])

    def test_wrong_completion_hash_of_trial_0_stops_the_search(self):
        with TemporaryDirectory() as folder:
            result, selection = synthetic_initial(Path(folder))
            self.assertEqual(initial_row(result, selection)["trial_index"], 0)
            with self.assertRaisesRegex(ValueError, "completion hash of trial 0"):
                initial_row(result, self.selection)  # The registered hash belongs to the real Drive result.
            with (Path(result["directory"]) / "completion.json").open("a", encoding="utf-8") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "completion hash of trial 0"):
                initial_row(result, selection)

    def test_different_settings_of_trial_0_are_rejected(self):
        with TemporaryDirectory() as folder:
            result, selection = synthetic_initial(Path(folder))
            changed = {**result, "identity": deepcopy(result["identity"])}
            changed["identity"]["configuration"]["learning_rate"] = 0.0003
            for wrong in (changed, {**result, "trial_id": "vit-b16-lr3e-4"}, {**result, "val_accuracy": 0.99}):
                with self.assertRaisesRegex(ValueError, "registered settings"):
                    initial_row(wrong, selection)

    def test_summary_files_when_trial_0_or_a_search_trial_wins(self):
        for accuracy, winner in ((0.94, "vit-b16-lr1e-4"), (0.97, "search-01")):
            with self.subTest(winner), TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                initial, selection = synthetic_initial(root)
                first = self.trials[0]
                result = synthetic_result(root / "result", first.id, accuracy, accuracy, first.settings(),
                                          {"trial": asdict(first), "plan_sha256": PLAN_SHA256})
                statuses = {trial.id: {"status": "missing"} for trial in self.trials}
                statuses[first.id] = {"status": "completed", "result": result}
                folder = publish_summary(root, self.trials, statuses, self.config, selection, initial, PLAN_SHA256,
                                         figures=True)
                verify_summary(folder)
                chosen = read_json(folder / "chosen_setting.json")
                self.assertEqual((chosen["trial_id"], chosen["candidates"]), (winner, 21))
                self.assertEqual(len(list(folder.glob("*.png"))), 6)
                with (folder / "search_trials.csv").open(encoding="utf-8", newline="") as stream:
                    saved = list(csv.DictReader(stream))
                self.assertEqual(len(saved), 21)
                self.assertEqual(saved[0]["candidate"], selection["initial_trial"]["label"])

    def test_accuracy_then_macro_f1_then_lower_index(self):
        self.assertEqual(self.best((0.90, 0.99), (0.95, 0.80))["trial_index"], 2)
        self.assertEqual(self.best((0.95, 0.94), (0.95, 0.95), (0.94, 0.99))["trial_index"], 2)
        self.assertEqual(self.best(None, (0.95, 0.95), (0.95, 0.95))["trial_index"], 2)
        self.assertEqual(self.best()["trial_index"], 0)  # Only trial 0 is completed.

    def test_failed_and_missing_trials_stay_in_the_table(self):
        statuses = {trial.id: {"status": "missing"} for trial in self.trials}
        statuses["search-02"] = {"status": "failed", "latest_recorded_failure": {
            "error_type": "OutOfMemoryError", "reason": "CUDA out of memory"}}
        rows = search_rows(self.trials, statuses, PLAN_SHA256, synthetic_rows(self.trials, [])[0])
        self.assertEqual(len(rows), 21)
        self.assertEqual(rows[2]["error_text"], "CUDA out of memory")
        self.assertEqual(tuple(rows[0]), TRIAL_COLUMNS)

    def test_choice_is_final_only_when_no_trial_is_open(self):
        rows = synthetic_rows(self.trials, [(0.9, 0.9)] * 19)
        self.assertEqual(chosen_setting(rows, self.selection, PLAN_SHA256)["choice"], "provisional")
        rows[20]["status"] = "failed"
        chosen = chosen_setting(rows, self.selection, PLAN_SHA256)
        self.assertEqual(chosen["choice"], "final")
        self.assertEqual(chosen["trial_id"], "search-01")
        self.assertIsNone(chosen["test_accuracy"])
        self.assertEqual(chosen["test_note"], TEST_NOTE)

    def test_table_2_4_leaves_test_cells_empty(self):
        rows = synthetic_rows(self.trials, [(0.9, 0.9), (0.95, 0.95)])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "table.csv"
            write_csv(path, table_2_4(rows))
            with path.open(encoding="utf-8", newline="") as stream:
                saved = list(csv.DictReader(stream))
        self.assertEqual(len(saved), 21)
        self.assertEqual(saved[0]["Trial"], "trial 0 (initial trial, not part of the 20 searched trials)")
        test_columns = [name for name in saved[0] if name.startswith("TEST")]
        self.assertEqual(len(test_columns), 2)
        self.assertTrue(all(TEST_NOTE in name and row[name] == "" for row in saved for name in test_columns))
        self.assertEqual([row["Trial"] for row in saved if row["Chosen setting"] == "yes"], ["2"])


class FigureTests(unittest.TestCase):
    def test_all_figures_are_created_from_synthetic_records(self):
        config, trials = load_plan(SOURCE)
        numbers = random.Random(0)
        rows = synthetic_rows(trials, [(numbers.randint(690, 710) / 736, 0.94) for _ in range(19)],
                              initial=(703 / 736, 0.955914))
        rows[20].update(status="failed", error_text="synthetic failure")
        histories = {row["trial_id"]: synthetic_history(row["val_accuracy"]) for row in rows[:20]}
        with TemporaryDirectory() as folder:
            names = save_search_figures(Path(folder), rows, histories, synthetic_confusion(), config)
            self.assertEqual(len(names), 6)
            for name in names:
                self.assertTrue((Path(folder) / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            with self.assertRaises(FileExistsError):
                save_search_figures(Path(folder), rows, histories, synthetic_confusion(), config)

    def test_trial_0_is_marked_in_the_figures(self):
        import matplotlib.pyplot as plt

        config, trials = load_plan(SOURCE)
        for score in ((0.94, 0.94), (0.97, 0.97)):  # Trial 0 wins, then a search trial wins.
            rows = synthetic_rows(trials, [score], initial=(0.955, 0.955))
            histories = {row["trial_id"]: synthetic_history(row["val_accuracy"]) for row in rows[:2]}
            scatter, curves, table = plot_hyperparameters(rows, config), plot_all_trials(rows, histories), plot_trial_table(rows)
            labels = [text.get_text() for text in scatter.legends[0].get_texts()]
            self.assertTrue(any("initial trial" in label for label in labels), labels)
            labels = [text.get_text() for text in curves.axes[0].get_legend().get_texts()]
            self.assertTrue(any("initial trial" in label for label in labels), labels)
            self.assertEqual(table.axes[0].tables[0][1, 0].get_text().get_text(), "0 (initial)")
            plt.close("all")


class NotebookTests(unittest.TestCase):
    def test_notebook_compiles_and_is_safe_by_default(self):
        notebook = read_json(SOURCE / "notebooks/milestone2/CSE480_M2_Hyperparameter_Search.ipynb")
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for cell in cells:
            compile("".join(cell["source"]), cell["id"], "exec")
            self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
        text = "\n".join("".join(cell["source"]) for cell in cells)
        self.assertIn("AUTHORIZE_ACTUAL_TRAINING = False\n", text)
        self.assertNotIn("AUTHORIZE_ACTUAL_TRAINING = True", text)
        self.assertIn("authorize_actual_training=AUTHORIZE_ACTUAL_TRAINING", text)
        self.assertEqual(text.count("search.execute("), 1)


if __name__ == "__main__":
    unittest.main()
