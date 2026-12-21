"""U-Net shapes and parameter counts, metrics on hand-computed examples, selection rules and the plan hash."""

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import torch

from milestone2.segmentation_config import (CONFIG_PATH, PLAN_PATH, PLAN_SHA256, check_plan, choose_best, load_config,
                                            load_plan, make_plan, selection_state, write_plan)
from milestone2.segmentation_metrics import confusion_matrix, normalized_rows, segmentation_scores
from milestone2.segmentation_models import (ENCODER_ENUM, architecture_description, block_shapes, build_unet,
                                            checkpoint_estimate, encoder_weight_source, parameter_report)
from milestone2.training_config import fingerprint

from segmentation_synthetic import SOURCE


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_unet()

    def test_output_is_three_logits_per_pixel(self):
        shapes = block_shapes(self.model)
        self.assertEqual(shapes["input"], [3, 256, 256])
        self.assertEqual(shapes["output"], [3, 256, 256])
        self.assertEqual(shapes["encoder.layer4"], [512, 8, 8])
        self.assertEqual(shapes["decoder.4"], [16, 256, 256])

    def test_parameter_counts_add_up_and_everything_is_trained(self):
        counts = parameter_report(self.model)
        self.assertEqual(counts["total"], counts["pretrained"] + counts["new"])
        self.assertEqual(counts["total"], sum(row["parameters"] for row in counts["blocks"]))
        self.assertEqual((counts["total"], counts["pretrained"], counts["new"]), (24_436_275, 21_284_672, 3_151_603))
        self.assertEqual(counts["trainable"], counts["total"])
        self.assertEqual(counts["frozen"], 0)
        # The pretrained part is torchvision's resnet34 without its 1000-class layer (512 * 1000 + 1000).
        from torchvision.models import resnet34
        self.assertEqual(counts["pretrained"], sum(p.numel() for p in resnet34().parameters()) - 513_000)
        origins = {row["block"]: row["origin"] for row in counts["blocks"]}
        self.assertEqual(origins["encoder.layer4"], "pretrained (ImageNet)")
        self.assertEqual(origins["decoder.0"], "new")
        self.assertEqual(origins["head"], "new")
        text = architecture_description(self.model)
        self.assertIn("24,436,275", text)
        self.assertIn("skip S1", text)
        self.assertEqual(checkpoint_estimate(self.model)["adamw_state_bytes"], 8 * counts["total"])

    def test_forward_and_backward_on_cpu(self):
        model = build_unet()
        model.train()
        images = torch.randn(2, 3, 256, 256)
        targets = torch.randint(0, 3, (2, 256, 256))
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 3, 256, 256))
        loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        self.assertTrue(math.isfinite(loss.item()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_same_seed_gives_the_same_initial_weights(self):
        other = build_unet()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(self.model.state_dict().values(),
                                                              other.state_dict().values())))
        self.assertEqual(self.model.engine_identity, other.engine_identity)

    def test_weights_identity_comes_from_the_installed_torchvision(self):
        source = encoder_weight_source()
        self.assertEqual(source.enum, ENCODER_ENUM)
        self.assertTrue(source.url.startswith("https://download.pytorch.org/models/resnet34-"))
        self.assertRegex(source.digest_prefix, r"^[0-9a-f]{8}$")
        self.assertIn(source.digest_prefix, source.filename)
        with self.assertRaises(ValueError):
            build_unet(weights=ENCODER_ENUM)  # A pretrained build needs a verified file.
        with self.assertRaises(ValueError):
            build_unet(weights="ResNet34_Weights.DEFAULT", verified_weight=None)
        self.assertFalse(self.model.provenance["pretrained_loaded"])


class MetricTests(unittest.TestCase):
    def test_hand_computed_example(self):
        target = torch.tensor([[0, 0, 1, 1], [2, 2, 1, 1]])
        predicted = torch.tensor([[0, 1, 1, 1], [2, 0, 1, 2]])
        matrix = confusion_matrix(predicted, target)
        # Rows are true classes: pet 2 pixels (1 right), background 4 (3 right), border 2 (1 right).
        self.assertEqual(matrix.tolist(), [[1, 1, 0], [0, 3, 1], [1, 0, 1]])
        scores = segmentation_scores(matrix)
        # pet: TP 1, FN 1, FP 1 -> 1/3. background: TP 3, FN 1, FP 1 -> 3/5. border: TP 1, FN 1, FP 1 -> 1/3.
        for value, expected in zip(scores["per_class_iou"], (1 / 3, 3 / 5, 1 / 3)):
            self.assertAlmostEqual(value, expected)
        self.assertAlmostEqual(scores["mean_iou"], (1 / 3 + 3 / 5 + 1 / 3) / 3)
        self.assertAlmostEqual(scores["pixel_accuracy"], 5 / 8)
        self.assertEqual(scores["pixels"], 8)

    def test_perfect_and_completely_wrong_predictions(self):
        target = torch.tensor([[0, 1, 2], [2, 1, 0]])
        perfect = segmentation_scores(confusion_matrix(target, target))
        self.assertEqual((perfect["per_class_iou"], perfect["mean_iou"], perfect["pixel_accuracy"]),
                         ([1.0, 1.0, 1.0], 1.0, 1.0))
        wrong = segmentation_scores(confusion_matrix((target + 1) % 3, target))
        self.assertEqual((wrong["per_class_iou"], wrong["mean_iou"], wrong["pixel_accuracy"]), ([0.0, 0.0, 0.0], 0.0, 0.0))

    def test_a_class_that_never_appears_is_undefined_and_left_out_of_the_mean(self):
        target = torch.tensor([[0, 0, 1, 1]])
        scores = segmentation_scores(confusion_matrix(torch.tensor([[0, 1, 1, 1]]), target))
        self.assertIsNone(scores["per_class_iou"][2])  # Border: not in the truth and never predicted.
        self.assertEqual(scores["defined_classes"], 2)
        self.assertAlmostEqual(scores["mean_iou"], (1 / 2 + 2 / 3) / 2)
        # Predicted but absent from the ground truth: IoU is 0, not undefined.
        scores = segmentation_scores(confusion_matrix(torch.tensor([[2, 0, 1, 1]]), target))
        self.assertEqual(scores["per_class_iou"][2], 0.0)
        self.assertEqual(scores["defined_classes"], 3)
        empty = segmentation_scores([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual((empty["mean_iou"], empty["pixel_accuracy"]), (None, None))
        json.dumps(scores, allow_nan=False)  # Undefined values are stored as null, so JSON stays valid.

    def test_accumulating_batches_equals_one_big_batch(self):
        generator = torch.Generator().manual_seed(1)
        target = torch.randint(0, 3, (4, 8, 8), generator=generator)
        predicted = torch.randint(0, 3, (4, 8, 8), generator=generator)
        total = confusion_matrix(predicted[:2], target[:2]) + confusion_matrix(predicted[2:], target[2:])
        self.assertTrue(torch.equal(total, confusion_matrix(predicted, target)))
        self.assertEqual(int(total.sum()), 4 * 8 * 8)
        rows = normalized_rows(total.tolist())
        self.assertTrue(all(abs(sum(row) - 1) < 1e-12 for row in rows))

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            confusion_matrix(torch.tensor([0, 3]), torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            confusion_matrix(torch.tensor([0]), torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            segmentation_scores([[1, 2], [3]])


def epoch(number, mean_iou, pixel_accuracy):
    return {"epoch": number, "validation": {"mean_iou": mean_iou, "pixel_accuracy": pixel_accuracy}}


class SelectionTests(unittest.TestCase):
    def test_best_epoch_uses_mean_iou_then_pixel_accuracy_then_the_earlier_epoch(self):
        history = [epoch(1, 0.70, 0.90), epoch(2, 0.75, 0.91), epoch(3, 0.75, 0.92), epoch(4, 0.75, 0.92)]
        state = selection_state(history, patience=5, max_epochs=25)
        self.assertEqual(state["best"]["epoch"], 3)  # Same IoU as epoch 2 but better accuracy; epoch 4 is a tie.
        self.assertEqual(state["epochs_without_improvement"], 1)
        self.assertIsNone(state["stop_reason"])

    def test_early_stopping_after_five_epochs_without_improvement(self):
        history = [epoch(1, 0.8, 0.9)] + [epoch(n, 0.7, 0.95) for n in range(2, 7)]
        self.assertEqual(selection_state(history, 5, 25)["stop_reason"], "patience")
        self.assertIsNone(selection_state(history[:-1], 5, 25)["stop_reason"])
        with self.assertRaisesRegex(ValueError, "beyond"):
            selection_state(history + [epoch(7, 0.9, 0.9)], 5, 25)
        full = [epoch(n, 0.5 + n / 100, 0.9) for n in range(1, 26)]
        self.assertEqual(selection_state(full, 5, 25)["stop_reason"], "max_epochs")
        with self.assertRaises(ValueError):
            selection_state([epoch(2, 0.5, 0.5)], 5, 25)  # Epochs must start at 1.

    def test_chosen_trial_uses_mean_iou_then_pixel_accuracy_then_the_lower_index(self):
        def row(index, mean_iou, accuracy, status="completed"):
            return {"trial_index": index, "status": status, "val_mean_iou": mean_iou, "val_pixel_accuracy": accuracy}

        self.assertEqual(choose_best([row(1, 0.80, 0.90), row(2, 0.82, 0.88), row(3, 0.81, 0.95)])["trial_index"], 2)
        self.assertEqual(choose_best([row(1, 0.82, 0.90), row(2, 0.82, 0.91), row(3, 0.82, 0.91)])["trial_index"], 2)
        self.assertEqual(choose_best([row(3, 0.82, 0.91), row(2, 0.82, 0.91)])["trial_index"], 2)
        self.assertEqual(choose_best([row(1, None, None, "failed"), row(2, 0.5, 0.6)])["trial_index"], 2)
        self.assertIsNone(choose_best([row(1, None, None, "missing")]))


class PlanTests(unittest.TestCase):
    def test_plan_hash_is_deterministic_and_registered(self):
        config, trials = load_plan(SOURCE)
        self.assertEqual(make_plan(config)["plan_sha256"], PLAN_SHA256)
        self.assertEqual(make_plan(deepcopy(config)), make_plan(config))
        self.assertEqual(config["plan_sha256"], PLAN_SHA256)
        self.assertEqual([(t.id, t.learning_rate) for t in trials],
                         [("seg-lr1e-4", 0.0001), ("seg-lr3e-4", 0.0003), ("seg-lr1e-3", 0.001)])
        self.assertEqual([t.index for t in trials], [1, 2, 3])

    def test_any_change_to_the_plan_or_the_configuration_is_rejected(self):
        config = load_config(SOURCE)
        plan = json.loads((SOURCE / PLAN_PATH).read_text(encoding="utf-8"))
        changed = deepcopy(plan)
        changed["trials"][0]["learning_rate"] = 0.0002
        with self.assertRaisesRegex(ValueError, "differs from the pre-registered"):
            check_plan(changed, config)
        changed["plan_sha256"] = make_plan({**config, "trials": changed["trials"]})["plan_sha256"]
        with self.assertRaises(ValueError):
            check_plan(changed, config)
        other = deepcopy(config)
        other["training"]["max_epochs"] = 30
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            check_plan(plan, other)
        self.assertEqual(fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"}), PLAN_SHA256)

    def test_registered_files_are_never_replaced_and_decisions_are_checked(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in (CONFIG_PATH, PLAN_PATH, "configs/milestone2/phase1b.json"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(SOURCE / name, root / name)
            before = (root / PLAN_PATH).read_bytes()
            with self.assertRaises(FileExistsError):
                write_plan(root)
            self.assertEqual((root / PLAN_PATH).read_bytes(), before)
            config = json.loads((root / CONFIG_PATH).read_text(encoding="utf-8"))
            for path, value in ((("loss", "class_weights"), [1, 2, 3]), (("training", "batch_size"), 32),
                                (("preprocessing", "mask_interpolation"), "bilinear")):
                broken = deepcopy(config)
                broken[path[0]][path[1]] = value
                (root / CONFIG_PATH).write_text(json.dumps(broken), encoding="utf-8")
                with self.subTest(change=path), self.assertRaises(ValueError):
                    load_config(root)


if __name__ == "__main__":
    unittest.main()
