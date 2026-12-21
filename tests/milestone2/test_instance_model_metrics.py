"""Mask R-CNN format and parameter counts, COCO AP on hand-computed cases, the pet IoU comparison, selection and the plan."""

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
from torchvision.ops.misc import FrozenBatchNorm2d

from milestone2.instance_config import (CONFIG_PATH, PLAN_PATH, PLAN_SHA256, check_plan, choose_best, learning_rate,
                                        load_config, load_plan, make_plan, selection_state, write_plan)
from milestone2.instance_data import mask_to_box
from milestone2.instance_metrics import (coco_average_precision, detection_records, encode_mask, ground_truth_record,
                                         instance_union_mask, pet_iou_comparison, resize_nearest)
from milestone2.instance_models import (COCO_CLASSES, architecture_description, build_maskrcnn, checkpoint_estimate,
                                        coco_weight_source, parameter_report)
from milestone2.training_config import fingerprint

from instance_synthetic import SOURCE, rectangle


CONFIG = load_config(SOURCE)


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_maskrcnn(min_size=128, max_size=213)

    def test_parameter_counts_add_up_and_everything_is_trained(self):
        counts = parameter_report(self.model)
        self.assertEqual(counts["total"], counts["pretrained"] + counts["new"])
        self.assertEqual(counts["total"], sum(row["parameters"] for row in counts["blocks"]))
        self.assertEqual((counts["total"], counts["pretrained"], counts["new"]), (43_922_395, 43_649_231, 273_164))
        self.assertEqual((counts["trainable"], counts["frozen"]), (counts["total"], 0))
        # New heads: box 1024 -> 2 scores and 2 x 4 offsets; mask 2x2 deconvolution 256 -> 256 and 1x1 conv to 2.
        box = (1024 * 2 + 2) + (1024 * 8 + 8)
        mask = (256 * 256 * 2 * 2 + 256) + (256 * 2 + 2)
        self.assertEqual(counts["new"], box + mask)
        # The pretrained part plus the original 91-class heads is the size of the official COCO model.
        old_heads = (1024 * 91 + 91) + (1024 * 364 + 364) + (256 * 256 * 4 + 256) + (256 * 91 + 91)
        self.assertEqual(counts["pretrained"] + old_heads, MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta["num_params"])
        origins = {row["block"]: row["origin"] for row in counts["blocks"]}
        self.assertEqual(origins["roi_heads.box_predictor"], "new")
        self.assertEqual(origins["roi_heads.mask_predictor"], "new")
        self.assertEqual(origins["backbone.body"], "pretrained (COCO)")
        self.assertEqual(checkpoint_estimate(self.model)["sgd_momentum_bytes"], 4 * counts["total"])
        text = architecture_description(self.model)
        self.assertIn("43,922,395", text)
        self.assertIn("Mask predictor (NEW)", text)

    def test_heads_have_two_classes_and_batchnorm_is_frozen_like_the_coco_model(self):
        self.assertEqual(self.model.roi_heads.box_predictor.cls_score.out_features, 2)
        self.assertEqual(self.model.roi_heads.box_predictor.bbox_pred.out_features, 8)
        self.assertEqual(self.model.roi_heads.mask_predictor.mask_fcn_logits.out_channels, 2)
        frozen = [module for module in self.model.modules() if isinstance(module, FrozenBatchNorm2d)]
        self.assertGreater(len(frozen), 50)
        self.assertTrue(all(module.eps == 0.0 for module in frozen))
        self.assertFalse(any(isinstance(module, torch.nn.BatchNorm2d) for module in self.model.modules()))
        self.assertEqual((self.model.transform.min_size, self.model.transform.max_size), ((128,), 213))

    def test_train_mode_returns_the_five_losses_and_gradients(self):
        model = build_maskrcnn(min_size=128, max_size=213)
        model.train()
        mask = rectangle(96, 128, (20, 70), (30, 100))
        target = {"boxes": torch.tensor([mask_to_box(mask)]), "labels": torch.tensor([1]),
                  "masks": torch.from_numpy(mask).unsqueeze(0)}
        losses = model([torch.rand(3, 96, 128)], [target])
        self.assertEqual(set(losses), {"loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness",
                                       "loss_rpn_box_reg"})
        total = sum(losses.values())
        self.assertTrue(math.isfinite(total.item()))
        total.backward()
        self.assertIsNotNone(model.roi_heads.mask_predictor.mask_fcn_logits.weight.grad)
        self.assertIsNotNone(model.backbone.body.conv1.weight.grad)  # The first layer is trained too.

    def test_eval_mode_returns_boxes_scores_labels_and_full_size_masks(self):
        self.model.eval()
        with torch.no_grad():
            outputs = self.model([torch.rand(3, 90, 120), torch.rand(3, 120, 80)])
        self.assertEqual(len(outputs), 2)
        for output, (height, width) in zip(outputs, ((90, 120), (120, 80))):
            self.assertEqual(set(output), {"boxes", "labels", "scores", "masks"})
            count = len(output["scores"])
            self.assertLessEqual(count, 100)
            self.assertEqual(tuple(output["boxes"].shape), (count, 4))
            self.assertEqual(tuple(output["masks"].shape), (count, 1, height, width))
            self.assertTrue(set(output["labels"].tolist()) <= {1})

    def test_same_seed_gives_the_same_new_heads_and_weights_come_from_the_installed_enum(self):
        other = build_maskrcnn(min_size=128, max_size=213)
        for name in ("roi_heads.box_predictor", "roi_heads.mask_predictor"):
            first, second = self.model.get_submodule(name).state_dict(), other.get_submodule(name).state_dict()
            self.assertTrue(all(torch.equal(first[key], second[key]) for key in first))
        self.assertEqual(self.model.engine_identity, other.engine_identity)
        source = coco_weight_source()
        self.assertEqual(source.enum, "MaskRCNN_ResNet50_FPN_Weights.COCO_V1")
        self.assertTrue(source.url.startswith("https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-"))
        self.assertRegex(source.digest_prefix, r"^[0-9a-f]{8}$")
        self.assertIn(source.digest_prefix, source.filename)
        self.assertEqual(COCO_CLASSES, len(MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]))
        self.assertIn("cat", MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"])  # Disclosed in the report.
        with self.assertRaises(ValueError):
            build_maskrcnn(min_size=128, max_size=213, weights="MaskRCNN_ResNet50_FPN_Weights.COCO_V1")
        self.assertFalse(self.model.provenance["pretrained_loaded"])


def image(image_id, mask):
    return ground_truth_record(image_id, mask, mask_to_box(mask))


def detection(image_id, mask, score):
    return detection_records(image_id, [mask_to_box(mask)], [score], [mask.astype(np.float32)])


class AveragePrecisionTests(unittest.TestCase):
    """Hand-computed cases through coco_average_precision, the function the Colab trials use."""

    truth = rectangle(40, 40, (0, 10), (0, 25))   # 10 x 25 = 250 pet pixels
    far = rectangle(40, 40, (30, 40), (30, 40))   # No overlap with the truth

    def test_a_perfect_prediction_has_ap_1(self):
        result = coco_average_precision([image(1, self.truth)], detection(1, self.truth, 0.9))
        for kind in ("box", "mask"):
            self.assertAlmostEqual(result[kind]["ap"], 1.0)
            self.assertAlmostEqual(result[kind]["ap50"], 1.0)

    def test_a_detection_without_overlap_has_ap_0(self):
        result = coco_average_precision([image(1, self.truth)], detection(1, self.far, 0.9))
        for kind in ("box", "mask"):
            self.assertEqual((result[kind]["ap"], result[kind]["ap50"]), (0.0, 0.0))

    def test_partial_overlap_counts_only_at_the_thresholds_it_passes(self):
        # Prediction: the left 18 of the 25 columns -> IoU = 180 / 250 = 0.72 for the mask and the box.
        # It is correct at the thresholds 0.50, 0.55, 0.60, 0.65, 0.70 (5 of 10) and wrong from 0.75 on.
        partial = rectangle(40, 40, (0, 10), (0, 18))
        result = coco_average_precision([image(1, self.truth)], detection(1, partial, 0.9))
        for kind in ("box", "mask"):
            self.assertAlmostEqual(result[kind]["ap50"], 1.0)
            self.assertAlmostEqual(result[kind]["ap"], 0.5)
            curve = result[kind]["ap_per_iou_threshold"]
            self.assertEqual([round(value) for value in curve.values()], [1] * 5 + [0] * 5)

    def test_a_false_positive_between_two_hits_lowers_the_precision(self):
        # Scores: hit (0.9), false positive (0.8), hit (0.7). Recall 0.5 at precision 1, recall 1 at precision 2/3.
        # COCO samples 101 recall points: 51 points (0 to 0.50) have precision 1, 50 points have 2/3.
        second = rectangle(40, 40, (20, 30), (10, 30))
        images = [image(1, self.truth), image(2, second)]
        detections = detection(1, self.truth, 0.9) + detection(1, self.far, 0.8) + detection(2, second, 0.7)
        result = coco_average_precision(images, detections)
        expected = (51 + 50 * 2 / 3) / 101
        for kind in ("box", "mask"):
            self.assertAlmostEqual(result[kind]["ap"], expected)
            self.assertAlmostEqual(result[kind]["ap50"], expected)
        self.assertEqual((result["detections"], result["images"]), (3, 2))

    def test_no_detection_gives_zero_and_invalid_inputs_are_rejected(self):
        result = coco_average_precision([image(1, self.truth)], [])
        self.assertEqual((result["box"]["ap"], result["mask"]["ap50"]), (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "positive"):
            coco_average_precision([image(0, self.truth)], [])  # pycocotools treats ID 0 as "no match".
        with self.assertRaisesRegex(ValueError, "unknown image"):
            coco_average_precision([image(1, self.truth)], detection(2, self.truth, 0.5))
        with self.assertRaises(ValueError):
            coco_average_precision([], [])
        json.dumps(coco_average_precision([image(1, self.truth)], detection(1, self.truth, 0.9)), allow_nan=False)

    def test_encoding_keeps_the_mask_and_mask_box_format(self):
        from pycocotools import mask as mask_utils

        rle = encode_mask(self.truth)
        decoded = mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})
        self.assertTrue(np.array_equal(decoded, self.truth))
        record = image(3, self.truth)
        self.assertEqual((record["bbox"], record["area"], record["height"]), ([0.0, 0.0, 25.0, 10.0], 250.0, 40))


class PetIouComparisonTests(unittest.TestCase):
    def test_hand_computed_comparison(self):
        truth = rectangle(4, 4, (0, 2), (0, 4))        # 8 pet pixels (top half)
        semantic = rectangle(4, 4, (0, 2), (0, 2))     # 4 correct, 4 missed -> IoU 4 / 8 = 0.5
        instance = rectangle(4, 4, (0, 3), (0, 4))     # 8 correct, 4 extra -> IoU 8 / 12
        second_truth = rectangle(4, 4, (2, 4), (2, 4))   # 4 pet pixels
        result = pet_iou_comparison(["a", "b"], [truth, second_truth], [semantic, second_truth],
                                    [instance, np.zeros((4, 4), dtype=bool)])
        first, second = result["per_image"]
        self.assertAlmostEqual(first["semantic_pet_iou"], 0.5)
        self.assertAlmostEqual(first["instance_pet_iou"], 8 / 12)
        self.assertEqual((second["semantic_pet_iou"], second["instance_pet_iou"]), (1.0, 0.0))
        # Pooled: semantic TP 4 + 4, FP 0, FN 4 + 0 -> 8 / 12; instance TP 8 + 0, FP 4, FN 0 + 4 -> 8 / 16.
        self.assertAlmostEqual(result["semantic_pet_iou"], 8 / 12)
        self.assertAlmostEqual(result["instance_pet_iou"], 8 / 16)
        self.assertEqual((result["instance_better_images"], result["semantic_better_images"]), (1, 1))
        self.assertAlmostEqual(result["mean_per_image_difference"], ((8 / 12 - 0.5) + (0.0 - 1.0)) / 2)
        with self.assertRaises(ValueError):
            pet_iou_comparison(["a"], [truth], [semantic], [rectangle(5, 4, (0, 1), (0, 1))])
        with self.assertRaises(ValueError):
            pet_iou_comparison(["a", "b"], [truth], [semantic], [instance])

    def test_union_mask_uses_the_score_threshold_and_nearest_resize_keeps_the_mask_binary(self):
        masks = np.stack([rectangle(6, 6, (0, 2), (0, 2)), rectangle(6, 6, (3, 6), (3, 6))]).astype(np.float32)
        union = instance_union_mask(masks, np.array([0.9, 0.4]), 0.5)
        self.assertEqual(int(union.sum()), 4)  # The second detection is below the threshold.
        self.assertEqual(int(instance_union_mask(masks, np.array([0.9, 0.6]), 0.5).sum()), 13)
        self.assertFalse(instance_union_mask(masks, np.array([0.1, 0.2]), 0.5).any())
        self.assertEqual(instance_union_mask(np.zeros((0, 6, 6)), np.zeros(0), 0.5, shape=(6, 6)).shape, (6, 6))
        resized = resize_nearest(rectangle(4, 6, (0, 2), (0, 3)), (8, 12))
        self.assertEqual((resized.shape, resized.dtype, int(resized.sum())), ((8, 12), np.dtype(bool), 24))


def epoch(number, mask_ap, box_ap):
    return {"epoch": number, "validation": {"mask_ap": mask_ap, "box_ap": box_ap}}


class SelectionAndScheduleTests(unittest.TestCase):
    def test_best_epoch_uses_mask_ap_then_box_ap_then_the_earlier_epoch(self):
        history = [epoch(1, 0.60, 0.70), epoch(2, 0.65, 0.70), epoch(3, 0.65, 0.72), epoch(4, 0.65, 0.72)]
        state = selection_state(history, patience=3, max_epochs=10)
        self.assertEqual(state["best"]["epoch"], 3)  # Same mask AP as epoch 2 but better box AP; epoch 4 is a tie.
        self.assertEqual((state["epochs_without_improvement"], state["stop_reason"]), (1, None))

    def test_early_stopping_after_three_epochs_without_improvement(self):
        history = [epoch(1, 0.7, 0.7)] + [epoch(n, 0.6, 0.9) for n in range(2, 5)]
        self.assertEqual(selection_state(history, 3, 10)["stop_reason"], "patience")
        self.assertIsNone(selection_state(history[:-1], 3, 10)["stop_reason"])
        with self.assertRaisesRegex(ValueError, "beyond"):
            selection_state(history + [epoch(5, 0.9, 0.9)], 3, 10)
        full = [epoch(n, 0.5 + n / 100, 0.5) for n in range(1, 11)]
        self.assertEqual(selection_state(full, 3, 10)["stop_reason"], "max_epochs")

    def test_chosen_trial_uses_mask_ap_then_box_ap_then_the_lower_index(self):
        def row(index, mask_ap, box_ap, status="completed"):
            return {"trial_index": index, "status": status, "val_mask_ap": mask_ap, "val_box_ap": box_ap}

        self.assertEqual(choose_best([row(1, 0.60, 0.70), row(2, 0.62, 0.60), row(3, 0.61, 0.90)])["trial_index"], 2)
        self.assertEqual(choose_best([row(1, 0.62, 0.70), row(2, 0.62, 0.71), row(3, 0.62, 0.71)])["trial_index"], 2)
        self.assertEqual(choose_best([row(3, 0.62, 0.71), row(2, 0.62, 0.71)])["trial_index"], 2)
        self.assertEqual(choose_best([row(1, None, None, "failed"), row(2, 0.3, 0.4)])["trial_index"], 2)
        self.assertIsNone(choose_best([row(1, None, None, "missing")]))

    def test_learning_rate_warm_up_and_cosine_schedule(self):
        schedule = CONFIG["schedule"]
        self.assertAlmostEqual(learning_rate(0.01, 1, 0, 735, schedule), 0.01 * 0.001)  # Warm-up starts at 0.1%.
        self.assertAlmostEqual(learning_rate(0.01, 1, 367, 735, schedule), 0.01 * (0.001 + 0.999 * 367 / 734))
        self.assertAlmostEqual(learning_rate(0.01, 1, 734, 735, schedule), 0.01)        # Last step of epoch 1.
        self.assertAlmostEqual(learning_rate(0.01, 2, 0, 735, schedule), 0.01 * 0.5 * (1 + math.cos(math.pi / 10)))
        self.assertAlmostEqual(learning_rate(0.01, 6, 5, 735, schedule), 0.005)         # Half-way: half the rate.
        self.assertAlmostEqual(learning_rate(0.01, 10, 0, 735, schedule),
                               0.01 * 0.5 * (1 + math.cos(0.9 * math.pi)))
        self.assertAlmostEqual(learning_rate(0.01, 1, 1500, 2000, schedule), 0.01)       # Warm-up ends at 1000.
        with self.assertRaises(ValueError):
            learning_rate(0.01, 11, 0, 735, schedule)


class PlanTests(unittest.TestCase):
    def test_plan_hash_is_deterministic_and_registered(self):
        config, trials = load_plan(SOURCE)
        self.assertEqual(make_plan(config)["plan_sha256"], PLAN_SHA256)
        self.assertEqual(make_plan(deepcopy(config)), make_plan(config))
        self.assertEqual(config["plan_sha256"], PLAN_SHA256)
        self.assertEqual([(t.index, t.id, t.learning_rate) for t in trials],
                         [(1, "maskrcnn-lr2p5e-3", 0.0025), (2, "maskrcnn-lr5e-3", 0.005), (3, "maskrcnn-lr1e-2", 0.01)])
        plan = json.loads((SOURCE / PLAN_PATH).read_text(encoding="utf-8"))
        self.assertEqual(fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"}), PLAN_SHA256)

    def test_any_change_to_the_plan_or_the_configuration_is_rejected(self):
        config = load_config(SOURCE)
        plan = json.loads((SOURCE / PLAN_PATH).read_text(encoding="utf-8"))
        changed = deepcopy(plan)
        changed["trials"][0]["learning_rate"] = 0.003
        with self.assertRaisesRegex(ValueError, "differs from the pre-registered"):
            check_plan(changed, config)
        other = deepcopy(config)
        other["training"]["batch_size"] = 8
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            check_plan(plan, other)

    def test_registered_files_are_never_replaced_and_decisions_are_checked(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in (CONFIG_PATH, PLAN_PATH):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(SOURCE / name, root / name)
            before = (root / PLAN_PATH).read_bytes()
            with self.assertRaises(FileExistsError):
                write_plan(root)
            self.assertEqual((root / PLAN_PATH).read_bytes(), before)
            config = json.loads((root / CONFIG_PATH).read_text(encoding="utf-8"))
            changes = ((("data", "targets", "border_merged_into_mask"), True), (("model", "num_classes"), 91),
                       (("optimizer", "momentum"), 0.95), (("training", "max_epochs"), 12),
                       (("augmentation", "train", "horizontal_flip_probability"), 0.3))
            for path, value in changes:
                broken = deepcopy(config)
                target = broken
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                (root / CONFIG_PATH).write_text(json.dumps(broken), encoding="utf-8")
                with self.subTest(change=path), self.assertRaises(ValueError):
                    load_config(root)


if __name__ == "__main__":
    unittest.main()
