"""TEST metrics and prediction passes on synthetic data, checked against values computed by hand.

The passes run on synthetic VAL-style datasets with stub models whose outputs are fixed in advance.
No real dataset file is read (a tripwire fails the test if one is opened).
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from milestone2.final_test_metrics import (classification_summary, image_confusion, pack_masks, pet_iou_summary,
                                           semantic_summary, unpack_masks)
from milestone2.final_test_passes import (classification_pass, instance_pass, save_classification, save_instance,
                                          save_semantic, semantic_pass)
from milestone2.final_test_registry import select_examples
from milestone2.segmentation_data import SemanticSegmentationDataset

from final_synthetic import install_tripwire
from instance_synthetic import small_config as instance_config, synthetic_datasets
from segmentation_synthetic import small_config as semantic_config, synthetic_data


BREEDS = [f"breed_{index}" for index in range(37)]


def setUpModule():
    install_tripwire(unittest.addModuleCleanup)


# ---- Stub models with fixed outputs -----------------------------------------------------------------------

class FixedLogits(nn.Module):
    """Return prepared outputs in order, one batch per call (the pass never shuffles)."""

    def __init__(self, batches):
        super().__init__()
        self.batches = list(batches)
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        return self.batches.pop(0)


class FakeClassificationData(torch.utils.data.Dataset):
    """Six tiny images with known breeds; metadata() and class_names like the real classification dataset."""

    class Row:
        def __init__(self, image_id, class_id):
            self.image_id, self.class_id = image_id, class_id

    def __init__(self, labels):
        self.labels = labels
        self.class_names = BREEDS

    def __len__(self):
        return len(self.labels)

    def metadata(self, index):
        return self.Row(f"image_{index}", self.labels[index])

    def __getitem__(self, index):
        return torch.zeros(3, 4, 4), torch.tensor(self.labels[index])


def one_hot_logits(labels, classes):
    logits = torch.full((len(labels), classes), -5.0)
    logits[torch.arange(len(labels)), torch.tensor(labels)] = 5.0
    return logits


class ExampleSelectionTests(unittest.TestCase):
    def test_selection_is_deterministic_and_depends_only_on_names(self):
        names = [f"pet_{index}" for index in range(50)]
        first = select_examples(names, 6)
        self.assertEqual(first, select_examples(list(names), 6))
        self.assertEqual(len(first), 6)
        self.assertEqual(first, [name for name in names if name in first])  # Kept in split order.
        # Reversing the order of the split does not change which images are chosen.
        self.assertEqual(sorted(select_examples(names[::-1], 6)), sorted(first))
        self.assertNotEqual(select_examples(names, 6, salt="another"), first)
        with self.assertRaises(ValueError):
            select_examples(["a", "a"], 1)


class ClassificationTests(unittest.TestCase):
    def test_summary_by_hand(self):
        # True 0 0 1 1 2 2, predicted 0 1 1 1 2 0: 4 of 6 correct.
        # F1: breed 0 = 2*1/(2+2) = 0.5, breed 1 = 2*2/(2+3) = 0.8, breed 2 = 2*1/(2+1) = 2/3, others 0.
        summary = classification_summary([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], BREEDS)
        self.assertAlmostEqual(summary["accuracy"], 4 / 6)
        self.assertAlmostEqual(summary["macro_f1"], (0.5 + 0.8 + 2 / 3) / 37)
        self.assertEqual(summary["confusion_matrix"][0][:3], [1, 1, 0])
        self.assertEqual(summary["per_class"][1]["support"], 2)
        self.assertAlmostEqual(summary["per_class"][1]["precision"], 2 / 3)

    def test_pass_and_saved_files(self):
        labels, guesses = [0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]
        dataset = FakeClassificationData(labels)
        model = FixedLogits([one_hot_logits(guesses[:4], 37), one_hot_logits(guesses[4:], 37)])
        prediction = classification_pass(model, dataset, torch.device("cpu"), "fp32", batch_size=4)
        self.assertEqual(prediction["predicted"], guesses)
        with TemporaryDirectory() as temporary:
            stage = Path(temporary)
            metrics = save_classification(stage, dataset, prediction, {"mean": [0.5] * 3, "std": [0.5] * 3}, 3)
            self.assertAlmostEqual(metrics["test_accuracy"], 4 / 6)
            self.assertEqual(metrics["test_correct"], 4)
            self.assertEqual(sorted(path.name for path in stage.iterdir()),
                             ["confusion_matrix.json", "examples.npz", "per_class.csv", "predictions.csv"])
            with np.load(stage / "examples.npz") as examples:
                self.assertEqual(list(examples["image_ids"]), metrics["example_image_ids"])
                self.assertEqual(examples["images"].shape[1:], (4, 4, 3))


class SemanticTests(unittest.TestCase):
    def test_image_confusion_and_eligible_versus_all(self):
        truth = np.array([[0, 0], [1, 2]])
        predicted = np.array([[0, 1], [1, 2]])
        matrix = image_confusion(predicted, truth)
        self.assertEqual(matrix.tolist(), [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        empty = image_confusion(np.array([[1, 0], [1, 1]]), np.ones((2, 2), dtype=int))  # all background, one pet error
        summary = semantic_summary([matrix, empty], [True, False])
        # Eligible: pet IoU 1/2, background 1/2, border 1, mean 2/3, pixel accuracy 3/4.
        self.assertAlmostEqual(summary["eligible"]["mean_iou"], (0.5 + 0.5 + 1.0) / 3)
        self.assertAlmostEqual(summary["eligible"]["pixel_accuracy"], 3 / 4)
        # All: matrix [[1,1,0],[1,4,0],[0,0,1]]: pet 1/3, background 4/6, border 1, pixel accuracy 6/8.
        self.assertAlmostEqual(summary["all"]["per_class_iou"][0], 1 / 3)
        self.assertAlmostEqual(summary["all"]["per_class_iou"][1], 4 / 6)
        self.assertAlmostEqual(summary["all"]["pixel_accuracy"], 6 / 8)
        self.assertEqual((summary["eligible"]["images"], summary["all"]["images"]), (1, 2))

    def test_pass_with_perfect_predictions(self):
        with TemporaryDirectory() as temporary:
            config = semantic_config(size=16)
            data = synthetic_data(temporary, train=1, val=3)
            dataset = SemanticSegmentationDataset(data, "val", config)
            masks = torch.stack([dataset[index][1] for index in range(len(dataset))])
            logits = torch.nn.functional.one_hot(masks, 3).permute(0, 3, 1, 2).float() * 10
            model = FixedLogits([logits[:2], logits[2:]])
            prediction = semantic_pass(model, dataset, torch.device("cpu"), "fp32", batch_size=2)
            stage = Path(temporary) / "stage"
            stage.mkdir()
            metrics = save_semantic(stage, dataset, prediction, [True, True, False], config, 2)
            self.assertEqual(metrics["test_eligible"]["mean_iou"], 1.0)
            self.assertEqual(metrics["test_all_including_excluded"]["pixel_accuracy"], 1.0)
            self.assertEqual(metrics["test_eligible"]["images"], 2)
            with np.load(stage / "predicted_masks.npz") as stored:
                self.assertTrue(np.array_equal(stored["predicted"], stored["truth"]))
                self.assertEqual(stored["eligible"].tolist(), [True, True, False])


class InstanceTests(unittest.TestCase):
    @staticmethod
    def outputs(dataset, keep):
        """Detections equal to the ground truth for the images in `keep`, nothing for the others."""
        batches, batch = [], []
        for index in range(len(dataset)):
            _, target = dataset[index]
            if keep[index]:
                batch.append({"boxes": target["boxes"].clone(), "scores": torch.tensor([0.9]),
                              "labels": torch.tensor([1]), "masks": target["masks"].float().unsqueeze(1)})
            else:
                height, width = target["masks"].shape[1:]
                batch.append({"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.int64),
                              "masks": torch.zeros(0, 1, height, width)})
            if len(batch) == 2:
                batches.append(batch)
                batch = []
        return batches + ([batch] if batch else [])

    def test_perfect_and_missed_detections_by_hand(self):
        with TemporaryDirectory() as temporary:
            _, dataset = synthetic_datasets(temporary, instance_config(), train=1, val=3)
            perfect = instance_pass(FixedLogits(self.outputs(dataset, [True] * 3)), dataset, torch.device("cpu"),
                                    "fp32", 2)
            self.assertAlmostEqual(perfect["scores"]["box"]["ap"], 1.0)
            self.assertAlmostEqual(perfect["scores"]["mask"]["ap50"], 1.0)
            # Two of three pets found, both perfect: precision 1 up to recall 2/3 (recall points 0.00 ... 0.66,
            # that is 67 of 101 points), then 0. AP = 67 / 101 at every IoU threshold.
            missed = instance_pass(FixedLogits(self.outputs(dataset, [True, False, True])), dataset,
                                   torch.device("cpu"), "fp32", 2)
            self.assertAlmostEqual(missed["scores"]["mask"]["ap"], 67 / 101)
            self.assertAlmostEqual(missed["scores"]["box"]["ap50"], 67 / 101)
            self.assertEqual(missed["unions"].shape, (3, 256, 256))
            self.assertFalse(missed["unions"][1].any())
            stage = Path(temporary) / "stage"
            stage.mkdir()
            metrics = save_instance(stage, dataset, missed, 2)
            self.assertEqual(metrics["test_images"], 3)
            with np.load(stage / "union_masks.npz") as stored:
                self.assertTrue(np.array_equal(unpack_masks(stored["packed"], stored["shape"]), missed["unions"]))


class PetIouTests(unittest.TestCase):
    def test_hand_made_masks(self):
        truth = np.zeros((4, 4), dtype=bool)
        truth[:2, :] = True                          # 8 pet pixels
        semantic = np.zeros((4, 4), dtype=bool)
        semantic[:2, :2] = True                      # 4 correct, 4 missed: IoU 4/8 = 0.5
        instance = np.zeros((4, 4), dtype=bool)
        instance[:3, :] = True                       # 8 correct, 4 extra: IoU 8/12 = 2/3
        second_truth = np.ones((4, 4), dtype=bool)   # second image: both perfect, IoU 1
        result = pet_iou_summary(["a", "b"], [truth, second_truth], [semantic, second_truth], [instance, second_truth])
        self.assertAlmostEqual(result["semantic_mean_per_image_iou"], (0.5 + 1) / 2)
        self.assertAlmostEqual(result["instance_mean_per_image_iou"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(result["difference_of_means_instance_minus_semantic"], (2 / 3 - 0.5) / 2)
        # Pooled: semantic TP 20, FN 4 -> 20/24; instance TP 24, FP 4 -> 24/28.
        self.assertAlmostEqual(result["semantic_pet_iou"], 20 / 24)
        self.assertAlmostEqual(result["instance_pet_iou"], 24 / 28)
        self.assertEqual((result["instance_better_images"], result["semantic_better_images"], result["ties"]), (1, 0, 1))

    def test_pack_and_unpack(self):
        masks = np.random.default_rng(0).random((3, 5, 7)) > 0.5
        packed, shape = pack_masks(masks)
        self.assertTrue(np.array_equal(unpack_masks(packed, shape), masks))


if __name__ == "__main__":
    unittest.main()
