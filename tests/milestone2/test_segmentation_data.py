"""Label mapping, paired transforms, exclusions and TEST protection of the segmentation data, on synthetic files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from milestone2.segmentation_config import load_config
from milestone2.segmentation_data import (PairedTransform, SegmentationImageError, SegmentationSample,
                                          SemanticSegmentationDataset, VerifiedSegmentationData, check_labels,
                                          load_exclusions, make_loader, map_trimap, select_eligible)
from milestone2.splits import MANIFEST_ROOT, read_manifest

from segmentation_synthetic import SOURCE, synthetic_data, write_pair


CONFIG = load_config(SOURCE)


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


class LabelMappingTests(unittest.TestCase):
    def test_raw_values_1_2_3_become_0_1_2(self):
        raw = np.array([[1, 2, 3], [3, 2, 1]], dtype=np.uint8)
        self.assertEqual(map_trimap(raw).tolist(), [[0, 1, 2], [2, 1, 0]])
        self.assertEqual(map_trimap(raw).dtype, np.uint8)

    def test_any_other_value_is_rejected(self):
        for bad in (0, 4, 255):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "Unexpected trimap values"):
                map_trimap(np.array([[1, 2], [3, bad]], dtype=np.uint8))
        with self.assertRaises(ValueError):
            map_trimap(np.ones((2, 2, 3), dtype=np.uint8))  # Not a 2-D mask.
        with self.assertRaises(ValueError):
            map_trimap(np.ones((2, 2), dtype=np.float32))

    def test_check_labels_accepts_only_0_1_2(self):
        check_labels(torch.tensor([[0, 1], [2, 2]]))
        with self.assertRaises(ValueError):
            check_labels(torch.tensor([[0, 3]]))
        with self.assertRaises(ValueError):
            check_labels(torch.tensor([[0, 1]], dtype=torch.int32))


class TransformTests(unittest.TestCase):
    def test_mask_resize_is_nearest_neighbour_and_keeps_the_label_set(self):
        # Two columns 0 | 2: bilinear interpolation would create the value 1 at the edge, nearest must not.
        labels = np.array([[0, 2], [0, 2]], dtype=np.uint8)
        image = Image.new("RGB", (2, 2))
        _, mask = PairedTransform(CONFIG, train=False)(image, labels)
        self.assertEqual(tuple(mask.shape), (256, 256))
        self.assertEqual(set(torch.unique(mask).tolist()), {0, 2})
        self.assertTrue((mask[:, :128] == 0).all() and (mask[:, 128:] == 2).all())
        # An odd-sized random mask: same as Pillow's nearest-neighbour resize and still a subset of {0, 1, 2}.
        random = np.random.default_rng(0).integers(0, 3, size=(37, 53)).astype(np.uint8)
        _, mask = PairedTransform(CONFIG, train=False)(Image.new("RGB", (53, 37)), random)
        expected = np.array(Image.fromarray(random).resize((256, 256), Image.NEAREST))
        self.assertTrue(np.array_equal(mask.numpy(), expected))
        self.assertTrue(set(torch.unique(mask).tolist()) <= {0, 1, 2})

    def test_image_and_mask_are_flipped_together(self):
        # Left half of the image is red and labelled pet (0); the right half is blue and labelled border (2).
        array = np.zeros((16, 16, 3), dtype=np.uint8)
        array[:, :8] = (255, 0, 0)
        array[:, 8:] = (0, 0, 255)
        labels = np.zeros((16, 16), dtype=np.uint8)
        labels[:, 8:] = 2
        transform = PairedTransform(CONFIG, train=True)
        transform.jitter = lambda image: image  # Colour jitter is checked separately.
        for draw, flipped in ((0.0, True), (0.99, False)):
            with self.subTest(flipped=flipped), patch("milestone2.segmentation_data.torch.rand",
                                                      return_value=torch.tensor([draw])):
                image, mask = transform(Image.fromarray(array), labels)
            red = image[0] > image[2]  # Normalised red channel above blue channel.
            away_from_edge = torch.cat([torch.arange(0, 120), torch.arange(136, 256)])  # Bilinear blends the edge.
            self.assertTrue(torch.equal(red[:, away_from_edge], (mask == 0)[:, away_from_edge]))
            self.assertEqual(bool((mask[:, 0] == 2).all()), flipped)

    def test_colour_jitter_changes_the_image_only_and_val_has_no_augmentation(self):
        labels = np.zeros((16, 16), dtype=np.uint8)
        labels[4:12, 4:12] = 1
        image = Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8))
        torch.manual_seed(3)
        train_image, train_mask = PairedTransform(CONFIG, train=True)(image, labels)
        val_image, val_mask = PairedTransform(CONFIG, train=False)(image, labels)
        self.assertEqual(train_image.shape, (3, 256, 256))
        self.assertEqual(train_image.dtype, torch.float32)
        self.assertEqual(set(torch.unique(train_mask).tolist()), {0, 1})
        self.assertTrue(torch.equal(train_mask, val_mask) or torch.equal(train_mask, val_mask.flip(-1)))
        again, _ = PairedTransform(CONFIG, train=False)(image, labels)
        self.assertTrue(torch.equal(val_image, again))
        mean = torch.tensor(CONFIG["preprocessing"]["mean"]).view(3, 1, 1)
        std = torch.tensor(CONFIG["preprocessing"]["std"]).view(3, 1, 1)
        self.assertTrue(torch.allclose(val_image * std + mean, torch.full_like(val_image, 120 / 255), atol=1e-5))


class ExclusionTests(unittest.TestCase):
    def test_the_14_masks_come_from_the_policy_file(self):
        exclusions = load_exclusions(SOURCE)
        self.assertEqual(len(exclusions), 14)
        counts = {split: sum(entry[0] == split for entry in exclusions) for split in ("train", "val", "test")}
        self.assertEqual(counts, CONFIG["data"]["excluded_counts"])
        self.assertEqual(counts, {"train": 7, "val": 0, "test": 7})

    def test_eligible_counts_are_2937_train_and_736_val(self):
        # TRAIN and VAL row manifests only (names, no images). The TEST manifest is not read.
        samples = {}
        for split in ("train", "val"):
            rows = read_manifest(SOURCE / MANIFEST_ROOT / f"{split}_row_manifest.csv", 37)
            samples[split] = [SegmentationSample(split, index, row.image_id, "JPEG", "0" * 64, "")
                              for index, row in enumerate(rows)]
        masks = {sample.image_id: "1" * 64 for rows in samples.values() for sample in rows}
        kept, removed = select_eligible(samples, load_exclusions(SOURCE), masks)
        expected = CONFIG["data"]["expected_eligible"]
        self.assertEqual((len(kept["train"]), len(kept["val"])), (expected["train"], expected["val"]))
        self.assertEqual((len(kept["train"]), len(kept["val"])), (2937, 736))
        self.assertEqual(len(samples["train"]) - len(kept["train"]), 7)
        train_exclusions = {entry for entry in load_exclusions(SOURCE) if entry[0] == "train"}
        self.assertEqual(set(removed), train_exclusions)
        kept_ids = {sample.image_id for sample in kept["train"]}
        self.assertFalse(kept_ids & {entry[2] for entry in train_exclusions})
        self.assertIn(("train", 208, "Egyptian_Mau_165"), train_exclusions)

    def test_an_exclusion_that_does_not_match_a_row_is_an_error(self):
        sample = SegmentationSample("train", 0, "a", "JPEG", "0" * 64, "")
        with self.assertRaisesRegex(ValueError, "not part of the TRAIN or VAL"):
            select_eligible({"train": [sample], "val": []}, [("train", 0, "b")], {"a": "1" * 64})


class DatasetTests(unittest.TestCase):
    def test_samples_have_the_expected_types_shapes_and_labels(self):
        with TemporaryDirectory() as temporary:
            data = synthetic_data(temporary)
            dataset = SemanticSegmentationDataset(data, "train", CONFIG)
            self.assertEqual(len(dataset), 6)
            for index in range(len(dataset)):  # Index 1 is PNG content stored under a .jpg name.
                image, mask, image_id = dataset[index]
                self.assertEqual((image.shape, image.dtype), ((3, 256, 256), torch.float32))
                self.assertEqual((mask.shape, mask.dtype), ((256, 256), torch.int64))
                self.assertEqual(set(torch.unique(mask).tolist()), {0, 1, 2})
                self.assertEqual(image_id, f"train_pet_{index}")
            images, masks, ids = next(iter(make_loader(SemanticSegmentationDataset(data, "val", CONFIG),
                                                       batch_size=2, seed=42)))
            self.assertEqual((tuple(images.shape), tuple(masks.shape), list(ids)),
                             ((2, 3, 256, 256), (2, 256, 256), ["val_pet_0", "val_pet_1"]))

    def test_changed_files_wrong_formats_and_invalid_values_are_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = synthetic_data(root, train=2, val=1)
            first = data.train[0]
            wrong_format = VerifiedSegmentationData(root, (SegmentationSample(
                "train", 0, first.image_id, "PNG", first.image_sha256, first.mask_sha256),), data.val, ())
            with self.assertRaisesRegex(SegmentationImageError, "Expected PNG"):
                SemanticSegmentationDataset(wrong_format, "train", CONFIG)[0]
            (root / "images" / f"{first.image_id}.jpg").write_bytes(b"changed")
            with self.assertRaisesRegex(SegmentationImageError, "SHA-256"):
                SemanticSegmentationDataset(data, "train", CONFIG)[0]
            bad = np.full((20, 24), 2, dtype=np.uint8)
            bad[0, 0] = 4
            image_hash, mask_hash = write_pair(root, "bad_value", bad, seed=1)
            invalid = VerifiedSegmentationData(root, (SegmentationSample("train", 0, "bad_value", "JPEG", image_hash,
                                                                         mask_hash),), data.val, ())
            with self.assertRaisesRegex(SegmentationImageError, "Unexpected trimap values"):
                SemanticSegmentationDataset(invalid, "train", CONFIG)[0]

    def test_test_split_is_rejected_by_construction(self):
        with TemporaryDirectory() as temporary:
            data = synthetic_data(temporary, train=2, val=1)
            for split in ("test", "TEST", "trainval"):
                with self.subTest(split=split), self.assertRaises(PermissionError):
                    SemanticSegmentationDataset(data, split, CONFIG)
            with self.assertRaises(PermissionError):
                data.records("test")
            self.assertFalse(hasattr(data, "test"))
            mixed = VerifiedSegmentationData(data.dataset_root, data.val, data.val, ())  # VAL rows offered as TRAIN.
            with self.assertRaisesRegex(ValueError, "must belong to train"):
                SemanticSegmentationDataset(mixed, "train", CONFIG)
            with self.assertRaises(TypeError):
                SemanticSegmentationDataset(object(), "train", CONFIG)


if __name__ == "__main__":
    unittest.main()
