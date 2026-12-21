"""Pet-only masks, boxes from masks, the paired flip, exclusions and TEST protection, on synthetic or hand-made data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from milestone2.files import read_json
from milestone2.instance_config import load_config
from milestone2.instance_data import (InstanceSegmentationDataset, InstanceTransform, flip_horizontal, make_loader,
                                      make_target, mask_to_box, pet_mask)
from milestone2.segmentation_data import (SegmentationImageError, SegmentationSample, VerifiedSegmentationData,
                                          load_exclusions, select_eligible)
from milestone2.splits import MANIFEST_ROOT, read_manifest

from instance_synthetic import SOURCE, rectangle
from segmentation_synthetic import synthetic_data, write_pair


CONFIG = load_config(SOURCE)


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


class TargetTests(unittest.TestCase):
    def test_the_mask_is_the_pet_pixels_only_and_the_border_is_not_merged(self):
        raw = np.array([[2, 3, 3, 2],
                        [3, 1, 1, 3],
                        [3, 1, 3, 2]], dtype=np.uint8)
        self.assertEqual(pet_mask(raw).tolist(), [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0]])
        self.assertEqual(pet_mask(raw).dtype, np.uint8)
        self.assertEqual(int(pet_mask(raw).sum()), 3)  # Three pet pixels; the six border pixels are not counted.

    def test_any_other_trimap_value_is_rejected(self):
        for bad in (0, 4, 255):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "Unexpected trimap values"):
                pet_mask(np.array([[1, 2], [3, bad]], dtype=np.uint8))
        with self.assertRaises(ValueError):
            pet_mask(np.ones((2, 2, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            pet_mask(np.ones((2, 2), dtype=np.float32))

    def test_box_is_the_tight_box_of_the_mask_on_hand_made_masks(self):
        # Rows 2..4 and columns 1..3: x_min 1, y_min 2, x_max 3 + 1, y_max 4 + 1.
        self.assertEqual(mask_to_box(rectangle(8, 6, (2, 5), (1, 4))), [1.0, 2.0, 4.0, 5.0])
        single = np.zeros((5, 5), dtype=np.uint8)
        single[3, 0] = 1  # One pixel at row 3, column 0: a 1 x 1 box.
        self.assertEqual(mask_to_box(single), [0.0, 3.0, 1.0, 4.0])
        shape = np.zeros((6, 7), dtype=np.uint8)
        shape[1, 2], shape[4, 5], shape[2, 2:6] = 1, 1, 1  # Scattered pixels: the box covers all of them.
        self.assertEqual(mask_to_box(shape), [2.0, 1.0, 6.0, 5.0])
        full = np.ones((3, 4), dtype=np.uint8)
        self.assertEqual(mask_to_box(full), [0.0, 0.0, 4.0, 3.0])  # The whole image: width 4, height 3.

    def test_an_empty_mask_has_no_instance_and_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no pet pixel"):
            mask_to_box(np.zeros((4, 4), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "no pet pixel"):
            make_target(np.zeros((4, 4), dtype=np.uint8), image_id=1)

    def test_target_dictionary_has_the_mask_r_cnn_format(self):
        mask = rectangle(10, 12, (2, 7), (3, 9))
        target = make_target(mask, image_id=5)
        self.assertEqual(set(target), {"boxes", "labels", "masks", "image_id", "area", "iscrowd"})
        self.assertEqual((target["boxes"].shape, target["boxes"].dtype), ((1, 4), torch.float32))
        self.assertEqual(target["boxes"].tolist(), [[3.0, 2.0, 9.0, 7.0]])
        self.assertEqual((target["labels"].tolist(), target["labels"].dtype), ([1], torch.int64))
        self.assertEqual((target["masks"].shape, target["masks"].dtype), ((1, 10, 12), torch.uint8))
        self.assertEqual((target["area"].tolist(), target["iscrowd"].tolist(), target["image_id"]), ([30.0], [0], 5))


class FlipTests(unittest.TestCase):
    def test_flip_moves_image_mask_and_box_together(self):
        mask = rectangle(6, 10, (1, 4), (0, 3))  # Columns 0..2 at the left edge.
        image = torch.zeros(3, 6, 10)
        image[0][torch.from_numpy(mask).bool()] = 1.0  # Red exactly where the pet is.
        flipped_image, flipped = flip_horizontal(image, make_target(mask, 1))
        self.assertEqual(flipped["boxes"].tolist(), [[7.0, 1.0, 10.0, 4.0]])  # Columns 7..9 at the right edge.
        self.assertEqual(flipped["boxes"][0].tolist(), mask_to_box(flipped["masks"][0].numpy()))
        self.assertTrue(torch.equal(flipped_image[0] > 0.5, flipped["masks"][0].bool()))
        twice_image, twice = flip_horizontal(flipped_image, flipped)
        self.assertTrue(torch.equal(twice_image, image))
        self.assertTrue(torch.equal(twice["boxes"], make_target(mask, 1)["boxes"]))

    def test_random_flip_is_one_draw_for_all_three_and_val_never_flips(self):
        mask = rectangle(8, 12, (2, 6), (1, 5))
        array = np.zeros((8, 12, 3), dtype=np.uint8)
        array[mask.astype(bool)] = (255, 0, 0)
        for draw, flipped in ((0.0, True), (0.99, False)):
            with self.subTest(flipped=flipped), patch("milestone2.instance_data.torch.rand",
                                                      return_value=torch.tensor([draw])):
                image, target = InstanceTransform(CONFIG, train=True)(Image.fromarray(array), make_target(mask, 1))
                self.assertTrue(torch.equal(image[0] > 0.5, target["masks"][0].bool()))
                self.assertEqual(target["boxes"][0].tolist(), mask_to_box(target["masks"][0].numpy()))
                self.assertEqual(bool(target["masks"][0, :, 0:1].any()), False)
                self.assertEqual(target["boxes"][0, 0].item(), 7.0 if flipped else 1.0)
        with patch("milestone2.instance_data.torch.rand", return_value=torch.tensor([0.0])):
            image, target = InstanceTransform(CONFIG, train=False)(Image.fromarray(array), make_target(mask, 1))
        self.assertEqual(target["boxes"][0].tolist(), [1.0, 2.0, 5.0, 6.0])
        self.assertEqual((image.dtype, float(image.max())), (torch.float32, 1.0))  # [0, 1], not normalised.


class ExclusionTests(unittest.TestCase):
    def test_the_14_masks_come_from_the_policy_file_and_match_the_instance_counts(self):
        exclusions = load_exclusions(SOURCE)
        counts = {split: sum(entry[0] == split for entry in exclusions) for split in ("train", "val", "test")}
        self.assertEqual(counts, CONFIG["data"]["excluded_counts"])
        self.assertEqual(counts, {"train": 7, "val": 0, "test": 7})
        policy = read_json(SOURCE / CONFIG["data"]["exclusion_policy"]["source"])
        expected = {key: value for key, value in policy["expected_counts"]["instance_supervision_available"].items()
                    if key != "total"}
        self.assertEqual(expected, CONFIG["data"]["expected_eligible"])
        self.assertEqual(expected, {"train": 2937, "val": 736, "test": 3662})

    def test_eligible_counts_are_2937_train_and_736_val(self):
        # TRAIN and VAL row manifests only (names, no images). The TEST manifest is not read.
        samples = {}
        for split in ("train", "val"):
            rows = read_manifest(SOURCE / MANIFEST_ROOT / f"{split}_row_manifest.csv", 37)
            samples[split] = [SegmentationSample(split, index, row.image_id, "JPEG", "0" * 64, "")
                              for index, row in enumerate(rows)]
        masks = {sample.image_id: "1" * 64 for rows in samples.values() for sample in rows}
        kept, removed = select_eligible(samples, load_exclusions(SOURCE), masks)
        self.assertEqual((len(kept["train"]), len(kept["val"])), (2937, 736))
        expected = CONFIG["data"]["expected_eligible"]
        self.assertEqual((len(kept["train"]), len(kept["val"])), (expected["train"], expected["val"]))
        self.assertEqual(len(removed), 7)
        self.assertFalse({sample.image_id for sample in kept["train"]} & {entry[2] for entry in removed})


class DatasetTests(unittest.TestCase):
    def test_samples_have_the_expected_images_and_targets(self):
        with TemporaryDirectory() as temporary:
            data = synthetic_data(temporary, size=(40, 48))
            dataset = InstanceSegmentationDataset(data, "val", CONFIG)
            self.assertEqual(len(dataset), 3)
            for index in range(len(dataset)):
                image, target = dataset[index]
                self.assertEqual((tuple(image.shape), image.dtype), ((3, 40, 48), torch.float32))
                self.assertEqual(target["image_id"], index + 1)
                _, mask = dataset.load_pair(index)
                self.assertTrue(np.array_equal(target["masks"][0].numpy(), mask))
                self.assertEqual(target["boxes"][0].tolist(), mask_to_box(mask))
                self.assertGreater(target["area"].item(), 0)
            train = InstanceSegmentationDataset(data, "train", CONFIG)
            image, target = train[1]  # PNG content stored under a .jpg name.
            self.assertEqual(image.shape[0], 3)
            images, targets = next(iter(make_loader(dataset, batch_size=2, seed=42)))
            self.assertEqual((type(images), len(images), [t["image_id"] for t in targets]), (list, 2, [1, 2]))

    def test_an_all_background_trimap_is_rejected_when_read(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            data = synthetic_data(root, train=1, val=1)
            empty = np.full((20, 24), 2, dtype=np.uint8)
            image_hash, mask_hash = write_pair(root, "empty_pet", empty, seed=1)
            verified = VerifiedSegmentationData(root, (SegmentationSample("train", 0, "empty_pet", "JPEG", image_hash,
                                                                          mask_hash),), data.val, ())
            with self.assertRaisesRegex(SegmentationImageError, "no pet pixel"):
                InstanceSegmentationDataset(verified, "train", CONFIG)[0]
            (root / "images" / f"{data.val[0].image_id}.jpg").write_bytes(b"changed")
            with self.assertRaisesRegex(SegmentationImageError, "SHA-256"):
                InstanceSegmentationDataset(data, "val", CONFIG)[0]

    def test_test_split_is_rejected_by_construction(self):
        with TemporaryDirectory() as temporary:
            data = synthetic_data(temporary, train=2, val=1)
            for split in ("test", "TEST", "trainval"):
                with self.subTest(split=split), self.assertRaises(PermissionError):
                    InstanceSegmentationDataset(data, split, CONFIG)
            with self.assertRaises(PermissionError):
                data.records("test")
            self.assertFalse(hasattr(data, "test"))
            mixed = VerifiedSegmentationData(data.dataset_root, data.val, data.val, ())  # VAL rows offered as TRAIN.
            with self.assertRaisesRegex(ValueError, "must belong to train"):
                InstanceSegmentationDataset(mixed, "train", CONFIG)
            with self.assertRaises(TypeError):
                InstanceSegmentationDataset(object(), "train", CONFIG)
            with self.assertRaises(TypeError):
                make_loader([1, 2], batch_size=2, seed=0)


if __name__ == "__main__":
    unittest.main()
