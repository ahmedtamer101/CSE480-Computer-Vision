"""Exercise classification tensors and loaders using generated image bytes only."""

from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from milestone2.audit import expected_path
from milestone2.classification_config import load_preprocessing
from milestone2.classification_provenance import ClassificationSample, VerifiedClassificationData


ROOT = Path(__file__).resolve().parents[2]
MISSING = [name for name in ("torch", "torchvision") if find_spec(name) is None]
if not MISSING:
    import torch

    from milestone2.classification import (
        ClassificationImageError, OxfordPetClassificationDataset, TestAccess, make_classification_loader,
    )
    from milestone2.classification_verification import verify_coverage, verify_tv_input_contract


@unittest.skipIf(bool(MISSING), f"Missing local dependency: {', '.join(MISSING)}")
class ClassificationTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / "images").mkdir()
        self.preprocessing = load_preprocessing(ROOT)
        self.mean = torch.tensor(self.preprocessing["mean"], dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(self.preprocessing["std"], dtype=torch.float32)[:, None, None]
        self.pixel = (21, 128, 240)
        class_names = tuple(f"Synthetic breed {i}" for i in range(37))
        pattern = np.random.default_rng(100).integers(0, 256, size=(258, 289, 3), dtype=np.uint8)
        with Image.fromarray(pattern) as colorful:
            train = tuple(self.put("train", i, f"Training_{i}", 36 - i, colorful) for i in range(5))
        with Image.new("RGB", (305, 258), self.pixel) as rgb, Image.new("RGBA", (258, 275), (*self.pixel, 0)) as rgba:
            val = (self.put("val", 0, "Zulu_1", 36, rgb, "JPEG"),
                   self.put("val", 1, "Alpha_1", 0, rgb),
                   self.put("val", 2, "Beta_1", 12, rgba))
            test = (self.put("test", 0, "Final_1", 0, rgb),)
        self.data = VerifiedClassificationData(self.root, class_names, train, val, test)

    def put(self, split, row, image_id, label, image, format="PNG"):
        path = self.root / expected_path("image", image_id)
        image.save(path, format=format)
        return ClassificationSample(split, row, image_id, label, format, sha256(path.read_bytes()).hexdigest())

    def open(self, split, **kwargs):
        return OxfordPetClassificationDataset(self.data, split, self.preprocessing, **kwargs)

    def assert_tensor_contract(self, image, label):
        self.assertEqual(image.shape, (3, 224, 224))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(label.shape, ())
        self.assertEqual(label.dtype, torch.int64)
        self.assertTrue(torch.isfinite(image).all().item())

    def assert_constant_rgb(self, tensor, pixel):
        unit_rgb = torch.tensor(pixel, dtype=torch.float32)[:, None, None] / 255
        normalized = (unit_rgb - self.mean) / self.std
        torch.testing.assert_close(tensor, normalized.expand_as(tensor))

    def test_rgb_jpeg_returns_finite_float_tensor_and_scalar_long_label(self):
        tensor, label = self.open("val")[0]
        self.assert_tensor_contract(tensor, label)
        self.assertEqual(label.item(), 36)
        with Image.open(self.root / "images/Zulu_1.jpg") as decoded:
            self.assertEqual(decoded.format, "JPEG")
            self.assert_constant_rgb(tensor, decoded.getpixel((0, 0)))

    def test_png_with_jpg_suffix_uses_known_pixel_normalization_and_preserves_bytes(self):
        path = self.root / "images/Alpha_1.jpg"
        before = path.read_bytes()
        tensor, label = self.open("val")[1]
        self.assert_tensor_contract(tensor, label)
        self.assertEqual(label.item(), 0)
        self.assert_constant_rgb(tensor, self.pixel)
        self.assertEqual(path.read_bytes(), before)

    def test_rgba_png_is_converted_to_rgb_without_alpha_compositing(self):
        tensor, label = self.open("val")[2]
        self.assert_tensor_contract(tensor, label)
        self.assertEqual(label.item(), 12)
        self.assert_constant_rgb(tensor, self.pixel)

    def test_label_bounds_are_checked_on_construction(self):
        for invalid in (-1, 37):
            with self.subTest(label=invalid), self.assertRaisesRegex(ValueError, "Out-of-bounds breed label"):
                data = replace(self.data, val=(replace(self.data.val[0], class_id=invalid),))
                OxfordPetClassificationDataset(data, "val", self.preprocessing)

    def test_matrix_order_and_labels_follow_verified_records(self):
        dataset = self.open("val")
        self.assertEqual(len(dataset), 3)
        self.assertEqual([(dataset.metadata(i).matrix_row, dataset.metadata(i).image_id, dataset[i][1].item())
                          for i in range(len(dataset))], [(0, "Zulu_1", 36), (1, "Alpha_1", 0), (2, "Beta_1", 12)])

    def test_validation_transform_is_deterministic_across_rng_states(self):
        patterned = replace(self.data.train[0], split="val")
        dataset = OxfordPetClassificationDataset(replace(self.data, val=(patterned,)), "val", self.preprocessing)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            first, _ = dataset[0]
            torch.manual_seed(18)
            second, _ = dataset[0]
        self.assertTrue(torch.equal(first, second))

    def test_training_augmentation_is_seeded_and_stochastic(self):
        dataset = self.open("train")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            first, label = dataset[0]
            torch.manual_seed(17)
            repeat, _ = dataset[0]
            torch.manual_seed(18)
            different, _ = dataset[0]
        self.assert_tensor_contract(first, label)
        self.assertTrue(torch.equal(first, repeat))
        self.assertFalse(torch.equal(first, different))

    def test_train_shuffling_is_reproducible_with_a_private_sampler_seed(self):
        dataset = self.open("train")

        def labels(seed):
            loader, settings = make_classification_loader(dataset, batch_size=2, seed=seed)
            self.assertTrue(settings.shuffle)
            return [label for _, batch_labels in loader for label in batch_labels.tolist()]

        with torch.random.fork_rng(devices=[]):
            first = labels(42)
            torch.manual_seed(999)
            repeat = labels(42)
        self.assertEqual(first, repeat)
        self.assertEqual(sorted(first), [32, 33, 34, 35, 36])
        self.assertNotEqual(first, [36, 35, 34, 33, 32])

    def test_validation_batches_are_ordered_and_retain_the_last_incomplete_batch(self):
        loader, settings = make_classification_loader(self.open("val"), batch_size=2)
        batches = list(loader)
        self.assertFalse(settings.shuffle or settings.drop_last)
        self.assertEqual([tuple(images.shape) for images, _ in batches], [(2, 3, 224, 224), (1, 3, 224, 224)])
        self.assertEqual([tuple(labels.shape) for _, labels in batches], [(2,), (1,)])
        self.assertEqual([labels.tolist() for _, labels in batches], [[36, 0], [12]])
        for images, labels in batches:
            self.assertEqual((images.dtype, labels.dtype), (torch.float32, torch.int64))

    def test_worker_seed_repeats_order_and_transforms_with_persistent_workers(self):
        def epoch():
            loader, settings = make_classification_loader(self.open("train"), batch_size=2, seed=42,
                                                           num_workers=1, persistent_workers=True)
            self.assertTrue(settings.persistent_workers)
            return list(loader)

        first, repeat = epoch(), epoch()
        self.assertEqual(len(first), 3)
        self.assertEqual(len(repeat), len(first))
        for (first_images, first_labels), (repeat_images, repeat_labels) in zip(first, repeat):
            self.assertTrue(torch.equal(first_images, repeat_images))
            self.assertTrue(torch.equal(first_labels, repeat_labels))

    def test_test_access_rejects_before_decode_and_requires_an_explicit_enum(self):
        with patch("milestone2.classification.decode_rgb") as decode:
            for access in (None, True, "final_evaluation"):
                with self.subTest(access=access), self.assertRaisesRegex(PermissionError, "final-evaluation"):
                    self.open("test", test_access=access)
            decode.assert_not_called()
        synthetic_test = self.open("test", test_access=TestAccess.FINAL_EVALUATION)
        image, label = synthetic_test[0]
        self.assert_tensor_contract(image, label)
        self.assert_constant_rgb(image, self.pixel)

    def test_missing_image_stops_at_the_original_row_without_replacement(self):
        (self.root / "images/Alpha_1.jpg").unlink()
        dataset = self.open("val")
        loader, _ = make_classification_loader(dataset, batch_size=1)
        iterator = iter(loader)
        self.assertEqual(next(iterator)[1].tolist(), [36])
        with self.assertRaisesRegex(ClassificationImageError, "val matrix row 1, Alpha_1: Missing"):
            next(iterator)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset.metadata(2).image_id, "Beta_1")

    def test_corrupt_image_reports_decode_error_for_its_own_row(self):
        payload = b"invalid image bytes"
        (self.root / "images/Alpha_1.jpg").write_bytes(payload)
        corrupt = replace(self.data.val[1], image_sha256=sha256(payload).hexdigest())
        self.data = replace(self.data, val=(self.data.val[0], corrupt, self.data.val[2]))
        with self.assertRaisesRegex(ClassificationImageError, "val matrix row 1, Alpha_1.*cannot identify"):
            self.open("val")[1]

    def test_a_valid_but_changed_image_fails_the_verified_byte_check(self):
        (self.root / "images/Alpha_1.jpg").write_bytes((self.root / "images/Beta_1.jpg").read_bytes())
        with self.assertRaisesRegex(ClassificationImageError, "Alpha_1.*SHA-256 differs"):
            self.open("val")[1]

    def test_torchvision_weight_metadata_matches_the_common_input_contract(self):
        records = verify_tv_input_contract(self.preprocessing)
        self.assertEqual(list(records), self.preprocessing["architectures"])
        self.assertTrue(all(record["crop_size"] == [224, 224] for record in records.values()))

    def test_cpu_coverage_emits_each_row_and_counts_the_partial_batch(self):
        dataset = self.open("val")
        observed = []
        result = verify_coverage(dataset, observed.append, batch_size=2)
        self.assertEqual((result["rows"], result["batches"]), (3, 2))
        self.assertEqual(result["last_batch"]["image_shape"], [1, 3, 224, 224])
        self.assertEqual([(row["matrix_row"], row["image_id"], row["class_id"]) for row in observed],
                         [(0, "Zulu_1", 36), (1, "Alpha_1", 0), (2, "Beta_1", 12)])
