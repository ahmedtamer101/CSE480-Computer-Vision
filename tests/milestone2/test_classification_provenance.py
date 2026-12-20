"""Test the classification gate without requiring PyTorch or real images."""

from dataclasses import FrozenInstanceError
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from milestone2.audit import decode_rgb
from milestone2.classification_config import LoaderSettings, load_preprocessing
from milestone2.classification_provenance import open_classification_data, verify_evidence_zip
from milestone2.files import read_json, sha256_file, write_json

import test_resolution as resolution_fixture


ROOT = Path(__file__).resolve().parents[2]


class ClassificationProvenanceTests(unittest.TestCase):
    def setUp(self):
        # Use the Phase 1B.2 fixture to produce a real seal over synthetic archive content.
        self.fixture = resolution_fixture.SyntheticRunTests("test_sealed_run_retains_original_audit_and_eligibility")
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.audit, self.marker = self.fixture.resolve()

    def open_data(self, cache=None, *, use_archives=False):
        with patch.multiple("milestone2.classification_provenance", AUDIT_RUN_ID=self.audit.name,
                            AUDIT_COMPLETION_SHA256=sha256_file(self.audit / "completion.json"),
                            POLICY_SHA256=self.fixture.digest):
            return open_classification_data(self.fixture.source, self.audit, cache or self.fixture.cache_root,
                                            archive_directory=self.fixture.archives if use_archives else None)

    def replace_sealed_file(self, name, payload):
        path = self.audit / name
        path.unlink()
        write_json(path, payload)
        self.marker["files_sha256"][name] = sha256_file(path)
        (self.audit / "completion.json").unlink()
        write_json(self.audit / "completion.json", self.marker)

    def test_ready_evidence_reuses_cache_and_preserves_immutable_original_rows(self):
        data, report = self.open_data()
        self.assertEqual(report["readiness"]["classification"]["status"], "READY")
        self.assertEqual(report["cache"]["status"], "VERIFIED")
        self.assertEqual([(row.matrix_row, row.image_id, row.class_id) for row in data.train],
                         [(0, "Beagle_1", 1), (1, "Abyssinian_1", 0)])
        self.assertEqual(data.train[0].image_format, "PNG")
        self.assertEqual(len(data.test), 2)
        with self.assertRaises(FrozenInstanceError):
            data.train[0].class_id = 0

    def test_restores_absent_cache_from_verified_archives(self):
        data, report = self.open_data(self.fixture.root / "fresh-cache", use_archives=True)
        self.assertEqual(report["cache"]["status"], "BUILT")
        self.assertEqual(report["cache"]["inventory_sha256"], report["cache_inventory_sha256"])
        self.assertTrue((data.dataset_root / "images/Beagle_1.jpg").is_file())

    def test_rejects_missing_or_incomplete_cache(self):
        cache = self.fixture.root / "missing"
        with self.assertRaisesRegex(ValueError, "ABSENT"):
            self.open_data(cache)
        cache.mkdir()
        with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
            self.open_data(cache, use_archives=True)

    def test_rejects_changed_cache_bytes(self):
        (self.fixture.dataset / "images/Beagle_1.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "INVALID.*bytes differ"):
            self.open_data()

    def test_rejects_a_cache_inventory_resealed_under_a_different_fingerprint(self):
        path = self.fixture.cache_root / "inventory.json"
        path.write_text(json.dumps(read_json(path)), encoding="utf-8")
        marker_path = self.fixture.cache_root / "complete.json"
        marker = read_json(marker_path)
        marker["inventory_sha256"] = sha256_file(path)
        marker_path.unlink()
        write_json(marker_path, marker)
        with self.assertRaisesRegex(ValueError, "cache inventory SHA-256 differs from the sealed audit"):
            self.open_data()

    def test_requires_the_reviewed_completion_fingerprint(self):
        with patch.multiple("milestone2.classification_provenance", AUDIT_RUN_ID=self.audit.name,
                            AUDIT_COMPLETION_SHA256="0" * 64):
            with self.assertRaisesRegex(ValueError, "completion SHA-256 mismatch"):
                open_classification_data(self.fixture.source, self.audit, self.fixture.cache_root)

    def test_missing_completion_blocks_before_cache_inspection(self):
        (self.audit / "completion.json").unlink()
        with (patch("milestone2.classification_provenance.AUDIT_RUN_ID", self.audit.name),
              patch("milestone2.classification_provenance.inspect_cache") as inspect_cache):
            with self.assertRaisesRegex(ValueError, "Missing evidence"):
                open_classification_data(self.fixture.source, self.audit, self.fixture.cache_root)
            inspect_cache.assert_not_called()

    def test_rejects_missing_referenced_evidence(self):
        (self.audit / "eligibility.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Missing referenced audit evidence"):
            self.open_data()

    def test_rejects_mismatched_evidence_hash(self):
        (self.audit / "eligibility.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "evidence fingerprint mismatch"):
            self.open_data()

    def test_requires_ready_classification_even_in_sealed_evidence(self):
        self.marker["readiness"]["classification"]["status"] = "BLOCKED"
        self.replace_sealed_file("readiness.json", self.marker["readiness"])
        with self.assertRaisesRegex(ValueError, "must be ready"):
            self.open_data()

    def test_rejects_resealed_eligibility_in_a_different_row_order(self):
        path = self.audit / "eligibility.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        lines[0], lines[1] = lines[1], lines[0]
        path.write_text("".join(lines), encoding="utf-8", newline="\n")
        self.marker["files_sha256"][path.name] = sha256_file(path)
        (self.audit / "completion.json").unlink()
        write_json(self.audit / "completion.json", self.marker)
        with self.assertRaisesRegex(ValueError, "historical order"):
            self.open_data()

    def test_rejects_a_changed_original_split(self):
        (self.fixture.source / "splits/train_indices.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Frozen classification inputs did not verify"):
            self.open_data()

    def test_rejects_resealed_archive_comparison_fingerprint_mismatch(self):
        comparison = read_json(self.audit / "archive_comparison.json")
        comparison["files"]["images/Beagle_1.jpg"]["cached_sha256"] = "0" * 64
        self.replace_sealed_file("archive_comparison.json", comparison)
        with self.assertRaisesRegex(ValueError, "Reviewed archive-member fingerprint mismatch"):
            self.open_data()

    def test_missing_or_wrong_zip_is_an_explicit_error(self):
        path = self.fixture.root / "evidence.zip"
        with self.assertRaisesRegex(FileNotFoundError, "evidence ZIP is missing"):
            verify_evidence_zip(ROOT, path)
        path.write_bytes(b"not the reviewed archive")
        with self.assertRaisesRegex(ValueError, "ZIP size or SHA-256 mismatch"):
            verify_evidence_zip(ROOT, path)


class ClassificationConfigurationTests(unittest.TestCase):
    def test_proposed_preprocessing_configuration(self):
        config = load_preprocessing(ROOT)
        self.assertEqual((config["version"], config["crop_size"], config["interpolation"], config["antialias"]),
                         ("1.0.0", 224, "bilinear", True))
        self.assertEqual(config["train"], {
            "scale": [0.8, 1.0], "ratio": [0.75, 1.333333], "horizontal_flip_probability": 0.5,
            "color_jitter": {"brightness": 0.1, "contrast": 0.1, "saturation": 0.1},
        })
        self.assertEqual(config["evaluation"], {"resize_shorter_side": 256})
        self.assertEqual(config["mean"], [0.485, 0.456, 0.406])
        self.assertEqual(config["std"], [0.229, 0.224, 0.225])

    def test_loader_defaults_and_worker_settings(self):
        self.assertEqual(LoaderSettings.for_split("train"), LoaderSettings(shuffle=True))
        self.assertEqual(LoaderSettings.for_split("val"), LoaderSettings())
        self.assertEqual(LoaderSettings.for_split("train", num_workers=2, persistent_workers=True, pin_memory=True),
                         LoaderSettings(num_workers=2, persistent_workers=True, pin_memory=True, shuffle=True))
        for options in ({"persistent_workers": True}, {"num_workers": -1}, {"num_workers": 0.5},
                        {"batch_size": 0}, {"batch_size": True}, {"seed": -1}, {"seed": 2**63},
                        {"pin_memory": 1}, {"shuffle": "False"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                LoaderSettings.for_split("train", **options)

    def test_eval_loaders_require_order_and_full_coverage(self):
        for split in ("val", "test"):
            for options in ({"shuffle": True}, {"drop_last": True}):
                with self.subTest(split=split, options=options), self.assertRaisesRegex(ValueError, "historical order"):
                    LoaderSettings.for_split(split, **options)

    def test_shared_decoder_can_verify_captured_bytes_and_keep_rgb(self):
        for mode, encoding, pixel in (("RGB", "JPEG", (10, 20, 30)), ("RGB", "PNG", (10, 20, 30)),
                                      ("RGBA", "PNG", (10, 20, 30, 0))):
            payload, details = BytesIO(), {}
            with Image.new(mode, (9, 4), pixel) as image:
                image.save(payload, format=encoding)
            with decode_rgb(BytesIO(payload.getvalue()), details) as rgb:
                self.assertEqual((details["format"], details["mode"], rgb.mode, rgb.size),
                                 (encoding, mode, "RGB", (9, 4)))
                with Image.open(payload) as original, original.convert("RGB") as reference:
                    self.assertEqual(rgb.tobytes(), reference.tobytes())
