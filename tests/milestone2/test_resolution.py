"""Test reviewed anomaly matching, full membership and sealed resolution evidence."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from milestone2.archives import compare_archive_members, complete_cache, prepare_cache, verify_archives
from milestone2.audit import audit_dataset, classify_inventory, decode_rgb, expected_path, verify_readme
from milestone2.evidence import AuditRun
from milestone2.files import read_json, sha256_file, write_json
from milestone2.resolution import (
    CONFIG_PATH, EMPTY_CODE, FORMAT_CODE, POLICY_PATH, ROW_FIELDS, eligibility_counts, load_policy,
    resolve_records, run_resolution, verify_resolution,
)
from milestone2.splits import (
    FEATURE_INVENTORY_PATH, LOCK_PATH, MANIFEST_ROOT, read_manifest, source_inputs, verify_frozen_inputs,
    verify_official_lists, verify_splits, write_split_snapshot,
)

from test_archives import make_tar
from test_audit import make_pair
from test_splits import write_fixture


ROOT = Path(__file__).resolve().parents[2]
RELEASE_POLICY_SHA256 = "fcd15c13d3d8125b83effefbd06da72e9c2a0067828f8315c662f0d6be184092"


def fingerprint_tree(directory):
    return {path.relative_to(directory).as_posix(): sha256_file(path)
            for path in directory.rglob("*") if path.is_file()}


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / CONFIG_PATH)
        self.policy = load_policy(ROOT, self.config, RELEASE_POLICY_SHA256)

    def test_policy_hash_and_dataset_hash_are_independent(self):
        with self.assertRaisesRegex(ValueError, "policy SHA-256 mismatch"):
            load_policy(ROOT, self.config, "0" * 64)
        self.config["split_sha256"]["train"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen dataset fingerprints"):
            load_policy(ROOT, self.config, RELEASE_POLICY_SHA256)

    def test_release_membership_order_and_exact_counts_on_synthetic_media_observations(self):
        original_hashes = {name: sha256_file(ROOT / name) for name in source_inputs(self.config)}
        self.assertEqual(original_hashes, source_inputs(self.config))
        cases = {(case["split"], case["matrix_row"]): case for case in self.policy["known_anomalies"]}
        raw, evidence = [], {}
        for split in ("train", "val", "test"):
            rows = read_manifest(ROOT / MANIFEST_ROOT / f"{split}_row_manifest.csv", 37)
            for index, row in enumerate(rows):
                case = cases.get((split, index), {})
                image_path, mask_path = (expected_path(kind, row.image_id) for kind in ("image", "mask"))
                image = {"path": image_path, "candidate_paths": [image_path], "dimensions": [3, 2],
                         "rgb_convertible": True, "format": case.get("image_format", "JPEG"),
                         "mode": case.get("image_mode", "RGB")}
                mask = {"path": mask_path, "candidate_paths": [mask_path], "dimensions": [3, 2],
                        "pixel_array_shape": [2, 3], "dtype": "uint8", "format": "PNG",
                        "raw_labels": [1, 2, 3], "trimap_pixel_counts": {"1": 1, "2": 2, "3": 3}}
                issues = []
                if case:
                    self.assertEqual((row.image_id, row.class_id), (case["image_id"], case["class_id"]))
                    evidence.update({path: {"status": "PASS"} for path in (image_path, mask_path)})
                    issues.append({"code": case["code"]})
                    if case["code"] == FORMAT_CODE:
                        issues[0]["actual"] = "PNG"
                    else:
                        mask.update(raw_labels=[2], trimap_pixel_counts={"1": 0, "2": 6, "3": 0})
                raw.append({"split": split, "matrix_row": index, "image_id": row.image_id, "class_id": row.class_id,
                            "image": image, "mask": mask, "anomalies": issues})
        unchanged = deepcopy(raw)
        manifest, anomalies, confirmed = resolve_records(raw, self.policy, evidence)
        self.assertEqual(raw, unchanged)
        self.assertEqual(len(manifest), 7349)
        self.assertEqual(len(confirmed), 18)
        self.assertEqual([tuple(row[field] for field in ROW_FIELDS) for row in raw],
                         [tuple(row[field] for field in ROW_FIELDS) for row in manifest])
        self.assertEqual(eligibility_counts(manifest), self.policy["expected_counts"])
        self.assertEqual(eligibility_counts(manifest)["semantic_supervision_available"],
                         {"train": 2937, "val": 736, "test": 3662, "total": 7335})
        self.assertEqual(sum(issue["severity"] == "warning" for issue in anomalies), 4)
        self.assertEqual(sum(issue["severity"] == "unavailable_supervision" for issue in anomalies), 14)
        self.assertEqual({name: sha256_file(ROOT / name) for name in original_hashes}, original_hashes)

    def test_shared_decoder_uses_pillow_rgb_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pet.jpg"
            for encoding, mode, color in (("JPEG", "RGB", (10, 20, 30)), ("PNG", "RGB", (1, 2, 3)),
                                          ("PNG", "RGBA", (1, 2, 3, 0))):
                with self.subTest(encoding=encoding, mode=mode):
                    with Image.new(mode, (3, 2), color) as image:
                        image.save(path, format=encoding)
                    details = {}
                    with Image.open(path) as original, original.convert("RGB") as expected, decode_rgb(path, details) as rgb:
                        self.assertEqual((details["format"], details["mode"], rgb.mode), (encoding, mode, "RGB"))
                        self.assertEqual(rgb.tobytes(), expected.tobytes())
                        if mode == "RGBA":
                            self.assertEqual(rgb.getpixel((0, 0)), (1, 2, 3))


class SyntheticRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.phase = self.root / "dataset"
        self.archives = self.phase / "archives"
        self.archives.mkdir(parents=True)
        self.source = self.root / "source"
        self.config = write_fixture(self.source)
        synthetic = self.root / "synthetic"
        self.tables, _ = verify_official_lists(self.source / "annotations", self.config)
        for table in self.tables.values():
            for row in table:
                if row.image_id == "Abyssinian_3":
                    make_pair(synthetic, row.image_id, pixels=(2,) * 6)
                else:
                    image, _ = make_pair(synthetic, row.image_id)
                    if row.image_id == "Beagle_1":
                        with Image.new("RGBA", (3, 2), (12, 23, 34, 0)) as rgba:
                            rgba.save(image, format="PNG")
        make_tar(self.archives / "images.tar.gz", [
            (path.relative_to(synthetic).as_posix(), path.read_bytes()) for path in sorted(synthetic.glob("images/*.jpg"))
        ])
        make_tar(self.archives / "annotations.tar.gz", [
            ("annotations/README", b"Trimaps\n1. Foreground\n2. Background\n3. Not classified\n"),
            *((f"annotations/{name}.txt", (self.source / f"annotations/{name}.txt").read_bytes())
              for name in self.tables),
            *((path.relative_to(synthetic).as_posix(), path.read_bytes())
              for path in sorted(synthetic.glob("annotations/trimaps/*.png"))),
        ])
        self.config["archives"] = {
            path.name: {"size": path.stat().st_size, "sha256": sha256_file(path), "root": path.name.split(".")[0]}
            for path in self.archives.iterdir()
        }
        corpus = self.config["archives"]
        inventory_path, lock_path = self.source / FEATURE_INVENTORY_PATH, self.source / LOCK_PATH
        inventory = read_json(inventory_path)
        inventory.update(annotations_sha256=corpus["annotations.tar.gz"]["sha256"],
                         images_sha256=corpus["images.tar.gz"]["sha256"])
        inventory_path.write_text(json.dumps(inventory), encoding="utf-8")
        self.config["feature_manifest_sha256"] = sha256_file(inventory_path)
        lock = read_json(lock_path)
        lock.update(annotation_sha256=corpus["annotations.tar.gz"]["sha256"],
                    feature_manifest_sha256=self.config["feature_manifest_sha256"])
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        self.config["validation_lock_sha256"] = sha256_file(lock_path)
        self.config["trimap_policy"] = {"raw_labels": {"1": "pet", "2": "background", "3": "unclassified"}}
        config_path = self.source / CONFIG_PATH
        config_path.parent.mkdir(parents=True)
        write_json(config_path, self.config)
        self.cache_root = self.root / "cache"
        self.original = self.build_original_audit()
        self.policy = read_json(ROOT / POLICY_PATH)
        self.policy["historical_test_exposure"] = self.config["historical_test_exposure"]
        self.policy["source_audit"].update(run_id=self.original.name, bundle_sha256="1" * 64,
                                           audited_records=6, clean_records=4, anomaly_count=2)
        self.policy["dataset_identity"] = {
            key: sha256_file(config_path) if key == "phase1b_config_sha256" else self.config[key]
            for key in self.policy["dataset_identity"]
        }
        self.policy["known_anomalies"] = [
            {"split": "train", "matrix_row": 0, "image_id": "Beagle_1", "class_id": 1, "code": FORMAT_CODE,
             "image_format": "PNG", "image_mode": "RGBA", "mask_raw_labels": [1, 2, 3]},
            {"split": "test", "matrix_row": 0, "image_id": "Abyssinian_3", "class_id": 0, "code": EMPTY_CODE,
             "mask_raw_labels": [2]},
        ]
        membership = {"train": 2, "val": 2, "test": 2, "total": 6}
        supervision = {"train": 2, "val": 2, "test": 1, "total": 5}
        self.policy["expected_counts"] = {
            "split_membership": membership, "classification_eligible": membership,
            "semantic_supervision_available": supervision, "instance_supervision_available": supervision,
        }
        write_json(self.source / POLICY_PATH, self.policy)
        self.digest = sha256_file(self.source / POLICY_PATH)

    def build_original_audit(self):
        run = AuditRun(self.phase, self.phase / "audit", {"fixture": True})
        run.write("source", {"status": "PASS", "sha256": "1" * 64})
        frozen = verify_frozen_inputs(self.source, self.config)
        run.write("frozen_inputs", frozen)
        specs = self.config["archives"]
        archives = verify_archives(self.archives, specs)
        run.write("drive_archives", {"status": "PASS", "files": archives})
        prepared = prepare_cache(self.cache_root, self.archives, specs, archives)
        run.write("cache_preparation", prepared)
        cache = complete_cache(self.cache_root, specs, prepared)
        run.write("cache", cache)
        self.dataset = Path(cache["dataset"])
        inventory = read_json(self.cache_root / "inventory.json")
        run.write("archive_inventory", inventory)
        tables, official = verify_official_lists(self.dataset / "annotations", self.config)
        run.write("official_lists", official)
        run.write("trimap_readme", verify_readme(self.dataset / "annotations/README", self.config["trimap_policy"]))
        rows, splits = verify_splits(self.source, tables, self.config, frozen)
        run.write("splits", splits)
        write_split_snapshot(self.source, run.directory / "split_snapshot", self.config, splits, "1" * 64, official)
        indexes, classification = classify_inventory(inventory, rows)
        run.write("inventory_classification", classification)
        with run.record_stream() as emit:
            audit_dataset(self.dataset, rows, indexes, emit)
        run.finish(rows, self.config)
        return run.directory

    def resolve(self):
        return run_resolution(self.source, "2" * 64, self.digest, self.phase, self.cache_root, {})

    def test_sealed_run_retains_original_audit_and_eligibility(self):
        historical = fingerprint_tree(self.original)
        original_data = fingerprint_tree(self.archives)
        cache_data = fingerprint_tree(self.cache_root)
        directory, result = self.resolve()
        self.assertEqual(historical, fingerprint_tree(self.original))
        self.assertEqual(original_data, fingerprint_tree(self.archives))
        self.assertEqual(cache_data, fingerprint_tree(self.cache_root))
        self.assertNotEqual(directory, self.original)
        self.assertEqual(result, verify_resolution(directory))
        self.assertEqual(result["original_completion_sha256"], historical["completion.json"])
        self.assertEqual(read_json(self.original / "completion.json")["dataset_readiness"], "BLOCKED")
        self.assertEqual(result["readiness"]["dataset_identity_and_structure"]["status"], "PASS")
        self.assertEqual(result["readiness"]["classification"]["status"], "READY")
        for task in ("semantic_segmentation", "instance_segmentation"):
            self.assertEqual(result["readiness"][task]["training"], "PENDING_APPROVAL")
            self.assertEqual(result["readiness"][task]["evaluation"], "PENDING_APPROVAL")
        self.assertIsNone(read_json(directory / "approval.json")["provenance"])
        self.assertEqual(read_json(directory / "archive_comparison.json")["status"], "PASS")
        self.assertEqual(len(read_json(directory / "archive_comparison.json")["files"]), 4)
        manifest = [json.loads(line) for line in (directory / "eligibility.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(read_json(directory / "summary.json")["counts"], self.policy["expected_counts"])
        affected = {row["image_id"]: row for row in manifest if row["reason_codes"]}
        self.assertEqual(affected["Beagle_1"]["reason_codes"], ["verified_png_in_jpg"])
        self.assertTrue(affected["Beagle_1"]["instance_supervision_available"])
        empty = affected["Abyssinian_3"]
        self.assertTrue(empty["classification_eligible"])
        self.assertFalse(empty["semantic_supervision_available"])
        self.assertFalse(empty["instance_supervision_available"])
        self.assertEqual(set(empty), {*ROW_FIELDS, "classification_eligible", "semantic_supervision_available",
                                      "instance_supervision_available", "anomaly_codes", "reason_codes", "policy_version"})
        native = [json.loads(line) for line in (directory / "per_image.jsonl").read_text(encoding="utf-8").splitlines()]
        clean = next(row for row in native if row["image_id"] == "Beagle_3")
        self.assertEqual(clean["mask"]["trimap_pixel_counts"]["1"], 1)
        self.assertTrue(next(row for row in manifest if row["image_id"] == "Beagle_3")["instance_supervision_available"])

    def test_missing_original_completion_prevents_readiness(self):
        (self.original / "completion.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing completion evidence"):
            self.resolve()
        output, = (self.phase / "audit").glob("phase1b2-*")
        self.assertEqual(read_json(output / "failure.json")["stage"], "original audit evidence verification")
        with self.assertRaisesRegex(ValueError, "Missing completion evidence"):
            verify_resolution(output)

    def test_missing_referenced_evidence_prevents_readiness(self):
        (self.original / "summary.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing referenced audit evidence"):
            self.resolve()

    def test_original_evidence_tampering_prevents_readiness(self):
        (self.original / "summary.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Audit evidence fingerprint mismatch"):
            self.resolve()

    def test_resolution_evidence_tampering_prevents_readiness(self):
        directory, _ = self.resolve()
        (directory / "eligibility.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Audit evidence fingerprint mismatch"):
            verify_resolution(directory)

    def test_archive_member_mismatch_is_detected(self):
        path = self.dataset / "images/Beagle_1.jpg"
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        comparisons = compare_archive_members(self.cache_root / "archives/images.tar.gz", "images", self.dataset,
                                              ["images/Beagle_1.jpg", "images/Missing_1.jpg"])
        self.assertEqual(comparisons["images/Beagle_1.jpg"]["status"], "BLOCKED")
        self.assertEqual(comparisons["images/Missing_1.jpg"]["status"], "MISSING_ARCHIVE_MEMBER")

    def test_unexpected_findings_cannot_be_waived(self):
        def audit_changed_cache(dataset, rows, indexes, emit, progress=None):
            (dataset / "images/Beagle_1.jpg").write_bytes(b"corrupt reviewed PNG")
            with Image.new("RGB", (3, 2)) as media:
                media.save(dataset / "images/Beagle_2.jpg", format="GIF")
                media.save(dataset / "images/Abyssinian_2.jpg", format="PNG")
            with Image.new("L", (3, 2), 2) as mask:
                mask.save(dataset / "annotations/trimaps/Beagle_3.png")
            with Image.new("L", (3, 2), 3) as mask:
                mask.save(dataset / "annotations/trimaps/Abyssinian_3.png")
            return audit_dataset(dataset, rows, indexes, emit, progress)

        with patch("milestone2.resolution.audit_dataset", side_effect=audit_changed_cache):
            directory, result = self.resolve()
        self.assertTrue(all(report["status"] == "BLOCKED" for report in result["readiness"].values()))
        anomalies = read_json(directory / "anomalies.json")
        self.assertTrue(all(issue["severity"] == "fatal" for issue in anomalies))
        by_record = {(issue.get("image_id"), issue["code"]) for issue in anomalies}
        self.assertTrue({("Beagle_1", "corrupt_image"), ("Beagle_1", "reviewed_anomaly_not_confirmed"),
                         ("Beagle_2", FORMAT_CODE), ("Abyssinian_2", FORMAT_CODE),
                         ("Beagle_3", EMPTY_CODE), ("Abyssinian_3", "reviewed_anomaly_not_confirmed")} <= by_record)
