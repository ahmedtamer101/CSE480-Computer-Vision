"""Exercise the phase workflow end to end with synthetic evidence."""

from pathlib import Path
import tempfile
import unittest

from milestone2.archives import complete_cache, prepare_cache, verify_archives
from milestone2.audit import audit_dataset, classify_inventory, verify_readme
from milestone2.evidence import AuditRun
from milestone2.files import read_json, sha256_file
from milestone2.splits import verify_frozen_inputs, verify_official_lists, verify_splits, write_split_snapshot

from test_archives import make_tar
from test_audit import make_pair
from test_splits import write_fixture


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.config = write_fixture(self.source)
        self.phase = self.root / "CSE480/Milestone2/dataset"
        self.audit = self.phase / "audit"
        self.stage = self.root / "synthetic-data"
        self.archives = self.phase / "archives"
        self.archives.mkdir(parents=True)
        self.readme = b"Trimap annotations\n1. Foreground\n2. Background\n3. Not classified\n"

    def prepare(self, *, damaged=None):
        frozen = verify_frozen_inputs(self.source, self.config)
        tables, _ = verify_official_lists(self.source / "annotations", self.config)
        for table in tables.values():
            for row in table:
                _, mask = make_pair(self.stage, row.image_id)
                if row.image_id == damaged:
                    mask.write_bytes(b"broken")
        annotations = self.source / "annotations"
        make_tar(self.archives / "images.tar.gz", [
            *((path.relative_to(self.stage).as_posix(), path.read_bytes()) for path in sorted((self.stage / "images").glob("*.jpg"))),
            ("images/extra.jpg", b"non-official"),
        ])
        make_tar(self.archives / "annotations.tar.gz", [
            ("annotations/README", self.readme),
            ("annotations/trainval.txt", (annotations / "trainval.txt").read_bytes()),
            ("annotations/test.txt", (annotations / "test.txt").read_bytes()),
            *((path.relative_to(self.stage).as_posix(), path.read_bytes())
              for path in sorted((self.stage / "annotations/trimaps").glob("*.png"))),
        ])
        specs = {
            path.name: {"size": path.stat().st_size, "sha256": sha256_file(path), "root": path.name.split(".")[0]}
            for path in self.archives.iterdir()
        }
        run = AuditRun(self.phase, self.audit, {"python": "synthetic fixture"})
        fingerprint = "1" * 64
        run.write("source", {"status": "PASS", "sha256": fingerprint})
        run.write("frozen_inputs", frozen)
        verified = verify_archives(self.archives, specs)
        run.write("drive_archives", {"status": "PASS", "files": verified})
        cache_root = self.root / "cache"
        prepared = prepare_cache(cache_root, self.archives, specs, verified)
        run.write("cache_preparation", prepared)
        cache = complete_cache(cache_root, specs, prepared)
        run.write("cache", cache)
        dataset = Path(cache["dataset"])
        inventory = read_json(cache_root / "inventory.json")
        run.write("archive_inventory", inventory)
        tables, official = verify_official_lists(dataset / "annotations", self.config)
        run.write("official_lists", official)
        run.write("trimap_readme", verify_readme(dataset / "annotations/README", {}))
        rows, splits = verify_splits(self.source, tables, self.config, frozen)
        run.write("splits", splits)
        write_split_snapshot(self.source, run.directory / "split_snapshot", self.config, splits, fingerprint, official)
        indexes, classification = classify_inventory(inventory, rows)
        run.write("inventory_classification", classification)
        return run, dataset, rows, indexes

    def test_completed_summary_counts_and_snapshot_fingerprints(self):
        run, dataset, rows, indexes = self.prepare()
        with run.record_stream() as emit:
            audit_dataset(dataset, rows, indexes, emit)
        completion = run.finish(rows, self.config)
        self.assertEqual(completion["dataset_readiness"], "PASS")
        self.assertEqual(completion["audited_records"], 6)
        self.assertEqual(completion["files_sha256"]["per_image.jsonl"], sha256_file(run.directory / "per_image.jsonl"))
        summary = read_json(run.directory / "summary.json")
        self.assertEqual(summary["by_split"]["train"]["audited_records"], 2)
        self.assertEqual(summary["overall"]["trimap_pixel_counts"], {"1": 6, "2": 12, "3": 18})
        self.assertEqual(summary["overall"]["native_dimensions"]["image"]["width"], {"min": 3, "max": 3})
        self.assertEqual(read_json(run.directory / "inventory_classification.json")["additional_file_count"], 1)
        self.assertEqual((run.directory / "split_snapshot/splits/train_indices.npy").read_bytes(),
                         (self.source / "splits/train_indices.npy").read_bytes())
        self.assertEqual(run.finish(rows, self.config), completion)

    def test_completed_evidence_reuse_detects_changed_files(self):
        run, dataset, rows, indexes = self.prepare()
        with run.record_stream() as emit:
            audit_dataset(dataset, rows, indexes, emit)
        run.finish(rows, self.config)
        (run.directory / "summary.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from its recorded fingerprints"):
            run.finish(rows, self.config)

    def test_failed_audit_cannot_report_pass(self):
        run, dataset, rows, indexes = self.prepare(damaged="Beagle_1")
        with run.record_stream() as emit:
            audit_dataset(dataset, rows, indexes, emit)
        completion = run.finish(rows, self.config)
        self.assertEqual((completion["audit_status"], completion["dataset_readiness"]), ("COMPLETE", "BLOCKED"))
        problems = read_json(run.directory / "anomalies.json")
        self.assertEqual((problems[0]["code"], problems[0]["image_id"], problems[0]["split"]),
                         ("corrupt_mask", "Beagle_1", "train"))

    def test_interrupted_or_partial_audit_cannot_be_complete(self):
        run, dataset, rows, indexes = self.prepare()
        records = audit_dataset(dataset, rows, indexes, emit=lambda _: None)
        with run.record_stream() as emit:
            emit(records[0])
        with self.assertRaisesRegex(ValueError, "do not match all verified rows"):
            run.finish(rows, self.config)
        self.assertTrue((run.directory / "per_image.jsonl").exists())
        self.assertFalse((run.directory / "completion.json").exists())

    def test_failed_prerequisite_is_recorded_without_completion(self):
        run = AuditRun(self.phase, self.audit, {})
        with self.assertRaises(ValueError), run.stage("source verification"):
            raise ValueError("fixture failure")
        self.assertEqual(read_json(run.directory / "failure.json")["stage"], "source verification")
        with self.assertRaisesRegex(ValueError, "failed run"):
            run.finish({}, self.config)
        self.assertFalse((run.directory / "completion.json").exists())

    def test_output_isolation_and_versioned_exclusive_writes(self):
        historical = self.root / "CSE480/results"
        historical.mkdir(parents=True)
        protected = historical / "existing.json"
        protected.write_text("preserve", encoding="utf-8")
        for destination in (historical, self.phase / "archives", self.phase / "archives/sub"):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                AuditRun(self.phase, destination, {})
        first = AuditRun(self.phase, self.audit, {})
        second = AuditRun(self.phase, self.audit, {})
        self.assertNotEqual(first.directory, second.directory)
        with self.assertRaises(FileExistsError):
            first.write("started", {"replacement": True})
        self.assertEqual(protected.read_text(encoding="utf-8"), "preserve")
