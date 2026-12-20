"""Synthetic archive and runtime cache tests."""

import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from milestone2.archives import complete_cache, extract_tar, inspect_cache, prepare_cache, verify_archives, verify_archive


def make_tar(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members:
            if isinstance(content, tarfile.TarInfo):
                archive.addfile(content)
            else:
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.staging = self.root / "staging"
        self.staging.mkdir()
        self.archive = self.root / "images.tar.gz"

    def test_matching_size_and_hash(self):
        archive = self.root / "file"
        archive.write_bytes(b"abc")
        expected = {"size": 3, "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
        self.assertEqual(verify_archive(archive, expected)["status"], "PASS")

    def test_incorrect_size_and_hash(self):
        archive = self.root / "file"
        archive.write_bytes(b"abc")
        with self.subTest("incorrect size"):
            result = verify_archive(archive, {"size": 4, "sha256": hashlib.sha256(b"abc").hexdigest()})
            self.assertEqual((result["status"], result["size"]), ("FAILED", 3))
        with self.subTest("incorrect hash"):
            result = verify_archive(archive, {"size": 3, "sha256": hashlib.sha256(b"xyz").hexdigest()})
            self.assertEqual(result["status"], "FAILED")

    def test_missing_archive_is_reported(self):
        result = verify_archive(self.archive, {"size": 10, "sha256": "0" * 64})
        self.assertEqual(result["status"], "FAILED")
        self.assertIsNone(result["sha256"])

    def test_valid_tar_extraction_with_explicit_and_implied_directories(self):
        directory = tarfile.TarInfo("./images/")
        directory.type = tarfile.DIRTYPE
        metadata = tarfile.TarInfo("./")
        metadata.type = tarfile.DIRTYPE
        make_tar(self.archive, [
            ("", metadata), ("", directory), ("./images/photo.jpg", b"raw"),
            ("images/sub/extra", b"additional"),
        ])
        report = extract_tar(self.archive, self.staging, "images")
        self.assertEqual((self.staging / "images/photo.jpg").read_bytes(), b"raw")
        self.assertEqual(report["directories"], ["images", "images/sub"])
        self.assertEqual(report["files"][0]["sha256"], hashlib.sha256(b"raw").hexdigest())

    def assert_reject(self, members):
        make_tar(self.archive, [("images/good.jpg", b"safe"), *members])
        with self.assertRaises(ValueError):
            extract_tar(self.archive, self.staging, "images")
        self.assertEqual(list(self.staging.iterdir()), [])

    def test_path_traversal(self):
        self.assert_reject([("images/../../escape", b"bad")])
        self.assertFalse((self.root / "escape").exists())

    def test_absolute_paths(self):
        for name in ("/images/bad", "C:/images/bad", "\\images\\bad"):
            with self.subTest(name=name):
                self.assert_reject([(name, b"bad")])

    def test_links_and_special_members(self):
        for member_type in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.FIFOTYPE):
            with self.subTest(member_type=member_type):
                member = tarfile.TarInfo("images/link")
                member.type = member_type
                member.linkname = "../outside"
                self.assert_reject([("", member)])

    def test_conflicting_duplicate_members(self):
        self.assert_reject([("./images/good.jpg", b"second")])

    def test_file_directory_conflicts_in_both_orders(self):
        first = ("images/conflict", b"data")
        second = ("images/conflict/child", b"data")
        for order in ((first, second), (second, first)):
            with self.subTest(order=order):
                self.assert_reject(list(order))

    def test_unexpected_root(self):
        self.assert_reject([("outside/extra", b"bad")])

    def test_existing_destination_is_preserved(self):
        (self.staging / "images").mkdir()
        existing = self.staging / "images/existing"
        existing.write_bytes(b"user data")
        make_tar(self.archive, [("images/existing", b"archive data")])
        with self.assertRaises(FileExistsError):
            extract_tar(self.archive, self.staging, "images")
        self.assertEqual(existing.read_bytes(), b"user data")

    def cache_fixture(self):
        make_tar(self.archive, [("images/sample.jpg", b"original")])
        annotations = self.root / "annotations.tar.gz"
        make_tar(annotations, [
            ("annotations/README", b"readme"), ("annotations/trainval.txt", b"trainval"),
            ("annotations/test.txt", b"test"), ("annotations/trimaps/sample.png", b"trimap"),
        ])
        specs = {
            path.name: {"root": path.name.split(".")[0], "size": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in (self.archive, annotations)
        }
        return self.root / "runtime/cache", specs, verify_archives(self.root, specs)

    def test_incomplete_cache_detection_and_recovery(self):
        cache, specs, verified = self.cache_fixture()
        prepared = prepare_cache(cache, self.root, specs, verified)
        self.assertEqual(prepared["status"], "STAGED")
        self.assertEqual(inspect_cache(cache, specs)["status"], "INCOMPLETE")
        marker = cache / "user-file"
        marker.write_bytes(b"preserve")
        with self.assertRaisesRegex(ValueError, "fresh runtime cache path"):
            prepare_cache(cache, self.root, specs, verified)
        fresh = cache.with_name("recovery")
        rebuilt = complete_cache(fresh, specs, prepare_cache(fresh, self.root, specs, verified))
        self.assertEqual(rebuilt["status"], "BUILT")
        self.assertEqual(marker.read_bytes(), b"preserve")

    def test_completed_cache_reuse_and_spec_fingerprint_mismatch(self):
        cache, specs, verified = self.cache_fixture()
        complete_cache(cache, specs, prepare_cache(cache, self.root, specs, verified))
        self.assertEqual(prepare_cache(cache, self.root, specs, verified)["status"], "VERIFIED")
        changed = {**specs, self.archive.name: {**specs[self.archive.name], "sha256": "0" * 64}}
        self.assertEqual(inspect_cache(cache, changed)["status"], "INVALID")

    def test_completed_cache_same_size_content_tampering(self):
        cache, specs, verified = self.cache_fixture()
        complete_cache(cache, specs, prepare_cache(cache, self.root, specs, verified))
        (cache / "extracted/images/sample.jpg").write_bytes(b"modified")
        status = inspect_cache(cache, specs)
        self.assertEqual(status["status"], "INVALID")
        self.assertIn("sample.jpg", status["error"])

    def test_verified_copy_rejects_changed_source_bytes(self):
        cache, specs, verified = self.cache_fixture()
        with self.archive.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Copied archive verification failed"):
            prepare_cache(cache, self.root, specs, verified)
        self.assertEqual(inspect_cache(cache, specs)["status"], "INCOMPLETE")
