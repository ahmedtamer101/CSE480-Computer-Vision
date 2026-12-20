"""Synthetic JPEG, native trimap, and file-pairing tests."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from milestone2.audit import audit_pair, classify_inventory, verify_readme
from milestone2.splits import Row


def make_pair(dataset, image_id, pixels=(1, 2, 2, 3, 3, 3), size=(3, 2)):
    image = dataset / f"images/{image_id}.jpg"
    mask = dataset / f"annotations/trimaps/{image_id}.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    mask.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", size, color=(10, 20, 30)) as jpeg:
        jpeg.save(image)
    with Image.new("P", size) as palette_mask:
        palette_mask.putpalette([0, 0, 0] * 256)
        palette_mask.putdata(pixels)
        palette_mask.save(mask)
    return image, mask


class ImageMaskTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.row = Row("Beagle_1", 1)
        self.image, self.mask = make_pair(self.root, self.row.image_id)

    def audit(self):
        inventory = {
            "files": [{"path": path.relative_to(self.root).as_posix()} for path in sorted(self.root.rglob("*"))
                      if path.is_file()],
            "directories": [],
        }
        indexes, report = classify_inventory(inventory, {"train": [self.row]})
        return audit_pair(self.root, indexes, "train", 0, self.row), report

    def codes(self):
        row, _ = self.audit()
        self.assertEqual(row["status"], "BLOCKED")
        return {issue["code"] for issue in row["anomalies"]}

    def test_valid_jpeg_and_unconverted_palette_trimap(self):
        row, _ = self.audit()
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["mask"]["mode"], "P")
        self.assertEqual(row["mask"]["dtype"], "uint8")
        self.assertEqual(row["mask"]["dimensions"], [3, 2])
        self.assertTrue(row["image"]["rgb_convertible"])

    def test_missing_image(self):
        self.image.unlink()
        self.assertEqual(self.codes(), {"missing_image"})

    def test_missing_mask(self):
        self.mask.unlink()
        self.assertEqual(self.codes(), {"missing_mask"})

    def test_corrupt_image(self):
        self.image.write_bytes(self.image.read_bytes()[:-12])
        self.assertEqual(self.codes(), {"corrupt_image"})

    def test_corrupt_mask(self):
        self.mask.write_bytes(self.mask.read_bytes()[:-25])
        self.assertEqual(self.codes(), {"corrupt_mask"})

    def test_dimension_mismatch(self):
        with Image.new("L", (2, 2), 1) as smaller:
            smaller.save(self.mask)
        self.assertEqual(self.codes(), {"dimension_mismatch"})

    def test_invalid_mask_values(self):
        make_pair(self.root, self.row.image_id, pixels=(0, 1, 2, 3, 4, 4))
        row, _ = self.audit()
        self.assertEqual(row["anomalies"], [{"code": "invalid_mask_values", "labels": [0, 4]}])
        self.assertEqual(row["mask"]["raw_pixel_counts"]["4"], 2)

    def test_empty_pet_foreground(self):
        make_pair(self.root, self.row.image_id, pixels=(2, 2, 2, 3, 3, 3))
        self.assertEqual(self.codes(), {"empty_pet_foreground"})

    def test_exact_raw_mask_pixel_counts(self):
        row, _ = self.audit()
        self.assertEqual(row["mask"]["raw_labels"], [1, 2, 3])
        self.assertEqual(row["mask"]["trimap_pixel_counts"], {"1": 1, "2": 2, "3": 3})

    def test_pairing_uses_exact_image_id(self):
        self.mask.rename(self.mask.with_name("Beagle_10.png"))
        row, report = self.audit()
        self.assertEqual(row["image_id"], "Beagle_1")
        self.assertEqual(row["anomalies"][0]["path"], "annotations/trimaps/Beagle_1.png")
        self.assertEqual(report["additional_file_count"], 1)
        self.assertEqual(report["non_official_files"][0]["path"], "annotations/trimaps/Beagle_10.png")

    def test_nested_alias_is_reported_even_with_an_exact_pair(self):
        alias = self.image.parent / "nested" / "beagle_1.JPEG"
        alias.parent.mkdir()
        alias.write_bytes(self.image.read_bytes())
        row, report = self.audit()
        self.assertEqual(row["anomalies"][0]["code"], "ambiguous_image_path")
        self.assertEqual(len(row["anomalies"][0]["candidates"]), 2)
        self.assertEqual(report["additional_file_count"], 1)

    def test_multichannel_mask_is_not_converted(self):
        with Image.new("RGB", (3, 2), (1, 2, 3)) as color_mask:
            color_mask.save(self.mask)
        self.assertEqual(self.codes(), {"invalid_mask_array"})

    def test_verify_trimap_readme_block_and_inline_styles(self):
        readme = self.root / "README"
        for text in (
            "Trimap annotations\n---\n\n1. Foreground\n2. Background\n3. Not classified\n",
            "Trimaps use these pixels: 1: Pet 2: Background 3: Border\n",
        ):
            with self.subTest(text=text):
                readme.write_text(text, encoding="utf-8")
                result = verify_readme(readme, {"future_instance_foreground": [1]})
                self.assertEqual(result["status"], "PASS")

    def test_wrong_or_unrelated_readme_policy_blocks(self):
        readme = self.root / "README"
        for text in (
            "Trimaps: 1. Background 2. Foreground 3. Border\n",
            "Other numbers: 1. Pet 2. Background 3. Border\n",
        ):
            with self.subTest(text=text):
                readme.write_text(text, encoding="utf-8")
                self.assertEqual(verify_readme(readme, {})["status"], "BLOCKED")
