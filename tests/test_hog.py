"""Tests for the from-scratch Standard and Pooled HOG descriptors."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.hog import (
    compute_cell_histograms,
    compute_gradients,
    extract_pooled_hog_features,
    extract_pooled_hog_features_from_rgb,
    extract_standard_hog_features,
    extract_standard_hog_features_from_rgb,
    make_pooled_hog_feature_dictionary,
    make_standard_hog_feature_dictionary,
    preprocess_rgb_image,
)


class PILStyleImage:
    """Small stand-in for the conversion interface provided by PIL images."""

    def __init__(self, pixels):
        self.pixels = pixels
        self.converted_mode = None

    def convert(self, mode):
        self.converted_mode = mode
        return self

    def __array__(self, dtype=None, copy=None):
        return np.array(self.pixels, dtype=dtype, copy=copy)


class TestHOG(unittest.TestCase):
    def test_output_shapes_and_finite_values(self):
        image = np.random.default_rng(42).integers(
            0, 256, size=(128, 128), dtype=np.uint8
        )
        standard = extract_standard_hog_features(image)
        pooled = extract_pooled_hog_features(image)

        self.assertEqual(standard.shape, (1764,))
        self.assertEqual(pooled.shape, (144,))
        self.assertTrue(np.isfinite(standard).all())
        self.assertTrue(np.isfinite(pooled).all())

    def test_constant_image_is_safe(self):
        image = np.full((128, 128), 100, dtype=np.uint8)
        standard = extract_standard_hog_features(image)
        pooled = extract_pooled_hog_features(image)

        self.assertTrue(np.isfinite(standard).all())
        self.assertTrue(np.isfinite(pooled).all())
        np.testing.assert_array_equal(standard, np.zeros(1764, dtype=np.float32))
        np.testing.assert_array_equal(pooled, np.zeros(144, dtype=np.float32))

    def test_orientation_on_simple_ramps(self):
        horizontal_ramp = np.tile(
            np.arange(128, dtype=np.float32), (128, 1)
        )
        horizontal_magnitude, horizontal_orientation = compute_gradients(
            horizontal_ramp
        )
        self.assertTrue(np.all(horizontal_magnitude > 0))
        np.testing.assert_allclose(horizontal_orientation, 0.0, atol=1e-6)

        cell_histograms = compute_cell_histograms(horizontal_ramp)
        self.assertTrue(np.all(cell_histograms[:, :, 0] > 0))
        np.testing.assert_allclose(cell_histograms[:, :, 1:], 0.0, atol=1e-6)

        vertical_ramp = np.tile(
            np.arange(128, dtype=np.float32)[:, None], (1, 128)
        )
        vertical_magnitude, vertical_orientation = compute_gradients(vertical_ramp)
        self.assertTrue(np.all(vertical_magnitude > 0))
        np.testing.assert_allclose(vertical_orientation, 90.0, atol=1e-6)

    def test_nonzero_regions_are_safely_normalized(self):
        image = np.random.default_rng(7).integers(
            0, 256, size=(128, 128), dtype=np.uint8
        )
        standard_blocks = extract_standard_hog_features(image).reshape(49, 36)
        pooled_regions = extract_pooled_hog_features(image).reshape(16, 9)

        np.testing.assert_allclose(
            np.linalg.norm(standard_blocks, axis=1), 1.0, atol=1e-5
        )
        np.testing.assert_allclose(
            np.linalg.norm(pooled_regions, axis=1), 1.0, atol=1e-5
        )

    def test_rgb_numpy_wrappers(self):
        rgb = np.random.default_rng(21).integers(
            0, 256, size=(48, 64, 3), dtype=np.uint8
        )
        grayscale = preprocess_rgb_image(rgb)

        standard = extract_standard_hog_features_from_rgb(rgb)
        pooled = extract_pooled_hog_features_from_rgb(rgb)

        np.testing.assert_array_equal(
            standard, extract_standard_hog_features(grayscale)
        )
        np.testing.assert_array_equal(
            pooled, extract_pooled_hog_features(grayscale)
        )

    def test_pil_style_wrappers(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        rgb[:, :, 2] = 180
        image = PILStyleImage(rgb)

        standard = extract_standard_hog_features_from_rgb(image)
        pooled = extract_pooled_hog_features_from_rgb(image)

        self.assertEqual(image.converted_mode, "RGB")
        self.assertEqual(standard.shape, (1764,))
        self.assertEqual(pooled.shape, (144,))
        self.assertTrue(np.isfinite(standard).all())
        self.assertTrue(np.isfinite(pooled).all())

    def test_feature_dictionaries(self):
        standard = make_standard_hog_feature_dictionary()
        pooled = make_pooled_hog_feature_dictionary()

        self.assertEqual(standard["number_of_features"], 1764)
        self.assertEqual(len(standard["features"]), 1764)
        self.assertEqual(pooled["number_of_features"], 144)
        self.assertEqual(len(pooled["features"]), 144)

        required_fields = {
            "index",
            "name",
            "method",
            "how_computed",
            "preprocessing",
            "resolution",
        }
        for dictionary in (standard, pooled):
            names = set()
            for index, entry in enumerate(dictionary["features"]):
                self.assertEqual(entry["index"], index)
                self.assertTrue(required_fields.issubset(entry))
                self.assertEqual(entry["resolution"], [128, 128])
                names.add(entry["name"])
            self.assertEqual(len(names), dictionary["number_of_features"])


if __name__ == "__main__":
    unittest.main()
