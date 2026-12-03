"""Tests for the from-scratch rotation-invariant uniform LBP descriptor."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.lbp import (
    compute_uniform_lbp,
    extract_lbp_features,
    extract_lbp_features_from_rgb,
    make_lbp_feature_dictionary,
    rotation_invariant_uniform_mapping,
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


class TestLBP(unittest.TestCase):
    def test_output_shape_and_dictionary(self):
        image = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
        features = extract_lbp_features(image)
        self.assertEqual(features.shape, (170,))

        dictionary = make_lbp_feature_dictionary()
        self.assertEqual(dictionary["number_of_features"], 170)
        self.assertEqual(len(dictionary["features"]), 170)
        self.assertEqual(dictionary["features"][0]["name"], "LBP_global_bin_0")
        for entry in dictionary["features"]:
            self.assertIn("preprocessing", entry)
            self.assertEqual(entry["resolution"], [128, 128])

    def test_no_nan_or_infinity(self):
        image = np.random.default_rng(42).integers(
            0, 256, size=(32, 32), dtype=np.uint8
        )
        features = extract_lbp_features(image)
        self.assertTrue(np.isfinite(features).all())

    def test_constant_image(self):
        image = np.full((24, 24), 100, dtype=np.uint8)
        features = extract_lbp_features(image).reshape(17, 10)

        # Every neighbour equals its centre, so every raw bit is 1.  This is
        # the uniform eight-one pattern and therefore belongs to bin 8.
        expected = np.zeros(10, dtype=np.float32)
        expected[8] = 1.0
        for histogram in features:
            np.testing.assert_array_equal(histogram, expected)

        labels = compute_uniform_lbp(image)
        self.assertTrue(np.all(labels == 8))

    def test_histograms_are_normalized(self):
        image = np.random.default_rng(7).integers(
            0, 256, size=(35, 37), dtype=np.uint8
        )
        histograms = extract_lbp_features(image).reshape(17, 10)
        np.testing.assert_allclose(histograms.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue(np.all(histograms >= 0.0))
        self.assertTrue(np.all(histograms <= 1.0))

    def test_rotation_invariant_uniform_mapping(self):
        raw_codes = np.array([
            0b00000000,  # zero 1-bits -> bin 0
            0b00011111,  # five adjacent 1-bits -> bin 5
            0b11110001,  # rotated five-adjacent-ones pattern -> bin 5
            0b10000001,  # two 1-bits joined across the circular boundary
            0b11111111,  # eight 1-bits -> bin 8
            0b01010101,  # eight transitions -> non-uniform bin 9
        ], dtype=np.uint8)
        expected = np.array([0, 5, 5, 2, 8, 9], dtype=np.uint8)
        np.testing.assert_array_equal(
            rotation_invariant_uniform_mapping(raw_codes), expected
        )

    def test_rgb_numpy_preprocessing_wrapper(self):
        rgb = np.random.default_rng(21).integers(
            0, 256, size=(48, 64, 3), dtype=np.uint8
        )
        actual = extract_lbp_features_from_rgb(rgb)

        grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(grayscale, (128, 128), interpolation=cv2.INTER_AREA)
        expected = extract_lbp_features(resized)

        self.assertEqual(actual.shape, (170,))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(actual, expected)

    def test_pil_style_preprocessing_wrapper(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        rgb[:, :, 0] = 180
        image = PILStyleImage(rgb)

        features = extract_lbp_features_from_rgb(image)

        self.assertEqual(image.converted_mode, "RGB")
        self.assertEqual(features.shape, (170,))
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
