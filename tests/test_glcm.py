"""Tests for the from-scratch GLCM descriptor."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.glcm import (
    ANGLES,
    DISTANCES,
    build_symmetric_glcm,
    calculate_glcm_properties,
    extract_glcm_features,
    extract_glcm_features_from_rgb,
    make_glcm_feature_dictionary,
    quantize_grayscale,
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


class TestGLCM(unittest.TestCase):
    def test_output_shape_and_dictionary(self):
        image = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32) % 256
        features = extract_glcm_features(image)
        self.assertEqual(features.shape, (40,))

        dictionary = make_glcm_feature_dictionary()
        self.assertEqual(dictionary["number_of_features"], 40)
        self.assertEqual(len(dictionary["features"]), 40)
        self.assertEqual(
            dictionary["features"][0]["name"],
            "GLCM_d1_a0_contrast",
        )
        for index, entry in enumerate(dictionary["features"]):
            self.assertEqual(entry["index"], index)
            self.assertIn("name", entry)
            self.assertIn("method", entry)
            self.assertIn("how_computed", entry)
            self.assertIn("preprocessing", entry)
            self.assertEqual(entry["resolution"], [128, 128])

    def test_glcms_are_symmetric_and_normalized(self):
        image = np.arange(49, dtype=np.uint8).reshape(7, 7) * 5
        quantized = quantize_grayscale(image)

        for distance in DISTANCES:
            for angle in ANGLES:
                matrix = build_symmetric_glcm(quantized, distance, angle)
                self.assertEqual(matrix.shape, (16, 16))
                self.assertTrue(np.isfinite(matrix).all())
                self.assertTrue(np.all(matrix >= 0))
                np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
                self.assertAlmostEqual(float(matrix.sum()), 1.0, places=12)

    def test_no_nan_or_infinity(self):
        image = np.random.default_rng(42).integers(
            0, 256, size=(32, 32), dtype=np.uint8
        )
        features = extract_glcm_features(image)
        self.assertTrue(np.isfinite(features).all())

    def test_known_property_values(self):
        matrix = np.zeros((16, 16), dtype=np.float64)
        matrix[0, 1] = 0.5
        matrix[1, 0] = 0.5

        # Both pairs differ by one level.  They are perfectly negatively
        # correlated because one level rises exactly when the other falls.
        expected = np.array([
            1.0,
            1.0,
            0.5,
            np.sqrt(0.5),
            -1.0,
        ], dtype=np.float32)
        np.testing.assert_allclose(
            calculate_glcm_properties(matrix), expected, atol=1e-7
        )

    def test_constant_image(self):
        image = np.full((24, 24), 100, dtype=np.uint8)
        properties = extract_glcm_features(image).reshape(8, 5)

        # No gray-level difference gives zero contrast and dissimilarity.
        # A single occupied matrix cell gives homogeneity and energy of one.
        # Correlation uses the documented safe value of one for zero variance.
        expected = np.array([0, 0, 1, 1, 1], dtype=np.float32)
        for row in properties:
            np.testing.assert_allclose(row, expected, atol=1e-7)

    def test_rgb_numpy_preprocessing_wrapper(self):
        rgb = np.random.default_rng(21).integers(
            0, 256, size=(48, 64, 3), dtype=np.uint8
        )
        actual = extract_glcm_features_from_rgb(rgb)

        grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(grayscale, (128, 128), interpolation=cv2.INTER_AREA)
        expected = extract_glcm_features(resized)

        self.assertEqual(actual.shape, (40,))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(actual, expected)

    def test_pil_style_preprocessing_wrapper(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        rgb[:, :, 1] = 180
        image = PILStyleImage(rgb)

        features = extract_glcm_features_from_rgb(image)

        self.assertEqual(image.converted_mode, "RGB")
        self.assertEqual(features.shape, (40,))
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
