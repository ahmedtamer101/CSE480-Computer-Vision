"""Small tests that do not download the Oxford-IIIT Pet dataset."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.color import extract_color_features, make_color_feature_dictionary
from cse480.knn import fit_standardizer, nearest_indices, predict_1nn, predict_knn
from cse480.preprocessing import (
    mean_filter, gaussian_filter, median_filter, histogram_256,
    histogram_equalization, contrast_stretching, intensity_normalization,
)


class TestPreprocessing(unittest.TestCase):
    def test_histogram_pixel_count(self):
        img = np.array([[0, 0], [128, 255]], dtype=np.uint8)
        counts = histogram_256(img)
        self.assertEqual(counts.sum(), 4)
        self.assertEqual(counts[0], 2)

    def test_constant_image_no_division_by_zero(self):
        img = np.full((8, 8), 100, dtype=np.uint8)
        np.testing.assert_array_equal(histogram_equalization(img), img)
        np.testing.assert_array_equal(contrast_stretching(img), img)
        self.assertTrue(np.isfinite(intensity_normalization(img)).all())

    def test_filters_keep_image_shape(self):
        img = np.arange(64, dtype=np.uint8).reshape(8, 8)
        for function in [mean_filter, gaussian_filter, median_filter]:
            self.assertEqual(function(img).shape, (8, 8))


class TestColor(unittest.TestCase):
    def test_vector_and_dictionary(self):
        image = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        vector = extract_color_features(image)
        self.assertEqual(vector.shape, (90,))
        self.assertTrue(np.isfinite(vector).all())
        dictionary = make_color_feature_dictionary()
        self.assertEqual(len(dictionary["features"]), 90)
        self.assertEqual(dictionary["features"][0]["name"], "R_mean")


class TestNearestNeighbours(unittest.TestCase):
    def test_known_one_nn_answer(self):
        X = np.array([[0, 0], [1, 1], [5, 5]], dtype=np.float32)
        y = np.array([0, 1, 2])
        query = np.array([[1.1, 1.1]], dtype=np.float32)
        self.assertEqual(predict_1nn(X, y, query).tolist(), [1])

    def test_tie_breaks_with_nearest(self):
        y = np.array([4, 3, 4, 3])
        neighbours = np.array([[1, 0, 2, 3]])
        self.assertEqual(predict_knn(neighbours, y, k=4).tolist(), [3])

    def test_standardizer(self):
        X = np.array([[1, 5], [3, 5]], dtype=np.float32)
        mean, std = fit_standardizer(X)
        self.assertEqual(std[1], 1)
        self.assertTrue(np.isfinite(mean).all())


if __name__ == "__main__":
    unittest.main()
