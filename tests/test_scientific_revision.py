"""Independent numerical checks for the Milestone 1 scientific revision."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.color import channel_statistics, extract_color_features
from cse480.glcm import build_symmetric_glcm, calculate_glcm_properties
from cse480.hog import compute_cell_histograms
from cse480.knn_v2 import Neighbors
from cse480.lbp import compute_uniform_lbp
from cse480.lbp_v2 import compute_uniform_lbp_v2, extract_lbp_features_v2
from cse480.preprocessing import histogram_equalization, contrast_stretching
from cse480.sift_bovw import encode_bovw_histogram


class ScientificReferenceTests(unittest.TestCase):
    def test_euclidean_keeps_exact_match_ahead_of_next_float32_value(self):
        one = np.float32(1)
        train = np.array([[np.nextafter(one, np.float32(2)), 1], [1, 1]], dtype=np.float32)
        query = np.array([[1, 1]], dtype=np.float32)
        model = Neighbors(train, np.array([7, 9]), "euclidean")
        np.testing.assert_array_equal(model.indices(query, 2), [[1, 0]])
        np.testing.assert_array_equal(model.predict(query, 1), [9])

    def test_order_against_scalar_reference_and_exact_ties(self):
        train = np.array([[0, 0], [1, 0], [1, 0], [0, 1], [-1, 0]])
        query = np.array([[1, 0], [1, .2], [0, 0]])
        labels = np.array([0, 3, 4, 4, 5])
        for distance in ("euclidean", "cosine"):
            model = Neighbors(train, labels, distance)
            expected = []
            for q in query:
                def key(index):
                    t = train[index]
                    if distance == "euclidean":
                        return sum((float(i) - float(j))**2 for i, j in zip(q, t)), index
                    norm = float(np.linalg.norm(q) * np.linalg.norm(t))
                    similarity = sum(float(i)*float(j) for i, j in zip(q, t)) / norm if norm else 0.0
                    return 1.0 - similarity, index
                expected.append(sorted(range(len(train)), key=key))
            np.testing.assert_array_equal(model.indices(query, 5), expected)
            np.testing.assert_array_equal(model.indices(query, 2), np.asarray(expected)[:, :2])
            self.assertEqual(model.predict(query[:1], 2).item(), 3)

    def test_lbp_exact_flat_and_center_extrema(self):
        x = np.full((3, 3), 79, dtype=np.float64)
        self.assertEqual(compute_uniform_lbp_v2(x).item(), 8)
        x[1, 1] = 100
        self.assertEqual(compute_uniform_lbp_v2(x).item(), 0)
        x[1, 1] = 0
        self.assertEqual(compute_uniform_lbp_v2(x).item(), 8)

    def test_lbp_rotation_and_positive_affine_on_tie_rich_input(self):
        x = np.random.default_rng(42).integers(0, 6, size=(170, 180)).astype(np.float64)
        old = compute_uniform_lbp(x)
        self.assertGreater(np.count_nonzero(np.rot90(old) != compute_uniform_lbp(np.rot90(x))), 0)
        new = compute_uniform_lbp_v2(x)
        np.testing.assert_array_equal(np.rot90(new), compute_uniform_lbp_v2(np.rot90(x)))
        np.testing.assert_array_equal(new, compute_uniform_lbp_v2((x - x.mean()) / x.std()))
        features = extract_lbp_features_v2(x)
        self.assertEqual(features.shape, (170,))
        np.testing.assert_allclose(features.reshape(17, 10).sum(axis=1), 1, atol=2e-7)

    def test_color_moments_and_constant_color_histograms(self):
        np.testing.assert_allclose(channel_statistics(np.array([0, 2])), [1, 1, 0, -2])
        image = np.full((8, 8, 3), (255, 0, 0), dtype=np.uint8)
        features = extract_color_features(image)
        for start, count, expected in [(24, 16, 15), (40, 16, 0), (56, 16, 0), (72, 18, 0)]:
            np.testing.assert_array_equal(features[start:start+count], np.eye(count)[expected])

    def test_glcm_from_alternating_neighbors(self):
        image = np.array([[0, 2, 0], [2, 0, 2]], dtype=np.uint8)
        expected = np.zeros((16, 16))
        expected[0, 2] = expected[2, 0] = 0.5
        matrix = build_symmetric_glcm(image, distance=1, angle_degrees=0)
        np.testing.assert_array_equal(matrix, expected)
        np.testing.assert_allclose(calculate_glcm_properties(matrix), [4, 2, .2, 2**-.5, -1])

    def test_hog_orientation_vote_for_known_45_degree_ramp(self):
        rows, cols = np.indices((128, 128))
        cell = compute_cell_histograms(rows + cols)[3, 3]
        expected = np.zeros(9)
        expected[2] = .75 * 256 * np.sqrt(8)
        expected[3] = .25 * 256 * np.sqrt(8)
        np.testing.assert_allclose(cell, expected, rtol=5e-6, atol=1e-4)

    def test_preprocessing_known_lookup_tables(self):
        values = np.array([[10, 10, 20, 30]], dtype=np.uint8)
        np.testing.assert_array_equal(contrast_stretching(values), [[0, 0, 127, 255]])
        np.testing.assert_array_equal(histogram_equalization(values), [[0, 0, 127, 255]])

    def test_bovw_counts_and_l1_normalization(self):
        class Vocabulary:
            cluster_centers_ = np.array([[0.0] * 128, [2.0] * 128])

            def predict(self, values):
                return np.argmin(((values[:, None, :] - self.cluster_centers_)**2).sum(axis=2), axis=1)

        sample = np.array([[0.0] * 128, [.1] * 128, [2.1] * 128])
        np.testing.assert_allclose(encode_bovw_histogram(sample, Vocabulary()), [2/3, 1/3])
