"""Independent mathematical fixtures and approval-gate checks for the revision."""

from collections import Counter
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from cse480.glcm import extract_glcm_features
from cse480.glcm_v3 import extract_glcm_features_v3, glcm_entropy_bits, make_glcm_feature_dictionary_v3
from run_milestone1_supplementary_test import CONFIRMATION, authorize


class GLCMEntropyTests(unittest.TestCase):
    def test_analytic_entropies_and_zero_cells(self):
        matrix = np.zeros((16, 16))
        matrix[0, 0] = 1
        self.assertEqual(glcm_entropy_bits(matrix), 0)
        matrix[0, 0] = .5
        matrix[0, 1] = matrix[1, 0] = .25
        self.assertEqual(glcm_entropy_bits(matrix), 1.5)
        self.assertEqual(glcm_entropy_bits(np.full((16, 16), 1 / 256)), 8)

    def test_invalid_entropy_input(self):
        for matrix in (np.zeros((16, 16)), np.ones((1, 1)), np.full((16, 16), np.nan)):
            with self.subTest(shape=matrix.shape), self.assertRaises(ValueError):
                glcm_entropy_bits(matrix)
        matrix = np.zeros((16, 16))
        matrix[0, :2] = [-.1, 1.1]
        with self.assertRaises(ValueError):
            glcm_entropy_bits(matrix)

    def test_all_offsets_against_independent_pair_counting(self):
        levels = [[0, 1, 2, 3], [3, 1, 2, 3], [1, 0, 2, 1], [1, 2, 0, 1]]
        image = np.array(levels, dtype=np.uint8) * 16
        actual = extract_glcm_features_v3(image).reshape(8, 6)
        np.testing.assert_array_equal(actual[:, :5].ravel(), extract_glcm_features(image))
        offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, 2), (-2, 2), (-2, 0), (-2, -2)]
        for i, (dy, dx) in enumerate(offsets):
            pairs = Counter()
            for y, row in enumerate(levels):
                for x, first in enumerate(row):
                    if 0 <= y + dy < 4 and 0 <= x + dx < 4:
                        second = levels[y + dy][x + dx]
                        pairs[first, second] += 1
                        pairs[second, first] += 1
            count = sum(pairs.values())
            expected = sum((frequency / count) * math.log2(count / frequency) for frequency in pairs.values())
            self.assertAlmostEqual(float(actual[i, 5]), expected, places=6)

    def test_dictionary_matches_offset_layout(self):
        dictionary = make_glcm_feature_dictionary_v3()
        self.assertEqual(dictionary["number_of_features"], 48)
        self.assertEqual([row["index"] for row in dictionary["features"]], list(range(48)))
        entropy = dictionary["features"][5::6]
        self.assertEqual([row["name"] for row in entropy],
                         [f"GLCM_d{d}_a{a}_entropy" for d in (1, 2) for a in (0, 45, 90, 135)])
        self.assertTrue(all(row["parameters"]["log_base"] == 2 for row in entropy))


class StageBGateTests(unittest.TestCase):
    def test_read_only_is_available_and_execution_requires_exact_confirmation(self):
        digest = "a" * 64
        authorize(False, None, None, digest)
        authorize(True, digest, CONFIRMATION, digest)
        for specified, confirmation in ((None, CONFIRMATION), (digest, None), (digest, "approve")):
            with self.assertRaises(PermissionError):
                authorize(True, specified, confirmation, digest)
        with self.assertRaises(ValueError):
            authorize(True, "b" * 64, CONFIRMATION, digest)
        with self.assertRaises(ValueError):
            authorize(False, digest, CONFIRMATION, digest)
