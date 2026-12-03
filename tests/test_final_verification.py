"""Independent numerical fixtures for the Milestone 1 technical review."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import ndimage
from scipy.stats import kurtosis, skew

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.color import channel_statistics, extract_color_features
from cse480.hog import extract_pooled_hog_features, extract_standard_hog_features
from cse480.knn import fit_standardizer, transform_standardizer
from cse480.lbp_v2 import compute_uniform_lbp_v2
from cse480.preprocessing import gaussian_filter, mean_filter, median_filter


class FinalNumericalVerification(unittest.TestCase):
    def test_constant_midgray_has_zero_dispersion_and_shape_statistics(self):
        rgb = np.full((128, 128, 3), 100, dtype=np.uint8)
        rgb_moments = extract_color_features(rgb)[:12].reshape(3, 4)
        np.testing.assert_array_equal(rgb_moments[:, 1:], np.zeros((3, 3)))

    def test_constant_training_columns_transform_to_zero(self):
        train = np.full((2944, 2), 0.4, dtype=np.float32)
        mean, std = fit_standardizer(train)
        np.testing.assert_array_equal(transform_standardizer(train, mean, std), np.zeros_like(train))

    def test_black_white_and_constant_rgb_hsv_channels(self):
        for gray in (0, 100, 255):
            with self.subTest(gray=gray):
                rgb = np.full((128, 128, 3), gray, dtype=np.uint8)
                moments = extract_color_features(rgb)[:24].reshape(6, 4)
                expected = np.array([gray, gray, gray, 0, 0, gray], dtype=np.float32) / 255
                np.testing.assert_array_equal(moments[:, 0], expected)
                np.testing.assert_array_equal(moments[:, 1:], 0)
        # Red is fixed, blue is zero and green ranges from 0 to 99.
        # HSV has varying hue, fixed full saturation and fixed value 100.
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[:, :, 0] = 100
        rgb[:, :, 1] = np.arange(128) % 100
        moments = extract_color_features(rgb)[:24].reshape(6, 4)
        np.testing.assert_array_equal(moments[[0, 2, 4, 5], 1:], 0)
        np.testing.assert_allclose(moments[[0, 2, 4, 5], 0], [100/255, 0, 1, 100/255])
        self.assertTrue((moments[[1, 3], 1] > 0).all())

    def test_varying_brightness_with_constant_hue(self):
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[:, :, 1] = np.arange(1, 129)
        moments = extract_color_features(rgb)[:24].reshape(6, 4)
        np.testing.assert_array_equal(moments[[0, 2, 3, 4], 1:], 0)
        np.testing.assert_allclose(moments[3, 0], 60/179)
        self.assertGreater(moments[5, 1], 0)

    def test_tiny_nonconstant_color_channel_keeps_standardized_moments(self):
        for dtype in (np.float32, np.float64):
            low = dtype(0.4)
            high = np.nextafter(low, dtype(1))
            moments = channel_statistics(np.array([low, high], dtype=dtype))
            self.assertGreater(moments[1], 0)
            np.testing.assert_allclose(moments[1:], [(float(high) - float(low))/2, 0, -2],
                                       rtol=1e-6, atol=0)

    def test_train_and_validation_use_only_fitted_constant_and_varying_columns(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                train = np.array([[0, .4, 1], [0, .4, 3], [0, .4, 5]], dtype=dtype)
                val = np.array([[99, -.2, 7], [0, .4, 1]], dtype=dtype)
                fit = fit_standardizer(train)
                train_z = transform_standardizer(train, *fit)
                val_z = transform_standardizer(val, *fit)
                np.testing.assert_array_equal(train_z[:, :2], 0)
                np.testing.assert_array_equal(val_z[:, :2], 0)
                sigma = np.sqrt(8/3)
                np.testing.assert_allclose(train_z[:, 2], np.array([-2, 0, 2])/sigma)
                np.testing.assert_allclose(val_z[:, 2], np.array([4, -2])/sigma)
                np.testing.assert_array_equal(val_z[:1], transform_standardizer(val[:1], *fit))

    def test_adjacent_floats_form_a_varying_feature(self):
        for dtype in (np.float32, np.float64):
            for base in (0.4, 1e-12):
                with self.subTest(dtype=dtype, base=base):
                    first = dtype(base)
                    second = np.nextafter(first, dtype(1))
                    third = np.nextafter(second, dtype(1))
                    train = np.array([[first], [second]], dtype=dtype)
                    fit = fit_standardizer(train)
                    # Two equally weighted observations are always one
                    # population standard deviation either side of the mean.
                    np.testing.assert_array_equal(transform_standardizer(train, *fit), [[-1], [1]])
                    np.testing.assert_array_equal(transform_standardizer(np.array([[third]]), *fit), [[3]])

    def test_invalid_data_cannot_silently_produce_nonfinite_coordinates(self):
        for invalid in (np.nan, np.inf):
            with self.assertRaises(ValueError):
                channel_statistics(np.array([0, invalid]))
            with self.assertRaises(ValueError):
                fit_standardizer([[0], [invalid]])
            with self.assertRaises(ValueError):
                transform_standardizer([[invalid]], *fit_standardizer([[0], [1]]))

    def test_nonconstant_population_moments_against_scipy(self):
        data = np.array([0, 0, 1, 3, 7, 9, 11], dtype=np.float64)
        expected = [data.mean(), data.std(), skew(data), kurtosis(data, fisher=True)]
        np.testing.assert_allclose(channel_statistics(data), expected, rtol=2e-6, atol=2e-7)

    def test_filters_against_scipy_with_reflected_borders(self):
        pixels = np.random.default_rng(480).integers(0, 256, (13, 19), dtype=np.uint8)
        floating = pixels.astype(np.float64)
        mean = ndimage.uniform_filter(floating, size=3, mode="mirror")
        gaussian = ndimage.gaussian_filter(floating, sigma=1, truncate=2, mode="mirror")
        median = ndimage.median_filter(pixels, size=3, mode="mirror")
        np.testing.assert_array_equal(mean_filter(pixels), np.rint(mean))
        np.testing.assert_array_equal(gaussian_filter(pixels), np.rint(gaussian))
        np.testing.assert_array_equal(median_filter(pixels), median)

    def test_uniform_lbp_against_interpolated_samples_and_circular_runs(self):
        image = np.random.default_rng(480).integers(0, 256, (25, 29)).astype(np.float64)
        y, x = np.mgrid[1:24, 1:28]
        bits = []
        for angle in np.arange(8) * np.pi / 4:
            coords = [y - np.sin(angle), x + np.cos(angle)]
            samples = ndimage.map_coordinates(image, coords, order=1, prefilter=False)
            bits.append(samples >= image[1:-1, 1:-1] - 1e-11)
        transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=0), axis=0)
        expected = np.where(transitions <= 2, np.sum(bits, axis=0), 9)
        np.testing.assert_array_equal(compute_uniform_lbp_v2(image), expected)

    def test_spatial_hog_layout_on_a_horizontal_ramp(self):
        image = np.tile(np.arange(128, dtype=np.float32), (128, 1))
        # Every cell votes only at zero degrees. Clipping equalizes the four
        # active components of each block, giving 1 / sqrt(4) after L2-Hys.
        standard = np.zeros((49, 4, 9))
        standard[:, :, 0] = 0.5
        pooled = np.zeros((16, 9))
        pooled[:, 0] = 1
        np.testing.assert_allclose(extract_standard_hog_features(image), standard.ravel(), atol=1e-6)
        np.testing.assert_allclose(extract_pooled_hog_features(image), pooled.ravel(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
