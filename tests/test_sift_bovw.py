"""Tests for SIFT Bag of Visual Words."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cse480.sift_bovw import (
    MAX_DESCRIPTORS_PER_IMAGE,
    REQUIRED_INPUT_SIZE,
    REQUIRED_VOCABULARY_SIZES,
    encode_bovw_histogram,
    extract_bovw_features_from_rgb,
    extract_sift_keypoints_and_descriptors,
    fit_visual_vocabulary_from_descriptors,
    fit_visual_vocabulary_from_sampled_descriptors,
    make_sift_bovw_feature_dictionary,
    preprocess_rgb_image,
    sample_descriptor_stream,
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


class RoundRobinVocabulary:
    """Predictable fitted-vocabulary stand-in for histogram unit tests."""

    def __init__(self, number_of_words=64):
        self.cluster_centers_ = np.zeros(
            (number_of_words, 128),
            dtype=np.float32,
        )

    def predict(self, descriptors):
        return np.arange(len(descriptors), dtype=np.int64) % len(
            self.cluster_centers_
        )


def checkerboard_image():
    rows, columns = np.indices((128, 128))
    return (((rows // 16 + columns // 16) % 2) * 255).astype(np.uint8)


def synthetic_descriptor_sets():
    random_generator = np.random.default_rng(7)
    return [
        random_generator.normal(
            loc=float(cluster),
            scale=0.05,
            size=(24, 128),
        ).astype(np.float32)
        for cluster in range(4)
    ]


class TestSIFTBoVW(unittest.TestCase):
    def test_sift_descriptor_shape(self):
        keypoints, descriptors = extract_sift_keypoints_and_descriptors(
            checkerboard_image()
        )
        self.assertGreater(len(keypoints), 0)
        self.assertEqual(len(keypoints), len(descriptors))
        self.assertLessEqual(len(keypoints), 128)
        self.assertEqual(descriptors.ndim, 2)
        self.assertEqual(descriptors.shape[1], 128)
        self.assertEqual(descriptors.dtype, np.float32)
        self.assertTrue(np.isfinite(descriptors).all())

    def test_required_224_preprocessing_and_200_descriptor_limit(self):
        grayscale = checkerboard_image()
        rgb = np.repeat(grayscale[:, :, None], 3, axis=2)
        processed = preprocess_rgb_image(rgb, input_size=REQUIRED_INPUT_SIZE)
        keypoints, descriptors = extract_sift_keypoints_and_descriptors(
            processed,
            max_keypoints=MAX_DESCRIPTORS_PER_IMAGE,
        )

        self.assertEqual(REQUIRED_INPUT_SIZE, 224)
        self.assertEqual(MAX_DESCRIPTORS_PER_IMAGE, 200)
        self.assertEqual(REQUIRED_VOCABULARY_SIZES, (100, 200, 500))
        self.assertEqual(processed.shape, (224, 224))
        self.assertLessEqual(len(keypoints), 200)
        self.assertEqual(descriptors.shape, (len(keypoints), 128))
        self.assertEqual(descriptors.dtype, np.float32)
        self.assertTrue(np.isfinite(descriptors).all())

    def test_bovw_shape_normalization_and_finite_values(self):
        descriptors = np.ones((130, 128), dtype=np.float32)
        histogram = encode_bovw_histogram(
            descriptors,
            RoundRobinVocabulary(),
        )
        self.assertEqual(histogram.shape, (64,))
        self.assertEqual(histogram.dtype, np.float32)
        self.assertTrue(np.isfinite(histogram).all())
        self.assertAlmostEqual(float(histogram.sum()), 1.0, places=6)
        self.assertTrue(np.all(histogram >= 0))

    def test_image_with_no_keypoints(self):
        constant = np.full((128, 128), 100, dtype=np.uint8)
        keypoints, descriptors = extract_sift_keypoints_and_descriptors(constant)
        self.assertEqual(keypoints, [])
        self.assertEqual(descriptors.shape, (0, 128))

        histogram = encode_bovw_histogram(
            descriptors,
            RoundRobinVocabulary(),
        )
        np.testing.assert_array_equal(
            histogram,
            np.zeros(64, dtype=np.float32),
        )
        self.assertTrue(np.isfinite(histogram).all())

    def test_rgb_numpy_and_pil_inputs(self):
        grayscale = checkerboard_image()
        rgb = np.repeat(grayscale[:, :, None], 3, axis=2)
        vocabulary = RoundRobinVocabulary()

        numpy_features = extract_bovw_features_from_rgb(rgb, vocabulary)
        pil_image = PILStyleImage(rgb)
        pil_features = extract_bovw_features_from_rgb(pil_image, vocabulary)

        self.assertEqual(preprocess_rgb_image(rgb).shape, (128, 128))
        self.assertEqual(pil_image.converted_mode, "RGB")
        self.assertEqual(numpy_features.shape, (64,))
        self.assertEqual(pil_features.shape, (64,))
        self.assertTrue(np.isfinite(numpy_features).all())
        self.assertTrue(np.isfinite(pil_features).all())
        np.testing.assert_array_equal(numpy_features, pil_features)
        self.assertAlmostEqual(float(numpy_features.sum()), 1.0, places=6)

    def test_histogram_size_follows_required_vocabulary(self):
        descriptors = np.ones((200, 128), dtype=np.float32)
        for vocabulary_size in REQUIRED_VOCABULARY_SIZES:
            vocabulary = RoundRobinVocabulary(vocabulary_size)
            histogram = encode_bovw_histogram(descriptors, vocabulary)
            self.assertEqual(histogram.shape, (vocabulary_size,))
            self.assertEqual(histogram.dtype, np.float32)
            self.assertAlmostEqual(float(histogram.sum()), 1.0, places=6)

    def test_descriptor_sampling_is_bounded_and_reproducible(self):
        descriptor_sets = synthetic_descriptor_sets()
        first = sample_descriptor_stream(
            descriptor_sets,
            max_descriptors=50,
            random_state=42,
        )
        second = sample_descriptor_stream(
            descriptor_sets,
            max_descriptors=50,
            random_state=42,
        )
        self.assertEqual(first.shape, (50, 128))
        np.testing.assert_array_equal(first, second)

    def test_vocabulary_fitting_is_reproducible(self):
        descriptor_sets = synthetic_descriptor_sets()
        first = fit_visual_vocabulary_from_descriptors(
            descriptor_sets,
            vocabulary_size=4,
            max_sampled_descriptors=80,
            random_state=42,
            kmeans_batch_size=32,
            split_name="train",
        )
        second = fit_visual_vocabulary_from_descriptors(
            descriptor_sets,
            vocabulary_size=4,
            max_sampled_descriptors=80,
            random_state=42,
            kmeans_batch_size=32,
            split_name="train",
        )
        np.testing.assert_allclose(
            first.cluster_centers_,
            second.cluster_centers_,
            atol=1e-7,
        )
        self.assertEqual(first.cse480_fitted_split_, "train")
        self.assertEqual(first.cse480_sampled_descriptors_, 80)

    def test_reusable_sample_fits_independent_vocabularies(self):
        sampled = np.concatenate(synthetic_descriptor_sets(), axis=0)
        centers_by_size = {}
        for vocabulary_size in (2, 3, 4):
            vocabulary = fit_visual_vocabulary_from_sampled_descriptors(
                sampled,
                vocabulary_size=vocabulary_size,
                random_state=42,
                kmeans_batch_size=32,
                split_name="train",
            )
            centers_by_size[vocabulary_size] = vocabulary.cluster_centers_
            self.assertEqual(
                vocabulary.cluster_centers_.shape,
                (vocabulary_size, 128),
            )
            self.assertEqual(vocabulary.cse480_fitted_split_, "train")
            self.assertEqual(
                vocabulary.cse480_sampled_descriptors_, len(sampled)
            )

        self.assertEqual(set(centers_by_size), {2, 3, 4})
        with self.assertRaises(ValueError):
            fit_visual_vocabulary_from_sampled_descriptors(
                sampled,
                vocabulary_size=2,
                split_name="val",
            )

    def test_vocabulary_is_train_only_and_encoding_does_not_update_it(self):
        descriptor_sets = synthetic_descriptor_sets()
        with self.assertRaises(ValueError):
            fit_visual_vocabulary_from_descriptors(
                descriptor_sets,
                vocabulary_size=4,
                split_name="val",
            )

        vocabulary = fit_visual_vocabulary_from_descriptors(
            descriptor_sets,
            vocabulary_size=4,
            max_sampled_descriptors=80,
            random_state=42,
            kmeans_batch_size=32,
            split_name="train",
        )
        centers_before_encoding = vocabulary.cluster_centers_.copy()
        validation_descriptors = np.full((10, 128), 1.5, dtype=np.float32)
        histogram = encode_bovw_histogram(
            validation_descriptors,
            vocabulary,
        )

        np.testing.assert_array_equal(
            vocabulary.cluster_centers_,
            centers_before_encoding,
        )
        self.assertEqual(histogram.shape, (4,))
        self.assertAlmostEqual(float(histogram.sum()), 1.0, places=6)

    def test_feature_dictionary_metadata(self):
        dictionary = make_sift_bovw_feature_dictionary()
        self.assertEqual(dictionary["number_of_features"], 64)
        self.assertEqual(len(dictionary["features"]), 64)

        required_fields = {
            "index",
            "name",
            "method",
            "how_computed",
            "preprocessing",
            "resolution",
        }
        names = set()
        for index, entry in enumerate(dictionary["features"]):
            self.assertEqual(entry["index"], index)
            self.assertTrue(required_fields.issubset(entry))
            self.assertEqual(entry["resolution"], [128, 128])
            self.assertEqual(
                entry["parameters"]["vocabulary_fit_split"],
                "TRAIN only",
            )
            names.add(entry["name"])
        self.assertEqual(len(names), 64)

    def test_required_feature_dictionaries(self):
        for vocabulary_size in REQUIRED_VOCABULARY_SIZES:
            dictionary = make_sift_bovw_feature_dictionary(
                vocabulary_size=vocabulary_size,
                input_size=REQUIRED_INPUT_SIZE,
                max_keypoints=MAX_DESCRIPTORS_PER_IMAGE,
            )
            self.assertEqual(
                dictionary["number_of_features"], vocabulary_size
            )
            self.assertEqual(len(dictionary["features"]), vocabulary_size)
            for index, entry in enumerate(dictionary["features"]):
                self.assertEqual(entry["index"], index)
                self.assertEqual(entry["resolution"], [224, 224])
                self.assertEqual(
                    entry["parameters"]["maximum_keypoints_per_image"],
                    200,
                )
                self.assertEqual(
                    entry["parameters"]["vocabulary_size"],
                    vocabulary_size,
                )


if __name__ == "__main__":
    unittest.main()
