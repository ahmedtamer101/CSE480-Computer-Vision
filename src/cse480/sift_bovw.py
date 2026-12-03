"""SIFT Bag of Visual Words (BoVW) features for CSE480.

OpenCV extracts local SIFT descriptors, scikit-learn fits a visual vocabulary,
and this module implements the L1-normalized histogram encoding.
"""

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans


# Legacy defaults are kept so the completed preliminary 64-word experiment
# remains reproducible.  The corrected assignment workflow passes the required
# 224-pixel size, 200-descriptor limit, and vocabulary size explicitly.
INPUT_SIZE = 128
SIFT_DESCRIPTOR_SIZE = 128
MAX_KEYPOINTS = 128
VOCABULARY_SIZE = 64
REQUIRED_INPUT_SIZE = 224
MAX_DESCRIPTORS_PER_IMAGE = 200
REQUIRED_VOCABULARY_SIZES = (100, 200, 500)
MAX_TRAINING_DESCRIPTORS = 100_000
RANDOM_STATE = 42


def _to_uint8(array, value_name):
    """Convert common 0-255 or normalized 0-1 image arrays to uint8."""
    values = np.asarray(array)
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError(f"{value_name} values must be numeric")
    if not np.isfinite(values).all():
        raise ValueError(f"{value_name} values must be finite")

    numeric = values.astype(np.float32)
    if numeric.min() < 0:
        raise ValueError(f"{value_name} values must not be negative")
    if np.issubdtype(values.dtype, np.floating) and numeric.max() <= 1.0:
        numeric = numeric * 255.0
    if numeric.max() > 255:
        raise ValueError(f"{value_name} values must not exceed 255")
    return np.rint(numeric).astype(np.uint8)


def preprocess_rgb_image(image, input_size=INPUT_SIZE):
    """Convert a PIL/RGB image to uint8 grayscale at a deterministic size."""
    if not isinstance(input_size, (int, np.integer)) or input_size < 1:
        raise ValueError("input_size must be a positive integer")
    if hasattr(image, "convert"):
        rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.asarray(image)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a PIL image or an RGB array with shape (H, W, 3)")
    rgb_uint8 = np.ascontiguousarray(_to_uint8(rgb, "RGB image"))
    grayscale = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    return cv2.resize(
        grayscale,
        (int(input_size), int(input_size)),
        interpolation=cv2.INTER_AREA,
    )


def _validate_grayscale(image):
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("SIFT expects a 2D grayscale image")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("SIFT grayscale input must not be empty")
    return np.ascontiguousarray(_to_uint8(array, "Grayscale image"))


def extract_sift_keypoints_and_descriptors(image, max_keypoints=MAX_KEYPOINTS):
    """Extract at most the requested number of 128-value SIFT descriptors."""
    if max_keypoints < 1:
        raise ValueError("max_keypoints must be positive")

    grayscale = _validate_grayscale(image)
    sift = cv2.SIFT_create(nfeatures=int(max_keypoints))
    keypoints, descriptors = sift.detectAndCompute(grayscale, None)

    if descriptors is None or not keypoints:
        return [], np.empty((0, SIFT_DESCRIPTOR_SIZE), dtype=np.float32)

    descriptors = np.asarray(descriptors, dtype=np.float32)
    if len(keypoints) > max_keypoints:
        strongest = sorted(
            range(len(keypoints)),
            key=lambda index: keypoints[index].response,
            reverse=True,
        )[:max_keypoints]
        keypoints = [keypoints[index] for index in strongest]
        descriptors = descriptors[strongest]

    if descriptors.ndim != 2 or descriptors.shape[1] != SIFT_DESCRIPTOR_SIZE:
        raise RuntimeError("OpenCV returned an invalid SIFT descriptor matrix")
    if not np.isfinite(descriptors).all():
        raise RuntimeError("OpenCV returned non-finite SIFT descriptors")
    return keypoints, descriptors


def extract_sift_descriptors(image, max_keypoints=MAX_KEYPOINTS):
    """Return only the SIFT descriptor matrix for a grayscale image."""
    _, descriptors = extract_sift_keypoints_and_descriptors(
        image,
        max_keypoints=max_keypoints,
    )
    return descriptors


def extract_sift_descriptors_from_rgb(
    image,
    max_keypoints=MAX_KEYPOINTS,
    input_size=INPUT_SIZE,
):
    """Preprocess a PIL/RGB image and return its SIFT descriptors."""
    return extract_sift_descriptors(
        preprocess_rgb_image(image, input_size=input_size),
        max_keypoints=max_keypoints,
    )


def _validate_descriptor_array(descriptors):
    if descriptors is None:
        return np.empty((0, SIFT_DESCRIPTOR_SIZE), dtype=np.float32)
    array = np.asarray(descriptors, dtype=np.float32)
    if array.size == 0:
        return np.empty((0, SIFT_DESCRIPTOR_SIZE), dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != SIFT_DESCRIPTOR_SIZE:
        raise ValueError("SIFT descriptors must have shape (N, 128)")
    if not np.isfinite(array).all():
        raise ValueError("SIFT descriptors must contain only finite values")
    return array


def sample_descriptor_stream(
    descriptor_sets,
    max_descriptors=MAX_TRAINING_DESCRIPTORS,
    random_state=RANDOM_STATE,
):
    """Reservoir-sample a descriptor stream with a fixed memory limit.

    Every descriptor seen in the stream has an equal chance of remaining in
    the final sample.  The same stream order and random state reproduce the
    same sample without collecting unlimited descriptors in memory.
    """
    if max_descriptors < 1:
        raise ValueError("max_descriptors must be positive")

    random_generator = np.random.default_rng(random_state)
    reservoir = np.empty(
        (max_descriptors, SIFT_DESCRIPTOR_SIZE),
        dtype=np.float32,
    )
    stored = 0
    seen = 0

    for descriptor_set in descriptor_sets:
        descriptors = _validate_descriptor_array(descriptor_set)
        for descriptor in descriptors:
            seen += 1
            if stored < max_descriptors:
                reservoir[stored] = descriptor
                stored += 1
            else:
                replacement_index = int(random_generator.integers(0, seen))
                if replacement_index < max_descriptors:
                    reservoir[replacement_index] = descriptor

    return reservoir[:stored].copy()


def _require_train_split(split_name):
    if str(split_name).lower() != "train":
        raise ValueError("The visual vocabulary may be fitted on TRAIN only")


def fit_visual_vocabulary_from_descriptors(
    train_descriptor_sets,
    vocabulary_size=VOCABULARY_SIZE,
    max_sampled_descriptors=MAX_TRAINING_DESCRIPTORS,
    random_state=RANDOM_STATE,
    kmeans_batch_size=1024,
    split_name="train",
):
    """Fit MiniBatchKMeans using a bounded sample of TRAIN descriptors."""
    _require_train_split(split_name)
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be positive")
    if kmeans_batch_size < 1:
        raise ValueError("kmeans_batch_size must be positive")

    sampled = sample_descriptor_stream(
        train_descriptor_sets,
        max_descriptors=max_sampled_descriptors,
        random_state=random_state,
    )
    if len(sampled) < vocabulary_size:
        raise ValueError(
            "Not enough TRAIN descriptors to fit the requested vocabulary"
        )

    return fit_visual_vocabulary_from_sampled_descriptors(
        sampled,
        vocabulary_size=vocabulary_size,
        random_state=random_state,
        kmeans_batch_size=kmeans_batch_size,
        split_name=split_name,
    )


def fit_visual_vocabulary_from_sampled_descriptors(
    sampled_train_descriptors,
    vocabulary_size=VOCABULARY_SIZE,
    random_state=RANDOM_STATE,
    kmeans_batch_size=1024,
    split_name="train",
):
    """Fit one vocabulary from a reusable, already sampled TRAIN matrix."""
    _require_train_split(split_name)
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be positive")
    if kmeans_batch_size < 1:
        raise ValueError("kmeans_batch_size must be positive")

    sampled = _validate_descriptor_array(sampled_train_descriptors)
    if len(sampled) < vocabulary_size:
        raise ValueError(
            "Not enough sampled TRAIN descriptors to fit the vocabulary"
        )

    vocabulary = MiniBatchKMeans(
        n_clusters=vocabulary_size,
        random_state=random_state,
        batch_size=min(kmeans_batch_size, len(sampled)),
        n_init=3,
    )
    vocabulary.fit(sampled)
    vocabulary.cse480_fitted_split_ = "train"
    vocabulary.cse480_sampled_descriptors_ = int(len(sampled))
    return vocabulary


def fit_visual_vocabulary(
    train_images,
    vocabulary_size=VOCABULARY_SIZE,
    max_sampled_descriptors=MAX_TRAINING_DESCRIPTORS,
    random_state=RANDOM_STATE,
    kmeans_batch_size=1024,
    split_name="train",
    input_size=INPUT_SIZE,
    max_keypoints=MAX_KEYPOINTS,
):
    """Extract descriptors from TRAIN images and fit the visual vocabulary."""
    _require_train_split(split_name)

    def descriptor_sets():
        for item in train_images:
            image = item[0] if isinstance(item, tuple) else item
            yield extract_sift_descriptors_from_rgb(
                image,
                max_keypoints=max_keypoints,
                input_size=input_size,
            )

    return fit_visual_vocabulary_from_descriptors(
        descriptor_sets(),
        vocabulary_size=vocabulary_size,
        max_sampled_descriptors=max_sampled_descriptors,
        random_state=random_state,
        kmeans_batch_size=kmeans_batch_size,
        split_name="train",
    )


def encode_bovw_histogram(descriptors, vocabulary):
    """Assign SIFT descriptors to visual words and build an L1 histogram."""
    if not hasattr(vocabulary, "cluster_centers_"):
        raise ValueError("Vocabulary must be fitted before BoVW encoding")
    centers = np.asarray(vocabulary.cluster_centers_)
    if centers.ndim != 2 or centers.shape[1] != SIFT_DESCRIPTOR_SIZE:
        raise ValueError("Vocabulary centers must have shape (K, 128)")

    number_of_words = centers.shape[0]
    histogram = np.zeros(number_of_words, dtype=np.float32)
    descriptor_array = _validate_descriptor_array(descriptors)
    if len(descriptor_array) == 0:
        return histogram

    word_indices = np.asarray(
        vocabulary.predict(descriptor_array),
        dtype=np.int64,
    )
    if np.any(word_indices < 0) or np.any(word_indices >= number_of_words):
        raise RuntimeError("Vocabulary returned an invalid visual-word index")

    histogram = np.bincount(
        word_indices,
        minlength=number_of_words,
    ).astype(np.float32)
    total = histogram.sum()
    if total > 0:
        histogram /= total
    if not np.isfinite(histogram).all():
        raise RuntimeError("Invalid BoVW histogram")
    return histogram


def extract_bovw_features_from_rgb(
    image,
    vocabulary,
    max_keypoints=MAX_KEYPOINTS,
    input_size=INPUT_SIZE,
):
    """Extract SIFT from a PIL/RGB image and encode its BoVW histogram."""
    descriptors = extract_sift_descriptors_from_rgb(
        image,
        max_keypoints=max_keypoints,
        input_size=input_size,
    )
    features = encode_bovw_histogram(descriptors, vocabulary)
    expected_size = len(np.asarray(vocabulary.cluster_centers_))
    if features.shape != (expected_size,):
        raise RuntimeError("BoVW histogram size does not match the vocabulary")
    return features


def make_sift_bovw_feature_dictionary(
    vocabulary_size=VOCABULARY_SIZE,
    input_size=INPUT_SIZE,
    max_keypoints=MAX_KEYPOINTS,
):
    """Describe every L1-normalized SIFT-BoVW histogram column."""
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be positive")
    if not isinstance(input_size, (int, np.integer)) or input_size < 1:
        raise ValueError("input_size must be a positive integer")
    if not isinstance(max_keypoints, (int, np.integer)) or max_keypoints < 1:
        raise ValueError("max_keypoints must be a positive integer")
    preprocessing = (
        "RGB converted to uint8 grayscale and resized to "
        f"{int(input_size)}x{int(input_size)} using OpenCV INTER_AREA; "
        f"at most {int(max_keypoints)} OpenCV SIFT descriptors per image"
    )
    entries = []
    for word_index in range(vocabulary_size):
        entries.append({
            "index": word_index,
            "name": f"SIFT_BoVW_word_{word_index}",
            "method": "sift_bag_of_visual_words",
            "how_computed": (
                "L1-normalized count of image SIFT descriptors assigned to "
                f"TRAIN-fitted visual word {word_index}"
            ),
            "preprocessing": preprocessing,
            "resolution": [int(input_size), int(input_size)],
            "parameters": {
                "sift_descriptor_size": SIFT_DESCRIPTOR_SIZE,
                "maximum_keypoints_per_image": int(max_keypoints),
                "vocabulary_size": vocabulary_size,
                "vocabulary_algorithm": "MiniBatchKMeans",
                "vocabulary_fit_split": "TRAIN only",
                "random_state": RANDOM_STATE,
                "maximum_sampled_train_descriptors": MAX_TRAINING_DESCRIPTORS,
                "histogram_normalization": "L1",
            },
        })

    return {
        "feature_set": "sift_bovw",
        "number_of_features": vocabulary_size,
        "features": entries,
    }
