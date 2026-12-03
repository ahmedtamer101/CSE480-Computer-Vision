"""Independent preprocessing configurations for the CSE480 LBP ablation.

The existing preprocessing functions and unchanged 170-feature LBP extractor
are reused. Each configuration changes only one item relative to the baseline.
"""

import cv2
import numpy as np

from cse480.lbp import extract_lbp_features
from cse480.preprocessing import (
    contrast_stretching,
    gaussian_filter,
    histogram_equalization,
    intensity_normalization,
    mean_filter,
    median_filter,
)


ABLATION_CONFIGS = (
    {
        "key": "baseline_128",
        "display_name": "Baseline 128x128",
        "size": 128,
        "operation": "none",
        "processing_order": "RGB → grayscale → resize 128x128 → LBP",
    },
    {
        "key": "mean_3x3",
        "display_name": "Mean filter 3x3",
        "size": 128,
        "operation": "mean_3x3",
        "processing_order": (
            "RGB → grayscale → resize 128x128 → mean filter 3x3 → LBP"
        ),
    },
    {
        "key": "gaussian_5x5",
        "display_name": "Gaussian filter 5x5",
        "size": 128,
        "operation": "gaussian_5x5_sigma_1",
        "processing_order": (
            "RGB → grayscale → resize 128x128 → Gaussian filter 5x5, sigma=1 → LBP"
        ),
    },
    {
        "key": "median_3x3",
        "display_name": "Median filter 3x3",
        "size": 128,
        "operation": "median_3x3",
        "processing_order": (
            "RGB → grayscale → resize 128x128 → median filter 3x3 → LBP"
        ),
    },
    {
        "key": "histogram_equalization",
        "display_name": "Histogram equalization",
        "size": 128,
        "operation": "histogram_equalization",
        "processing_order": (
            "RGB → grayscale → resize 128x128 → histogram equalization → LBP"
        ),
    },
    {
        "key": "contrast_stretching",
        "display_name": "Contrast stretching",
        "size": 128,
        "operation": "contrast_stretching",
        "processing_order": (
            "RGB → grayscale → resize 128x128 → contrast stretching → LBP"
        ),
    },
    {
        "key": "intensity_normalization",
        "display_name": "Intensity normalization",
        "size": 128,
        "operation": "per_image_zscore",
        "processing_order": (
            "RGB → grayscale → resize 128x128 → per-image z-score normalization → LBP"
        ),
    },
    {
        "key": "resize_96",
        "display_name": "Resize 96x96",
        "size": 96,
        "operation": "none",
        "processing_order": "RGB → grayscale → resize original image to 96x96 → LBP",
    },
    {
        "key": "resize_64",
        "display_name": "Resize 64x64",
        "size": 64,
        "operation": "none",
        "processing_order": "RGB → grayscale → resize original image to 64x64 → LBP",
    },
)
CONFIG_BY_KEY = {configuration["key"]: configuration for configuration in ABLATION_CONFIGS}


def _to_rgb_uint8(image):
    """Convert a PIL image or RGB array to a finite contiguous uint8 array."""
    if hasattr(image, "convert"):
        rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a PIL image or RGB array with shape (H, W, 3)")
    if not np.issubdtype(rgb.dtype, np.number) or not np.isfinite(rgb).all():
        raise ValueError("RGB image must contain finite numeric values")
    values = rgb.astype(np.float32)
    if values.min() < 0 or values.max() > 255:
        raise ValueError("RGB image values must be between 0 and 255")
    return np.ascontiguousarray(np.rint(values).astype(np.uint8))


def preprocess_for_lbp_ablation(image, configuration_key):
    """Apply exactly one documented ablation configuration to one image."""
    if configuration_key not in CONFIG_BY_KEY:
        raise ValueError(f"Unknown preprocessing configuration: {configuration_key}")
    configuration = CONFIG_BY_KEY[configuration_key]
    rgb = _to_rgb_uint8(image)
    grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    size = configuration["size"]
    processed = cv2.resize(
        grayscale,
        (size, size),
        interpolation=cv2.INTER_AREA,
    )

    operation = configuration["operation"]
    if operation == "none":
        return processed
    if operation == "mean_3x3":
        return mean_filter(processed, kernel_size=3)
    if operation == "gaussian_5x5_sigma_1":
        return gaussian_filter(processed, kernel_size=5, sigma=1.0)
    if operation == "median_3x3":
        return median_filter(processed, kernel_size=3)
    if operation == "histogram_equalization":
        return histogram_equalization(processed)
    if operation == "contrast_stretching":
        return contrast_stretching(processed)
    if operation == "per_image_zscore":
        return intensity_normalization(processed)
    raise RuntimeError(f"Unsupported operation: {operation}")


def extract_lbp_ablation_features(image, configuration_key):
    """Preprocess one image, then call the unchanged 170-feature LBP code."""
    processed = preprocess_for_lbp_ablation(image, configuration_key)
    features = extract_lbp_features(processed)
    if features.shape != (170,) or features.dtype != np.float32:
        raise RuntimeError("Invalid LBP ablation feature vector")
    if not np.isfinite(features).all():
        raise RuntimeError("Non-finite LBP ablation feature value")
    return features


def verify_baseline_matrices(new_matrices, original_matrices):
    """Require exact TRAIN/VAL equality with the previously validated LBP.

    Matching matrices prove that the new baseline has not accidentally changed
    grayscale conversion, resize interpolation, LBP calculation, or row order.
    """
    reports = {}
    for split_name in ("train", "val"):
        if split_name not in new_matrices or split_name not in original_matrices:
            raise RuntimeError(f"Missing {split_name.upper()} baseline matrix")
        new = np.asarray(new_matrices[split_name])
        original = np.asarray(original_matrices[split_name])
        if new.shape != original.shape:
            raise RuntimeError(
                f"Baseline reproducibility failed for {split_name.upper()}: "
                f"new shape {new.shape} != original shape {original.shape}. "
                "Stop before running the remaining ablations."
            )
        exact = np.array_equal(new, original)
        maximum_difference = float(np.max(np.abs(new - original)))
        reports[split_name] = {
            "exact_matrix_match": bool(exact),
            "maximum_absolute_difference": maximum_difference,
        }
        if not exact:
            raise RuntimeError(
                f"Baseline reproducibility failed for {split_name.upper()}: "
                f"the new and original LBP matrices differ "
                f"(maximum absolute difference {maximum_difference}). "
                "Stop before running the remaining ablations and investigate "
                "preprocessing, software versions, and row ordering."
            )
    return reports


def verify_baseline_accuracy(actual_accuracy, expected_accuracy=0.125):
    """Require the previously validated 12.5000% Euclidean 1-NN baseline."""
    actual = float(actual_accuracy)
    expected = float(expected_accuracy)
    if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
        raise RuntimeError(
            "Baseline reproducibility failed: Euclidean 1-NN VAL accuracy "
            f"was {actual * 100:.4f}%, expected {expected * 100:.4f}%. "
            "Stop before running or selecting among the remaining ablations."
        )
    return actual


def ablation_metadata():
    """Return serializable configuration metadata in experiment order."""
    return {
        "descriptor": "unchanged rotation-invariant uniform LBP",
        "feature_count": 170,
        "classifier": "1-NN Euclidean",
        "standardization": "fit on TRAIN only",
        "independent_configurations": True,
        "configurations": [dict(configuration) for configuration in ABLATION_CONFIGS],
    }
