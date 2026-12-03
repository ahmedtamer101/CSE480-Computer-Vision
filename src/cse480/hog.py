"""From-scratch Standard HOG and Pooled HOG descriptors.

The implementation uses NumPy for gradients, orientation voting, pooling, and
normalization.  It does not use cv2.HOGDescriptor or skimage.feature.hog.
"""

import cv2
import numpy as np


INPUT_SIZE = 128
CELL_SIZE = 16
NUMBER_OF_BINS = 9
BIN_WIDTH_DEGREES = 180.0 / NUMBER_OF_BINS
CELLS_PER_SIDE = INPUT_SIZE // CELL_SIZE
BLOCK_SIZE_CELLS = 2
BLOCKS_PER_SIDE = CELLS_PER_SIDE - BLOCK_SIZE_CELLS + 1
L2_HYS_CLIP = 0.2
NORMALIZATION_EPSILON = 1e-6


def _validate_grayscale(image, require_fixed_size=False):
    """Return a finite float32 grayscale image after basic validation."""
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("HOG expects a 2D grayscale image")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("Grayscale image values must be numeric")
    if array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("Image must be at least 2x2 pixels")
    if require_fixed_size and array.shape != (INPUT_SIZE, INPUT_SIZE):
        raise ValueError("HOG grayscale input must have shape (128, 128)")

    grayscale = array.astype(np.float32)
    if not np.isfinite(grayscale).all():
        raise ValueError("Grayscale image values must be finite")
    return grayscale


def compute_gradients(image):
    """Calculate gradient magnitude and unsigned orientation in [0, 180)."""
    grayscale = _validate_grayscale(image)
    horizontal = np.empty_like(grayscale)
    vertical = np.empty_like(grayscale)

    # Central differences are used inside the image.  Forward/backward
    # differences provide a gradient at the outer border.
    horizontal[:, 1:-1] = grayscale[:, 2:] - grayscale[:, :-2]
    horizontal[:, 0] = grayscale[:, 1] - grayscale[:, 0]
    horizontal[:, -1] = grayscale[:, -1] - grayscale[:, -2]

    vertical[1:-1, :] = grayscale[2:, :] - grayscale[:-2, :]
    vertical[0, :] = grayscale[1, :] - grayscale[0, :]
    vertical[-1, :] = grayscale[-1, :] - grayscale[-2, :]

    magnitude = np.hypot(horizontal, vertical).astype(np.float32)
    orientation = np.mod(
        np.degrees(np.arctan2(vertical, horizontal)), 180.0
    ).astype(np.float32)
    return magnitude, orientation


def compute_cell_histograms(image):
    """Return the shared 8x8 grid of nine-bin orientation histograms."""
    grayscale = _validate_grayscale(image, require_fixed_size=True)
    magnitude, orientation = compute_gradients(grayscale)
    histograms = np.zeros(
        (CELLS_PER_SIDE, CELLS_PER_SIDE, NUMBER_OF_BINS),
        dtype=np.float32,
    )

    for cell_row in range(CELLS_PER_SIDE):
        row_start = cell_row * CELL_SIZE
        row_stop = row_start + CELL_SIZE
        for cell_column in range(CELLS_PER_SIDE):
            column_start = cell_column * CELL_SIZE
            column_stop = column_start + CELL_SIZE
            cell_magnitude = magnitude[
                row_start:row_stop, column_start:column_stop
            ].ravel()
            cell_orientation = orientation[
                row_start:row_stop, column_start:column_stop
            ].ravel()

            # Split a pixel's vote between its two nearest orientation bins.
            bin_position = cell_orientation / BIN_WIDTH_DEGREES
            lower_bin_unwrapped = np.floor(bin_position).astype(np.int32)
            upper_weight = bin_position - lower_bin_unwrapped
            lower_weight = 1.0 - upper_weight
            lower_bin = lower_bin_unwrapped % NUMBER_OF_BINS
            upper_bin = (lower_bin + 1) % NUMBER_OF_BINS

            histogram = histograms[cell_row, cell_column]
            np.add.at(
                histogram,
                lower_bin,
                cell_magnitude * lower_weight,
            )
            np.add.at(
                histogram,
                upper_bin,
                cell_magnitude * upper_weight,
            )

    return histograms


def _l2_normalize(vector):
    """Safely L2-normalize a vector; an all-zero vector stays all zero."""
    values = np.asarray(vector, dtype=np.float32)
    denominator = np.sqrt(
        np.sum(values * values) + NORMALIZATION_EPSILON**2
    )
    return (values / denominator).astype(np.float32)


def _l2_hys_normalize(vector):
    """Apply L2 normalization, clipping, and a second L2 normalization."""
    normalized = _l2_normalize(vector)
    clipped = np.minimum(normalized, L2_HYS_CLIP)
    return _l2_normalize(clipped)


def extract_standard_hog_features(image):
    """Extract 1,764 overlapping-block Standard HOG features."""
    cell_histograms = compute_cell_histograms(image)
    blocks = []

    for block_row in range(BLOCKS_PER_SIDE):
        for block_column in range(BLOCKS_PER_SIDE):
            block = cell_histograms[
                block_row:block_row + BLOCK_SIZE_CELLS,
                block_column:block_column + BLOCK_SIZE_CELLS,
                :,
            ].ravel()
            blocks.append(_l2_hys_normalize(block))

    result = np.concatenate(blocks).astype(np.float32)
    if result.shape != (1764,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid Standard HOG feature vector")
    return result


def extract_pooled_hog_features(image):
    """Extract 144 features by pooling non-overlapping 2x2 cell groups."""
    cell_histograms = compute_cell_histograms(image)
    pooled_regions = []

    for pooled_row in range(CELLS_PER_SIDE // 2):
        for pooled_column in range(CELLS_PER_SIDE // 2):
            row_start = pooled_row * 2
            column_start = pooled_column * 2
            pooled_histogram = cell_histograms[
                row_start:row_start + 2,
                column_start:column_start + 2,
                :,
            ].sum(axis=(0, 1))
            pooled_regions.append(_l2_normalize(pooled_histogram))

    result = np.concatenate(pooled_regions).astype(np.float32)
    if result.shape != (144,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid Pooled HOG feature vector")
    return result


def preprocess_rgb_image(image):
    """Convert a PIL/RGB image to grayscale and resize it to 128x128."""
    if hasattr(image, "convert"):
        rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.asarray(image)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a PIL image or an RGB array with shape (H, W, 3)")
    if not np.issubdtype(rgb.dtype, np.number):
        raise TypeError("RGB image values must be numeric")
    if not np.isfinite(rgb).all():
        raise ValueError("RGB image values must be finite")

    if rgb.dtype not in (np.uint8, np.uint16, np.float32):
        rgb = rgb.astype(np.float32)
    rgb = np.ascontiguousarray(rgb)

    grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(
        grayscale,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_AREA,
    )


def extract_standard_hog_features_from_rgb(image):
    """Preprocess a PIL/RGB image and extract Standard HOG features."""
    return extract_standard_hog_features(preprocess_rgb_image(image))


def extract_pooled_hog_features_from_rgb(image):
    """Preprocess a PIL/RGB image and extract Pooled HOG features."""
    return extract_pooled_hog_features(preprocess_rgb_image(image))


def _orientation_range(bin_index):
    lower = int(bin_index * BIN_WIDTH_DEGREES)
    upper = int((bin_index + 1) * BIN_WIDTH_DEGREES)
    return f"{lower}-{upper} degrees"


def make_standard_hog_feature_dictionary():
    """Describe all 1,764 Standard HOG output columns in their exact order."""
    preprocessing = (
        "RGB converted to grayscale and resized to 128x128 using OpenCV "
        "INTER_AREA; NumPy gradients use unsigned 0-180 degree orientations"
    )
    entries = []

    for block_row in range(BLOCKS_PER_SIDE):
        for block_column in range(BLOCKS_PER_SIDE):
            for cell_row in range(BLOCK_SIZE_CELLS):
                for cell_column in range(BLOCK_SIZE_CELLS):
                    for bin_index in range(NUMBER_OF_BINS):
                        entries.append({
                            "index": len(entries),
                            "name": (
                                f"HOG_block_r{block_row}_c{block_column}_"
                                f"cell_r{cell_row}_c{cell_column}_bin_{bin_index}"
                            ),
                            "method": "standard_hog_l2_hys",
                            "how_computed": (
                                "L2-Hys normalized overlapping 2x2-cell block "
                                f"value for local cell ({cell_row}, {cell_column}), "
                                f"orientation bin {_orientation_range(bin_index)}"
                            ),
                            "preprocessing": preprocessing,
                            "resolution": [INPUT_SIZE, INPUT_SIZE],
                            "parameters": {
                                "orientation_bins": NUMBER_OF_BINS,
                                "cell_size_pixels": [CELL_SIZE, CELL_SIZE],
                                "block_size_cells": [2, 2],
                                "block_row": block_row,
                                "block_column": block_column,
                                "l2_hys_clip": L2_HYS_CLIP,
                            },
                        })

    assert len(entries) == 1764
    return {
        "feature_set": "hog_standard",
        "number_of_features": 1764,
        "features": entries,
    }


def make_pooled_hog_feature_dictionary():
    """Describe all 144 Pooled HOG output columns in their exact order."""
    preprocessing = (
        "RGB converted to grayscale and resized to 128x128 using OpenCV "
        "INTER_AREA; NumPy gradients use unsigned 0-180 degree orientations"
    )
    entries = []

    for pooled_row in range(CELLS_PER_SIDE // 2):
        for pooled_column in range(CELLS_PER_SIDE // 2):
            for bin_index in range(NUMBER_OF_BINS):
                entries.append({
                    "index": len(entries),
                    "name": (
                        f"HOG_pooled_r{pooled_row}_c{pooled_column}_"
                        f"bin_{bin_index}"
                    ),
                    "method": "pooled_hog_l2",
                    "how_computed": (
                        "Sum of a non-overlapping 2x2 group of cell "
                        "histograms, safely L2-normalized; orientation bin "
                        f"{_orientation_range(bin_index)}"
                    ),
                    "preprocessing": preprocessing,
                    "resolution": [INPUT_SIZE, INPUT_SIZE],
                    "parameters": {
                        "orientation_bins": NUMBER_OF_BINS,
                        "cell_size_pixels": [CELL_SIZE, CELL_SIZE],
                        "pooled_size_cells": [2, 2],
                        "pooled_row": pooled_row,
                        "pooled_column": pooled_column,
                        "normalization": "L2",
                    },
                })

    assert len(entries) == 144
    return {
        "feature_set": "hog_pooled",
        "number_of_features": 144,
        "features": entries,
    }
