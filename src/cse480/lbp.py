"""Rotation-invariant uniform Local Binary Pattern (LBP) features.

This module implements the descriptor with NumPy instead of using a ready-made
LBP function.  It uses 8 neighbours on a circle of radius 1 pixel.
"""

import cv2
import numpy as np


NUMBER_OF_NEIGHBOURS = 8
RADIUS = 1
NUMBER_OF_BINS = 10
GRID_SIZE = 4
INPUT_SIZE = 128


def _make_uniform_lookup():
    """Build the rotation-invariant uniform (RIU2) mapping for 8-bit codes."""
    codes = np.arange(256, dtype=np.uint16)
    bit_positions = np.arange(NUMBER_OF_NEIGHBOURS, dtype=np.uint16)
    bits = (codes[:, None] >> bit_positions) & 1

    # The last bit is next to the first bit because LBP is circular.
    transitions = np.count_nonzero(bits != np.roll(bits, -1, axis=1), axis=1)
    one_counts = bits.sum(axis=1)

    # Uniform patterns have at most two circular 0-to-1 or 1-to-0 changes.
    # Their bin is the number of 1-bits (0 through 8).  Every other pattern
    # is placed in the shared non-uniform bin 9.
    return np.where(transitions <= 2, one_counts, 9).astype(np.uint8)


_UNIFORM_LOOKUP = _make_uniform_lookup()


def rotation_invariant_uniform_mapping(codes):
    """Map raw 8-bit LBP codes to the 10 RIU2 histogram bins.

    Bins 0 through 8 contain uniform patterns with that many 1-bits.  Bin 9
    contains patterns with more than two circular bit transitions.
    """
    values = np.asarray(codes)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError("LBP codes must be integers")
    if np.any(values < 0) or np.any(values > 255):
        raise ValueError("LBP codes must be between 0 and 255")
    return _UNIFORM_LOOKUP[values.astype(np.uint8)]


def _bilinear_sample(image, y, x):
    """Sample a 2D image at floating-point coordinates using NumPy."""
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    # At an exact border coordinate the second pixel has zero weight.  Clip
    # its index so that NumPy still receives a valid location.
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)

    weight_y = y - y0
    weight_x = x - x0

    top = (1.0 - weight_x) * image[y0, x0] + weight_x * image[y0, x1]
    bottom = (1.0 - weight_x) * image[y1, x0] + weight_x * image[y1, x1]
    return (1.0 - weight_y) * top + weight_y * bottom


def compute_uniform_lbp(image):
    """Return the 10-bin RIU2 label at every valid image centre.

    One border pixel is omitted because a complete radius-1 neighbourhood is
    not available there.  A neighbour greater than or equal to the centre
    contributes a 1-bit to the raw LBP code.
    """
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("LBP expects a 2D grayscale image")
    if array.shape[0] < 3 or array.shape[1] < 3:
        raise ValueError("Image must be at least 3x3 pixels")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("Image values must be numeric")

    pixels = array.astype(np.float32)
    if not np.isfinite(pixels).all():
        raise ValueError("Image values must be finite")

    height, width = pixels.shape
    centre_y, centre_x = np.mgrid[1:height - 1, 1:width - 1]
    centres = pixels[centre_y, centre_x]
    raw_codes = np.zeros(centres.shape, dtype=np.uint16)

    angles = 2.0 * np.pi * np.arange(NUMBER_OF_NEIGHBOURS) / NUMBER_OF_NEIGHBOURS
    for bit, angle in enumerate(angles):
        sample_y = centre_y - RADIUS * np.sin(angle)
        sample_x = centre_x + RADIUS * np.cos(angle)
        neighbours = _bilinear_sample(pixels, sample_y, sample_x)
        raw_codes |= (neighbours >= centres).astype(np.uint16) << bit

    return rotation_invariant_uniform_mapping(raw_codes)


def _normalized_histogram(labels):
    """Return a 10-bin histogram whose values sum to one."""
    counts = np.bincount(labels.ravel(), minlength=NUMBER_OF_BINS).astype(np.float32)
    return counts / counts.sum()


def extract_lbp_features(image):
    """Extract 170 RIU2 LBP features from a grayscale image.

    Feature order:
      1. One 10-bin histogram for the full valid LBP image.
      2. Sixteen 10-bin histograms from a 4x4 grid, in row-major order.
    """
    labels = compute_uniform_lbp(image)
    if labels.shape[0] < GRID_SIZE or labels.shape[1] < GRID_SIZE:
        raise ValueError("Image must be at least 6x6 for a 4x4 LBP grid")

    features = [_normalized_histogram(labels)]
    for row_part in np.array_split(labels, GRID_SIZE, axis=0):
        for cell in np.array_split(row_part, GRID_SIZE, axis=1):
            features.append(_normalized_histogram(cell))

    result = np.concatenate(features).astype(np.float32)
    if result.shape != (170,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid LBP feature vector")
    return result


def extract_lbp_features_from_rgb(image):
    """Preprocess a PIL image or RGB NumPy array and extract 170 LBP features.

    PIL images are explicitly converted to RGB.  NumPy inputs must already
    have three RGB channels.  The RGB image is converted to grayscale and
    resized to 128x128 before the existing LBP calculation is called.
    """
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

    # OpenCV supports uint8, uint16, and float32 colour arrays.  Convert other
    # numeric types to float32 without changing their relative intensities.
    if rgb.dtype not in (np.uint8, np.uint16, np.float32):
        rgb = rgb.astype(np.float32)
    rgb = np.ascontiguousarray(rgb)

    grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(
        grayscale,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    return extract_lbp_features(resized)


def make_lbp_feature_dictionary():
    """Describe every column produced by :func:`extract_lbp_features`."""
    entries = []

    def bin_description(bin_index):
        if bin_index < 9:
            return f"uniform pattern with {bin_index} one-bits"
        return "non-uniform pattern with more than two circular transitions"

    def add(name, region, bin_index):
        entries.append({
            "index": len(entries),
            "name": name,
            "method": "rotation_invariant_uniform_lbp",
            "how_computed": (
                f"Normalized frequency of {bin_description(bin_index)} "
                f"in the {region}"
            ),
            "region": region,
            "histogram_bin": bin_index,
            "preprocessing": (
                "RGB converted to grayscale, then resized to 128x128 "
                "using OpenCV INTER_AREA"
            ),
            "resolution": [INPUT_SIZE, INPUT_SIZE],
            "parameters": {
                "neighbours": NUMBER_OF_NEIGHBOURS,
                "radius": RADIUS,
                "mapping": "rotation-invariant uniform (RIU2)",
                "number_of_bins": NUMBER_OF_BINS,
                "grid": [GRID_SIZE, GRID_SIZE],
            },
        })

    for bin_index in range(NUMBER_OF_BINS):
        add(f"LBP_global_bin_{bin_index}", "full image", bin_index)

    for row in range(GRID_SIZE):
        for column in range(GRID_SIZE):
            region = f"grid cell row {row}, column {column}"
            for bin_index in range(NUMBER_OF_BINS):
                add(
                    f"LBP_grid_r{row}_c{column}_bin_{bin_index}",
                    region,
                    bin_index,
                )

    assert len(entries) == 170
    return {
        "feature_set": "lbp",
        "number_of_features": 170,
        "features": entries,
    }
