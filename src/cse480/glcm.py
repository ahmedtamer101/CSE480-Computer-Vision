"""From-scratch Gray-Level Co-occurrence Matrix (GLCM) features.

The descriptor uses NumPy to count neighboring gray-level pairs.  It does not
use a ready-made GLCM implementation from scikit-image or another library.
"""

import cv2
import numpy as np


INPUT_SIZE = 128
NUMBER_OF_LEVELS = 16
DISTANCES = (1, 2)
ANGLES = (0, 45, 90, 135)
PROPERTY_NAMES = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
)

# A positive row direction points downward in a NumPy image.  Each basic step
# is multiplied by the requested distance.
_ANGLE_STEPS = {
    0: (0, 1),
    45: (-1, 1),
    90: (-1, 0),
    135: (-1, -1),
}


def quantize_grayscale(image):
    """Convert grayscale values from 0-255 into integer levels 0-15."""
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("GLCM expects a 2D grayscale image")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("Grayscale image values must be numeric")

    pixels = array.astype(np.float32)
    if not np.isfinite(pixels).all():
        raise ValueError("Grayscale image values must be finite")
    if pixels.min() < 0 or pixels.max() > 255:
        raise ValueError("Grayscale image values must be between 0 and 255")

    quantized = np.floor(pixels * NUMBER_OF_LEVELS / 256.0)
    return np.clip(quantized, 0, NUMBER_OF_LEVELS - 1).astype(np.uint8)


def build_symmetric_glcm(quantized, distance, angle_degrees):
    """Count, symmetrize, and normalize one 16x16 co-occurrence matrix."""
    levels = np.asarray(quantized)
    if levels.ndim != 2:
        raise ValueError("Quantized image must be two-dimensional")
    if levels.size == 0:
        raise ValueError("Quantized image must not be empty")
    if not np.issubdtype(levels.dtype, np.integer):
        raise TypeError("Quantized gray levels must be integers")
    if levels.min() < 0 or levels.max() >= NUMBER_OF_LEVELS:
        raise ValueError("Quantized values must be between 0 and 15")
    if distance not in DISTANCES:
        raise ValueError(f"Distance must be one of {DISTANCES}")
    if angle_degrees not in ANGLES:
        raise ValueError(f"Angle must be one of {ANGLES}")

    step_y, step_x = _ANGLE_STEPS[angle_degrees]
    offset_y = step_y * distance
    offset_x = step_x * distance
    height, width = levels.shape

    source_y_start = max(0, -offset_y)
    source_y_stop = min(height, height - offset_y)
    source_x_start = max(0, -offset_x)
    source_x_stop = min(width, width - offset_x)

    source = levels[
        source_y_start:source_y_stop,
        source_x_start:source_x_stop,
    ]
    neighbour = levels[
        source_y_start + offset_y:source_y_stop + offset_y,
        source_x_start + offset_x:source_x_stop + offset_x,
    ]
    if source.size == 0:
        raise ValueError("Image is too small for the requested GLCM offset")

    counts = np.zeros(
        (NUMBER_OF_LEVELS, NUMBER_OF_LEVELS), dtype=np.float64
    )
    np.add.at(counts, (source.ravel(), neighbour.ravel()), 1.0)

    # Adding the transpose makes pair (i, j) equivalent to pair (j, i).
    symmetric_counts = counts + counts.T
    return symmetric_counts / symmetric_counts.sum()


def calculate_glcm_properties(matrix):
    """Calculate five texture properties from one normalized GLCM."""
    glcm = np.asarray(matrix, dtype=np.float64)
    expected_shape = (NUMBER_OF_LEVELS, NUMBER_OF_LEVELS)
    if glcm.shape != expected_shape:
        raise ValueError(f"GLCM must have shape {expected_shape}")
    if not np.isfinite(glcm).all() or np.any(glcm < 0):
        raise ValueError("GLCM values must be finite and non-negative")
    if not np.isclose(glcm.sum(), 1.0):
        raise ValueError("GLCM must be normalized to sum to one")

    row_levels, column_levels = np.indices(glcm.shape, dtype=np.float64)
    difference = row_levels - column_levels

    contrast = np.sum(glcm * difference**2)
    dissimilarity = np.sum(glcm * np.abs(difference))
    homogeneity = np.sum(glcm / (1.0 + difference**2))
    energy = np.sqrt(np.sum(glcm**2))

    row_probabilities = glcm.sum(axis=1)
    column_probabilities = glcm.sum(axis=0)
    row_mean = np.sum(np.arange(NUMBER_OF_LEVELS) * row_probabilities)
    column_mean = np.sum(
        np.arange(NUMBER_OF_LEVELS) * column_probabilities
    )
    row_variance = np.sum(
        (np.arange(NUMBER_OF_LEVELS) - row_mean) ** 2
        * row_probabilities
    )
    column_variance = np.sum(
        (np.arange(NUMBER_OF_LEVELS) - column_mean) ** 2
        * column_probabilities
    )
    standard_deviation_product = np.sqrt(row_variance * column_variance)

    if standard_deviation_product < 1e-12:
        # A constant image has no gray-level variance.  Correlation would
        # otherwise be 0/0, so use the standard safe value of 1.0.
        correlation = 1.0
    else:
        correlation = np.sum(
            glcm
            * (row_levels - row_mean)
            * (column_levels - column_mean)
        ) / standard_deviation_product

    return np.array(
        [contrast, dissimilarity, homogeneity, energy, correlation],
        dtype=np.float32,
    )


def extract_glcm_features(image):
    """Extract 40 GLCM properties from a grayscale image."""
    quantized = quantize_grayscale(image)
    if quantized.shape[0] <= max(DISTANCES) or quantized.shape[1] <= max(DISTANCES):
        raise ValueError("Image must be at least 3x3 pixels")

    features = []
    for distance in DISTANCES:
        for angle in ANGLES:
            matrix = build_symmetric_glcm(quantized, distance, angle)
            features.append(calculate_glcm_properties(matrix))

    result = np.concatenate(features).astype(np.float32)
    if result.shape != (40,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid GLCM feature vector")
    return result


def extract_glcm_features_from_rgb(image):
    """Preprocess a PIL image or RGB NumPy array and extract 40 features."""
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
    resized = cv2.resize(
        grayscale,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    return extract_glcm_features(resized)


def make_glcm_feature_dictionary():
    """Describe all 40 columns produced by the RGB GLCM wrapper."""
    descriptions = {
        "contrast": "Sum of P(i,j) times the squared gray-level difference",
        "dissimilarity": "Sum of P(i,j) times the absolute gray-level difference",
        "homogeneity": "Sum of P(i,j) divided by one plus squared difference",
        "energy": "Square root of the sum of squared GLCM probabilities",
        "correlation": "Normalized linear relationship between neighboring levels",
    }
    preprocessing = (
        "RGB converted to grayscale, resized to 128x128 using OpenCV "
        "INTER_AREA, then quantized to 16 gray levels"
    )
    entries = []

    for distance in DISTANCES:
        for angle in ANGLES:
            for property_name in PROPERTY_NAMES:
                entries.append({
                    "index": len(entries),
                    "name": (
                        f"GLCM_d{distance}_a{angle}_{property_name}"
                    ),
                    "method": "handcrafted_symmetric_normalized_glcm",
                    "how_computed": (
                        f"{descriptions[property_name]}; distance={distance}, "
                        f"angle={angle} degrees"
                    ),
                    "preprocessing": preprocessing,
                    "resolution": [INPUT_SIZE, INPUT_SIZE],
                    "parameters": {
                        "gray_levels": NUMBER_OF_LEVELS,
                        "distance": distance,
                        "angle_degrees": angle,
                        "symmetric": True,
                        "normalized": True,
                    },
                })

    assert len(entries) == 40
    return {
        "feature_set": "glcm",
        "number_of_features": 40,
        "features": entries,
    }
