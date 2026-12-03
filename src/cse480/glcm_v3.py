"""48-column GLCM with Shannon entropy in bits for each distance/angle."""

import copy

import numpy as np

from cse480.glcm import (
    ANGLES, DISTANCES, NUMBER_OF_LEVELS, build_symmetric_glcm, calculate_glcm_properties,
    make_glcm_feature_dictionary, quantize_grayscale,
)


def glcm_entropy_bits(probabilities):
    """Compute -Σ p log₂(p) in float64, with 0 log₂(0) defined as zero."""
    matrix = np.asarray(probabilities, dtype=np.float64)
    if (matrix.shape != (NUMBER_OF_LEVELS, NUMBER_OF_LEVELS) or not np.isfinite(matrix).all()
            or np.any(matrix < 0) or not np.isclose(matrix.sum(), 1.0)):
        raise ValueError("Expected a normalized 16 × 16 nonnegative GLCM")
    nonzero = matrix[matrix > 0]
    return float(np.sum(-nonzero * np.log2(nonzero)))


def extract_glcm_features_v3(grayscale):
    """Append entropy after the five existing metrics within each offset."""
    levels = quantize_grayscale(grayscale)
    if min(levels.shape) < 3:
        raise ValueError("Image must be at least 3x3 pixels")
    features = np.empty((len(DISTANCES) * len(ANGLES), 6), dtype=np.float32)
    for row, (distance, angle) in enumerate((d, a) for d in DISTANCES for a in ANGLES):
        matrix = build_symmetric_glcm(levels, distance, angle)
        features[row, :5] = calculate_glcm_properties(matrix)
        features[row, 5] = glcm_entropy_bits(matrix)
    return features.ravel()


def make_glcm_feature_dictionary_v3():
    archived = make_glcm_feature_dictionary()["features"]
    entries = []
    for start in range(0, len(archived), 5):
        entries.extend(archived[start:start + 5])
        entropy = copy.deepcopy(archived[start])
        entropy["name"] = entropy["name"].replace("_contrast", "_entropy")
        entropy["how_computed"] = "Shannon entropy in bits, -sum(p * log2(p)) over strictly positive GLCM probabilities"
        entropy["parameters"].update(log_base=2, zero_probability_contribution=0.0)
        entries.append(entropy)
    for index, entry in enumerate(entries):
        entry.update(index=index, method="handcrafted_symmetric_normalized_glcm_v3")
    return {"feature_set": "glcm", "number_of_features": len(entries), "features": entries}
