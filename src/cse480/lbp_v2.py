"""Versioned circular RIU2 LBP with stable comparisons at exact ties."""

import math

import numpy as np

from cse480.lbp import (
    GRID_SIZE,
    _normalized_histogram,
    make_lbp_feature_dictionary,
    rotation_invariant_uniform_mapping,
)


def compute_uniform_lbp_v2(image):
    """Compare center-subtracted bilinear samples on the 8-neighbor circle."""
    pixels = np.asarray(image, dtype=np.float64)
    if pixels.ndim != 2 or min(pixels.shape) < 3 or not np.isfinite(pixels).all():
        raise ValueError("Expected a finite 2-D grayscale image of size at least 3x3")
    height, width = pixels.shape
    center = pixels[1:-1, 1:-1]
    codes = np.zeros(center.shape, dtype=np.uint8)
    diagonal = math.sqrt(0.5)
    offsets = ((0.0, 1.0), (-diagonal, diagonal), (-1.0, 0.0), (-diagonal, -diagonal),
               (0.0, -1.0), (diagonal, -diagonal), (1.0, 0.0), (diagonal, diagonal))
    for bit, (dy, dx) in enumerate(offsets):
        iy, ix = math.floor(dy), math.floor(dx)
        fy, fx = dy - iy, dx - ix
        # Subtract before blending. Cardinal offsets have one nonzero weight.
        delta = np.zeros(center.shape, dtype=np.float64)
        scale = np.abs(center)
        for r, wy in ((iy, 1 - fy), (iy + 1, fy)):
            for c, wx in ((ix, 1 - fx), (ix + 1, fx)):
                weight = wy * wx
                if weight == 0:
                    continue
                corner = pixels[1+r:height-1+r, 1+c:width-1+c]
                delta += weight * (corner - center)
                np.maximum(scale, np.abs(corner), out=scale)
        # Allow roundoff at mathematically equal values. A true tie is a 1-bit.
        tolerance = 32 * np.finfo(np.float64).eps * scale
        codes |= (delta >= -tolerance).astype(np.uint8) << bit
    return rotation_invariant_uniform_mapping(codes)


def extract_lbp_features_v2(image):
    labels = compute_uniform_lbp_v2(image)
    if min(labels.shape) < GRID_SIZE:
        raise ValueError("Image must be at least 6x6 for the 4x4 grid")
    histograms = [_normalized_histogram(labels)]
    for region_row in np.array_split(labels, GRID_SIZE, axis=0):
        histograms.extend(_normalized_histogram(cell) for cell in np.array_split(region_row, GRID_SIZE, axis=1))
    return np.concatenate(histograms).astype(np.float32)


def make_lbp_feature_dictionary_v2():
    payload = make_lbp_feature_dictionary()
    payload["feature_set"] = "lbp_riu2_stable_v2"
    for entry in payload["features"]:
        entry["method"] = "rotation_invariant_uniform_lbp_v2"
        entry["parameters"]["comparison"] = (
            "float64 center-subtracted bilinear interpolation; exact and roundoff-level ties set the bit"
        )
    return payload
