"""Preprocessing for 2D uint8 grayscale images."""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _odd_positive(k):
    if k < 1 or k % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number")


def mean_filter(img, kernel_size=3):
    _odd_positive(kernel_size)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
    return cv2.filter2D(img, -1, kernel / kernel.sum())


def gaussian_filter(img, kernel_size=5, sigma=1.0):
    _odd_positive(kernel_size)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x = np.arange(kernel_size) - kernel_size // 2
    xx, yy = np.meshgrid(x, x)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return cv2.filter2D(img, -1, (kernel / kernel.sum()).astype(np.float32))


def median_filter(img, kernel_size=3):
    _odd_positive(kernel_size)
    pad = kernel_size // 2
    padded = np.pad(img, pad, mode="reflect")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    return np.median(windows, axis=(-2, -1)).astype(np.uint8)


def histogram_256(img):
    histogram = np.zeros(256, dtype=np.int64)
    np.add.at(histogram, img.ravel(), 1)
    return histogram


def histogram_equalization(img):
    cdf = np.cumsum(histogram_256(img))
    nonzero = cdf[cdf > 0]
    if not len(nonzero) or nonzero[0] == cdf[-1]:
        return img.copy()
    lookup = (cdf - nonzero[0]) * 255 / (cdf[-1] - nonzero[0])
    return np.clip(lookup, 0, 255).astype(np.uint8)[img]


def contrast_stretching(img):
    levels = np.flatnonzero(histogram_256(img))
    lo, hi = int(levels[0]), int(levels[-1])
    if lo == hi:
        return img.copy()
    stretched = (img.astype(np.float32) - lo) * 255 / (hi - lo)
    return np.clip(stretched, 0, 255).astype(np.uint8)


def intensity_normalization(img):
    arr = img.astype(np.float32)
    return (arr - arr.mean()) / (arr.std() + 1e-8)

