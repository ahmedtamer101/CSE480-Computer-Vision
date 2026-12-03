"""90-dimension handcrafted colour features from the uploaded notebook."""

import cv2
import numpy as np


def channel_statistics(channel, *, normalized_uint8=False):
    """Return population mean, std, skewness and Fisher excess kurtosis.

    Standardized moments are undefined at zero variance. The descriptor
    encodes both as zero, and uses the repeated pixel value as the mean.
    """
    pixels = np.asarray(channel).ravel()
    if not pixels.size or pixels.dtype.kind not in "uif" or not np.isfinite(pixels).all():
        raise ValueError("Expected a nonempty channel of finite real intensities")
    low, high = float(pixels.min()), float(pixels.max())
    if max(abs(low), abs(high)) > float(np.finfo(np.float32).max):
        raise ValueError("Intensity outside the float32 descriptor range")
    if low == high:
        return np.array([low, 0, 0, 0], dtype=np.float32)

    # The extractor's normalized uint8 channels have a minimum nonzero range
    # of about 1/255. Preserve their published float32 arithmetic exactly.
    if normalized_uint8:
        mean, std = np.mean(pixels), np.std(pixels)
        z = (pixels - mean) / std
    else:
        # Compute on [0, 1] to retain small differences from a large offset.
        unit = (pixels.astype(np.float64) - low) / (high - low)
        center, spread = unit.mean(), unit.std()
        mean, std = low + center * (high - low), spread * (high - low)
        z = (unit - center) / spread
    skewness, kurtosis = np.mean(z**3), np.mean(z**4) - 3
    return np.array([mean, std, skewness, kurtosis], dtype=np.float32)


def color_histogram(channel, bins, max_value):
    indices = channel.astype(np.int32) * bins // max_value
    indices = np.clip(indices, 0, bins - 1)
    hist = np.bincount(indices.ravel(), minlength=bins).astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def extract_color_features(image, size=128):
    rgb = cv2.resize(np.asarray(image), (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rgb_float = rgb.astype(np.float32) / 255.0
    hsv_float = hsv.astype(np.float32)
    hsv_float[:, :, 0] /= 179.0
    hsv_float[:, :, 1:] /= 255.0
    chunks = [channel_statistics(space[:, :, c], normalized_uint8=rgb.dtype == np.uint8)
              for space in (rgb_float, hsv_float) for c in range(3)]
    chunks += [color_histogram(rgb[:, :, c], 16, 256) for c in range(3)]
    chunks.append(color_histogram(hsv[:, :, 0], 18, 180))
    result = np.concatenate(chunks).astype(np.float32)
    if result.shape != (90,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid colour feature vector")
    return result


def make_color_feature_dictionary(size=128):
    """Metadata in precisely the same order as the 90 output columns."""
    entries = []
    prep = "RGB resized to 128x128; RGB/HSV channel normalisation for statistics"

    def add(name, description):
        entries.append({
            "index": len(entries),
            "name": name,
            "method": "handcrafted_color",
            "how_computed": description,
            "preprocessing": prep,
            "resolution": [size, size],
        })

    definitions = {
        "mean": "Population mean of normalised intensities",
        "std": "Population standard deviation of normalised intensities",
        "skewness": "Third standardised central moment",
        "kurtosis": "Fourth standardised central moment minus 3",
    }
    for ch in ("R", "G", "B", "H", "S", "V"):
        for metric, description in definitions.items():
            add(f"{ch}_{metric}", f"{description}, {ch} channel")
    for ch in ("R", "G", "B"):
        for b in range(16):
            add(f"{ch}_hist_bin_{b}", f"Normalised histogram count in {ch} range {16*b}-{16*b+15}")
    for b in range(18):
        add(f"Hue_hist_bin_{b}", f"Normalised HSV Hue count for values {10*b}-{10*b+9}")
    assert len(entries) == 90
    return {"feature_set": "color", "number_of_features": 90, "features": entries}

