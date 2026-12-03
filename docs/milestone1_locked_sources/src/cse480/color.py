"""90-dimension handcrafted colour features from the uploaded notebook."""

import cv2
import numpy as np


def channel_statistics(channel):
    pixels = channel.astype(np.float32).ravel()
    mean, std = np.mean(pixels), np.std(pixels)
    if std < 1e-8:
        skewness = kurtosis = 0.0
    else:
        z = (pixels - mean) / std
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
    chunks = [channel_statistics(rgb_float[:, :, c]) for c in range(3)]
    chunks += [channel_statistics(hsv_float[:, :, c]) for c in range(3)]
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

