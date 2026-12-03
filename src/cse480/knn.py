"""Vectorised NumPy nearest neighbours. No sklearn.neighbors is used."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrainingScale:
    """Fitted divisor and TRAIN-only state needed to apply it to new rows.

    Indexing or converting to a NumPy array exposes the conventional divisor
    (one for a constant column). Pass the fitted object itself to transform.
    """

    values: np.ndarray
    constant: np.ndarray
    mean_residual: np.ndarray

    def __getitem__(self, key):
        values = self.values[key]
        if np.isscalar(values):
            return values
        return TrainingScale(values, self.constant[key], self.mean_residual[key])

    def __array__(self, dtype=None, copy=None):
        array = np.asarray(self.values, dtype=dtype)
        return array.copy() if copy else array


def fit_standardizer(X_train):
    """Fit population moments to finite TRAIN rows, including very narrow ranges."""
    train = np.asarray(X_train)
    if (train.ndim != 2 or not all(train.shape) or train.dtype.kind not in "uif"
            or not np.isfinite(train).all()):
        raise ValueError("Expected a nonempty, finite TRAIN feature matrix")
    train = train.astype(np.float64, copy=False)
    low, high = train.min(axis=0), train.max(axis=0)
    constant = low == high
    midpoint = low * 0.5 + high * 0.5
    midpoint[constant] = low[constant]
    offsets = train - midpoint
    radius = np.max(np.abs(offsets), axis=0)
    radius[constant] = 1.0
    # Bounded offsets avoid squaring large numbers or underflowing tiny ones.
    offsets /= radius
    center = offsets.mean(axis=0)
    offsets -= center
    spread = np.sqrt(np.mean(np.square(offsets), axis=0)) * radius
    spread[constant] = 1.0
    if np.any(spread == 0):
        raise ValueError("Nonconstant standard deviation is below the float64 range")
    shift = center * radius
    mean = midpoint + shift
    # The true center can lie halfway between adjacent representable floats.
    residual = (midpoint - mean) + shift
    return mean, TrainingScale(spread, constant, residual)


def transform_standardizer(X, mean, std):
    """Apply the same fitted coordinates to every split. TRAIN constants stay zero."""
    values = np.asarray(X)
    mean = np.asarray(mean, dtype=np.float64)
    divisor = np.asarray(std, dtype=np.float64)
    if values.ndim != 2 or mean.shape != (values.shape[1],) or divisor.shape != mean.shape:
        raise ValueError("Feature columns must match the fitted TRAIN statistics")
    if (values.dtype.kind not in "uif" or not np.isfinite(values).all()
            or not np.isfinite(mean).all() or not np.isfinite(divisor).all() or np.any(divisor <= 0)):
        raise ValueError("Expected finite values and positive scale divisors")
    active = ~std.constant if isinstance(std, TrainingScale) else np.ones(mean.shape, dtype=bool)
    residual = std.mean_residual if isinstance(std, TrainingScale) else 0.0
    result = np.zeros(values.shape, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        np.subtract(values, mean, out=result, where=active)
        np.subtract(result, residual, out=result, where=active)
        np.divide(result, divisor, out=result, where=active)
        return result.astype(np.float32) if values.dtype == np.float32 else result


def nearest_indices(X_train, X_query, distance="euclidean", max_k=15):
    if max_k < 1 or max_k > len(X_train):
        raise ValueError("Invalid max_k")
    if distance == "euclidean":
        train_norm = np.sum(X_train ** 2, axis=1)
        query_norm = np.sum(X_query ** 2, axis=1)
        D = query_norm[:, None] + train_norm[None, :] - 2 * X_query @ X_train.T
    elif distance == "cosine":
        train_unit = X_train / (np.linalg.norm(X_train, axis=1, keepdims=True) + 1e-12)
        query_unit = X_query / (np.linalg.norm(X_query, axis=1, keepdims=True) + 1e-12)
        D = 1 - query_unit @ train_unit.T
    else:
        raise ValueError("Distance must be euclidean or cosine")
    candidates = np.argpartition(D, max_k - 1, axis=1)[:, :max_k]
    distances = np.take_along_axis(D, candidates, axis=1)
    return np.take_along_axis(candidates, np.argsort(distances, axis=1), axis=1)


def predict_knn(nearest, y_train, k):
    """Majority vote; if tied choose nearest label among tied classes."""
    if k < 1 or k > nearest.shape[1]:
        raise ValueError("Invalid k")
    predictions = []
    for row in nearest:
        labels = y_train[row[:k]]
        classes, counts = np.unique(labels, return_counts=True)
        tied = set(classes[counts == counts.max()].tolist())
        predictions.append(next(label for label in labels if label in tied))
    return np.asarray(predictions, dtype=y_train.dtype)


def predict_1nn(X_train, y_train, X_query):
    nearest = nearest_indices(X_train, X_query, distance="euclidean", max_k=1)
    return y_train[nearest[:, 0]]

