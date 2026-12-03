"""Vectorised NumPy nearest neighbours. No sklearn.neighbors is used."""

import numpy as np


def fit_standardizer(X_train):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def transform_standardizer(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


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

