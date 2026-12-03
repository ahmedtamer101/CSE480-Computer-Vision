"""NumPy neighbors for the versioned scientific revision.

The archived evaluator remains in cse480.knn. Euclidean differences are
subtracted before squaring to avoid cancellation. Exact distance ties use
TRAIN row order, independently of K or query batch size.
"""

import numpy as np

from cse480.knn import predict_knn


class Neighbors:
    def __init__(self, X_train, y_train, distance):
        self.X_train = np.asarray(X_train, dtype=np.float64)
        self.y_train = np.asarray(y_train)
        if self.X_train.ndim != 2 or self.y_train.shape != (len(self.X_train),):
            raise ValueError("Expected a matrix and one label per TRAIN row")
        if distance not in {"euclidean", "cosine"}:
            raise ValueError("Distance must be euclidean or cosine")
        self.distance = distance
        if distance == "cosine":
            self.X_train = self._unit_rows(self.X_train)

    @staticmethod
    def _unit_rows(matrix):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        # Match the historical convention: zero vectors have similarity zero.
        return matrix / np.where(norms > 0, norms, 1.0)

    def indices(self, X_query, k):
        query = np.asarray(X_query, dtype=np.float64)
        if query.ndim != 2 or query.shape[1] != self.X_train.shape[1]:
            raise ValueError("Query columns must match TRAIN")
        if not 1 <= k <= len(self.X_train):
            raise ValueError("Invalid k")
        if self.distance == "cosine":
            distances = 1.0 - self._unit_rows(query) @ self.X_train.T
            return np.argsort(distances, axis=1, kind="stable")[:, :k].copy()

        result = np.empty((len(query), k), dtype=np.int64)
        difference = np.empty_like(self.X_train)
        for i, sample in enumerate(query):
            np.subtract(self.X_train, sample, out=difference)
            distances = np.einsum("ij,ij->i", difference, difference)
            result[i] = np.argsort(distances, kind="stable")[:k]
        return result

    def predict(self, X_query, k):
        neighbors = self.indices(X_query, k)
        if k == 1:
            return self.y_train[neighbors[:, 0]]
        return predict_knn(neighbors, self.y_train, k)
