"""Pixel confusion matrix, IoU and pixel accuracy for the three trimap classes.

The confusion matrix counts pixels over a whole split: row = true class, column = predicted class.
For class c:
    TP = matrix[c][c]                    (pixels of class c predicted as c)
    FN = sum of row c    - TP            (pixels of class c predicted as something else)
    FP = sum of column c - TP            (pixels of other classes predicted as c)
    IoU = TP / (TP + FP + FN)            (overlap divided by union of the true and predicted regions)

Rule for a class that never appears: if TP + FP + FN = 0, the class is neither in the ground truth
nor in the prediction, so its IoU is undefined. It is stored as None (shown as NaN) and left out of
the mean IoU. A class that is predicted but absent from the ground truth has IoU 0, because FP > 0.
Mean IoU averages the defined IoU values; it is None when no class is defined (an empty split).
Pixel accuracy = correct pixels / all pixels.
"""

import math

import torch


NUM_CLASSES = 3


def confusion_matrix(predicted, target, num_classes=NUM_CLASSES):
    """Pixel confusion matrix of one batch. Both tensors hold class indices of the same shape."""
    if predicted.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")
    if target.numel() and (target.min() < 0 or target.max() >= num_classes
                           or predicted.min() < 0 or predicted.max() >= num_classes):
        raise ValueError("Class indices must lie in [0, num_classes)")
    pairs = target.reshape(-1).long() * num_classes + predicted.reshape(-1).long()
    return torch.bincount(pairs, minlength=num_classes * num_classes).reshape(num_classes, num_classes).cpu()


def segmentation_scores(matrix):
    """Per-class IoU, mean IoU and pixel accuracy from a confusion matrix (nested lists or a tensor)."""
    matrix = [[int(value) for value in row] for row in (matrix.tolist() if hasattr(matrix, "tolist") else matrix)]
    size = len(matrix)
    if size < 1 or any(len(row) != size or any(value < 0 for value in row) for row in matrix):
        raise ValueError("Expected a square confusion matrix of nonnegative counts")
    total = sum(map(sum, matrix))
    per_class = []
    for index in range(size):
        true_positive = matrix[index][index]
        false_negative = sum(matrix[index]) - true_positive
        false_positive = sum(row[index] for row in matrix) - true_positive
        union = true_positive + false_positive + false_negative
        per_class.append(true_positive / union if union else None)
    defined = [value for value in per_class if value is not None]
    correct = sum(matrix[index][index] for index in range(size))
    return {"pixels": total, "correct_pixels": correct,
            "pixel_accuracy": correct / total if total else None,
            "per_class_iou": per_class,
            "mean_iou": math.fsum(defined) / len(defined) if defined else None,
            "defined_classes": len(defined), "confusion_matrix": matrix}


def normalized_rows(matrix):
    """Each row divided by its sum, so row c shows where the true pixels of class c went (rows of zeros stay zero)."""
    rows = []
    for row in matrix:
        total = sum(row)
        rows.append([value / total if total else 0.0 for value in row])
    return rows
