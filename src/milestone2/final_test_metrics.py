"""Metrics of the one-time TEST evaluation, written as small functions of plain arrays.

They reuse the formulas of the VAL experiments, so a TEST number means exactly what the VAL number means:

- classification: accuracy and macro-F1 over the 37 breeds (training_metrics.classification_scores) and the
  per-breed precision, recall and F1 table (experiment_results.per_class);
- semantic segmentation: a 3 x 3 pixel confusion matrix, per-class IoU, mean IoU and pixel accuracy
  (segmentation_metrics.segmentation_scores);
- pet IoU of the instance and semantic predictions on the same images (instance_metrics.pet_iou_comparison).

Instance AP is computed by pycocotools through instance_metrics.coco_average_precision (see final_test_passes).
"""

import math

import numpy as np

from .experiment_results import per_class
from .instance_metrics import pet_iou_comparison
from .segmentation_metrics import segmentation_scores
from .training_metrics import classification_scores


NUM_BREEDS = 37
SEGMENTATION_CLASSES = 3  # 0 pet, 1 background, 2 border


# ---- Classification ---------------------------------------------------------------------------------------

def confusion_counts(true_labels, predicted_labels, size):
    """Confusion matrix as nested lists of int: rows are true classes, columns are predictions."""
    true_labels, predicted_labels = np.asarray(true_labels), np.asarray(predicted_labels)
    if true_labels.shape != predicted_labels.shape or true_labels.ndim != 1 or not len(true_labels):
        raise ValueError("Give one true and one predicted label per image")
    if min(true_labels.min(), predicted_labels.min()) < 0 or max(true_labels.max(), predicted_labels.max()) >= size:
        raise ValueError(f"Labels must lie in [0, {size})")
    matrix = np.zeros((size, size), dtype=np.int64)
    np.add.at(matrix, (true_labels, predicted_labels), 1)
    return [[int(value) for value in row] for row in matrix]


def classification_summary(true_labels, predicted_labels, class_names):
    """Accuracy, macro-F1 (mean of the 37 breed F1 values), the confusion matrix and the per-breed table."""
    if len(class_names) != NUM_BREEDS:
        raise ValueError("Expected the 37 breed names")
    matrix = confusion_counts(true_labels, predicted_labels, NUM_BREEDS)
    scores = classification_scores(matrix)
    return {"samples": scores["samples"], "correct": scores["correct"], "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"], "confusion_matrix": matrix, "per_class": per_class(matrix, class_names)}


# ---- Semantic segmentation ----------------------------------------------------------------------------------

def image_confusion(predicted, target, num_classes=SEGMENTATION_CLASSES):
    """3 x 3 pixel confusion matrix of one image (rows = true class, columns = predicted class)."""
    predicted, target = np.asarray(predicted), np.asarray(target)
    if predicted.shape != target.shape:
        raise ValueError("Prediction and ground truth must have the same shape")
    if target.size and (min(target.min(), predicted.min()) < 0 or max(target.max(), predicted.max()) >= num_classes):
        raise ValueError(f"Labels must lie in [0, {num_classes})")
    pairs = target.reshape(-1).astype(np.int64) * num_classes + predicted.reshape(-1).astype(np.int64)
    return np.bincount(pairs, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def semantic_summary(image_matrices, eligible):
    """TEST scores on the eligible images and, as the sensitivity check, on all images.

    image_matrices: [N, 3, 3] confusion matrix of each image. eligible: N booleans (False for the
    all-background masks that are excluded by default). Both results come from the same predictions: the
    matrices of the chosen images are summed, then IoU and pixel accuracy are computed from the sum.
    """
    matrices, eligible = np.asarray(image_matrices, dtype=np.int64), np.asarray(eligible, dtype=bool)
    if matrices.ndim != 3 or matrices.shape[1:] != (3, 3) or len(eligible) != len(matrices) or not eligible.any():
        raise ValueError("Expected [N, 3, 3] matrices and one eligibility flag per image")
    result = {}
    for name, keep in (("eligible", eligible), ("all", np.ones_like(eligible))):
        scores = segmentation_scores(matrices[keep].sum(axis=0))
        result[name] = {"images": int(keep.sum()), **scores}
    return result


# ---- Pet IoU: instance masks against semantic masks ------------------------------------------------------------

def _mean(values):
    defined = [value for value in values if value is not None]
    return math.fsum(defined) / len(defined) if defined else None


def pet_iou_summary(image_ids, truths, semantic, instance):
    """Per-image pet IoU of both models on the same images and grid, their means and the difference.

    truths, semantic, instance: binary pet masks of identical shape per image (here 256 x 256).
    The per-image IoU is TP / (TP + FP + FN) of that image; the mean is over the images where it is
    defined (an image whose ground truth and prediction are both empty has no IoU). The pooled IoU sums
    TP, FP and FN over all images first, which is the definition of the per-class IoU in Table 2.2.
    """
    comparison = pet_iou_comparison(image_ids, truths, semantic, instance)
    rows = comparison["per_image"]
    semantic_mean = _mean(row["semantic_pet_iou"] for row in rows)
    instance_mean = _mean(row["instance_pet_iou"] for row in rows)
    return {**comparison,
            "semantic_mean_per_image_iou": semantic_mean, "instance_mean_per_image_iou": instance_mean,
            "difference_of_means_instance_minus_semantic":
                None if semantic_mean is None or instance_mean is None else instance_mean - semantic_mean,
            "difference_of_pooled_instance_minus_semantic":
                comparison["instance_pet_iou"] - comparison["semantic_pet_iou"],
            "ties": sum(row["instance_minus_semantic"] == 0 for row in rows
                        if row["instance_minus_semantic"] is not None)}


# ---- Packing binary masks for storage ---------------------------------------------------------------------------

def pack_masks(masks):
    """[N, H, W] booleans -> (uint8 bytes, shape). Eight pixels per byte, so 256 x 256 needs 8 KB per image."""
    masks = np.asarray(masks, dtype=bool)
    return np.packbits(masks.reshape(len(masks), -1), axis=1), np.asarray(masks.shape, dtype=np.int64)


def unpack_masks(packed, shape):
    shape = tuple(int(value) for value in shape)
    return np.unpackbits(packed, axis=1, count=shape[1] * shape[2]).reshape(shape).astype(bool)
