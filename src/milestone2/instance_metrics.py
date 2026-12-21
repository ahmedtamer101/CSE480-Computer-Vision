"""COCO average precision (AP) for boxes and masks, and the pet IoU comparison with the semantic model.

COCO AP in short:
1. Every detection has a score. Sort all detections of the split from the highest score down.
2. At one IoU threshold t, a detection is a true positive if it overlaps a not yet matched ground-truth
   pet with IoU >= t (box IoU for box AP, mask IoU for mask AP); otherwise it is a false positive.
3. Walking down the sorted list gives precision (correct / detections so far) and recall
   (found pets / all pets) after every detection.
4. AP at t is the area under the precision-recall curve, sampled at 101 recall points
   (0, 0.01, ..., 1) with the precision made non-increasing from right to left.
5. "AP" (the main number) averages AP over t = 0.50, 0.55, ..., 0.95; "AP50" is AP at t = 0.50.

The computation is done by pycocotools (the PDF allows a library evaluator). This module only builds
its inputs and reads its outputs. At most 100 detections per image count (maxDets = 100).
"""

from contextlib import redirect_stdout
import io
import math

import numpy as np
from PIL import Image


CATEGORY_ID = 1  # The single "pet" category of the COCO evaluation (the model's label 1).
STAT_NAMES = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large",
              "ar1", "ar10", "ar100", "ar_small", "ar_medium", "ar_large")
IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * index, 2) for index in range(10))


# ---- Conversion to the COCO format --------------------------------------------------------------------

def encode_mask(mask):
    """COCO run-length encoding (RLE) of a 2-D binary mask, with a text "counts" field so it fits in JSON."""
    from pycocotools import mask as mask_utils

    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("Expected a 2-D mask")
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(value) for value in rle["size"]], "counts": rle["counts"].decode("ascii")}


def xyxy_to_xywh(box):
    """[x_min, y_min, x_max, y_max] -> COCO [x, y, width, height]."""
    x_min, y_min, x_max, y_max = (float(value) for value in box)
    return [x_min, y_min, x_max - x_min, y_max - y_min]


def ground_truth_record(image_id, mask, box):
    """One VAL image with its one pet instance, ready for the COCO evaluator."""
    mask = np.asarray(mask, dtype=np.uint8)
    return {"image_id": int(image_id), "height": int(mask.shape[0]), "width": int(mask.shape[1]),
            "bbox": xyxy_to_xywh(box), "area": float(mask.sum()), "segmentation": encode_mask(mask)}


def detection_records(image_id, boxes, scores, masks, mask_threshold=0.5):
    """COCO result rows of one image. masks: [N, H, W] probabilities (Mask R-CNN output without its channel axis)."""
    boxes, scores, masks = np.asarray(boxes, dtype=np.float64), np.asarray(scores, dtype=np.float64), np.asarray(masks)
    if len(boxes) != len(scores) or len(masks) != len(scores):
        raise ValueError("Boxes, scores and masks must have one entry per detection")
    return [{"image_id": int(image_id), "category_id": CATEGORY_ID, "bbox": xyxy_to_xywh(box), "score": float(score),
             "segmentation": encode_mask(mask > mask_threshold)}
            for box, score, mask in zip(boxes, scores, masks)]


def _coco_ground_truth(images):
    from pycocotools.coco import COCO

    dataset ={"images": [{"id": row["image_id"], "height": row["height"], "width": row["width"]} for row in images],
               "categories": [{"id": CATEGORY_ID, "name": "pet"}],
               "annotations": [{"id": index, "image_id": row["image_id"], "category_id": CATEGORY_ID,
                                "bbox": row["bbox"], "area": row["area"], "iscrowd": 0,
                                "segmentation": {"size": row["segmentation"]["size"],
                                                 "counts": row["segmentation"]["counts"].encode("ascii")}}
                               for index, row in enumerate(images, start=1)]}
    ground_truth = COCO()
    ground_truth.dataset = dataset
    with redirect_stdout(io.StringIO()):
        ground_truth.createIndex()
    return ground_truth


def _summary(evaluation):
    """Named COCO statistics, AP at each IoU threshold, and undefined values (-1) stored as None."""
    stats = {name: (None if value < 0 else float(value)) for name, value in zip(STAT_NAMES, evaluation.stats)}
    precision = evaluation.eval["precision"][:, :, 0, 0, -1]  # [threshold, recall point], area "all", maxDets 100
    per_threshold = []
    for row in precision:
        valid = row[row > -1]
        per_threshold.append(float(valid.mean()) if valid.size else None)
    return {**stats, "ap_per_iou_threshold": dict(zip((f"{t:.2f}" for t in IOU_THRESHOLDS), per_threshold))}


def coco_average_precision(images, detections):
    """Box and mask AP of one split. images: ground_truth_record rows; detections: detection_records rows.

    Returns {"box": {...}, "mask": {...}} with ap (IoU 0.50:0.95), ap50, ap75, recall values and the AP at
    every IoU threshold. A split without any detection has AP 0 everywhere (no pet was found).
    """
    from pycocotools.cocoeval import COCOeval

    if not images:
        raise ValueError("AP needs at least one ground-truth image")
    known = {row["image_id"] for row in images}
    if len(known) != len(images) or any(type(image_id) is not int or image_id <= 0 for image_id in known):
        raise ValueError("Image IDs must be unique positive integers")  # pycocotools treats ID 0 as "no match".
    if any(row["image_id"] not in known or row["category_id"] != CATEGORY_ID for row in detections):
        raise ValueError("A detection refers to an unknown image or category")
    if not detections:
        zero = {name: 0.0 for name in ("ap", "ap50", "ap75", "ar1", "ar10", "ar100")}
        empty = {**zero, "ap_per_iou_threshold": {f"{t:.2f}": 0.0 for t in IOU_THRESHOLDS}, "no_detections": True}
        return {"box": dict(empty), "mask": dict(empty), "detections": 0, "images": len(images)}
    ground_truth = _coco_ground_truth(images)
    rows = [{**row, "segmentation": {"size": row["segmentation"]["size"],
                                     "counts": row["segmentation"]["counts"].encode("ascii")}} for row in detections]
    result = {"detections": len(detections), "images": len(images)}
    with redirect_stdout(io.StringIO()):  # pycocotools prints its progress and summary table.
        predicted = ground_truth.loadRes(rows)
        for name, kind in (("box", "bbox"), ("mask", "segm")):
            evaluation = COCOeval(ground_truth, predicted, kind)
            evaluation.params.imgIds = sorted(known)
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
            result[name] = _summary(evaluation)
    return result


# ---- Pet IoU of the instance masks compared with the semantic model ----------------------------------------

def instance_union_mask(masks, scores, score_threshold, mask_threshold=0.5, shape=None):
    """Pet pixels predicted by Mask R-CNN: union of the masks of every detection with score >= score_threshold.

    masks: [N, H, W] probabilities. With no such detection the mask is empty (shape must then be given if N = 0).
    """
    masks, scores = np.asarray(masks), np.asarray(scores)
    if masks.ndim != 3 or len(masks) != len(scores):
        raise ValueError("Expected masks [N, H, W] and one score per mask")
    if len(masks) == 0:
        if shape is None:
            raise ValueError("Give the image shape when there is no detection")
        return np.zeros(shape, dtype=bool)
    keep = scores >= score_threshold
    return (masks[keep] > mask_threshold).any(axis=0) if keep.any() else np.zeros(masks.shape[1:], dtype=bool)


def resize_nearest(mask, size):
    """Resize a binary mask to size = (height, width) with nearest-neighbour interpolation (as the semantic masks)."""
    image = Image.fromarray(np.asarray(mask, dtype=np.uint8))
    return np.array(image.resize((size[1], size[0]), Image.NEAREST)).astype(bool)


def _counts(truth, predicted):
    truth, predicted = np.asarray(truth, dtype=bool), np.asarray(predicted, dtype=bool)
    if truth.shape != predicted.shape:
        raise ValueError("Ground truth and prediction must have the same shape")
    true_positive = int(np.logical_and(truth, predicted).sum())
    return true_positive, int(np.logical_and(~truth, predicted).sum()), int(np.logical_and(truth, ~predicted).sum())


def _iou(true_positive, false_positive, false_negative):
    union = true_positive + false_positive + false_negative
    return true_positive / union if union else None  # Undefined when neither mask has a pet pixel.


def pet_iou_comparison(image_ids, truths, semantic, instance):
    """Pet-class IoU of the semantic and the instance predictions on the same images and the same pixel grid.

    truths, semantic, instance: one binary pet mask per image, all of the same shape for one image.
    Pooled IoU sums TP, FP and FN over all images first (the definition of the semantic per-class IoU).
    Works on any split; the course compares the two models on TEST, once, at the final gate.
    """
    if not (len(image_ids) == len(truths) == len(semantic) == len(instance)) or not image_ids:
        raise ValueError("Give one ground truth, one semantic and one instance mask for every image")
    totals = {"semantic": [0, 0, 0], "instance": [0, 0, 0]}
    rows = []
    for image_id, truth, semantic_mask, instance_mask in zip(image_ids, truths, semantic, instance):
        row = {"image_id": image_id, "pet_pixels": int(np.asarray(truth, dtype=bool).sum())}
        for name, predicted in (("semantic", semantic_mask), ("instance", instance_mask)):
            counts = _counts(truth, predicted)
            totals[name] = [a + b for a, b in zip(totals[name], counts)]
            row[f"{name}_pet_iou"] = _iou(*counts)
        both = row["semantic_pet_iou"] is not None and row["instance_pet_iou"] is not None
        row["instance_minus_semantic"] = row["instance_pet_iou"] - row["semantic_pet_iou"] if both else None
        rows.append(row)
    pooled = {name: _iou(*counts) for name, counts in totals.items()}
    differences = [row["instance_minus_semantic"] for row in rows if row["instance_minus_semantic"] is not None]
    return {"images": len(rows), "semantic_pet_iou": pooled["semantic"], "instance_pet_iou": pooled["instance"],
            "pooled_counts": {name: dict(zip(("tp", "fp", "fn"), counts)) for name, counts in totals.items()},
            "mean_per_image_difference": math.fsum(differences) / len(differences) if differences else None,
            "instance_better_images": sum(value > 0 for value in differences),
            "semantic_better_images": sum(value < 0 for value in differences), "per_image": rows}
