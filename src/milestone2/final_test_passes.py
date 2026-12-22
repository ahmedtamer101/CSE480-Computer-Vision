"""One prediction pass over TEST for each kind of model, and the files saved from it.

Each pass predicts every TEST image exactly once, in the original order, with the same batch size and
precision (FP16 autocast) as the VAL evaluation. Only the synchronized model forward is timed, as on VAL.
The passes return plain arrays; the metrics come from final_test_metrics and pycocotools.

These functions accept any dataset with the right outputs, so the tests run them on synthetic data.
On Colab they receive the TEST datasets that only the gate can create.
"""

import csv
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from .final_test_metrics import (classification_summary, image_confusion, pack_masks, semantic_summary)
from .final_test_registry import select_examples
from .instance_data import collate
from .instance_metrics import (coco_average_precision, detection_records, ground_truth_record,
                               instance_union_mask, resize_nearest)
from .files import write_json
from .training_engine import _autocast, _synchronize


GRID = (256, 256)  # The semantic model's grid, used for the pet IoU comparison and the example figures.


def _timed_forward(model, inputs, device, precision):
    """Run the model once and return (outputs, seconds). Only the synchronized forward is timed."""
    with _autocast(precision):
        _synchronize(device)
        start = perf_counter()
        outputs = model(inputs)
        _synchronize(device)
    return outputs, perf_counter() - start


def _display_image(tensor, mean, std):
    """Undo the normalisation of a [3, H, W] tensor and return an [H, W, 3] uint8 picture."""
    mean, std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    return (((tensor * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy())


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---- Classification ---------------------------------------------------------------------------------------

def classification_pass(model, dataset, device, precision, batch_size):
    """Predict every image once. Returns the true and predicted breed and the softmax confidence per image."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    true, predicted, confidence, seconds = [], [], [], 0.0
    with torch.inference_mode():
        for images, labels in loader:
            logits, elapsed = _timed_forward(model, images.to(device), device, precision)
            seconds += elapsed
            probabilities = torch.softmax(logits.float(), dim=1)
            top = probabilities.max(dim=1)
            true.extend(labels.tolist())
            predicted.extend(top.indices.cpu().tolist())
            confidence.extend(top.values.cpu().tolist())
    if len(true) != len(dataset):
        raise ValueError("The pass must cover every image once")
    return {"true": true, "predicted": predicted, "confidence": confidence, "forward_seconds": seconds}


def save_classification(stage, dataset, prediction, preprocessing, example_count):
    """predictions.csv, per_class.csv, confusion_matrix.json, examples.npz. Returns the metrics for the record."""
    names = list(dataset.class_names)
    summary = classification_summary(prediction["true"], prediction["predicted"], names)
    rows = []
    for position, (label, guess, score) in enumerate(zip(prediction["true"], prediction["predicted"],
                                                         prediction["confidence"])):
        sample = dataset.metadata(position)
        if sample.class_id != label:
            raise ValueError("The prediction order differs from the TEST rows")
        rows.append({"position": position, "image_id": sample.image_id, "true_class_id": label,
                     "predicted_class_id": guess, "true_breed": names[label], "predicted_breed": names[guess],
                     "correct": int(label == guess), "confidence": score})
    write_rows(stage / "predictions.csv", rows)
    write_rows(stage / "per_class.csv", summary["per_class"])
    write_json(stage / "confusion_matrix.json", {"class_names": names, "orientation": "rows=true, columns=predicted",
                                                 "matrix": summary["confusion_matrix"]})
    ids = [row["image_id"] for row in rows]
    chosen = select_examples(ids, example_count)
    positions = [ids.index(name) for name in chosen]
    pictures = np.stack([_display_image(dataset[position][0], preprocessing["mean"], preprocessing["std"])
                         for position in positions])
    np.savez_compressed(stage / "examples.npz", image_ids=np.array(chosen), images=pictures,
                        true=np.array([rows[p]["true_class_id"] for p in positions]),
                        predicted=np.array([rows[p]["predicted_class_id"] for p in positions]),
                        class_names=np.array(names))
    return {"test_images": summary["samples"], "test_correct": summary["correct"],
            "test_accuracy": summary["accuracy"], "test_macro_f1": summary["macro_f1"],
            "forward_seconds": prediction["forward_seconds"],
            "forward_ms_per_image": 1000 * prediction["forward_seconds"] / summary["samples"],
            "forward_scope": "Synchronized GPU forward of preprocessed TEST batches, excluding reading, decoding, "
                             "transfer and metrics", "example_image_ids": chosen}


# ---- Semantic segmentation ----------------------------------------------------------------------------------

def semantic_pass(model, dataset, device, precision, batch_size):
    """Predict every image once at 256 x 256. Returns labels, ground truth and a confusion matrix per image."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    ids, predicted, truth, seconds = [], [], [], 0.0
    with torch.inference_mode():
        for images, masks, names in loader:
            logits, elapsed = _timed_forward(model, images.to(device), device, precision)
            seconds += elapsed
            predicted.append(logits.argmax(dim=1).to(torch.uint8).cpu().numpy())
            truth.append(masks.to(torch.uint8).numpy())
            ids.extend(names)
    predicted, truth = np.concatenate(predicted), np.concatenate(truth)
    if ids != [dataset.metadata(index).image_id for index in range(len(dataset))]:
        raise ValueError("The pass must cover every image once, in the original order")
    matrices = np.stack([image_confusion(p, t) for p, t in zip(predicted, truth)])
    return {"image_ids": ids, "predicted": predicted, "truth": truth, "matrices": matrices, "forward_seconds": seconds}


def save_semantic(stage, dataset, prediction, eligible, config, example_count):
    """confusion_matrices.json, per_image.csv, predicted_masks.npz, examples.npz. Returns the metrics."""
    eligible = np.asarray(eligible, dtype=bool)
    summary = semantic_summary(prediction["matrices"], eligible)
    write_json(stage / "confusion_matrices.json", {
        "class_names": ["pet", "background", "border"], "orientation": "rows=true, columns=predicted",
        "eligible": summary["eligible"]["confusion_matrix"], "all": summary["all"]["confusion_matrix"]})
    rows = []
    for name, matrix, keep in zip(prediction["image_ids"], prediction["matrices"], eligible):
        total = matrix.sum()
        union = matrix[0, :].sum() + matrix[:, 0].sum() - matrix[0, 0]
        rows.append({"image_id": name, "eligible": int(keep), "pixel_accuracy": float(np.trace(matrix) / total),
                     "pet_iou": float(matrix[0, 0] / union) if union else None})
    write_rows(stage / "per_image.csv", rows)
    np.savez_compressed(stage / "predicted_masks.npz", image_ids=np.array(prediction["image_ids"]),
                        predicted=prediction["predicted"], truth=prediction["truth"], eligible=eligible)
    eligible_ids = [name for name, keep in zip(prediction["image_ids"], eligible) if keep]
    chosen = select_examples(eligible_ids, example_count)
    positions = [prediction["image_ids"].index(name) for name in chosen]
    settings = config["preprocessing"]
    pictures = np.stack([_display_image(dataset[p][0], settings["mean"], settings["std"]) for p in positions])
    np.savez_compressed(stage / "examples.npz", image_ids=np.array(chosen), images=pictures,
                        truth=prediction["truth"][positions], predicted=prediction["predicted"][positions])

    def scores(part):
        iou = part["per_class_iou"]
        return {"images": part["images"], "mean_iou": part["mean_iou"], "pixel_accuracy": part["pixel_accuracy"],
                "iou_pet": iou[0], "iou_background": iou[1], "iou_border": iou[2]}

    count = len(prediction["image_ids"])
    return {"test_eligible": scores(summary["eligible"]), "test_all_including_excluded": scores(summary["all"]),
            "forward_seconds": prediction["forward_seconds"],
            "forward_ms_per_image": 1000 * prediction["forward_seconds"] / count,
            "forward_scope": "Synchronized GPU forward of preprocessed 256 x 256 TEST batches (all 3,669 images)",
            "example_image_ids": chosen}


# ---- Instance segmentation ----------------------------------------------------------------------------------

def instance_pass(model, dataset, device, precision, batch_size, *, union_score_threshold=0.5, grid=GRID):
    """Predict every eligible image once. Returns COCO records, per-image rows and the pet union masks on the grid.

    The union mask (every detection with score >= 0.5, mask probability > 0.5) is computed at the original
    image size, then resized to the 256 x 256 grid with nearest-neighbour interpolation.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    model.eval()
    truths, detections, rows, unions, ids, seconds = [], [], [], [], [], 0.0
    with torch.inference_mode():
        for images, targets in loader:
            outputs, elapsed = _timed_forward(model, [image.to(device) for image in images], device, precision)
            seconds += elapsed
            for target, output in zip(targets, outputs):
                name = dataset.metadata(target["image_id"] - 1).image_id
                boxes, scores = output["boxes"].float().cpu().numpy(), output["scores"].float().cpu().numpy()
                if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                    raise FloatingPointError(f"Non-finite prediction for {name}")
                masks = (output["masks"][:, 0] > 0.5).cpu().numpy()
                truth = target["masks"][0].numpy().astype(bool)
                truths.append(ground_truth_record(target["image_id"], truth, target["boxes"][0].tolist()))
                detections.extend(detection_records(target["image_id"], boxes, scores, masks))
                union = instance_union_mask(masks, scores, union_score_threshold, shape=truth.shape)
                unions.append(resize_nearest(union, grid))
                ids.append(name)
                rows.append({"image_id": name, "height": truth.shape[0], "width": truth.shape[1],
                             "detections": len(scores), "top_score": float(scores.max()) if len(scores) else None,
                             "detections_at_or_above_threshold": int((scores >= union_score_threshold).sum())})
    if ids != [dataset.metadata(index).image_id for index in range(len(dataset))]:
        raise ValueError("The pass must cover every image once, in the original order")
    return {"image_ids": ids, "truths": truths, "detections": detections, "per_image": rows,
            "unions": np.stack(unions), "forward_seconds": seconds,
            "scores": coco_average_precision(truths, detections)}


def save_instance(stage, dataset, prediction, example_count, grid=GRID):
    """coco_metrics.json, detections.json, per_image.csv, union_masks.npz, examples.npz. Returns the metrics."""
    scores = prediction["scores"]
    write_json(stage / "coco_metrics.json", scores)
    write_json(stage / "detections.json", prediction["detections"])
    write_rows(stage / "per_image.csv", prediction["per_image"])
    packed, shape = pack_masks(prediction["unions"])
    np.savez_compressed(stage / "union_masks.npz", image_ids=np.array(prediction["image_ids"]), packed=packed, shape=shape)
    chosen = select_examples(prediction["image_ids"], example_count)
    positions = [prediction["image_ids"].index(name) for name in chosen]
    pictures, truths = [], []
    for position in positions:
        image, target = dataset[position]
        picture = Image.fromarray((image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        pictures.append(np.array(picture.resize((grid[1], grid[0]), Image.BILINEAR)))
        truths.append(resize_nearest(target["masks"][0].numpy(), grid))
    np.savez_compressed(stage / "examples.npz", image_ids=np.array(chosen), images=np.stack(pictures),
                        truth=np.stack(truths), predicted=prediction["unions"][positions])
    count = len(prediction["image_ids"])
    return {"test_images": count, "test_detections": scores["detections"],
            "test_box_ap50": scores["box"]["ap50"], "test_box_ap": scores["box"]["ap"],
            "test_mask_ap50": scores["mask"]["ap50"], "test_mask_ap": scores["mask"]["ap"],
            "forward_seconds": prediction["forward_seconds"],
            "forward_ms_per_image": 1000 * prediction["forward_seconds"] / count,
            "forward_scope": "Synchronized GPU forward of TEST batches of 4, including Mask R-CNN's resizing, "
                             "normalisation and mask pasting", "example_image_ids": chosen}
