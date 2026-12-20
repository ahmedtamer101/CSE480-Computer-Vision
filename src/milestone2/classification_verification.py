"""CPU verification and evidence export for the Phase 1C notebook."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json

import torch
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights, ViT_B_16_Weights

from .classification import make_classification_loader
from .evidence import AuditRun
from .files import read_json
from .resolution import _check_seal


REQUIRED_FILES = {
    "started.json", "environment.json", "source.json", "provenance.json", "protocol.json",
    "synthetic_tests.json", "synthetic_tests.txt", "smoke.json", "train_preview.png", "per_image.jsonl",
    "coverage.json", "summary.json",
}


def verify_tv_input_contract(preprocessing):
    """Compare with installed weight metadata and transform definitions only."""
    weights = {
        "ResNet-50": ResNet50_Weights.DEFAULT,
        "ViT-B/16": ViT_B_16_Weights.DEFAULT,
        "EfficientNet-B0": EfficientNet_B0_Weights.DEFAULT,
    }
    size = preprocessing["crop_size"]
    reports = {}
    for architecture, weight in weights.items():
        preset = weight.transforms()
        crop = list(preset.crop_size)
        if len(crop) == 1:
            crop *= 2
        min_size = weight.meta.get("min_size")
        if (crop != [size, size] or (min_size is not None and (len(min_size) != 2 or any(value > size for value in min_size))) or
                list(preset.mean) != preprocessing["mean"] or
                list(preset.std) != preprocessing["std"] or len(preset.mean) != 3):
            raise ValueError(f"Common preprocessing differs from the RGB crop or normalization for {architecture}")
        reports[architecture] = {
            "reference_weights_enum": weight.name, "crop_size": crop, "min_input_size": min_size, "channels": 3,
            "mean": list(preset.mean), "std": list(preset.std), "input_dtype": "torch.float32",
            "preset_resize": list(preset.resize_size), "preset_interpolation": preset.interpolation.value,
            "preset_antialias": getattr(preset, "antialias", None),
        }
    return reports


def check_sample(image, label, sample):
    if (image.shape != (3, 224, 224) or image.dtype != torch.float32 or image.device.type != "cpu" or
            not torch.isfinite(image).all().item() or label.shape != () or label.dtype != torch.int64 or
            label.device.type != "cpu" or label.item() != sample.class_id):
        raise ValueError(f"Invalid tensor, label or identity at {sample.split} row {sample.matrix_row}")
    return {
        "image_shape": list(image.shape), "image_dtype": str(image.dtype), "finite": True,
        "label_shape": list(label.shape), "label_dtype": str(label.dtype), "breed_label": label.item(),
        "split": sample.split, "matrix_row": sample.matrix_row, "image_id": sample.image_id,
        "image_format": sample.image_format,
    }


def check_batch(images, labels, expected):
    count = len(expected)
    if (images.shape != (count, 3, 224, 224) or images.dtype != torch.float32 or images.device.type != "cpu" or
            not torch.isfinite(images).all().item() or labels.shape != (count,) or labels.dtype != torch.int64 or
            labels.device.type != "cpu" or labels.tolist() != [row.class_id for row in expected]):
        raise ValueError("Invalid batch shape, dtype, device, pixels, order or breed-label correspondence")
    return {"image_shape": list(images.shape), "label_shape": list(labels.shape),
            "image_dtype": str(images.dtype), "label_dtype": str(labels.dtype)}


def check_train_order(dataset):
    if dataset.split != "train":
        raise ValueError("Seeded shuffle verification requires TRAIN")

    def sampler_order():
        loader, settings = make_classification_loader(dataset)
        return [index for batch in loader.batch_sampler for index in batch], settings

    first, settings = sampler_order()
    second, _ = sampler_order()
    historical = list(range(len(dataset)))
    if first != second or first == historical or sorted(first) != historical:
        raise ValueError("TRAIN batch sampler is not a repeatable, complete shuffled sequence")
    digest = sha256(json.dumps(first, separators=(",", ":")).encode()).hexdigest()
    return {"settings": asdict(settings), "rows": len(first), "order_sha256": digest, "first_rows": first[:16],
            "stable_across_fresh_loaders": True, "shuffled": True}


def verify_coverage(dataset, emit, *, progress=None, batch_size=16):
    """Load every TRAIN or VAL tensor once in historical order and record each identity."""
    if dataset.split not in ("train", "val"):
        raise PermissionError("Phase 1C coverage is limited to TRAIN and VAL")
    loader, settings = make_classification_loader(dataset, batch_size=batch_size, shuffle=False)
    loaded, batches = 0, 0
    first_batch = last_batch = None
    for images, labels in loader:
        stop = min(loaded + settings.batch_size, len(dataset))
        expected = [dataset.metadata(index) for index in range(loaded, stop)]
        last_batch = check_batch(images, labels, expected)
        if first_batch is None:
            first_batch = last_batch
        for index, row in enumerate(expected, start=loaded):
            if row.split != dataset.split or row.matrix_row != index:
                raise ValueError(f"Invalid coverage identity for {dataset.split} row {index}")
            emit(asdict(row))
        loaded = stop
        batches += 1
        if progress and (batches % 25 == 0 or loaded == len(dataset)):
            progress(dataset.split, loaded, len(dataset))
    if loaded != len(dataset) or batches != len(loader):
        raise ValueError(f"Incomplete {dataset.split} coverage: {loaded}/{len(dataset)}")
    return {"status": "PASS", "rows": loaded, "batches": batches, "settings": asdict(settings),
            "exact_rows_and_labels": True, "first_batch": first_batch, "last_batch": last_batch}


class ClassificationVerificationRun(AuditRun):
    run_prefix = "phase1c"

    def finish_classification(self, datasets):
        """Write the completion marker only after all required evidence exists."""
        if (self.directory / "failure.json").exists():
            raise ValueError("A failed classification verification requires a fresh evidence directory")
        if REQUIRED_FILES - {"summary.json"} != self._fingerprints().keys():
            raise ValueError("Incomplete or unexpected classification verification artifacts")
        coverage = read_json(self.directory / "coverage.json")
        synthetic = read_json(self.directory / "synthetic_tests.json")
        smoke = read_json(self.directory / "smoke.json")
        if (set(datasets) != {"train", "val"} or set(coverage) != set(datasets) or
                not synthetic["successful"] or synthetic["skipped"] or
                not smoke["val_deterministic"] or not smoke["test_access_rejected"] or
                not smoke["train_order"]["stable_across_fresh_loaders"] or len(smoke["reviewed_pngs"]) != 3 or
                any(coverage[split]["status"] != "PASS" or not coverage[split]["exact_rows_and_labels"] or
                    coverage[split]["rows"] != len(dataset) for split, dataset in datasets.items())):
            raise ValueError("Incomplete classification verification")
        with (self.directory / "per_image.jsonl").open(encoding="utf-8") as stream:
            for split in ("train", "val"):
                dataset = datasets[split]
                for index in range(len(dataset)):
                    line = stream.readline()
                    if not line or json.loads(line) != asdict(dataset.metadata(index)):
                        raise ValueError(f"Persisted coverage differs from {split} matrix row {index}")
            if stream.readline():
                raise ValueError("Persisted coverage contains unexpected records")
        summary = {
            "phase": "1C", "classification_pipeline": "READY", "device": "cpu",
            "loaded_rows": {split: coverage[split]["rows"] for split in ("train", "val")},
            "actual_test_tensors_loaded": 0, "training_performed": False, "inference_performed": False,
            "verified_reviewed_train_val_pngs": len(smoke["reviewed_pngs"]),
            "historical_test_exposure": read_json(self.directory / "provenance.json")["historical_test_exposure"],
        }
        self.write("summary", summary)
        self.write("completion", {
            "schema": 1, "phase": "1C", "audit_status": "COMPLETE", "run_id": self.directory.name,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(), "classification_pipeline": "READY",
            "files_sha256": self._fingerprints(),
        })
        completion, digest = _check_seal(self.directory, REQUIRED_FILES, schema=1)
        return {**summary, "completion_sha256": digest, "verified_evidence_files": len(completion["files_sha256"])}
