"""Run the one-time TEST evaluation of one registered model at a time (one notebook cell per model).

For each model `run(model_id)` does, in this order:
1. If the model already has a sealed TEST record, print it and stop (TEST is never evaluated twice).
2. Ask the gate to open TEST (authorization, plan, selection and checkpoint hashes, attempt log).
3. Build the TEST dataset with the gate's ticket and the model with random weights (weights=None, so
   nothing is downloaded), then load the verified best weights with strict=True.
4. Predict every TEST image once and save the predictions and metrics.
5. The gate copies the files to Drive and seals them.

If Colab disconnects during a model, nothing is published for that model. Its attempt stays logged and
the next session can run it again; models that were already sealed are skipped.
"""

from pathlib import Path

import numpy as np
import torch

from .classification_config import load_preprocessing
from .classification_models import create_classifier
from .classification_provenance import AUDIT_RUN_ID, open_classification_data
from .final_test_gate import (FinalTestGate, test_classification_dataset, test_instance_dataset,
                              test_segmentation_records, test_semantic_dataset)
from .final_test_metrics import pet_iou_summary, unpack_masks
from .final_test_passes import (classification_pass, instance_pass, save_classification, save_instance,
                                save_semantic, semantic_pass, write_rows)
from .final_test_registry import COMPARISON_ID, model_entry
from .instance_config import load_config as load_instance_config
from .instance_models import build_maskrcnn
from .segmentation_config import load_config as load_semantic_config
from .segmentation_models import build_unet


def build_model(model, instance_config):
    """The registered architecture with random weights. The trained weights are loaded afterwards."""
    if model["task"] == "classification":
        return create_classifier(model["architecture"], weights=None)
    if model["task"] == "semantic_segmentation":
        return build_unet()
    settings = instance_config["preprocessing"]
    return build_maskrcnn(min_size=settings["min_size"], max_size=settings["max_size"])


class FinalTestEvaluation:
    def __init__(self, source, project, cache, staging, source_sha256, *, authorize=False):
        self.source, self.project = Path(source).resolve(), Path(project).absolute()
        self.cache, self.staging = Path(cache).absolute(), Path(staging).absolute()
        self.gate = FinalTestGate(self.source, self.project, authorize=authorize, source_sha256=source_sha256)
        self.preprocessing = load_preprocessing(self.source)
        self.semantic_config = load_semantic_config(self.source)
        self.instance_config = load_instance_config(self.source)
        self.registration = self.gate.registration
        self._verified = None

    def verified_data(self):
        """The verified dataset (split files, official lists, image cache), as in every earlier notebook.

        This reads the stored TEST names and labels only to confirm the splits; no TEST image is opened here.
        """
        if self._verified is None:
            self._verified, _ = open_classification_data(
                self.source, self.project / f"dataset/audit/{AUDIT_RUN_ID}", self.cache,
                archive_directory=self.project / "dataset/archives")
        return self._verified

    def run(self, model_id, runtime):
        """Evaluate one registered model on TEST once, or return its existing sealed record."""
        existing = self.gate.read_record(model_id)
        if existing is not None:
            print(f"{model_id}: already evaluated on TEST; the sealed record is reused (no new TEST pass).")
            return existing
        model = model_entry(self.registration, model_id)
        if runtime["fp16"]["status"] != "PASS":
            raise RuntimeError("The FP16 check failed; the VAL results used FP16, so TEST must too")
        device = torch.device(runtime["device"])
        examples = self.registration["examples"]
        with self.gate.evaluation(model_id, self.staging, runtime={"device": runtime["device"],
                                                                     "cuda": runtime["cuda"]}) as (ticket, stage, checks):
            verified = self.verified_data()
            network = build_model(model, self.instance_config)
            network.load_state_dict(self.gate.load_weights(ticket, checks), strict=True)
            network.to(device).eval()
            if model["task"] == "classification":
                dataset = test_classification_dataset(ticket, verified, self.preprocessing)
                prediction = classification_pass(network, dataset, device, model["precision"], model["batch_size"])
                metrics = save_classification(stage, dataset, prediction, self.preprocessing,
                                              examples["classification_count"])
            else:
                records, eligible = test_segmentation_records(ticket, self.source, self.project, verified)
                if model["task"] == "semantic_segmentation":
                    dataset = test_semantic_dataset(ticket, verified, records, self.semantic_config)
                    prediction = semantic_pass(network, dataset, device, model["precision"], model["batch_size"])
                    metrics = save_semantic(stage, dataset, prediction, eligible, self.semantic_config,
                                            examples["segmentation_count"])
                else:
                    kept = [sample for sample, keep in zip(records, eligible) if keep]
                    dataset = test_instance_dataset(ticket, verified, kept, self.instance_config)
                    prediction = instance_pass(network, dataset, device, model["precision"], model["batch_size"],
                                               union_score_threshold=model["union_score_threshold"])
                    metrics = save_instance(stage, dataset, prediction, examples["segmentation_count"])
            checks["record"].update(model=model, metrics=metrics)
            del network
            if device.type == "cuda":
                torch.cuda.empty_cache()
        found = self.gate.read_record(model_id)
        print(f"{model_id}: TEST evaluated once and sealed in {found['directory']}")
        return found

    def run_comparison(self):
        """Pet IoU of the instance and semantic TEST predictions on the same 3,662 images (no new prediction)."""
        existing = self.gate.read_record(COMPARISON_ID)
        if existing is not None:
            print("The pet IoU comparison is already sealed; it is reused.")
            return existing
        with self.gate.evaluation(COMPARISON_ID, self.staging) as (ticket, stage, checks):
            ticket.check(COMPARISON_ID)
            summary = compare_records(self.gate, self.registration)
            rows = summary.pop("per_image")
            write_rows(stage / "per_image.csv", rows)
            checks["record"].update(metrics=summary)
        return self.gate.read_record(COMPARISON_ID)


def _model_ids(registration, task):
    return next(model["id"] for model in registration["models"] if model["task"] == task)


def compare_records(gate, registration):
    """Read the two sealed segmentation records and compare their pet masks on the 256 x 256 grid.

    Ground truth: label 0 (pet) of the semantic TEST masks, i.e. raw trimap value 1 resized to 256 x 256 with
    nearest-neighbour. Semantic prediction: argmax label 0. Instance prediction: the stored union masks, already
    resized to 256 x 256 with nearest-neighbour. Only the 3,662 eligible images are compared.
    """
    semantic = gate.read_record(_model_ids(registration, "semantic_segmentation"))
    instance = gate.read_record(_model_ids(registration, "instance_segmentation"))
    if semantic is None or instance is None:
        raise ValueError("Both segmentation records are needed")
    with np.load(Path(semantic["directory"]) / "predicted_masks.npz") as stored:
        ids, eligible = list(stored["image_ids"]), stored["eligible"]
        truths, predicted = stored["truth"][eligible] == 0, stored["predicted"][eligible] == 0
    with np.load(Path(instance["directory"]) / "union_masks.npz") as stored:
        instance_ids, unions = list(stored["image_ids"]), unpack_masks(stored["packed"], stored["shape"])
    eligible_ids = [str(name) for name, keep in zip(ids, eligible) if keep]
    if [str(name) for name in instance_ids] != eligible_ids:
        raise ValueError("The two records do not cover the same TEST images in the same order")
    summary = pet_iou_summary(eligible_ids, truths, predicted, unions)
    summary["grid"] = registration["pet_iou_comparison"]["grid"]
    summary["rule"] = registration["pet_iou_comparison"]["rule"]
    summary["inputs"] = {"semantic": semantic["completion_sha256"], "instance": instance["completion_sha256"]}
    return summary


def comparison_examples(gate, registration):
    """Images, ground truth and both predictions of the fixed examples, for the comparison figure."""
    semantic = gate.read_record(_model_ids(registration, "semantic_segmentation"))
    instance = gate.read_record(_model_ids(registration, "instance_segmentation"))
    with np.load(Path(semantic["directory"]) / "examples.npz") as first, \
            np.load(Path(instance["directory"]) / "examples.npz") as second:
        if list(first["image_ids"]) != list(second["image_ids"]):
            raise ValueError("The two records saved different example images")
        return {"image_ids": [str(name) for name in first["image_ids"]], "images": first["images"],
                "truth": first["truth"] == 0, "semantic": first["predicted"] == 0, "instance": second["predicted"]}
