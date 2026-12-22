"""The registered list of models for the one-time TEST evaluation, and the fixed example images.

Every model in the Milestone 2 tables was chosen on VAL before this file was written. The registration
names each chosen model and the SHA-256 values that its files must have:

- the plan of its experiment (the trials registered before training),
- the selection evidence (the VAL result file that names the chosen trial),
- the sealed result folder (its completion.json) and the best weights (best_model_state.pt).

The registration is not typed by hand. `build_registration` reads it from the saved VAL results in this
repository, and a test checks that the JSON file equals what that function returns. Its own fingerprint
is stored in REGISTRATION_SHA256, so any later edit is detected.

This module needs only the standard library. It never opens a TEST image, mask or label.
"""

import csv
from hashlib import sha256
from pathlib import Path

from .files import read_json, sha256_file, write_json
from .training_config import fingerprint


REGISTRATION_PATH = "configs/milestone2/final_test_evaluation_v1.json"
REGISTRATION_SHA256 = "287a92b7438fab3596d596f4d20eecc4e4f9201cd719bac594c7e7567a7399a8"  # fingerprint of the JSON content

# The experiments and where their VAL evidence lives in the repository (and in the source ZIP).
CLASSIFICATION_MANIFEST = "configs/milestone2/classification_experiments_v1.json"
CLASSIFICATION_COMPARISON = "results/milestone2/classification/comparison/comparison.csv"
SEARCH_PLAN = "configs/milestone2/classification_search_plan_v1.json"
SEARCH_SELECTION = "configs/milestone2/classification_search_selection_v1.json"
SEARCH_CHOSEN = "results/milestone2/classification_search/chosen_setting.json"
SEMANTIC_PLAN = "configs/milestone2/semantic_segmentation_plan_v1.json"
SEMANTIC_CONFIG = "configs/milestone2/semantic_segmentation_v1.json"
SEMANTIC_CHOSEN = "results/milestone2/semantic_segmentation_search/chosen_setting.json"
INSTANCE_PLAN = "configs/milestone2/instance_segmentation_plan_v1.json"
INSTANCE_CONFIG = "configs/milestone2/instance_segmentation_v1.json"
INSTANCE_CHOSEN = "results/milestone2/instance_segmentation_search/chosen_setting.json"

ARCHITECTURE_LABELS = {"resnet50": "ResNet-50", "vit_b_16": "ViT-B/16", "efficientnet_b0": "EfficientNet-B0"}
EXAMPLE_SALT = "cse480-m2-final-test-examples-v1"
COMPARISON_ID = "pet-iou-comparison"


# ---- Fixed example images -------------------------------------------------------------------------------

def select_examples(image_ids, count, salt=EXAMPLE_SALT):
    """Choose `count` example images from their names only, before any prediction exists.

    Each name gets the score SHA-256(salt + ":" + name). The images with the smallest scores are chosen,
    then returned in their original split order. The choice depends only on the names and the salt, so it
    is the same for every model and cannot be influenced by any result. No image, mask or label is read.
    """
    image_ids = list(image_ids)
    if len(set(image_ids)) != len(image_ids) or not 0 < count <= len(image_ids):
        raise ValueError("Give unique image names and a count between 1 and the number of names")
    score = {name: sha256(f"{salt}:{name}".encode("utf-8")).hexdigest() for name in image_ids}
    chosen = set(sorted(image_ids, key=lambda name: score[name])[:count])
    return [name for name in image_ids if name in chosen]


# ---- Building the registration from the saved VAL results ---------------------------------------------------

def _file(source, relative):
    """A repository file and the SHA-256 of its raw bytes."""
    return {"file": relative, "sha256": sha256_file(Path(source) / relative)}


def _plan(source, relative):
    """A plan file and the fingerprint of its JSON content (the value registered before training)."""
    content = read_json(Path(source) / relative)
    return {"file": relative, "sha256": content.get("plan_sha256", fingerprint(content))}


def _classification_models(source):
    """The trial chosen on VAL for each architecture, from the sealed initial comparison.

    comparison.csv ranks the six trials by VAL accuracy, then VAL macro-F1, then manifest order (rank 1 is
    best). The chosen trial of an architecture is its row with the smallest rank.
    """
    with (Path(source) / CLASSIFICATION_COMPARISON).open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["architecture"] in ARCHITECTURE_LABELS]
    models = []
    for architecture, label in ARCHITECTURE_LABELS.items():
        best = min((row for row in rows if row["architecture"] == architecture), key=lambda row: int(row["rank"]))
        seal_path = Path(source) / f"results/milestone2/classification/{best['trial_id']}/completion.json"
        seal = read_json(seal_path)
        if sha256_file(seal_path) != best["completion_sha256"]:
            raise ValueError(f"The saved completion record of {best['trial_id']} differs from the comparison")
        models.append({
            "id": best["trial_id"], "task": "classification", "experiment": "classification", "table": "2.1",
            "label": label, "architecture": architecture, "completion_sha256": best["completion_sha256"],
            "best_weights_sha256": seal["files"]["best_model_state.pt"]["sha256"],
            "best_weights_bytes": seal["files"]["best_model_state.pt"]["size"],
            "batch_size": 16, "precision": "fp16"})
    return models


def _chosen(source, relative, task, experiment, table, label, **extra):
    """A model chosen by a sealed VAL summary (chosen_setting.json must say "final")."""
    chosen = read_json(Path(source) / relative)
    if chosen["choice"] != "final" or chosen["selection_split"] != "val":
        raise ValueError(f"{relative} is not a final VAL choice")
    return {"id": chosen["trial_id"], "task": task, "experiment": experiment, "table": table, "label": label,
            "completion_sha256": chosen["completion_sha256"], "best_weights_sha256": chosen["best_weights_sha256"],
            **extra}


def build_registration(source):
    """The complete registration, derived from the saved VAL results (no value is typed by hand)."""
    source = Path(source)
    experiments = {
        "classification": {
            "directory": "experiments/classification",
            "plan": {"file": CLASSIFICATION_MANIFEST, "sha256": fingerprint(read_json(source / CLASSIFICATION_MANIFEST))},
            "selection_rule": None,
            "selection_rule_note": "VAL accuracy, then VAL macro-F1, then manifest order (experiment_results.comparison)",
            "selection_record": _file(source, CLASSIFICATION_COMPARISON),
            "registered_on_drive": {},
        },
        "classification_search": {
            "directory": "experiments/classification_search",
            "plan": _plan(source, SEARCH_PLAN),
            "selection_rule": {"file": SEARCH_SELECTION, "sha256": fingerprint(read_json(source / SEARCH_SELECTION))},
            "selection_record": _file(source, SEARCH_CHOSEN),
            "registered_on_drive": {"registered_plan.json": SEARCH_PLAN, "registered_selection.json": SEARCH_SELECTION},
        },
        "semantic_segmentation": {
            "directory": "experiments/semantic_segmentation",
            "plan": _plan(source, SEMANTIC_PLAN),
            "selection_rule": None,
            "selection_rule_note": "Part of the registered configuration, which the plan hash covers",
            "selection_record": _file(source, SEMANTIC_CHOSEN),
            "registered_on_drive": {"registered_plan.json": SEMANTIC_PLAN, "registered_config.json": SEMANTIC_CONFIG},
        },
        "instance_segmentation": {
            "directory": "experiments/instance_segmentation",
            "plan": _plan(source, INSTANCE_PLAN),
            "selection_rule": None,
            "selection_rule_note": "Part of the registered configuration, which the plan hash covers",
            "selection_record": _file(source, INSTANCE_CHOSEN),
            "registered_on_drive": {"registered_plan.json": INSTANCE_PLAN, "registered_config.json": INSTANCE_CONFIG},
        },
    }
    models = _classification_models(source) + [
        _chosen(source, SEARCH_CHOSEN, "classification", "classification_search", "2.4", "ViT-B/16 (tuned)",
                architecture="vit_b_16", batch_size=16, precision="fp16"),
        _chosen(source, SEMANTIC_CHOSEN, "semantic_segmentation", "semantic_segmentation", "2.2",
                "U-Net (ResNet-34 encoder)", batch_size=16, precision="fp16"),
        _chosen(source, INSTANCE_CHOSEN, "instance_segmentation", "instance_segmentation", "2.3",
                "Mask R-CNN (ResNet-50 FPN)", batch_size=4, precision="fp16", union_score_threshold=0.5),
    ]
    return {
        "schema": 1,
        "purpose": "One-time TEST evaluation of the models chosen on VAL for the Milestone 2 tables. "
                   "Registered before any TEST image is read.",
        "test_split": {"all_images": 3669, "segmentation_eligible": 3662, "excluded_all_background": 7},
        "exclusion_rule": "The 7 all-background TEST masks are excluded from the segmentation and instance metrics. "
                          "The semantic metrics are also reported on all 3,669 TEST images, from the same single pass.",
        "examples": {"salt": EXAMPLE_SALT, "classification_count": 8, "segmentation_count": 6,
                     "rule": "Smallest SHA-256(salt:image name) among the TEST image names (all 3,669 for "
                             "classification, the 3,662 eligible ones for segmentation); chosen from names only"},
        "pet_iou_comparison": {"id": COMPARISON_ID, "grid": [256, 256],
                               "rule": "Same 3,662 TEST images. Ground truth = the semantic TEST mask label 'pet' "
                                       "(raw trimap value 1, resized to 256 x 256 with nearest-neighbour). Semantic "
                                       "prediction = argmax label 'pet' at 256 x 256. Instance prediction = union of "
                                       "the masks (probability > 0.5) of every detection with score >= 0.5 at the "
                                       "original size, resized to 256 x 256 with nearest-neighbour."},
        "experiments": experiments,
        "models": models,
    }


def write_registration(source):
    """Create the registration file once. An existing file is never replaced (mode "x")."""
    registration = build_registration(source)
    write_json(Path(source) / REGISTRATION_PATH, registration)
    return fingerprint(registration)


def load_registration(source, expected_sha256=None):
    """Read the registration and check its fingerprint against the value fixed in this module."""
    registration = read_json(Path(source) / REGISTRATION_PATH)
    expected = REGISTRATION_SHA256 if expected_sha256 is None else expected_sha256
    if fingerprint(registration) != expected:
        raise ValueError("The final TEST registration differs from the registered version")
    ids = [model["id"] for model in registration["models"]]
    if len(set(ids)) != len(ids) or COMPARISON_ID in ids:
        raise ValueError("Model names in the registration must be unique")
    return registration


def model_entry(registration, model_id):
    for model in registration["models"]:
        if model["id"] == model_id:
            return model
    raise KeyError(f"{model_id} is not a registered model")
