"""Helpers for the final TEST evaluation tests: a tripwire against real TEST files and a synthetic gate setup.

No real dataset file is read. The tripwire makes any attempt to open a real TEST file fail the test.
"""

import builtins
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil

import torch
from torch import nn

from milestone2.final_test_registry import REGISTRATION_PATH, SEMANTIC_CHOSEN, write_registration
from milestone2.files import read_json, write_json


SOURCE = Path(__file__).resolve().parents[2]

# Real files that hold TEST names, labels, images, masks or features. Opening one of them fails the test.
FORBIDDEN = ("splits/test_indices.npy", "features/milestone1_comprehensive_v3/test_row_manifest.csv",
             "features/X_test_", "features/y_test", "dataset/", "images/", "annotations/",
             "results/final_test_evaluation/", "results/milestone1_supplementary_test_v3/confusion/")


def forbidden(path):
    path = os.path.abspath(os.fsdecode(path)).replace("\\", "/")
    root = str(SOURCE).replace("\\", "/") + "/"
    return path.startswith(root) and any(path[len(root):].startswith(part) or f"/{part}" in path[len(root):]
                                         for part in FORBIDDEN)


class TestFileTripwire:
    """Replace open() so that reading a real TEST file raises AssertionError. Use install() and remove()."""

    def __init__(self):
        self.original_builtin, self.original_io = builtins.open, io.open

    def _guarded(self, file, *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)) and forbidden(file):
            raise AssertionError(f"A test tried to open a real TEST file: {file}")
        return self.original_io(file, *args, **kwargs)

    def install(self):
        builtins.open = io.open = self._guarded

    def remove(self):
        builtins.open, io.open = self.original_builtin, self.original_io


TRIPWIRE = TestFileTripwire()


def install_tripwire(test_module_cleanup):
    TRIPWIRE.install()
    test_module_cleanup(TRIPWIRE.remove)


# ---- A synthetic source workspace and Drive project for the gate ------------------------------------------------

SOURCE_FILES = (
    "results/milestone2/classification/comparison/comparison.csv",
    "results/milestone2/classification/resnet50-lr1e-4/completion.json",
    "results/milestone2/classification/vit-b16-lr1e-4/completion.json",
    "results/milestone2/classification/efficientnet-b0-lr3e-4/completion.json",
    "results/milestone2/classification_search/chosen_setting.json",
    "results/milestone2/semantic_segmentation_search/chosen_setting.json",
    "results/milestone2/instance_segmentation_search/chosen_setting.json",
)


class TinySegmenter(nn.Module):
    """A 1 x 1 convolution from RGB to 3 class scores: the smallest model with the U-Net's inputs and outputs."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)

    def forward(self, images):
        return self.conv(images)


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def make_gate_workspace(root):
    """A copy of the configs and VAL selection files, with the semantic model pointing at synthetic weights.

    Returns (source, project, registration fingerprint, weights path). The project holds the Drive layout
    the gate expects: the registered plan copies and one sealed result folder for seg-lr1e-4.
    """
    root = Path(root)
    source, project = root / "source", root / "project"
    shutil.copytree(SOURCE / "configs/milestone2", source / "configs/milestone2",
                    ignore=shutil.ignore_patterns(Path(REGISTRATION_PATH).name))
    for name in SOURCE_FILES:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / name, source / name)
    # Synthetic sealed result of the chosen semantic trial.
    result = project / "experiments/semantic_segmentation/seg-lr1e-4/result-synthetic"
    result.mkdir(parents=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        torch.save(TinySegmenter().state_dict(), result / "best_model_state.pt")
    weights = result / "best_model_state.pt"
    write_json(result / "completion.json", {"schema": 1, "trial_id": "seg-lr1e-4", "files": {
        "best_model_state.pt": {"sha256": file_sha256(weights), "size": weights.stat().st_size}}})
    chosen = read_json(source / SEMANTIC_CHOSEN)
    chosen.update(best_weights_sha256=file_sha256(weights), completion_sha256=file_sha256(result / "completion.json"))
    (source / SEMANTIC_CHOSEN).unlink()
    write_json(source / SEMANTIC_CHOSEN, chosen)
    for drive_name, local in (("registered_plan.json", "configs/milestone2/semantic_segmentation_plan_v1.json"),
                              ("registered_config.json", "configs/milestone2/semantic_segmentation_v1.json")):
        write_json(project / "experiments/semantic_segmentation" / drive_name, read_json(source / local))
    registration_sha256 = write_registration(source)
    return source, project, registration_sha256, weights
