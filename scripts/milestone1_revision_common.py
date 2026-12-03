"""Verified input readers for the versioned Milestone 1 scripts."""

import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REVISION = "milestone1_revision_v2"
FEATURES = ROOT / "features"
RESULTS = ROOT / "results"
LOCK = RESULTS / "final_locked_configurations.json"
LOCK_SHA256 = "94c5ae325dde22f46d8eb320c049f4acec3b593e1c05fe4714ebf4bf08cb53a8"
SETS = {
    "color": 90, "lbp": 170, "glcm": 40, "hog": 1764, "hog_pooled": 144,
    "all_handcrafted": 2208, "vit": 768, "sift_bovw_200": 200, "all_features": 3176,
}
CHANGED = {"lbp", "all_handcrafted", "all_features"}
ROWS = {"train": 2944, "val": 736, "test": 3669}
ANNOTATION_MD5 = "95a8c909bbe2e81eed6a22bccdf3f68f"
IMAGES_MD5 = "5c4f3ee8e5d25df40f4fd59a7f44e54c"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def verified_lock():
    if digest(LOCK) != LOCK_SHA256:
        raise ValueError("Archived lock does not match its published SHA-256")
    lock = read_json(LOCK)
    for relative, expected in lock["source_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Archived lock input changed: {relative}")
    return lock


def official_rows(annotations, splits):
    """Read Oxford IDs in the exact TorchVision annotation/split order."""
    if digest(annotations, "md5") != ANNOTATION_MD5:
        raise ValueError("Official annotations failed the TorchVision archive checksum")
    lock = verified_lock()
    archived_run = read_json(RESULTS / "final_test_evaluation/reproducibility_metadata.json")
    tables = {}
    with tarfile.open(annotations, "r:gz") as archive:
        for split in sorted({"test" if split == "test" else "trainval" for split in splits}):
            with archive.extractfile(f"annotations/{split}.txt") as stream:
                fields = [line.decode("utf-8").split() for line in stream if line.strip()]
            tables[split] = [(row[0], int(row[1])-1) for row in fields]
    splits_data, index_data = {}, {}
    source_names = {}
    for split in splits:
        indices = np.load(ROOT / f"splits/{split}_indices.npy", allow_pickle=False)
        fingerprint = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
        if fingerprint != archived_run["split_index_sha256"][split]:
            raise ValueError(f"{split} ordered index fingerprint differs from archived run")
        table = tables["test" if split == "test" else "trainval"]
        if (indices.shape != (ROWS[split],) or len(np.unique(indices)) != ROWS[split]
                or np.any(indices < 0) or np.any(indices >= len(table))):
            raise ValueError(f"Invalid {split} ordered indices")
        ordered = [table[i] for i in indices]
        labels = np.asarray([label for _, label in ordered], dtype=np.int64)
        require_cached_labels(FEATURES / f"y_{split}_lbp.npy", labels)
        for image_id, label in ordered:
            name = image_id.rsplit("_", 1)[0].replace("_", " ").title()
            if source_names.setdefault(label, name) != name:
                raise ValueError(f"Inconsistent original breed name for class {label}")
        splits_data[split] = ordered
        index_data[split] = indices
    if "train" in index_data and "val" in index_data:
        full = np.sort(np.concatenate((index_data["train"], index_data["val"])))
        if not np.array_equal(full, np.arange(3680)):
            raise ValueError("TRAIN and VAL must partition the official trainval")
    if "test" in index_data and not np.array_equal(index_data["test"], np.arange(3669)):
        raise ValueError("The fixed TEST indices must follow original annotation row order")
    if [source_names[i] for i in range(37)] != lock["class_names"]:
        raise ValueError("Oxford breed ordering differs from the archived lock")
    return splits_data


def require_cached_labels(path, expected):
    actual = np.load(path, allow_pickle=False)
    if actual.dtype != np.int64 or not np.array_equal(actual, expected):
        raise ValueError(f"Cached label order differs from Oxford annotations: {path}")


def load_feature(path, split, width):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != (ROWS[split], width) or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f"Unexpected shape, dtype or values: {path}")
    return array


def verify_archived_array(path):
    hashes = read_json(FEATURES / "combined_feature_provenance.json")["source_file_sha256"]
    hashes.update(read_json(RESULTS / "mrmr_metadata.json")["source_sha256"])
    selection = read_json(RESULTS / "mrmr_independent_metadata.json")["input_sha256"]
    hashes.update({Path(name).name: value for name, value in selection.items()})
    expected = hashes.get(path.name)
    if expected is None or digest(path) != expected:
        raise ValueError(f"Missing or mismatched archived checksum: {path}")
