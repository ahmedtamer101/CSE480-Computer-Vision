"""Check a trusted Notebook 08 joblib against archived metadata and TRAIN histograms."""

import argparse
import csv
import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from build_milestone1_lbp_v2 import image_stream
from milestone1_revision_common import ROOT, digest, read_json
from cse480.sift_bovw import extract_sift_descriptors_from_rgb, encode_bovw_histogram


MODEL = ROOT / "models/sift_bovw_vocabulary_200_required_224_max200.joblib"
LOCK_SHA256 = "3e504421dedeb1a4571f105ac2f1620d737ff9985391525df9656fd82f687689"


def check_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def validate_payload(payload, metadata):
    if not isinstance(payload, dict) or payload.get("metadata") != metadata:
        raise ValueError("Embedded metadata differs from the published Notebook 08 sidecar")
    model = payload.get("vocabulary")
    if not isinstance(model, MiniBatchKMeans):
        raise ValueError("Expected the fitted MiniBatchKMeans vocabulary")
    centers = np.asarray(getattr(model, "cluster_centers_", None))
    if centers.shape != (200, 128) or centers.dtype.kind != "f" or not np.isfinite(centers).all():
        raise ValueError("Expected 200 finite 128-dimensional cluster centers")
    if (model.n_clusters != 200 or model.random_state != 42 or model.n_init != 3
            or model.batch_size != 1024
            or getattr(model, "cse480_fitted_split_", None) != "train"
            or getattr(model, "cse480_sampled_descriptors_", None) != 100_000):
        raise ValueError("Vocabulary parameters or TRAIN provenance differ")
    return model


def verify(candidate, images, expected_sha256=None):
    if not candidate.is_file():
        raise FileNotFoundError(f"Original Notebook 08 vocabulary unavailable: {candidate}")
    candidate_hash = digest(candidate)
    if expected_sha256 and candidate_hash != expected_sha256.lower():
        raise ValueError("Vocabulary differs from the independently supplied backup checksum")
    lock_path = ROOT / "results/milestone1_comprehensive_v3/validation_lock.json"
    check_digest(lock_path, LOCK_SHA256)
    lock = read_json(lock_path)
    features = ROOT / "features/milestone1_comprehensive_v3"
    manifest_path = features / "feature_manifest.json"
    check_digest(manifest_path, lock["feature_manifest_sha256"])
    manifest = read_json(manifest_path)
    check_digest(images, manifest["images_sha256"])
    sidecar = MODEL.with_name(MODEL.stem + "_metadata.json")
    originals = read_json(ROOT / "docs/milestone1_original_artifact_sha256.json")
    check_digest(sidecar, originals[sidecar.relative_to(ROOT).as_posix()])
    metadata = read_json(sidecar)
    index_path = ROOT / "splits/train_indices.npy"
    check_digest(index_path, lock["split_sha256"]["splits/train_indices.npy"])
    fingerprint = hashlib.sha256(np.load(index_path).astype("<i8").tobytes()).hexdigest()
    if fingerprint != metadata["train_index_sha256"]:
        raise ValueError("TRAIN index fingerprint differs from vocabulary metadata")
    # joblib uses pickle. Load only a trusted original from the team's Drive.
    model = validate_payload(joblib.load(candidate), metadata)
    row_path = features / "train_row_manifest.csv"
    check_digest(row_path, manifest["files_sha256"][row_path.name])
    with row_path.open(encoding="utf-8", newline="") as file:
        rows = {r["oxford_image_id"]: int(r["matrix_row"]) for r in csv.DictReader(file)}
    name = "features/X_train_sift_bovw_200.npy"
    check_digest(ROOT / name, lock["train_val_sha256"][name])
    cached = np.load(ROOT / name, mmap_mode="r", allow_pickle=False)
    if cached.shape != (2944, 200) or sorted(rows.values()) != list(range(2944)):
        raise ValueError("Expected all 2,944 TRAIN histogram rows")
    for image_id, rgb in image_stream(images, rows):
        descriptors = extract_sift_descriptors_from_rgb(rgb, input_size=224, max_keypoints=200)
        if not np.array_equal(encode_bovw_histogram(descriptors, model), cached[rows[image_id]]):
            raise ValueError(f"TRAIN histogram mismatch at row {rows[image_id]} ({image_id})")
    print(f"Metadata, fitted state and 2,944 TRAIN histograms matched. Candidate SHA-256 {candidate_hash}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=MODEL)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--expected-sha256", help="Original file checksum from an independent backup, if known")
    args = parser.parse_args()
    try:
        verify(args.candidate, args.images, args.expected_sha256)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
