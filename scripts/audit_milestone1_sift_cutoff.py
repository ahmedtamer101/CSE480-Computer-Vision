"""Measure SIFT cutoff ties with the verified vocabulary, using TRAIN only."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

import cv2
import joblib
import numpy as np
import sklearn
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from build_milestone1_lbp_v2 import image_stream
from milestone1_comprehensive_common import FEATURE_OUT, ROOT, VAL_OUT, paths_for
from verify_milestone1_sift_vocabulary import MODEL, check_digest, read_json, validate_payload
from verify_milestone1_team_handover import MODEL_SHA256, VAL_LOCK_SHA256
from cse480.sift_bovw import encode_bovw_histogram, preprocess_rgb_image


def geometric_key(point):
    x, y = point.pt
    return (-point.response, y, x, point.octave, point.size, point.angle)


def audit(images):
    lock_path = VAL_OUT / "validation_lock.json"
    check_digest(lock_path, VAL_LOCK_SHA256)
    lock = read_json(lock_path)
    manifest_path = FEATURE_OUT / "feature_manifest.json"
    check_digest(manifest_path, lock["feature_manifest_sha256"])
    manifest = read_json(manifest_path)
    check_digest(images, manifest["images_sha256"])
    check_digest(MODEL, MODEL_SHA256)
    metadata_path = MODEL.with_name(MODEL.stem + "_metadata.json")
    model = validate_payload(joblib.load(MODEL), read_json(metadata_path))
    row_path = FEATURE_OUT / "train_row_manifest.csv"
    check_digest(row_path, manifest["files_sha256"][row_path.name])
    with row_path.open(encoding="utf-8", newline="") as stream:
        rows = {r["oxford_image_id"]: int(r["matrix_row"]) for r in csv.DictReader(stream)}
    cache = paths_for("train", "sift_bovw_200")[0]
    check_digest(cache, lock["train_val_sha256"][cache.relative_to(ROOT).as_posix()])
    expected = np.load(cache, mmap_mode="r", allow_pickle=False)
    found = Counter()
    mismatches = []
    native_digest = hashlib.sha256()
    geometry_digest = hashlib.sha256()
    histogram_digests = {name: hashlib.sha256() for name in ("native", "geometric")}
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create(nfeatures=200)
    with threadpool_limits(limits=1):
        for name, rgb in image_stream(images, rows):
            pts, descriptors = sift.detectAndCompute(preprocess_rgb_image(rgb, input_size=224), None)
            row = rows[name]
            native_order = list(range(len(pts)))
            if len(pts) > 200:
                native_order = sorted(native_order, key=lambda idx: -pts[idx].response)[:200]
            stable_order = sorted(range(len(pts)), key=lambda idx: geometric_key(pts[idx]))[:200]
            native = descriptors[native_order] if len(pts) else None
            stable = descriptors[stable_order] if len(pts) else None
            for desc, target in ((native, native_digest), (stable, geometry_digest)):
                if desc is not None:
                    target.update(name.encode("ascii"))
                    target.update(desc.astype("<f4", copy=False).tobytes())
            before = encode_bovw_histogram(native, model)
            after = encode_bovw_histogram(stable, model)
            histogram_digests["native"].update(before.astype("<f4", copy=False).tobytes())
            histogram_digests["geometric"].update(after.astype("<f4", copy=False).tobytes())
            found["rows"] += 1
            found["native_exact"] += int(np.array_equal(before, expected[row]))
            found["geometric_exact"] += int(np.array_equal(after, expected[row]))
            found["geometric_changes_native_histogram"] += int(not np.array_equal(before, after))
            if len(pts) > 200:
                found["cutoff_ties"] += 1
            if np.array_equal(before, expected[row]):
                continue
            responses = np.array([pt.response for pt in pts])
            cutoff = responses[native_order[-1]]
            assigned = model.predict(descriptors)
            reference_assignments = np.argmin(cdist(descriptors, model.cluster_centers_, "sqeuclidean"), axis=1)
            found["native_mismatch_rows_with_exact_assignment_agreement"] += int(
                np.array_equal(assigned, reference_assignments))
            fixed = np.bincount(assigned[responses > cutoff], minlength=200)
            tied = np.bincount(assigned[responses == cutoff], minlength=200)
            required = np.rint(expected[row] * len(native_order)).astype(int) - fixed
            feasible = bool(np.all(required >= 0) and np.all(required <= tied)
                            and required.sum() == len(native_order) - fixed.sum())
            found["native_mismatches_explained_by_cutoff_ties"] += int(feasible)
            mismatches.append({
                "row": row, "image": name,
                "changed_bins": np.flatnonzero(before != expected[row]).tolist(),
                "max_bin_error": float(np.max(np.abs(before - expected[row]))),
                "response_cutoff": float(cutoff), "tie_explains_difference": feasible,
                "cutoff_keypoints": [
                    {"x": pt.pt[0], "y": pt.pt[1], "angle": pt.angle,
                     "word": int(assigned[idx]), "retained": idx in native_order}
                    for idx, pt in enumerate(pts) if pt.response == cutoff
                ],
            })
    assert found["rows"] == len(rows) == 2944
    return {"platform": platform.platform(), "opencv": cv2.__version__, "sklearn": sklearn.__version__,
            "opencv_build": cv2.getBuildInformation(), "counts": found,
            "native_descriptor_order_sha256": native_digest.hexdigest(),
            "geometric_descriptor_order_sha256": geometry_digest.hexdigest(),
            "histogram_sha256_in_archive_order": {k: v.hexdigest() for k, v in histogram_digests.items()},
            "native_mismatches": mismatches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    print(json.dumps(audit(parser.parse_args().images), indent=2))
