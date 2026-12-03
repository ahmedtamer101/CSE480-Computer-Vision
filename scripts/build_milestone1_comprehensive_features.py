"""Build GLCM-48, handcrafted-2216 and ALL-3184 without classifier inference."""

import argparse
import csv
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import numpy as np

from build_milestone1_lbp_v2 import image_stream
from milestone1_revision_common import IMAGES_MD5, official_rows, write_json
from milestone1_comprehensive_common import (
    FEATURES, FEATURE_OUT, ORIGINAL_FILES, ROOT, ROWS, SPLITS, WIDTHS, REBUILT, REVISION,
    check_hashes, digest, label_vectors, read_json, verified_input, v2_val_lock,
)
from cse480.feature_combination import ALL_FEATURE_ORDER, HANDCRAFTED_ORDER, build_combined_dictionary, concatenate_feature_blocks
from cse480.glcm_v3 import extract_glcm_features_v3, make_glcm_feature_dictionary_v3
from cse480.hog import preprocess_rgb_image


def extract(images, ordered):
    locations = {image_id: (split, row) for split, rows in ordered.items()
                 for row, (image_id, _) in enumerate(rows)}
    glcm = {split: np.empty((ROWS[split], WIDTHS["glcm"]), dtype=np.float32) for split in SPLITS}
    times = {split: [0.0, 0.0] for split in SPLITS}
    for n, (image_id, rgb) in enumerate(image_stream(images, locations), start=1):
        split, row = locations[image_id]
        started = perf_counter()
        gray = preprocess_rgb_image(rgb)
        prepared = perf_counter()
        glcm[split][row] = extract_glcm_features_v3(gray)
        times[split][0] += prepared - started
        times[split][1] += perf_counter() - prepared
        if n % 1000 == 0:
            print(f"GLCM-48 extracted for {n:,}/{len(locations):,} images", flush=True)
    return glcm, times


def dictionaries(stage):
    sources = {}
    for key in ALL_FEATURE_ORDER:
        path = f"feature_dictionary_{key}.json"
        if key == "glcm":
            sources[key] = make_glcm_feature_dictionary_v3()
        else:
            folder = FEATURES / REVISION if key in {"lbp", "hog", "hog_pooled"} else FEATURES
            sources[key] = read_json(folder / path)
    output = {"glcm": sources["glcm"]}
    for key, order in (("all_handcrafted", HANDCRAFTED_ORDER), ("all_features", ALL_FEATURE_ORDER)):
        dictionary = build_combined_dictionary(key, order, sources)
        for source in dictionary["sources"]:
            source["number_of_features"] = WIDTHS[source["descriptor"]]
        output[key] = dictionary
    for key, dictionary in output.items():
        if dictionary["number_of_features"] != WIDTHS[key]:
            raise ValueError(f"Feature dictionary width mismatch for {key}")
        write_json(stage / f"feature_dictionary_{key}.json", dictionary)


def write_features(stage, ordered, labels, glcm):
    inputs = {}
    comparison = {}
    for split in SPLITS:
        blocks = {"glcm": glcm[split]}
        for key in ALL_FEATURE_ORDER:
            if key != "glcm":
                blocks[key], hashes = verified_input(split, key, labels[split])
                inputs.update(hashes)
        original_path = FEATURES / f"X_{split}_glcm.npy"
        historical = np.load(original_path, mmap_mode="r", allow_pickle=False)
        retained = glcm[split].reshape(-1, 8, 6)[:, :, :5].reshape(-1, 40)
        comparison[split] = {
            "bit_identical_rows": int(np.all(retained == historical, axis=1).sum()),
            "rows": ROWS[split], "maximum_absolute_delta": float(np.max(np.abs(retained - historical))),
        }
        np.save(stage / f"X_{split}_glcm.npy", glcm[split], allow_pickle=False)
        np.save(stage / f"y_{split}.npy", labels[split], allow_pickle=False)
        for key, order in (("all_handcrafted", HANDCRAFTED_ORDER), ("all_features", ALL_FEATURE_ORDER)):
            matrix = concatenate_feature_blocks(blocks, order, WIDTHS)
            np.save(stage / f"X_{split}_{key}.npy", matrix, allow_pickle=False)
        with (stage / f"{split}_row_manifest.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("matrix_row", "oxford_image_id", "class_id"))
            writer.writerows((row, image, label) for row, (image, label) in enumerate(ordered[split]))
    return inputs, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    args = parser.parse_args()
    if FEATURE_OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {FEATURE_OUT}")
    check_hashes(ROOT, read_json(ORIGINAL_FILES))
    earlier = v2_val_lock()
    prior = FEATURES / REVISION / "feature_manifest.json"
    if digest(prior) != earlier["revision_feature_manifest_sha256"]:
        raise ValueError("LBP revision provenance does not match the earlier VAL lock")
    check_hashes(prior.parent, read_json(prior)["files_sha256"])
    images_md5 = digest(args.images, "md5")
    if images_md5 != IMAGES_MD5:
        raise ValueError("Image archive does not match the official Oxford archive")
    ordered = official_rows(args.annotations, SPLITS)
    cv2.setNumThreads(1)
    glcm, times = extract(args.images, ordered)
    with tempfile.TemporaryDirectory(dir=FEATURES, prefix=".milestone1_glcm_v3_") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        inputs, comparison = write_features(stage, ordered, label_vectors(ordered), glcm)
        dictionaries(stage)
        write_json(stage / "feature_manifest.json", {
            "status": "feature caches only; no classifier predictions",
            "widths": {key: WIDTHS[key] for key in sorted(REBUILT)},
            "images_md5": images_md5, "images_sha256": digest(args.images),
            "annotations_sha256": digest(args.annotations), "split_rows": ROWS,
            "lbp_source": REVISION, "lbp_preprocessing": read_json(prior)["preprocessing_selected_on_VAL"],
            "split_files_sha256": {f"splits/{s}_indices.npy": digest(ROOT / f"splits/{s}_indices.npy") for s in SPLITS},
            "source_input_sha256": inputs,
            "previous_five_statistics_comparison": comparison,
            "time_scope": "decoded original RGB, excludes JPEG decoding and file I/O",
            "GLCM_timing": {s: {"preprocessing_s": p, "descriptor_s": d, "images": ROWS[s]}
                            for s, (p, d) in times.items()},
            "opencv": cv2.__version__, "numpy": np.__version__,
            "source_code_sha256": {p: digest(ROOT / p) for p in (
                "src/cse480/glcm.py", "src/cse480/glcm_v3.py", "src/cse480/hog.py",
                "src/cse480/feature_combination.py", "scripts/build_milestone1_comprehensive_features.py")},
            "files_sha256": {p.name: digest(p) for p in sorted(stage.iterdir())},
        })
        stage.rename(FEATURE_OUT)
    print(f"Saved {FEATURE_OUT}; no TEST predictions", flush=True)


if __name__ == "__main__":
    main()
