"""Measure missing extraction stages on a fixed sample of original TRAIN images."""

import argparse
import csv
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from build_milestone1_lbp_v2 import ABLATION_CONFIGS, image_stream, transform
from milestone1_revision_common import FEATURES, IMAGES_MD5, RESULTS, REVISION, ROOT, digest, official_rows, read_json, write_json
from run_milestone1_val_v2 import peak_resident_bytes

sys.path.insert(0, str(ROOT / "src"))
from cse480.color import extract_color_features
from cse480.glcm import extract_glcm_features_from_rgb
from cse480.hog import extract_pooled_hog_features_from_rgb, extract_standard_hog_features_from_rgb
from cse480.lbp_v2 import extract_lbp_features_v2
from cse480.sift_bovw import extract_sift_descriptors, preprocess_rgb_image


def measure(image, config):
    start = perf_counter()
    color = extract_color_features(image)
    color_wall = perf_counter() - start

    start = perf_counter()
    glcm = extract_glcm_features_from_rgb(image)
    hog = extract_standard_hog_features_from_rgb(image)
    pooled = extract_pooled_hog_features_from_rgb(image)
    lbp = extract_lbp_features_v2(transform(image, config))
    combined = np.concatenate((color, lbp, glcm, hog, pooled))
    handcrafted_wall = perf_counter() - start + color_wall

    start = perf_counter()
    grayscale = preprocess_rgb_image(image, input_size=224)
    prepared = perf_counter()
    descriptors = extract_sift_descriptors(grayscale, max_keypoints=200)
    extracted = perf_counter()
    if color.shape != (90,) or combined.shape != (2208,) or grayscale.shape != (224, 224):
        raise ValueError("Unexpected descriptor dimensions")
    if descriptors.ndim != 2 or descriptors.shape[1] != 128 or len(descriptors) > 200:
        raise ValueError("Unexpected SIFT descriptor shape")
    return color_wall, handcrafted_wall, prepared - start, extracted - prepared, len(descriptors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    args = parser.parse_args()

    destination = RESULTS / "milestone1_train_cost_v2"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    if digest(args.images, "md5") != IMAGES_MD5:
        raise ValueError("Image archive does not match the official Oxford download")
    manifest = FEATURES / REVISION / "feature_manifest.json"
    selected = read_json(manifest)["preprocessing_selected_on_VAL"]
    config = next(item for item in ABLATION_CONFIGS if item["key"] == selected)
    train = official_rows(args.annotations, ("train",))["train"]
    chosen = dict((image_id, index) for index, (image_id, _) in enumerate(train[:33]))
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        images = dict(image_stream(args.images, chosen))
        measure(images.pop(train[0][0]), config)
        rows = [(image_id, chosen[image_id], *measure(image, config))
                for image_id, image in sorted(images.items(), key=lambda item: chosen[item[0]])]

    with tempfile.TemporaryDirectory(dir=RESULTS, prefix=".train_cost_v2_") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        with (stage / "train_extraction_by_image.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image_id", "train_matrix_row", "color_preprocess_and_extract_s",
                             "handcrafted_preprocess_extract_and_concatenate_s", "sift_preprocess_s",
                             "sift_keypoint_and_descriptor_s", "sift_descriptor_count"))
            writer.writerows(rows)
        write_json(stage / "reproducibility.json", {
            "train_image_count": len(rows), "warmup_train_row": 0, "measured_train_rows": [1, 32],
            "scope": "Decoded official TRAIN RGB inputs. Excludes JPEG reads, fitting, SIFT vocabulary encoding and classification. Color is included in handcrafted time.",
            "lbp_preprocessing": selected, "feature_manifest_sha256": digest(manifest),
            "peak_process_resident_bytes": peak_resident_bytes(),
            "peak_scope": "Whole process, including imports and the 32 decoded RGB images held in memory",
            "cpu": platform.processor(), "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "opencv": cv2.__version__, "blas_threads": 1, "opencv_threads": 1,
            "script_sha256": digest(Path(__file__)),
        })
        stage.rename(destination)
    print(f"Saved timing evidence for {len(rows)} TRAIN images in {destination}", flush=True)


if __name__ == "__main__":
    main()
