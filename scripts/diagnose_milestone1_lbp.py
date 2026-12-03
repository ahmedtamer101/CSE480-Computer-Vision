"""Compare archived LBP rows with controlled TRAIN/VAL decoding and preprocessing probes."""

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path, PurePosixPath
import platform
import tarfile

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version

from milestone1_comprehensive_common import FEATURES, RESULTS, ROOT, digest
from milestone1_revision_common import IMAGES_MD5, official_rows, write_json
from cse480.lbp import extract_lbp_features
from cse480.lbp_v2 import extract_lbp_features_v2


def resized(grayscale):
    return cv2.resize(grayscale, (128, 128), interpolation=cv2.INTER_AREA)


def compare(images, locations, archived):
    counts = {split: Counter() for split in archived}
    maximum = dict.fromkeys(archived, 0.0)
    seen = set()
    with tarfile.open(images, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.suffix != ".jpg" or name.stem not in locations:
                continue
            if name.stem in seen:
                raise ValueError(f"Duplicate JPEG: {name.stem}")
            seen.add(name.stem)
            split, row = locations[name.stem]
            with archive.extractfile(member) as file:
                jpeg = file.read()
            with Image.open(BytesIO(jpeg)) as image:
                rgb = np.asarray(image.convert("RGB"))
                pillow_gray = np.asarray(image.convert("L"))
            cv2_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8),
                                               cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2RGB)
            original_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            baseline = resized(original_gray)
            opencv_decode = resized(cv2.cvtColor(cv2_rgb, cv2.COLOR_RGB2GRAY))
            pillow_luminance = resized(pillow_gray)
            cv2.setUseOptimized(False)
            unoptimized = resized(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            cv2.setUseOptimized(True)

            expected = archived[split][row]
            original = extract_lbp_features(baseline)
            tally = counts[split]
            tally["images"] += 1
            tally["opencv_rgb_matches_pillow_rgb"] += int(np.array_equal(cv2_rgb, rgb))
            tally["legacy_rows_exact"] += int(np.array_equal(original, expected))
            maximum[split] = max(maximum[split], float(np.max(np.abs(expected - original))))
            for key, gray in (("opencv_decode", opencv_decode), ("pillow_luminance", pillow_luminance),
                              ("opencv_unoptimized", unoptimized)):
                equal_pixels = np.array_equal(gray, baseline)
                actual = original if equal_pixels else extract_lbp_features(gray)
                tally[f"{key}_pixels_match_baseline"] += int(equal_pixels)
                tally[f"{key}_rows_match_archive"] += int(np.array_equal(actual, expected))
                tally[f"{key}_fixes_a_legacy_mismatch"] += int(np.array_equal(actual, expected)
                                                              and not np.array_equal(original, expected))
            tally["stable_sampler_rows_match_archive"] += int(np.array_equal(extract_lbp_features_v2(baseline), expected))
            if len(seen) % 1000 == 0:
                print(f"Compared {len(seen):,}/{len(locations):,} TRAIN/VAL images", flush=True)
    if seen != set(locations):
        raise ValueError("One or more original JPEGs are missing")
    return counts, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    args = parser.parse_args()
    output = RESULTS / "milestone1_lbp_reproducibility_v3.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if digest(args.images, "md5") != IMAGES_MD5:
        raise ValueError("Image archive does not match Oxford")
    cv2.setNumThreads(1)
    cv2.setUseOptimized(True)
    ordered = official_rows(args.annotations, ("train", "val"))
    locations = {image: (split, row) for split, rows in ordered.items()
                 for row, (image, _) in enumerate(rows)}
    paths = {split: FEATURES / f"X_{split}_lbp.npy" for split in ordered}
    archived = {split: np.load(path, mmap_mode="r", allow_pickle=False) for split, path in paths.items()}
    comparison, maximum = compare(args.images, locations, archived)
    write_json(output, {
        "scope": "TRAIN/VAL pixel-stage diagnostics; no classifier or TEST inputs",
        "counts": comparison, "legacy_maximum_absolute_difference": maximum,
        "images_sha256": digest(args.images), "annotations_sha256": digest(args.annotations),
        "archived_features_sha256": {s: digest(path) for s, path in paths.items()},
        "scripts_sha256": {p: digest(ROOT / p) for p in (
            "src/cse480/lbp.py", "src/cse480/lbp_v2.py", "scripts/diagnose_milestone1_lbp.py")},
        "opencv": cv2.__version__, "numpy": np.__version__, "pillow": pillow_version,
        "platform": platform.platform(),
    })
    print(comparison, maximum, flush=True)


if __name__ == "__main__":
    main()
