"""Audit exact image/trimap pairs without changing data or split membership."""

from collections import Counter, defaultdict
import re
from pathlib import PurePosixPath

import numpy as np
from PIL import Image, ImageFile

from .files import regular_file, sha256_file


RAW_LABELS = (1, 2, 3)
MEDIA_LAYOUT = {
    "image": ("images", ".jpg", {".jpg", ".jpeg"}, "JPEG"),
    "mask": ("annotations/trimaps", ".png", {".png"}, "PNG"),
}
README_DEFINITION = re.compile(r"(?:^|[\s;,])([123])\s*[.:=)–-]\s*", re.M)
README_MEANINGS = {
    1: re.compile(r"^(?:pet(?: foreground)?|foreground(?: pet)?)(?:\b|$)", re.I),
    2: re.compile(r"^background(?:\b|$)", re.I),
    3: re.compile(r"^(?:not classified|unclassified|border|boundary|uncertain)(?:\b|$)", re.I),
}


def verify_readme(path, policy):
    result = {"status": "BLOCKED", "sha256": None, "definitions": {}, "policy": policy}
    try:
        result["sha256"] = sha256_file(path)
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, ValueError) as error:
        result["anomalies"] = [{"code": "trimap_readme_unreadable", "error": str(error)}]
        return result
    for match in re.finditer(r"\btrimaps?\b", text, re.I):
        section = text[match.start():match.start() + 800]
        for paragraph in re.split(r"\n\s*\n", section)[:3]:
            definitions = list(README_DEFINITION.finditer(paragraph))
            if [int(definition[1]) for definition in definitions] != list(RAW_LABELS):
                continue
            observed = {}
            for index, definition in enumerate(definitions):
                end = definitions[index + 1].start() if index + 1 < len(definitions) else len(paragraph)
                description = paragraph[definition.end():end].strip().splitlines()
                observed[int(definition[1])] = description[0] if description else ""
            result["definitions"] = {str(key): value for key, value in observed.items()}
            if all(meaning.match(observed[label]) for label, meaning in README_MEANINGS.items()):
                result.update({"status": "PASS", "anomalies": []})
                return result
    result["anomalies"] = [{"code": "trimap_readme_policy_unverified", "observed": result["definitions"]}]
    return result


def expected_path(kind, image_id):
    directory, suffix, _, _ = MEDIA_LAYOUT[kind]
    return f"{directory}/{image_id}{suffix}"


def classify_inventory(inventory, rows):
    """Index path aliases and retain a separate inventory of non-official members."""
    official = {
        expected_path(kind, row.image_id)
        for table in rows.values() for row in table for kind in MEDIA_LAYOUT
    }
    indexes = {kind: defaultdict(list) for kind in MEDIA_LAYOUT}
    additional_files = []
    required_metadata = {"annotations/README", "annotations/trainval.txt", "annotations/test.txt"}
    for entry in inventory["files"]:
        relative = entry["path"]
        path = PurePosixPath(relative)
        for kind, (directory, _, suffixes, _) in MEDIA_LAYOUT.items():
            if relative.startswith(directory + "/") and path.suffix.casefold() in suffixes:
                indexes[kind][path.stem.casefold()].append(relative)
        if relative not in official:
            category = "required_annotation_metadata" if relative in required_metadata else "additional_member"
            additional_files.append({**entry, "category": category})
    report = {
        "official_expected_paths": len(official),
        "official_paths_in_inventory": len(inventory["files"]) - len(additional_files),
        "non_official_files": additional_files,
        "additional_file_count": sum(row["category"] == "additional_member" for row in additional_files),
        "directories": inventory["directories"],
    }
    return indexes, report


def decode_rgb(path, details=None):
    """Strictly decode a JPEG or PNG and return a detached Pillow RGB image."""
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise ValueError("Pillow must use strict decoding")
    with Image.open(path) as opened:
        encoding = opened.format
        if details is not None:
            details.update({"format": encoding, "mode": opened.mode, "dimensions": list(opened.size)})
        opened.verify()
    with Image.open(path) as opened:
        opened.load()
        if encoding not in {"JPEG", "PNG"}:
            raise UnsupportedImageEncoding(encoding)
        return opened.convert("RGB")


class UnsupportedImageEncoding(ValueError):
    """Pillow recognized content outside the JPEG and PNG decoding convention."""


def _decode(path, kind, details, problems):
    try:
        if kind == "image":
            try:
                with decode_rgb(path, details) as rgb:
                    rgb.load()
                details["rgb_convertible"] = True
            finally:
                if details.get("format") not in (None, MEDIA_LAYOUT[kind][3]):
                    problems.append({"code": "unexpected_image_format", "actual": details["format"]})
            return
        with Image.open(path) as opened:
            details.update({"format": opened.format, "mode": opened.mode, "dimensions": list(opened.size)})
            expected_format = MEDIA_LAYOUT[kind][3]
            if opened.format != expected_format:
                problems.append({"code": f"unexpected_{kind}_format", "actual": opened.format})
            opened.verify()
        with Image.open(path) as opened:
            opened.load()
            pixels = np.asarray(opened)
            details.update({"dtype": str(pixels.dtype), "pixel_array_shape": list(pixels.shape)})
            if pixels.ndim != 2 or pixels.dtype.kind not in ("i", "u"):
                problems.append({"code": "invalid_mask_array", "shape": list(pixels.shape), "dtype": str(pixels.dtype)})
                return
            labels, counts = np.unique(pixels, return_counts=True)
            count_by_label = {str(int(label)): int(count) for label, count in zip(labels, counts)}
            details["raw_labels"] = [int(label) for label in labels]
            details["raw_pixel_counts"] = count_by_label
            details["trimap_pixel_counts"] = {str(label): count_by_label.get(str(label), 0) for label in RAW_LABELS}
            invalid = sorted(set(details["raw_labels"]) - set(RAW_LABELS))
            if invalid:
                problems.append({"code": "invalid_mask_values", "labels": invalid})
            if details["trimap_pixel_counts"]["1"] == 0:
                problems.append({"code": "empty_pet_foreground"})
    except UnsupportedImageEncoding:
        return  # The detected encoding is already recorded as an anomaly.
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        problems.append({"code": f"corrupt_{kind}", "error": f"{type(error).__name__}: {error}"})


def audit_pair(dataset, indexes, split, matrix_row, row):
    result = {
        "split": split, "matrix_row": matrix_row, "image_id": row.image_id,
        "class_id": row.class_id, "anomalies": [],
    }
    problems = result["anomalies"]
    for kind in MEDIA_LAYOUT:
        relative = expected_path(kind, row.image_id)
        candidates = indexes[kind].get(row.image_id.casefold(), [])
        result[kind] = details = {"path": relative, "candidate_paths": candidates}
        if any(candidate != relative for candidate in candidates):
            problems.append({"code": f"ambiguous_{kind}_path", "candidates": candidates})
        path = dataset / relative
        if relative not in candidates or not regular_file(path):
            problems.append({"code": f"missing_{kind}", "path": relative})
            continue
        _decode(path, kind, details, problems)
    image_size = result["image"].get("dimensions")
    mask_size = result["mask"].get("dimensions")
    if image_size is not None and mask_size is not None and image_size != mask_size:
        problems.append({"code": "dimension_mismatch", "image": image_size, "mask": mask_size})
    result["status"] = "BLOCKED" if problems else "PASS"
    return result


def _dimension_stats(sizes):
    if not sizes:
        return {"observed": 0}
    widths, heights = zip(*sizes)
    return {
        "observed": len(sizes), "unique_sizes": len(set(sizes)),
        "width": {"min": min(widths), "max": max(widths)},
        "height": {"min": min(heights), "max": max(heights)},
    }


def summarize(records):
    raw_counts = Counter()
    issue_counts = Counter()
    dimensions = {kind: [] for kind in MEDIA_LAYOUT}
    modes, dtypes, affected = Counter(), Counter(), 0
    for row in records:
        raw_counts.update(row["mask"].get("raw_pixel_counts", {}))
        issue_counts.update(issue["code"] for issue in row["anomalies"])
        affected += bool(row["anomalies"])
        for kind in MEDIA_LAYOUT:
            if "dimensions" in row[kind]:
                dimensions[kind].append(tuple(row[kind]["dimensions"]))
        if "mode" in row["mask"]:
            modes[row["mask"]["mode"]] += 1
        if "dtype" in row["mask"]:
            dtypes[row["mask"]["dtype"]] += 1
    return {
        "audited_records": len(records), "clean_records": len(records) - affected,
        "records_with_anomalies": affected, "anomalies_by_code": dict(issue_counts),
        "raw_mask_pixel_counts": dict(raw_counts),
        "trimap_pixel_counts": {str(label): raw_counts[str(label)] for label in RAW_LABELS},
        "native_dimensions": {kind: _dimension_stats(sizes) for kind, sizes in dimensions.items()},
        "native_mask_modes": dict(modes), "native_mask_dtypes": dict(dtypes),
    }


def audit_dataset(dataset, rows, indexes, emit, progress=None):
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise ValueError("Pillow must use strict decoding. Restart the notebook in a fresh runtime.")
    records = []
    for split, table in rows.items():
        for index, row in enumerate(table):
            record = audit_pair(dataset, indexes, split, index, row)
            emit(record)
            records.append(record)
            if progress and (len(records) % 500 == 0 or index + 1 == len(table)):
                progress(len(records), split)
    return records


def preview_train(dataset, records, limit=3):
    """Display only verified TRAIN pairs with the original raw mask codes."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    chosen = [row for row in records if row["split"] == "train" and row["status"] == "PASS"][:limit]
    if not chosen:
        print("There are no structurally verified TRAIN pairs to preview.")
        return
    figure, axes = plt.subplots(len(chosen), 2, figsize=(8, 3 * len(chosen)), squeeze=False)
    colors = ListedColormap(["#137e80", "#24283b", "#edad36"])
    scale = BoundaryNorm([0.5, 1.5, 2.5, 3.5], colors.N)
    for row, (image_axis, mask_axis) in zip(chosen, axes):
        with Image.open(dataset / row["image"]["path"]) as image, Image.open(dataset / row["mask"]["path"]) as mask:
            image_axis.imshow(image.convert("RGB"))
            mask_axis.imshow(np.asarray(mask), cmap=colors, norm=scale, interpolation="nearest")
        image_axis.set_title(f"TRAIN {row['image_id']}")
        mask_axis.set_title("Raw trimap")
        image_axis.axis("off")
        mask_axis.axis("off")
    figure.supxlabel("1 pet  ·  2 background  ·  3 border / unclassified")
    figure.tight_layout()
    plt.show()
