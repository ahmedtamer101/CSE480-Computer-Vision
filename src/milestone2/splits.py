"""Validate Oxford identities against the frozen Milestone 1 row evidence."""

from collections import Counter
import csv
from dataclasses import dataclass
from itertools import combinations
import re

import numpy as np

from .files import copy_new, read_json, regular_file, sha256_file, write_json


SPLIT_NAMESPACES = {"train": "trainval", "val": "trainval", "test": "test"}
MANIFEST_ROOT = "features/milestone1_comprehensive_v3"
LOCK_PATH = "results/milestone1_comprehensive_v3/validation_lock.json"
FEATURE_INVENTORY_PATH = f"{MANIFEST_ROOT}/feature_manifest.json"
MANIFEST_COLUMNS = ["matrix_row", "oxford_image_id", "class_id"]
IMAGE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]*_[0-9]+")


@dataclass(frozen=True)
class Row:
    image_id: str
    class_id: int


def source_inputs(config):
    files = {f"splits/{name}_indices.npy": config["split_sha256"][name] for name in SPLIT_NAMESPACES}
    files.update({
        f"{MANIFEST_ROOT}/{name}_row_manifest.csv": config["manifest_sha256"][name]
        for name in SPLIT_NAMESPACES
    })
    files[LOCK_PATH] = config["validation_lock_sha256"]
    files[FEATURE_INVENTORY_PATH] = config["feature_manifest_sha256"]
    return files


def _row(image_id, label, class_count):
    if not IMAGE_ID.fullmatch(image_id) or not 0 <= label < class_count:
        raise ValueError(f"Invalid image ID or breed label: {image_id!r}, {label}")
    return Row(image_id, label)


def parse_official(path, class_count):
    """Read official nonempty rows in file order and convert the breed to zero-based."""
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            try:
                image_id, raw_class, species, species_breed = fields
                if int(species) not in (1, 2) or int(species_breed) < 1:
                    raise ValueError("Invalid Oxford species or within-species breed ID")
                rows.append(_row(image_id, int(raw_class) - 1, class_count))
            except ValueError as error:
                raise ValueError(f"{path.name} line {number}: {error}") from error
    return rows


def read_manifest(path, class_count):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != MANIFEST_COLUMNS:
            raise ValueError(f"Unexpected historical row manifest schema: {path.name}")
        rows = []
        for expected_index, fields in enumerate(reader):
            try:
                matrix_row, image_id, label = fields
                if int(matrix_row) != expected_index:
                    raise ValueError(f"Expected matrix_row {expected_index}, got {matrix_row}")
                rows.append(_row(image_id, int(label), class_count))
            except ValueError as error:
                raise ValueError(f"{path.name} data row {expected_index}: {error}") from error
    return rows


def _duplicates(values):
    return sorted(value for value, count in Counter(values).items() if count > 1)


def _breed_report(name, rows, config, issues):
    names = config["class_names"]
    counts = Counter(row.class_id for row in rows)
    missing = sorted(set(range(len(names))) - counts.keys())
    if missing:
        issues.append({"code": "missing_breed_coverage", "table": name, "class_ids": missing})
    for row in rows:
        breed = row.image_id.rsplit("_", 1)[0].replace("_", " ").title()
        if breed != names[row.class_id]:
            issues.append({
                "code": "breed_name_mismatch", "table": name, "image_id": row.image_id,
                "class_id": row.class_id, "expected_name": names[row.class_id], "observed_name": breed,
            })
    return [
        {"class_id": label, "breed": breed, "count": counts[label]}
        for label, breed in enumerate(names)
    ]


def verify_frozen_inputs(source, config):
    """Verify the authenticated local inputs and their historical cross-references."""
    issues = []
    hashes = {}
    for relative, expected in source_inputs(config).items():
        path = source / relative
        actual = sha256_file(path) if regular_file(path) else None
        hashes[relative] = {"expected_sha256": expected, "sha256": actual, "match": actual == expected}
        if actual != expected:
            issues.append({"code": "source_hash_mismatch", "path": relative})
    if hashes[LOCK_PATH]["match"] and hashes[FEATURE_INVENTORY_PATH]["match"]:
        lock = read_json(source / LOCK_PATH)
        inventory = read_json(source / FEATURE_INVENTORY_PATH)
        checks = {
            "breed_ids": lock["class_ids"] == list(range(len(config["class_names"]))),
            "breed_names": lock["class_names"] == config["class_names"],
            "split_sizes": lock["shape_rows"] == config["split_sizes"],
            "archive_hashes": (
                lock["annotation_sha256"] == inventory["annotations_sha256"] == config["archives"]["annotations.tar.gz"]["sha256"]
                and inventory["images_sha256"] == config["archives"]["images.tar.gz"]["sha256"]
            ),
            "feature_inventory": lock["feature_manifest_sha256"] == config["feature_manifest_sha256"],
            "split_hashes": all(
                lock["split_sha256"][f"splits/{name}_indices.npy"] == config["split_sha256"][name]
                for name in SPLIT_NAMESPACES
            ),
            "manifest_hashes": all(
                inventory["files_sha256"][f"{name}_row_manifest.csv"] == config["manifest_sha256"][name]
                for name in SPLIT_NAMESPACES
            ),
            "historical_test_exposure": "TEST previously exposed" in lock["protocol"],
        }
        for name, passed in checks.items():
            if not passed:
                issues.append({"code": "historical_cross_reference_mismatch", "check": name})
    else:
        checks = {}
    return {"status": "BLOCKED" if issues else "PASS", "files": hashes, "checks": checks, "anomalies": issues}


def verify_official_lists(annotation_dir, config):
    tables, checks, issues = {}, {}, []
    for name, size in config["official_rows"].items():
        path = annotation_dir / f"{name}.txt"
        check = {"expected_rows": size, "sha256": None, "rows": None}
        checks[name] = check
        try:
            if not regular_file(path):
                raise ValueError(f"Missing or unsafe official list: {path.name}")
            check["sha256"] = sha256_file(path)
            rows = parse_official(path, len(config["class_names"]))
        except (OSError, ValueError) as error:
            issues.append({"code": "official_list_unreadable", "table": name, "error": str(error)})
            continue
        tables[name] = rows
        check["rows"] = len(rows)
        check["duplicate_image_ids"] = _duplicates(row.image_id for row in rows)
        check["per_breed"] = _breed_report(name, rows, config, issues)
        if len(rows) != size:
            issues.append({"code": "official_list_size", "table": name, "expected": size, "actual": len(rows)})
        if check["duplicate_image_ids"]:
            issues.append({"code": "duplicate_official_image_ids", "table": name, "ids": check["duplicate_image_ids"]})
    return tables, {"status": "BLOCKED" if issues else "PASS", "tables": checks, "anomalies": issues}


def check_indices(indices, split, namespace_size, config, issues):
    size = config["split_sizes"][split]
    if indices.dtype != np.dtype(config["split_dtype"]) or indices.shape != (size,):
        issues.append({
            "code": "index_dtype_or_shape", "split": split,
            "dtype": str(indices.dtype), "shape": list(indices.shape), "expected_shape": [size],
        })
        return False
    bad = np.flatnonzero((indices < 0) | (indices >= namespace_size))
    if bad.size:
        issues.append({
            "code": "index_bounds", "split": split,
            "rows_and_indices": [[int(i), int(indices[i])] for i in bad],
        })
    duplicate = _duplicates(indices.tolist())
    if duplicate:
        issues.append({"code": "duplicate_indices", "split": split, "indices": duplicate})
    return not bool(bad.size)


def check_namespaces(indices, config, issues):
    checks = {}
    if {"train", "val"} <= indices.keys():
        train, val = set(indices["train"].tolist()), set(indices["val"].tolist())
        overlap = sorted(train & val)
        expected = set(range(config["official_rows"]["trainval"]))
        missing, outside = sorted(expected - (train | val)), sorted((train | val) - expected)
        checks["train_val"] = {
            "overlap_indices": overlap, "missing_trainval_indices": missing, "outside_trainval_indices": outside,
            "covers_trainval": not (missing or outside),
        }
        if overlap:
            issues.append({"code": "train_val_index_overlap", "indices": overlap})
        if missing or outside:
            issues.append({"code": "trainval_namespace_coverage", "missing": missing, "outside": outside})
    if "test" in indices:
        ordered = bool(np.array_equal(indices["test"], np.arange(config["official_rows"]["test"])))
        checks["test"] = {"covers_test_in_original_order": ordered}
        if not ordered:
            issues.append({"code": "test_namespace_order", "split": "test"})
    return checks


def check_image_id_overlap(rows, issues):
    sets = {name: {row.image_id for row in table} for name, table in rows.items()}
    overlaps = {}
    for first, second in combinations(sets, 2):
        overlap = sorted(sets[first] & sets[second])
        overlaps[f"{first}_{second}"] = {"count": len(overlap), "image_ids": overlap}
        if overlap:
            issues.append({"code": "split_image_id_overlap", "splits": [first, second], "image_ids": overlap})
    return overlaps


def compare_manifest(split, official, historical, issues):
    differences = []
    position = {row.image_id: i for i, row in enumerate(historical)}
    image_id_matches = breed_label_matches = 0
    if len(official) != len(historical):
        issues.append({
            "code": "manifest_row_count", "split": split, "official": len(official), "historical": len(historical),
        })
    for index, (actual, expected) in enumerate(zip(official, historical)):
        image_matches = actual.image_id == expected.image_id
        label_matches = actual.class_id == expected.class_id
        image_id_matches += image_matches
        breed_label_matches += label_matches
        if not (image_matches and label_matches):
            differences.append({
                "code": "manifest_row_mismatch", "split": split, "matrix_row": index,
                "official_image_id": actual.image_id, "historical_image_id": expected.image_id,
                "official_class_id": actual.class_id, "historical_class_id": expected.class_id,
                "official_id_historical_position": position.get(actual.image_id),
            })
    issues.extend(differences)
    return {
        "official_rows": len(official), "manifest_rows": len(historical),
        "compared_rows": min(len(official), len(historical)),
        "image_id_matches": image_id_matches, "breed_label_matches": breed_label_matches,
        "exact_row_order": image_id_matches == len(official) == len(historical),
        "exact_rows": len(official) == len(historical) and not differences,
    }


def verify_splits(source, tables, config, frozen):
    """Check each split against the matching annotation namespace and historical CSV."""
    rows, indices, issues, details = {}, {}, [], {}
    for name, namespace in SPLIT_NAMESPACES.items():
        split = f"splits/{name}_indices.npy"
        manifest = f"{MANIFEST_ROOT}/{name}_row_manifest.csv"
        check = {
            "namespace": namespace, "expected_rows": config["split_sizes"][name],
            "split_file": frozen["files"][split], "manifest_file": frozen["files"][manifest],
        }
        details[name] = check
        if not check["split_file"]["match"] or not check["manifest_file"]["match"]:
            issues.append({"code": "unverified_split_input", "split": name})
            continue
        if namespace not in tables:
            issues.append({"code": "missing_official_namespace", "split": name, "namespace": namespace})
            continue
        try:
            array = np.load(source / split, allow_pickle=False)
            historical = read_manifest(source / manifest, len(config["class_names"]))
        except (OSError, ValueError) as error:
            issues.append({"code": "split_input_unreadable", "split": name, "error": str(error)})
            continue
        check.update({"dtype": str(array.dtype), "shape": list(array.shape)})
        if not check_indices(array, name, len(tables[namespace]), config, issues):
            continue
        indices[name] = array
        ordered = [tables[namespace][int(i)] for i in array]
        rows[name] = ordered
        check["rows"] = len(ordered)
        check["comparison"] = compare_manifest(name, ordered, historical, issues)
        check["per_breed"] = _breed_report(name, ordered, config, issues)
    namespace_checks = check_namespaces(indices, config, issues)
    overlap = check_image_id_overlap(rows, issues)
    return rows, {
        "status": "BLOCKED" if issues or frozen["status"] != "PASS" else "PASS",
        "split_sizes": {name: len(table) for name, table in rows.items()},
        "namespace_checks": namespace_checks, "image_id_overlap": overlap,
        "splits": details, "anomalies": issues,
    }


def write_split_snapshot(source, destination, config, report, source_sha256, official_report):
    if report["status"] != "PASS" or official_report["status"] != "PASS":
        raise ValueError("Split snapshot requires verified official rows and all three split identities")
    destination.mkdir()
    files = source_inputs(config)
    for relative, expected in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_new(source / relative, target)
        if sha256_file(target) != expected:
            raise ValueError(f"Snapshot copy fingerprint mismatch: {relative}")
    write_json(destination / "identity.json", {
        "schema": 1, "source_bundle_sha256": source_sha256, "files_sha256": files,
        "split_seed": config["split_seed"], "class_names": config["class_names"],
        "split_sizes": report["split_sizes"], "namespaces": SPLIT_NAMESPACES,
        "official_list_sha256": {name: table["sha256"] for name, table in official_report["tables"].items()},
        "historical_test_exposure": config["historical_test_exposure"],
    })
