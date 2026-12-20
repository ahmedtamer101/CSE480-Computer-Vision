"""Bind classification access to the reviewed audit, original rows and verified cache."""

from dataclasses import dataclass
from io import BytesIO
import hashlib
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .archives import complete_cache, inspect_cache, prepare_cache, verify_archives
from .audit import expected_path
from .files import read_json, regular_file, sha256_file
from .resolution import (
    CONFIG_PATH, FORMAT_CODE, _expected_rows, _read_records, _row_key, eligibility_counts,
    load_policy, resolve_records, verify_resolution,
)
from .splits import (
    MANIFEST_ROOT, SPLIT_NAMESPACES, read_manifest, verify_frozen_inputs,
    verify_official_lists, verify_splits,
)


AUDIT_RUN_ID = "phase1b2-20261211T160025Z-c2aa9322e19f"
AUDIT_COMPLETION_SHA256 = "f940259957978403c1203307f313d2b7cd38ff2c10f652e1cdb7feaf36b7b3eb"
AUDIT_ZIP_SHA256 = "7ea49fadaf32bbad26452a1064174c9f21d29f95490f1ebe8dec79426211f073"
AUDIT_ZIP_SIZE = 1616516
POLICY_SHA256 = "fcd15c13d3d8125b83effefbd06da72e9c2a0067828f8315c662f0d6be184092"


@dataclass(frozen=True, slots=True)
class ClassificationSample:
    split: str
    matrix_row: int
    image_id: str
    class_id: int
    image_format: str
    image_sha256: str


@dataclass(frozen=True, slots=True)
class VerifiedClassificationData:
    dataset_root: Path
    class_names: tuple[str, ...]
    train: tuple[ClassificationSample, ...]
    val: tuple[ClassificationSample, ...]
    test: tuple[ClassificationSample, ...]

    def records(self, split):
        if split not in SPLIT_NAMESPACES:
            raise ValueError(f"Unknown classification split: {split!r}")
        return getattr(self, split)


def _verify_evidence(source, audit_dir):
    marker = audit_dir / "completion.json"
    if audit_dir.name != AUDIT_RUN_ID or not regular_file(marker):
        raise ValueError(f"Missing evidence for the reviewed audit {AUDIT_RUN_ID}: {audit_dir}")
    if sha256_file(marker) != AUDIT_COMPLETION_SHA256:
        raise ValueError("Reviewed audit completion SHA-256 mismatch")
    completion = verify_resolution(audit_dir)
    readiness = completion["readiness"]
    if (readiness["classification"]["status"] != "READY" or
            readiness["dataset_identity_and_structure"]["status"] != "PASS"):
        raise ValueError("Classification and dataset provenance must be ready in the sealed audit")

    config = read_json(source / CONFIG_PATH)
    policy = load_policy(source, config, POLICY_SHA256)
    if completion["policy_sha256"] != POLICY_SHA256:
        raise ValueError("Reviewed audit policy SHA-256 mismatch")
    frozen = verify_frozen_inputs(source, config)
    if frozen["status"] != "PASS":
        raise ValueError(f"Frozen classification inputs did not verify: {frozen['anomalies']}")

    rows = {split: read_manifest(source / MANIFEST_ROOT / f"{split}_row_manifest.csv", len(config["class_names"]))
            for split in SPLIT_NAMESPACES}
    sizes = {split: len(records) for split, records in rows.items()}
    keys = _expected_rows(rows)
    if (sizes != config["split_sizes"] or completion["audited_records"] != len(keys) or
            len({key[2] for key in keys}) != len(keys)):
        raise ValueError("Historical split sizes or unique image identities differ from the audit")
    identity = read_json(audit_dir / "split_snapshot/identity.json")
    if (identity["class_names"] != config["class_names"] or identity["split_sizes"] != sizes or
            identity["split_seed"] != config["split_seed"] or identity["namespaces"] != SPLIT_NAMESPACES or
            identity["historical_test_exposure"] != config["historical_test_exposure"]):
        raise ValueError("Sealed split snapshot disagrees with the original split identity")

    native = _read_records(audit_dir / "per_image.jsonl")
    eligibility = _read_records(audit_dir / "eligibility.jsonl")
    if ([_row_key(row) for row in native] != keys or [_row_key(row) for row in eligibility] != keys):
        raise ValueError("Sealed rows differ from the historical order, image IDs or breed labels")
    if any(row["classification_eligible"] is not True for row in eligibility):
        raise ValueError("At least one original image is missing classification eligibility")

    inventory_hash = completion["files_sha256"]["archive_inventory.json"]
    if read_json(audit_dir / "cache.json")["inventory_sha256"] != inventory_hash:
        raise ValueError("Sealed audit cache identity differs from its archive inventory")
    inventory = {row["path"]: row for row in read_json(audit_dir / "archive_inventory.json")["files"]}
    comparison = read_json(audit_dir / "archive_comparison.json")
    compared_paths = {expected_path(kind, case["image_id"])
                      for case in policy["known_anomalies"] for kind in ("image", "mask")}
    if comparison["status"] != "PASS" or comparison["files"].keys() != compared_paths:
        raise ValueError("Reviewed archive-member comparison inventory differs")
    for path, observed in comparison["files"].items():
        expected = inventory[path]
        if observed["status"] != "PASS" or any(
            observed[f"{location}_sha256"] != expected["sha256"] or
            observed[f"{location}_size"] != expected["size"] for location in ("archive", "cached")
        ):
            raise ValueError(f"Reviewed archive-member fingerprint mismatch: {path}")

    resolved, anomalies, confirmed = resolve_records(native, policy, comparison["files"])
    counts = eligibility_counts(eligibility)
    summary = read_json(audit_dir / "summary.json")
    if (eligibility != resolved or counts != policy["expected_counts"] or counts != summary["counts"] or
            anomalies != read_json(audit_dir / "anomalies.json") or any(a["severity"] == "fatal" for a in anomalies) or
            confirmed != summary["confirmed_reviewed_rows"] or len(confirmed) != len(policy["known_anomalies"])):
        raise ValueError("Sealed eligibility disagrees with the verified structural observations")

    samples = {split: [] for split in SPLIT_NAMESPACES}
    for row in native:
        split, matrix_row, image_id, class_id = _row_key(row)
        path = expected_path("image", image_id)
        image = row["image"]
        if (image["path"] != path or image["candidate_paths"] != [path] or image["rgb_convertible"] is not True or
                image["format"] not in ("JPEG", "PNG")):
            raise ValueError(f"Invalid sealed classification image at {split} row {matrix_row}: {image_id}")
        samples[split].append(ClassificationSample(split, matrix_row, image_id, class_id,
                                                  image["format"], inventory[path]["sha256"]))
    report = {
        "status": "PASS", "run_id": AUDIT_RUN_ID, "completion_sha256": AUDIT_COMPLETION_SHA256,
        "verified_evidence_files": len(completion["files_sha256"]), "matched_archive_members": len(compared_paths),
        "split_sizes": sizes, "class_count": len(config["class_names"]), "unique_image_ids": len(keys),
        "exact_historical_eligibility_rows": len(eligibility), "exact_historical_structural_rows": len(native),
        "verified_frozen_inputs": len(frozen["files"]), "cache_inventory_sha256": inventory_hash,
        "reviewed_png_cases": [case for case in policy["known_anomalies"] if case["code"] == FORMAT_CODE],
        "severity_counts": summary["severity_counts"], "readiness": readiness,
        "historical_test_exposure": config["historical_test_exposure"],
    }
    return config, frozen, identity, samples, report


def verify_evidence_zip(source, path):
    """Independently verify the exact local evidence ZIP without loading dataset images."""
    source, path = Path(source), Path(path)
    if not regular_file(path):
        raise FileNotFoundError(f"Phase 1B.2 evidence ZIP is missing: {path}")
    payload = path.read_bytes()
    if len(payload) != AUDIT_ZIP_SIZE or hashlib.sha256(payload).hexdigest() != AUDIT_ZIP_SHA256:
        raise ValueError("Phase 1B.2 evidence ZIP size or SHA-256 mismatch")
    with TemporaryDirectory(prefix="cse480-phase1c-evidence-") as temporary, ZipFile(BytesIO(payload)) as bundle:
        root = Path(temporary)
        seen = set()
        for member in bundle.infolist():
            parts = member.filename.split("/")
            if (len(parts) < 2 or parts[0] != AUDIT_RUN_ID or any(part in ("", ".", "..") for part in parts) or
                    "\\" in member.filename or ":" in member.filename or PurePosixPath(member.filename).is_absolute() or
                    member.is_dir() or stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG) or
                    member.filename.casefold() in seen):
                raise ValueError(f"Invalid evidence ZIP member: {member.filename}")
            seen.add(member.filename.casefold())
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(bundle.read(member))
        _, _, _, _, report = _verify_evidence(source, root / AUDIT_RUN_ID)
    return {**report, "zip_size": len(payload), "zip_sha256": AUDIT_ZIP_SHA256}


def open_classification_data(source, audit_dir, cache_root, *, archive_directory=None):
    """Verify the sealed audit first, then reuse or restore the identified runtime cache."""
    source, audit_dir, cache_root = map(Path, (source, audit_dir, cache_root))
    config, frozen, identity, samples, report = _verify_evidence(source, audit_dir)
    if (not cache_root.is_absolute() or cache_root.resolve() != cache_root or
            cache_root.is_relative_to(audit_dir.parent.resolve())):
        raise ValueError("Use a direct runtime-local cache path outside the audit directory")

    specs = config["archives"]
    cache = inspect_cache(cache_root, specs)
    if cache["status"] == "ABSENT" and archive_directory is not None:
        archives = Path(archive_directory)
        if archives.resolve() != archives or cache_root.is_relative_to(archives.parent):
            raise ValueError("Use direct archive paths and a separate runtime-local cache")
        verified = verify_archives(archives, specs)
        prepared = prepare_cache(cache_root, archives, specs, verified)
        cache = complete_cache(cache_root, specs, prepared)
    if cache["status"] not in ("BUILT", "VERIFIED"):
        raise ValueError(f"Runtime cache was not verified: {cache}")
    if cache["inventory_sha256"] != report["cache_inventory_sha256"]:
        raise ValueError("Runtime cache inventory SHA-256 differs from the sealed audit")

    dataset = Path(cache["dataset"])
    tables, official = verify_official_lists(dataset / "annotations", config)
    if (official["status"] != "PASS" or {name: out["sha256"] for name, out in official["tables"].items()} !=
            identity["official_list_sha256"]):
        raise ValueError("Runtime official annotation lists differ from the sealed split snapshot")
    _, splits = verify_splits(source, tables, config, frozen)
    if splits["status"] != "PASS":
        raise ValueError(f"Runtime split verification failed: {splits['anomalies']}")
    verified_data = VerifiedClassificationData(dataset, tuple(config["class_names"]),
                                               **{split: tuple(rows) for split, rows in samples.items()})
    return verified_data, {**report, "cache": cache, "official_lists": official, "splits": splits}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Verify a local Phase 1B.2 ZIP for Phase 1C.")
    parser.add_argument("evidence_zip", type=Path)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(verify_evidence_zip(args.source, args.evidence_zip), indent=2))
