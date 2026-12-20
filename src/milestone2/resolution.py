"""Verify the reviewed Oxford anomalies and publish Phase 1B.2 eligibility evidence."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from .archives import compare_archive_members, complete_cache, prepare_cache, verify_archives
from .audit import audit_dataset, classify_inventory, expected_path, summarize, verify_readme
from .evidence import AuditRun, GATES
from .files import read_json, regular_file, sha256_file
from .splits import (
    SPLIT_NAMESPACES, source_inputs, verify_frozen_inputs, verify_official_lists, verify_splits, write_split_snapshot,
)


CONFIG_PATH = "configs/milestone2/phase1b.json"
POLICY_PATH = "configs/milestone2/phase1b_resolution_v2.json"
FORMAT_CODE = "unexpected_image_format"
EMPTY_CODE = "empty_pet_foreground"
ROW_FIELDS = ("split", "matrix_row", "image_id", "class_id")
TASK_FIELDS = ("classification_eligible", "semantic_supervision_available", "instance_supervision_available")
STRUCTURAL_FILES = {
    "started.json", "environment.json", "cache_preparation.json", "archive_inventory.json",
    "inventory_classification.json", "per_image.jsonl", "split_snapshot/identity.json",
    *(f"{name}.json" for name in GATES),
}
RESOLUTION_FILES = STRUCTURAL_FILES | {
    "original_audit.json", "policy.json", "archive_comparison.json", "anomalies.json", "summary.json",
    "eligibility.jsonl", "approval.json", "readiness.json",
}


def _row_key(row):
    return tuple(row[name] for name in ROW_FIELDS)


def _read_records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def eligibility_counts(records):
    membership = Counter(row["split"] for row in records)
    counts = {"split_membership": {split: membership[split] for split in SPLIT_NAMESPACES}}
    for field in TASK_FIELDS:
        eligible = Counter(row["split"] for row in records if row[field])
        counts[field] = {split: eligible[split] for split in SPLIT_NAMESPACES}
    return {name: {**splits, "total": sum(splits.values())} for name, splits in counts.items()}


def load_policy(source, config, expected_sha256):
    policy_bytes = (source / POLICY_PATH).read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != expected_sha256:
        raise ValueError("Resolution policy SHA-256 mismatch")
    policy = json.loads(policy_bytes)
    identity = policy["dataset_identity"]
    if (identity["phase1b_config_sha256"] != sha256_file(source / CONFIG_PATH) or
            any(identity[key] != config[key] for key in identity if key != "phase1b_config_sha256")):
        raise ValueError("Resolution policy does not match the frozen dataset fingerprints")
    approval = policy["approval"]
    if (policy["schema"] != 1 or approval["status"] != "PENDING" or approval["provenance"] is not None or
            policy["historical_test_exposure"] != config["historical_test_exposure"]):
        raise ValueError("Invalid proposed policy schema, disclosure or approval state")
    cases = policy["known_anomalies"]
    case_slots = {(case["split"], case["matrix_row"]) for case in cases}
    audit = policy["source_audit"]
    if (len(case_slots) != len(cases) or len(cases) != audit["anomaly_count"] or
            audit["audited_records"] != sum(config["split_sizes"].values()) or
            audit["clean_records"] != audit["audited_records"] - len(cases) or
            not re.fullmatch(r"phase1b-\d{8}T\d{6}Z-[0-9a-f]{12}", audit["run_id"])):
        raise ValueError("Invalid reviewed anomaly inventory or original audit identity")
    for case in cases:
        split, index, _, breed = _row_key(case)
        if (split not in SPLIT_NAMESPACES or not 0 <= index < config["split_sizes"][split] or
                not 0 <= breed < len(config["class_names"]) or case["code"] not in (FORMAT_CODE, EMPTY_CODE)):
            raise ValueError(f"Invalid reviewed anomaly row: {case}")
    return policy


def _check_seal(directory, required_files, schema):
    marker = directory / "completion.json"
    if directory.is_symlink() or not regular_file(marker):
        raise ValueError(f"Missing completion evidence: {directory}")
    raw = marker.read_bytes()
    completion = json.loads(raw)
    files = completion["files_sha256"]
    if (completion["schema"] != schema or completion["audit_status"] != "COMPLETE" or
            (directory / "failure.json").exists() or not required_files <= files.keys()):
        raise ValueError(f"Incomplete audit evidence: {directory}")
    observed = set()
    for path in directory.rglob("*"):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError(f"Unexpected link in audit evidence: {path}")
        if path.is_dir() or path == marker:
            continue
        name = path.relative_to(directory).as_posix()
        if not regular_file(path) or name not in files or sha256_file(path) != files[name]:
            raise ValueError(f"Audit evidence fingerprint mismatch: {path}")
        observed.add(name)
    if observed != files.keys():
        raise ValueError(f"Missing referenced audit evidence: {directory}")
    return completion, hashlib.sha256(raw).hexdigest()


def _archive_report_matches(report, specs):
    return report.keys() == specs.keys() and all(
        report[name]["status"] == "PASS" and (report[name]["size"], report[name]["sha256"]) ==
        (spec["size"], spec["sha256"]) for name, spec in specs.items()
    )


def _matches_case(record, case):
    image, mask = record["image"], record["mask"]
    dimensions = image.get("dimensions")
    if (len(record["anomalies"]) != 1 or record["anomalies"][0]["code"] != case["code"] or
            not image.get("rgb_convertible") or not dimensions or dimensions != mask.get("dimensions") or
            mask.get("format") != "PNG" or mask.get("dtype") != "uint8" or
            mask.get("pixel_array_shape") != dimensions[::-1] or mask.get("raw_labels") != case["mask_raw_labels"] or
            any(record[kind]["path"] != expected_path(kind, record["image_id"]) or
                record[kind]["candidate_paths"] != [record[kind]["path"]] for kind in ("image", "mask"))):
        return False
    counts = mask["trimap_pixel_counts"]
    if case["code"] == FORMAT_CODE:
        return (image["format"], image["mode"], record["anomalies"][0].get("actual")) == (
            case["image_format"], case["image_mode"], case["image_format"],
        ) and all(counts[label] > 0 for label in ("1", "2", "3"))
    return image["format"] == "JPEG" and counts == {"1": 0, "2": dimensions[0] * dimensions[1], "3": 0}


def _expected_rows(rows):
    return [(split, index, row.image_id, row.class_id)
            for split, table in rows.items() for index, row in enumerate(table)]


def verify_original_audit(directory, policy, config, rows, official, trimap):
    """Read and validate the original BLOCKED audit without modifying its directory."""
    source = policy["source_audit"]
    inputs = source_inputs(config)
    required = STRUCTURAL_FILES | {"anomalies.json", "summary.json", *(f"split_snapshot/{path}" for path in inputs)}
    completion, digest = _check_seal(directory, required, schema=1)
    if any(completion[field] != source[field] for field in
           ("audit_status", "dataset_readiness", "audited_records", "anomaly_count")):
        raise ValueError("Original completion differs from the reviewed audit")
    started = read_json(directory / "started.json")
    identity = read_json(directory / "split_snapshot/identity.json")
    source_report = read_json(directory / "source.json")
    archive_report = read_json(directory / "drive_archives.json")
    original_trimap = read_json(directory / "trimap_readme.json")
    original_splits = read_json(directory / "splits.json")
    summary = read_json(directory / "summary.json")
    files = completion["files_sha256"]
    if (directory.name != source["run_id"] or started["run_id"] != source["run_id"] or
            started["status"] != "STARTED" or source_report["status"] != "PASS" or
            identity["source_bundle_sha256"] != source_report["sha256"] or source_report["sha256"] != source["bundle_sha256"] or
            archive_report["status"] != "PASS" or not _archive_report_matches(archive_report["files"], config["archives"]) or
            identity["files_sha256"] != inputs or any(files[f"split_snapshot/{path}"] != sha for path, sha in inputs.items()) or
            identity["official_list_sha256"] != {name: table["sha256"] for name, table in official["tables"].items()} or
            identity["class_names"] != config["class_names"] or identity["split_sizes"] != config["split_sizes"] or
            identity["historical_test_exposure"] != config["historical_test_exposure"] or
            original_splits["status"] != "PASS" or original_splits["split_sizes"] != config["split_sizes"] or
            original_trimap["status"] != "PASS" or original_trimap["anomalies"] or original_trimap["sha256"] != trimap["sha256"] or
            summary["dataset_anomaly_count"] != source["dataset_anomaly_count"] or
            summary["total_anomalies"] != source["anomaly_count"] or
            summary["overall"]["clean_records"] != source["clean_records"]):
        raise ValueError("Original audit provenance does not match the reviewed dataset")
    records = _read_records(directory / "per_image.jsonl")
    cases = {_row_key(case): case for case in policy["known_anomalies"]}
    anomalous = [row for row in records if row["anomalies"]]
    observations = [{"split": row["split"], "matrix_row": row["matrix_row"], "image_id": row["image_id"], **issue}
                    for row in anomalous for issue in row["anomalies"]]
    if ([_row_key(row) for row in records] != _expected_rows(rows) or
            any(row["status"] != ("BLOCKED" if row["anomalies"] else "PASS") for row in records) or
            {_row_key(row) for row in anomalous} != cases.keys() or
            any(not _matches_case(row, cases[_row_key(row)]) for row in anomalous) or
            observations != read_json(directory / "anomalies.json")):
        raise ValueError("Original row observations do not match the reviewed anomaly inventory")
    return {
        "status": "PASS", "path": str(directory), "run_id": source["run_id"],
        "completion_sha256": digest, "completion": completion, "source_bundle_sha256": source_report["sha256"],
        "confirmed_observations": observations,
    }


def resolve_records(records, policy, member_comparison):
    """Apply reviewed exceptions to native observations without changing any row or target."""
    cases = {_row_key(case): case for case in policy["known_anomalies"]}
    eligibility, anomalies, confirmed = [], [], []
    for row in records:
        key = _row_key(row)
        case = cases.get(key)
        image, mask = row["image"], row["mask"]
        issues = [(issue, "observed") for issue in row["anomalies"]]
        verified = False
        if case is not None:
            byte_match = all(member_comparison.get(row[kind]["path"], {}).get("status") == "PASS"
                             for kind in ("image", "mask"))
            verified = byte_match and _matches_case(row, case)
            if verified:
                confirmed.append(dict(zip(ROW_FIELDS, key)))
            else:
                issues.append(({"code": "reviewed_anomaly_not_confirmed", "expected": case["code"],
                                "archive_byte_match": byte_match}, "resolution"))
        if mask.get("dtype") not in (None, "uint8"):
            issues.append(({"code": "invalid_native_mask_dtype", "actual": mask["dtype"]}, "resolution"))
        rule = policy["rules"][case["code"]] if verified else policy["rules"]["unresolved"]
        identity = dict(zip(ROW_FIELDS, key))
        for issue, origin in issues:
            anomalies.append({**identity, **issue, "origin": origin, "severity": rule["severity"],
                              "reason_code": rule["reason_code"]})
        classification = (image.get("rgb_convertible") is True and
                          not any(issue["code"] in {"corrupt_image", "missing_image", "ambiguous_image_path"}
                                  for issue, _ in issues) and
                          (image.get("format") == "JPEG" or (verified and case["code"] == FORMAT_CODE)))
        supervision = (classification and bool(mask.get("trimap_pixel_counts", {}).get("1")) and
                       (not issues or (verified and case["code"] == FORMAT_CODE)))
        if verified:
            classification, semantic, instance = (rule[field] for field in TASK_FIELDS)
        else:
            semantic = instance = supervision
        eligibility.append({
            **identity, "classification_eligible": classification,
            "semantic_supervision_available": semantic, "instance_supervision_available": instance,
            "anomaly_codes": [issue["code"] for issue, origin in issues if origin == "observed"],
            "reason_codes": [rule["reason_code"]] if issues else [],
            "policy_version": policy["policy_version"],
        })
    return eligibility, anomalies, confirmed


class ResolutionRun(AuditRun):
    run_prefix = "phase1b2"

    def finish(self, rows, config):
        if (self.directory / "completion.json").exists():
            return verify_resolution(self.directory)
        if (self.directory / "failure.json").exists():
            raise ValueError("A failed resolution run requires a fresh evidence directory")
        sizes, records, reports = self._validated_audit(rows, config)
        policy_report = read_json(self.directory / "policy.json")
        original = read_json(self.directory / "original_audit.json")
        comparison = read_json(self.directory / "archive_comparison.json")
        if (policy_report["status"] != "PASS" or original["status"] != "PASS" or
                original["run_id"] != policy_report["definition"]["source_audit"]["run_id"] or
                not _archive_report_matches(reports["drive_archives"]["files"], config["archives"]) or
                not _archive_report_matches(reports["cache"]["archives"], config["archives"])):
            raise ValueError("Resolution requires verified policy, original audit and archive fingerprints")
        policy = policy_report["definition"]
        eligibility, anomalies, confirmed = resolve_records(records, policy, comparison["files"])
        counts = eligibility_counts(eligibility)
        dataset_issues = list(reports["trimap_readme"]["anomalies"])
        if counts != policy["expected_counts"]:
            dataset_issues.append({"code": "eligibility_count_mismatch", "expected": policy["expected_counts"],
                                   "actual": counts})
        if len(confirmed) != len(policy["known_anomalies"]):
            dataset_issues.append({"code": "reviewed_inventory_incomplete", "confirmed": len(confirmed),
                                   "expected": len(policy["known_anomalies"])})
        anomalies.extend({**issue, "origin": "resolution", "severity": "fatal",
                          "reason_code": policy["rules"]["unresolved"]["reason_code"]} for issue in dataset_issues)
        severity = Counter(issue["severity"] for issue in anomalies)
        blocked = severity["fatal"] > 0
        approval = {**policy["approval"], "policy_id": policy["policy_id"], "policy_version": policy["policy_version"],
                    "policy_sha256": policy_report["sha256"], "approval_required_for": ["semantic", "instance"],
                    "scope": ["training", "evaluation"]}
        segmentation_status = "BLOCKED" if blocked else "PENDING_APPROVAL"
        readiness = {
            "dataset_identity_and_structure": {"status": "BLOCKED" if blocked else "PASS"},
            "classification": {"status": "BLOCKED" if blocked else "READY"},
            **{task: {"status": segmentation_status, "training": segmentation_status, "evaluation": segmentation_status,
                      "approval_status": approval["status"]} for task in ("semantic_segmentation", "instance_segmentation")},
        }
        with (self.directory / "eligibility.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in eligibility:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self.write("anomalies", anomalies)
        self.write("summary", {"original_split_sizes": sizes, "native_observations": summarize(records),
                               "counts": counts, "expected_counts": policy["expected_counts"],
                               "severity_counts": dict(severity), "confirmed_reviewed_rows": confirmed,
                               "historical_test_exposure": config["historical_test_exposure"]})
        self.write("approval", approval)
        self.write("readiness", readiness)
        self.write("completion", {
            "schema": 2, "audit_status": "COMPLETE", "run_id": self.directory.name, "audited_records": len(records),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(), "readiness": readiness,
            "original_completion_sha256": original["completion_sha256"],
            "policy_sha256": policy_report["sha256"], "files_sha256": self._fingerprints(),
        })
        return verify_resolution(self.directory)


def verify_resolution(directory):
    """Read readiness only from a sealed, complete resolution result."""
    completion, _ = _check_seal(directory, RESOLUTION_FILES, schema=2)
    policy = read_json(directory / "policy.json")
    inputs = source_inputs(policy["definition"]["dataset_identity"])
    if (completion["run_id"] != directory.name or completion["readiness"] != read_json(directory / "readiness.json") or
            completion["policy_sha256"] != policy["sha256"] or
            any(completion["files_sha256"].get(f"split_snapshot/{path}") != sha for path, sha in inputs.items()) or
            completion["original_completion_sha256"] != read_json(directory / "original_audit.json")["completion_sha256"]):
        raise ValueError("Resolution completion differs from its referenced evidence")
    return completion


def run_resolution(source, bundle_sha256, policy_sha256, phase_root, cache_root, environment, progress=None):
    """Run the CPU-only archive, provenance and native-media verification workflow."""
    archive_dir = phase_root / "archives"
    audit_root = phase_root / "audit"
    if (archive_dir.resolve() != archive_dir or audit_root.resolve() != audit_root or
            cache_root.resolve() != cache_root or cache_root.is_relative_to(phase_root)):
        raise ValueError("Use direct archive and audit paths and a separate runtime-local cache")
    run = ResolutionRun(phase_root, audit_root, environment)
    with run.stage("source and proposed policy verification"):
        config = read_json(source / CONFIG_PATH)
        policy = load_policy(source, config, policy_sha256)
        run.write("source", {"status": "PASS", "sha256": bundle_sha256})
        run.write("policy", {"status": "PASS", "sha256": policy_sha256, "definition": policy})
        frozen = verify_frozen_inputs(source, config)
        run.write("frozen_inputs", frozen)
        if frozen["status"] != "PASS":
            raise ValueError("Frozen inputs did not verify")
    with run.stage("verified archives and runtime cache"):
        archives = verify_archives(archive_dir, config["archives"])
        verified = _archive_report_matches(archives, config["archives"])
        run.write("drive_archives", {"status": "PASS" if verified else "BLOCKED", "files": archives})
        prepared = prepare_cache(cache_root, archive_dir, config["archives"], archives)
        run.write("cache_preparation", prepared)
        cache = complete_cache(cache_root, config["archives"], prepared)
        run.write("cache", cache)
        dataset = Path(cache["dataset"])
        inventory = read_json(cache_root / "inventory.json")
        run.write("archive_inventory", inventory)
    with run.stage("official annotations and exact split identities"):
        tables, official = verify_official_lists(dataset / "annotations", config)
        run.write("official_lists", official)
        trimap = verify_readme(dataset / "annotations/README", config["trimap_policy"])
        run.write("trimap_readme", trimap)
        rows, splits = verify_splits(source, tables, config, frozen)
        run.write("splits", splits)
        write_split_snapshot(source, run.directory / "split_snapshot", config, splits, bundle_sha256, official)
        indexes, inventory_report = classify_inventory(inventory, rows)
        run.write("inventory_classification", inventory_report)
    with run.stage("original audit evidence verification"):
        original = audit_root / policy["source_audit"]["run_id"]
        run.write("original_audit", verify_original_audit(original, policy, config, rows, official, trimap))
    with run.stage("reviewed archive member comparison"):
        files = {}
        for archive, kind in (("images.tar.gz", "image"), ("annotations.tar.gz", "mask")):
            paths = {expected_path(kind, case["image_id"]) for case in policy["known_anomalies"]}
            files.update(compare_archive_members(cache_root / "archives" / archive,
                                                 config["archives"][archive]["root"], dataset, paths))
        run.write("archive_comparison", {"status": "PASS" if all(file["status"] == "PASS" for file in files.values())
                                         else "BLOCKED", "files": files})
    with run.stage("full native image and mask re-audit"):
        with run.record_stream() as emit:
            audit_dataset(dataset, rows, indexes, emit, progress=progress)
    with run.stage("eligibility and readiness finalization"):
        completion = run.finish(rows, config)
    return run.directory, completion
