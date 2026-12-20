"""Verify the pinned Phase 1C CPU evidence without opening any dataset images."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from .classification_config import PREPROCESSING_PATH
from .classification_provenance import AUDIT_COMPLETION_SHA256, _verify_evidence
from .files import read_json, regular_file, sha256_file


CONFIG_PATH = "configs/milestone2/phase1d_gpu_v1.json"
PHASE1C_FILES = {
    "started.json", "environment.json", "source.json", "provenance.json", "protocol.json",
    "synthetic_tests.json", "synthetic_tests.txt", "smoke.json", "train_preview.png", "per_image.jsonl",
    "coverage.json", "summary.json",
}


def _verify_phase1c(read, filenames, source, config, audit):
    def report(name):
        return json.loads(read(f"{name}.json"))

    raw = read("completion.json")
    digest = sha256(raw).hexdigest()
    if digest != config["phase1c_completion_sha256"]:
        raise ValueError("Phase 1C completion SHA-256 mismatch")
    marker = json.loads(raw)
    if (marker["schema"] != 1 or marker["phase"] != "1C" or marker["audit_status"] != "COMPLETE" or
            marker["classification_pipeline"] != "READY" or marker["run_id"] != config["phase1c_run_id"] or
            marker["files_sha256"].keys() != PHASE1C_FILES or filenames != PHASE1C_FILES | {"completion.json"}):
        raise ValueError("Phase 1C completion metadata or evidence inventory differs")
    for name, expected in marker["files_sha256"].items():
        if sha256(read(name)).hexdigest() != expected:
            raise ValueError(f"Phase 1C evidence fingerprint mismatch: {name}")

    tests = report("synthetic_tests")
    summary = report("summary")
    smoke = report("smoke")
    protocol = report("protocol")
    coverage = report("coverage")
    if (report("source")["sha256"] != config["phase1c_source_sha256"] or
            report("provenance")["completion_sha256"] != AUDIT_COMPLETION_SHA256 or
            sha256_file(source / PREPROCESSING_PATH) != protocol["sha256"] or
            protocol["sha256"] != config["preprocessing_sha256"] or
            protocol["configuration"]["version"] != "1.0.0"):
        raise ValueError("Phase 1C source, preprocessing, or linked audit differs")
    if (tests["passed"] != config["phase1c_test_count"] or tests["tests_discovered"] != tests["passed"] or
            any(tests[key] for key in ("failures", "errors", "skipped")) or not tests["successful"] or
            not smoke["val_deterministic"] or not smoke["test_access_rejected"] or
            not smoke["train_order"]["stable_across_fresh_loaders"] or
            summary["actual_test_tensors_loaded"] != 0 or summary["training_performed"] or summary["inference_performed"]):
        raise ValueError("Phase 1C safety or regression evidence differs")

    rows = [json.loads(line) for line in read("per_image.jsonl").splitlines()]
    expected = [asdict(row) for split in ("train", "val") for row in audit[split]]
    if rows != expected or set(coverage) != {"train", "val"}:
        raise ValueError("Phase 1C TRAIN/VAL rows differ from the sealed Phase 1B.2 audit")
    for split, batch_count in (("train", 184), ("val", 46)):
        record = coverage[split]
        if (record["status"] != "PASS" or not record["exact_rows_and_labels"] or
                record["rows"] != len(audit[split]) or record["batches"] != batch_count or any(
                    record[key] != {"image_shape": [16, 3, 224, 224], "label_shape": [16],
                                    "image_dtype": "torch.float32", "label_dtype": "torch.int64"}
                    for key in ("first_batch", "last_batch"))):
            raise ValueError(f"Phase 1C coverage differs for {split}")
    png_rows = {(row["split"], row["matrix_row"], row["image_id"], row["class_id"]) for row in rows
                if row["image_format"] == "PNG"}
    if len(png_rows) != 3 or len(smoke["reviewed_pngs"]) != 3 or png_rows != {
        (row["split"], row["matrix_row"], row["image_id"], row["breed_label"]) for row in smoke["reviewed_pngs"]
        if row["finite"] and row["image_shape"] == [3, 224, 224] and row["image_dtype"] == "torch.float32"
        and row["label_shape"] == [] and row["label_dtype"] == "torch.int64"
    }:
        raise ValueError("Phase 1C reviewed PNG evidence differs")
    return {"status": "PASS", "run_id": marker["run_id"], "completion_sha256": digest,
            "verified_evidence_files": len(PHASE1C_FILES), "historical_tests_passed": tests["passed"],
            "verified_rows": {split: len(audit[split]) for split in ("train", "val")},
            "reviewed_png_cases": len(png_rows), "actual_test_tensors_loaded": 0,
            "environment": report("environment"), "preprocessing_sha256": protocol["sha256"]}


def verify_previous_runs(source, audit_dir, classification_dir):
    """Verify the exact reviewed Phase 1B.2 and Phase 1C Drive directories."""
    config = read_json(source / CONFIG_PATH)
    _, _, _, samples, audit_report = _verify_evidence(source, audit_dir)
    if classification_dir.name != config["phase1c_run_id"] or classification_dir.resolve() != classification_dir:
        raise ValueError("Use the direct pinned Phase 1C evidence directory")
    entries = list(classification_dir.iterdir())
    if not all(regular_file(entry) for entry in entries):
        raise ValueError("Unexpected non-file entry in Phase 1C evidence")
    result = _verify_phase1c(lambda name: (classification_dir / name).read_bytes(),
                             {entry.name for entry in entries}, source, config, samples)
    return {"status": "PASS", "phase1b2": audit_report, "phase1c": result}


def verify_phase1c_zip(source, path, samples):
    """Verify an exact local ZIP against the already verified Phase 1B.2 samples."""
    config = read_json(source / CONFIG_PATH)
    payload = path.read_bytes()
    if len(payload) != config["phase1c_zip_size"] or sha256(payload).hexdigest() != config["phase1c_zip_sha256"]:
        raise ValueError("Phase 1C evidence ZIP size or SHA-256 mismatch")
    prefix = f"{config['phase1c_run_id']}/"
    with ZipFile(BytesIO(payload)) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or any(not name.startswith(prefix) for name in names):
            raise ValueError("Phase 1C ZIP members differ from its expected inventory")
        result = _verify_phase1c(lambda name: bundle.read(prefix + name),
                                 {name.removeprefix(prefix) for name in names}, source, config, samples)
    return {**result, "zip_size": len(payload), "zip_sha256": config["phase1c_zip_sha256"]}


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from .classification_provenance import AUDIT_RUN_ID, AUDIT_ZIP_SHA256, AUDIT_ZIP_SIZE

    workspace = Path.cwd()
    results = workspace / "results/milestone2"
    audit_payload = (results / "CSE480_M2_Phase1B2_Colab_Evidence.zip").read_bytes()
    if len(audit_payload) != AUDIT_ZIP_SIZE or sha256(audit_payload).hexdigest() != AUDIT_ZIP_SHA256:
        raise ValueError("Phase 1B.2 evidence ZIP size or SHA-256 mismatch")
    with TemporaryDirectory(prefix="cse480-phase1d-prior-") as temporary, ZipFile(BytesIO(audit_payload)) as bundle:
        # Only the exact, pre-reviewed ZIP is extracted into this fresh directory.
        bundle.extractall(temporary)
        _, _, _, audit_samples, b_report = _verify_evidence(workspace, Path(temporary) / AUDIT_RUN_ID)
        c_report = verify_phase1c_zip(workspace, results / "CSE480_M2_Phase1C_Colab_Evidence.zip", audit_samples)
        print(json.dumps({"phase1b2": b_report, "phase1c": c_report}, indent=2))
