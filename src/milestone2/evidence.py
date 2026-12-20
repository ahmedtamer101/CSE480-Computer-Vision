"""Keep versioned, overwrite-safe evidence and distinguish interrupted runs."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from .audit import summarize
from .files import inside, read_json, sha256_file, write_json
from .splits import source_inputs


GATES = {
    "source": "PASS", "frozen_inputs": "PASS", "drive_archives": "PASS",
    "cache": ("BUILT", "VERIFIED"), "official_lists": "PASS", "splits": "PASS",
    "trimap_readme": ("PASS", "BLOCKED"),
}


class AuditRun:
    run_prefix = "phase1b"

    def __init__(self, phase_dataset_root, audit_root, environment):
        audit_root = inside(audit_root, phase_dataset_root)
        archive_root = Path(phase_dataset_root).resolve() / "archives"
        if audit_root.is_relative_to(archive_root):
            raise ValueError("Choose a dedicated audit directory outside archives")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.directory = audit_root / f"{self.run_prefix}-{stamp}-{uuid4().hex[:12]}"
        audit_root.mkdir(parents=True, exist_ok=True)
        self.directory.mkdir()
        self.write("started", {"schema": 1, "status": "STARTED", "run_id": self.directory.name})
        self.write("environment", environment)

    def write(self, name, value):
        if not name.isidentifier():
            raise ValueError(f"Invalid evidence filename: {name}")
        write_json(self.directory / f"{name}.json", value)

    @contextmanager
    def stage(self, name):
        """Record failures when possible. A stopped runtime leaves no completion record."""
        try:
            yield
        except (Exception, KeyboardInterrupt) as error:
            if not any((self.directory / name).exists() for name in ("completion.json", "failure.json")):
                self.write("failure", {
                    "stage": name, "status": "BLOCKED", "type": type(error).__name__, "message": str(error),
                })
            raise

    @contextmanager
    def record_stream(self):
        with (self.directory / "per_image.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            count = 0

            def emit(record):
                nonlocal count
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                count += 1
                if count % 32 == 0:
                    stream.flush()

            yield emit

    def finish(self, rows, config):
        """Certify completion only after persisted rows, reports and snapshot agree."""
        if (self.directory / "failure.json").exists():
            raise ValueError("A failed run cannot be finalized. Start a new run.")
        marker = self.directory / "completion.json"
        if marker.exists():
            completion = read_json(marker)
            if completion["audit_status"] != "COMPLETE" or completion["files_sha256"] != self._fingerprints():
                raise ValueError("Completed evidence differs from its recorded fingerprints. Start a new run.")
            return completion
        sizes, records, reports = self._validated_audit(rows, config)
        readme_issues = reports["trimap_readme"]["anomalies"]
        row_issues = [
            {"split": row["split"], "matrix_row": row["matrix_row"], "image_id": row["image_id"], **issue}
            for row in records for issue in row["anomalies"]
        ]
        anomalies = readme_issues + row_issues
        summary = {
            "records_expected": sum(sizes.values()),
            "overall": summarize(records),
            "by_split": {name: summarize([row for row in records if row["split"] == name]) for name in sizes},
            "dataset_anomaly_count": len(readme_issues), "total_anomalies": len(anomalies),
        }
        self.write("anomalies", anomalies)
        self.write("summary", summary)
        completion = {
            "schema": 1, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "audit_status": "COMPLETE", "dataset_readiness": "BLOCKED" if anomalies else "PASS",
            "audited_records": len(records), "anomaly_count": len(anomalies),
            "files_sha256": self._fingerprints(),
        }
        self.write("completion", completion)
        return completion

    def _validated_audit(self, rows, config):
        for name in ("started", "environment", "cache_preparation", "archive_inventory", "inventory_classification"):
            read_json(self.directory / f"{name}.json")
        reports = {}
        for name, expected in GATES.items():
            report = read_json(self.directory / f"{name}.json")
            acceptable = (expected,) if isinstance(expected, str) else expected
            if report["status"] not in acceptable:
                raise ValueError(f"Unsuccessful audit prerequisite: {name}")
            reports[name] = report
        snapshot = self.directory / "split_snapshot"
        identity = read_json(snapshot / "identity.json")
        if identity["source_bundle_sha256"] != reports["source"]["sha256"]:
            raise ValueError("Split snapshot differs from the audited source bundle")
        expected_inputs = source_inputs(config)
        if identity["files_sha256"] != expected_inputs:
            raise ValueError("Split snapshot inventory differs from the frozen inputs")
        for relative, expected in expected_inputs.items():
            if sha256_file(snapshot / relative) != expected:
                raise ValueError(f"Split snapshot changed: {relative}")
        sizes = {name: len(table) for name, table in rows.items()}
        if sizes != config["split_sizes"]:
            raise ValueError(f"Audit expected split sizes differ from verified row counts: {sizes}")
        expected_rows = [
            (name, index, row.image_id, row.class_id)
            for name, table in rows.items() for index, row in enumerate(table)
        ]
        with (self.directory / "per_image.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        actual_rows = [(row["split"], row["matrix_row"], row["image_id"], row["class_id"]) for row in records]
        if actual_rows != expected_rows or len(set(actual_rows)) != len(actual_rows):
            raise ValueError("Saved structural records do not match all verified rows in order")
        if any(row["status"] != ("BLOCKED" if row["anomalies"] else "PASS") for row in records):
            raise ValueError("Saved structural row status does not match its anomalies")
        readme_issues = reports["trimap_readme"]["anomalies"]
        if reports["trimap_readme"]["status"] != ("BLOCKED" if readme_issues else "PASS"):
            raise ValueError("Trimap README status does not match its anomalies")
        return sizes, records, reports

    def _fingerprints(self):
        return {
            path.relative_to(self.directory).as_posix(): sha256_file(path)
            for path in sorted(self.directory.rglob("*"))
            if path.is_file() and path != self.directory / "completion.json"
        }
