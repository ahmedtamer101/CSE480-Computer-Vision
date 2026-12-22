"""The gate of the one-time TEST evaluation. It is the only code that may build TEST datasets.

How the gate protects TEST:

1. Authorization. Nothing happens unless the notebook sets AUTHORIZE_TEST_EVALUATION = True.
2. Pre-registration. The registration file (final_test_registry) must have its registered fingerprint.
   For every experiment, the plan and the selection hashes are recomputed from the source files, and the
   copies that the training notebooks registered on Drive must be identical to them.
3. Checkpoints. The sealed result folder of the chosen trial must have the registered completion.json
   SHA-256, and its best weights must have the registered SHA-256 (checked again on the exact bytes loaded).
4. One pass only. A model that already has a sealed TEST record is refused. Records are append-only:
   nothing is ever overwritten or deleted. Every attempt is logged before TEST is touched, so an
   interrupted attempt stays visible and is listed in the final record.
5. Tickets. The TEST datasets below can only be created with a ticket, and only the gate creates tickets,
   inside `evaluation(...)`. The ticket is closed when the evaluation ends.

The existing segmentation and instance data modules still reject TEST by construction. The TEST datasets
here are subclasses that reuse their file checks, decoding, label mapping and VAL transforms unchanged;
only the list of records (the TEST rows) differs.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import csv
import json
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from uuid import uuid4

from .classification_search import load_plan as load_search_plan, load_selection
from .experiment_protocol import load_trials
from .experiment_storage import publish_json, record, writer
from .files import copy_new, read_json, regular_file, sha256_file, write_json
from .final_test_registry import COMPARISON_ID, load_registration, model_entry
from .instance_config import load_plan as load_instance_plan
from .segmentation_config import load_plan as load_semantic_plan
from .training_config import fingerprint, is_digest


RECORD_DIRECTORY = "final_test_evaluation"
_TICKET_KEY = object()  # Private to this module: no other code can create a valid ticket.


class TestGateError(PermissionError):
    """The gate refused: missing authorization, a hash mismatch, or a model that was already evaluated."""


@dataclass
class TestTicket:
    """Permission to read TEST for one model during one evaluation. Created only by FinalTestGate."""

    name: str
    attempt: str
    key: object = field(repr=False)
    active: bool = True

    def check(self, name=None):
        if self.key is not _TICKET_KEY or not self.active:
            raise TestGateError("TEST data needs an open ticket from the final evaluation gate")
        if name is not None and name != self.name:
            raise TestGateError(f"This ticket was issued for {self.name}, not for {name}")


def _now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


# ---- The gate ---------------------------------------------------------------------------------------------

class FinalTestGate:
    """Checks, tickets and sealed records of the TEST evaluation under <project>/final_test_evaluation/."""

    def __init__(self, source, project, *, authorize=False, source_sha256=None, registration_sha256=None):
        self.source, self.project = Path(source).resolve(), Path(project).absolute()
        if type(authorize) is not bool:
            raise ValueError("authorize must be True or False")
        if source_sha256 is not None and not is_digest(source_sha256):
            raise ValueError("Give the verified source ZIP SHA-256")
        self.authorized = authorize
        self.source_sha256 = source_sha256
        self.registration = load_registration(self.source, registration_sha256)
        self.registration_sha256 = fingerprint(self.registration)
        self.root = self.project / RECORD_DIRECTORY

    # ---- Read-only checks (allowed without authorization; they never touch TEST) -------------------------

    def verify_experiment(self, name):
        """Recompute the plan and selection hashes of one experiment and compare them with the registration."""
        entry = self.registration["experiments"][name]
        plan_file, plan = self.source / entry["plan"]["file"], read_json(self.source / entry["plan"]["file"])
        if name == "classification":
            load_trials(self.source)  # The six predefined trials in their stable order.
            plan_sha256 = fingerprint(plan)
        else:
            plan_sha256 = plan["plan_sha256"]
            # Each loader recomputes the plan hash from the file and rejects any change to the plan or config.
            {"classification_search": load_search_plan, "semantic_segmentation": load_semantic_plan,
             "instance_segmentation": load_instance_plan}[name](self.source)
        if plan_sha256 != entry["plan"]["sha256"]:
            raise TestGateError(f"The plan of {name} differs from the registration ({plan_file.name})")
        if entry["selection_rule"] is not None:
            rule = load_selection(self.source)  # Checks the registered selection hash of the search.
            if fingerprint(rule) != entry["selection_rule"]["sha256"]:
                raise TestGateError(f"The selection rule of {name} differs from the registration")
        selection_file = self.source / entry["selection_record"]["file"]
        if sha256_file(selection_file) != entry["selection_record"]["sha256"]:
            raise TestGateError(f"The VAL selection record of {name} differs from the registration")
        for drive_name, local in entry["registered_on_drive"].items():
            path = self.project / entry["directory"] / drive_name
            if not regular_file(path) or read_json(path) != read_json(self.source / local):
                raise TestGateError(f"{entry['directory']}/{drive_name} on Drive is missing or differs from {local}")
        return {"experiment": name, "plan_sha256": plan_sha256, "selection_record_sha256": entry["selection_record"]["sha256"],
                "selection_rule_sha256": entry["selection_rule"]["sha256"] if entry["selection_rule"] else None,
                "drive_registrations_checked": sorted(entry["registered_on_drive"])}

    def _check_selection_names_model(self, model):
        """The VAL selection record must name this trial with the registered hashes, and no TEST value yet."""
        entry = self.registration["experiments"][model["experiment"]]
        path = self.source / entry["selection_record"]["file"]
        if model["experiment"] == "classification":
            with path.open(encoding="utf-8", newline="") as stream:
                rows = [row for row in csv.DictReader(stream) if row["architecture"] == model["architecture"]]
            best = min(rows, key=lambda row: int(row["rank"]))
            chosen, completion = best["trial_id"], best["completion_sha256"]
        else:
            setting = read_json(path)
            if setting["choice"] != "final" or setting["selection_split"] != "val":
                raise TestGateError(f"{path.name} is not a final VAL choice")
            if any(value is not None for key, value in setting.items() if key.startswith("test_") and key != "test_note"):
                raise TestGateError(f"{path.name} already contains a TEST value")
            if setting["best_weights_sha256"] != model["best_weights_sha256"]:
                raise TestGateError(f"{path.name} names other best weights")
            chosen, completion = setting["trial_id"], setting["completion_sha256"]
        if chosen != model["id"] or completion != model["completion_sha256"]:
            raise TestGateError(f"The VAL selection of {model['experiment']} does not name {model['id']}")

    def verify_checkpoint(self, model_id, *, hash_weights=True):
        """Find the sealed result of the chosen trial on Drive and check its recorded SHA-256 values."""
        model = model_entry(self.registration, model_id)
        directory = self.project / self.registration["experiments"][model["experiment"]]["directory"] / model_id
        sealed = [path for path in sorted(directory.glob("result-*")) if regular_file(path / "completion.json")]
        if len(sealed) != 1:
            raise TestGateError(f"Expected exactly one sealed result in {directory}, found {len(sealed)}")
        marker = sealed[0] / "completion.json"
        if sha256_file(marker) != model["completion_sha256"]:
            raise TestGateError(f"The sealed result of {model_id} differs from the registered completion.json")
        recorded = read_json(marker)["files"]["best_model_state.pt"]
        weights = sealed[0] / "best_model_state.pt"
        if recorded["sha256"] != model["best_weights_sha256"] or not regular_file(weights):
            raise TestGateError(f"The recorded best weights of {model_id} differ from the registration")
        if weights.stat().st_size != recorded["size"]:
            raise TestGateError(f"The best weights of {model_id} have the wrong size")
        if hash_weights and sha256_file(weights) != model["best_weights_sha256"]:
            raise TestGateError(f"The best weights of {model_id} differ from their recorded SHA-256")
        return {"model_id": model_id, "result_directory": str(sealed[0]), "weights_path": str(weights),
                "weights_bytes": recorded["size"], "best_weights_sha256": recorded["sha256"],
                "completion_sha256": model["completion_sha256"]}

    def verify_model(self, model_id, *, hash_weights=True):
        model = model_entry(self.registration, model_id)
        experiment = self.verify_experiment(model["experiment"])
        self._check_selection_names_model(model)
        return {**experiment, **self.verify_checkpoint(model_id, hash_weights=hash_weights)}

    def prerequisites(self):
        """One row per model: every plan, selection and checkpoint hash. Reads no TEST file."""
        rows = []
        for model in self.registration["models"]:
            try:
                checked = self.verify_model(model["id"])
                rows.append({"model": model["id"], "table": model["table"], "status": "PASS",
                             "best_weights_sha256": checked["best_weights_sha256"], "detail": checked["result_directory"]})
            except (OSError, ValueError, KeyError) as error:
                rows.append({"model": model["id"], "table": model["table"], "status": "FAIL",
                             "best_weights_sha256": model["best_weights_sha256"], "detail": str(error)})
        return rows

    # ---- Records -------------------------------------------------------------------------------------------

    def _attempts(self, name):
        folder = self.root / "attempts"
        return sorted(path for path in folder.glob(f"{name}--*.json")) if folder.is_dir() else []

    def read_record(self, name):
        """The sealed record of one model (or of the comparison) after re-hashing every file, or None."""
        directory = self.root / name
        marker = directory / "completion.json"
        if not marker.exists():
            return None
        seal = read_json(marker)
        inventory = {path.name: record(path) for path in directory.iterdir() if path.name != "completion.json"}
        if seal != {"schema": 1, "name": name, "files": inventory} or "record.json" not in inventory:
            raise TestGateError(f"The sealed TEST record of {name} changed or is incomplete")
        return {**read_json(directory / "record.json"), "directory": str(directory),
                "completion_sha256": sha256_file(marker)}

    def status(self):
        """Evaluated, interrupted or not evaluated, for every model and the comparison."""
        rows = []
        for name in [model["id"] for model in self.registration["models"]] + [COMPARISON_ID]:
            sealed = (self.root / name / "completion.json").exists()
            attempts = len(self._attempts(name))
            state = "evaluated" if sealed else "interrupted" if attempts else "not evaluated"
            rows.append({"name": name, "status": state, "attempts": attempts})
        return rows

    # ---- The evaluation of one model -------------------------------------------------------------------------

    @contextmanager
    def evaluation(self, name, staging_parent, runtime=None):
        """Open TEST for one model (or the comparison), then seal its record. Refuses a second evaluation.

        Usage:
            with gate.evaluation(model_id, staging) as (ticket, stage, checks):
                ... build the TEST dataset with the ticket, predict, write files into `stage` ...
                checks["record"].update(metrics)
        On success the files are copied to <project>/final_test_evaluation/<name>/ and sealed with
        completion.json. On an error nothing is published; the logged attempt stays.
        """
        if self.authorized is not True:
            raise TestGateError("TEST evaluation is not authorized. Set AUTHORIZE_TEST_EVALUATION = True.")
        if (self.root / name / "completion.json").exists():
            raise TestGateError(f"{name} already has a sealed TEST record. TEST is evaluated only once.")
        if (self.root / name).exists():
            raise TestGateError(f"{self.root / name} exists without a seal (an interrupted copy). Move it aside "
                                "in Drive; the attempt stays logged.")
        if name == COMPARISON_ID:
            checks = {"inputs": {}}
            for model in self.registration["models"]:
                if model["task"] in ("semantic_segmentation", "instance_segmentation"):
                    found = self.read_record(model["id"])
                    if found is None:
                        raise TestGateError(f"The comparison needs the sealed TEST record of {model['id']}")
                    checks["inputs"][model["id"]] = found["completion_sha256"]
        else:
            checks = self.verify_model(name, hash_weights=False)  # load_weights hashes the bytes it loads.
        self.root.mkdir(parents=True, exist_ok=True)
        with writer(self.root):  # One writer at a time (a folder named .writer is the lease).
            if (self.root / name).exists():
                raise TestGateError(f"{name} was evaluated by another session")
            attempts = self.root / "attempts"
            attempts.mkdir(exist_ok=True)
            attempt = attempts / f"{name}--{_now()}--{uuid4().hex[:8]}.json"
            publish_json(attempt, {"name": name, "started_utc": _now(), "source_sha256": self.source_sha256,
                                   "registration_sha256": self.registration_sha256, "runtime": runtime})
            ticket = TestTicket(name, attempt.name, _TICKET_KEY)
            staging_parent = Path(staging_parent)
            staging_parent.mkdir(parents=True, exist_ok=True)
            stage = Path(mkdtemp(prefix=f"final-{name}-", dir=staging_parent))
            checks["record"] = {}
            try:
                yield ticket, stage, checks
                ticket.check(name)
                if not checks["record"]:
                    raise RuntimeError("The evaluation finished without a record")
                payload = {**checks["record"], "name": name, "schema": 1, "test_passes": 1,
                           "registration_sha256": self.registration_sha256, "source_sha256": self.source_sha256,
                           "checks": {key: value for key, value in checks.items() if key != "record"},
                           "attempts": [path.name for path in self._attempts(name)],
                           "sealed_utc": _now(), "runtime": runtime}
                write_json(stage / "record.json", payload)
                self._publish(name, stage)
            finally:
                ticket.active = False
                rmtree(stage, ignore_errors=True)

    def _publish(self, name, stage):
        """Copy the staged files to Drive, check every copy, then write the seal (completion.json)."""
        inventory = {path.name: record(path) for path in stage.iterdir()}
        target = self.root / name
        target.mkdir()  # Fails if it exists: a record is never overwritten.
        for filename, expected in inventory.items():
            copy_new(stage / filename, target / filename)
            if record(target / filename) != expected:
                raise OSError(f"Copy check failed for {target / filename}")
        publish_json(target / "completion.json", {"schema": 1, "name": name, "files": inventory})

    # ---- Weights ---------------------------------------------------------------------------------------------

    def load_weights(self, ticket, checks):
        """Read the best weights once, check the SHA-256 of exactly these bytes, then load them on the CPU."""
        import torch

        ticket.check()
        payload = Path(checks["weights_path"]).read_bytes()
        if sha256(payload).hexdigest() != checks["best_weights_sha256"]:
            raise TestGateError("The best weights changed after the prerequisite check")
        return torch.load(BytesIO(payload), map_location="cpu", weights_only=True)


# ---- TEST datasets (only with an open ticket) --------------------------------------------------------------------

def test_classification_dataset(ticket, verified, preprocessing):
    """All 3,669 TEST images with the VAL transform (resize 256, centre crop 224, ImageNet normalisation)."""
    from .classification import OxfordPetClassificationDataset, TestAccess

    ticket.check()
    return OxfordPetClassificationDataset(verified, "test", preprocessing, test_access=TestAccess.FINAL_EVALUATION)


def test_segmentation_records(ticket, source, project, verified):
    """The 3,669 TEST image and trimap records, with the eligibility of each (False for the 7 excluded masks).

    Built exactly like open_segmentation_data builds TRAIN and VAL: the mask fingerprints come from the
    sealed archive inventory, the exclusions from the hash-checked policy file, and both must agree with the
    sealed semantic and instance eligibility flags of the dataset audit.
    """
    from .classification_provenance import AUDIT_RUN_ID
    from .audit import expected_path
    from .resolution import verify_resolution
    from .segmentation_data import SegmentationSample, _sealed_file, load_exclusions

    ticket.check()
    audit_dir = Path(project) / f"dataset/audit/{AUDIT_RUN_ID}"
    completion = verify_resolution(audit_dir)
    inventory = {row["path"]: row["sha256"] for row in json.loads(
        _sealed_file(audit_dir, completion, "archive_inventory.json"))["files"]}
    flags = {}
    for line in _sealed_file(audit_dir, completion, "eligibility.jsonl").splitlines():
        row = json.loads(line)
        if row["split"] == "test":
            flags[(row["matrix_row"], row["image_id"])] = (row["semantic_supervision_available"],
                                                           row["instance_supervision_available"])
    excluded = {(row, image) for split, row, image in load_exclusions(source) if split == "test"}
    records, eligible = [], []
    for sample in verified.records("test"):
        key = (sample.matrix_row, sample.image_id)
        if flags[key] != ((key not in excluded),) * 2:
            raise ValueError(f"The sealed eligibility flags of TEST row {sample.matrix_row} disagree with the policy")
        records.append(SegmentationSample("test", sample.matrix_row, sample.image_id, sample.image_format,
                                          sample.image_sha256, inventory[expected_path("mask", sample.image_id)]))
        eligible.append(key not in excluded)
    if (len(records), sum(eligible)) != (3669, 3662):
        raise ValueError(f"Expected 3,669 TEST records with 3,662 eligible, got {len(records)} and {sum(eligible)}")
    return tuple(records), tuple(eligible)


def _test_dataset(base, ticket, root, records, transform):
    """A dataset of class `base` over TEST records, without its TRAIN/VAL-only constructor."""
    ticket.check()
    dataset = base.__new__(base)
    dataset._split, dataset._root, dataset._records = "test", Path(root), tuple(records)
    names = [sample.image_id for sample in records]
    if not names or len(set(names)) != len(names) or any(sample.split != "test" for sample in records):
        raise ValueError("TEST records must be non-empty, unique and from the TEST split")
    dataset.ids = frozenset(names)
    dataset.transform = transform
    return dataset


def test_semantic_dataset(ticket, verified, records, config):
    """Semantic segmentation TEST dataset: the unchanged VAL steps (file check, 1/2/3 -> 0/1/2, 256 x 256)."""
    from .segmentation_data import PairedTransform, SemanticSegmentationDataset

    return _test_dataset(SemanticSegmentationDataset, ticket, verified.dataset_root, records,
                         PairedTransform(config, train=False))


def test_instance_dataset(ticket, verified, records, config):
    """Instance TEST dataset over the eligible records: the unchanged VAL steps (pet mask, tight box, no flip)."""
    from .instance_data import InstanceSegmentationDataset, InstanceTransform

    return _test_dataset(InstanceSegmentationDataset, ticket, verified.dataset_root, records,
                         InstanceTransform(config, train=False))
