"""Build a deterministic, allowlisted Windows-to-Colab source ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .files import read_json, sha256_file
from .splits import source_inputs, verify_frozen_inputs


CONFIG = "configs/milestone2/phase1b.json"
NOTEBOOK = "notebooks/milestone2/CSE480_M2_01_Dataset_Integrity.ipynb"
MODULES = (
    "__init__.py", "archives.py", "audit.py", "evidence.py", "files.py", "splits.py",
)
DEFAULT_OUTPUT = "results/milestone2/CSE480_M2_Phase1B_Source_v1.zip"
RESOLUTION_CONFIG = "configs/milestone2/phase1b_resolution_v2.json"
RESOLUTION_NOTEBOOK = "notebooks/milestone2/CSE480_M2_02_Dataset_Anomaly_Resolution_v2.ipynb"
RESOLUTION_OUTPUT = "results/milestone2/CSE480_M2_Phase1B_Resolution_Source_v2.zip"
CLASSIFICATION_CONFIG = "configs/milestone2/classification_preprocessing_v1.json"
CLASSIFICATION_NOTEBOOK = "notebooks/milestone2/CSE480_M2_03_Classification_DataPipeline.ipynb"
CLASSIFICATION_OUTPUT = "results/milestone2/CSE480_M2_Phase1C_Classification_Source_v1.zip"
CLASSIFICATION_MODULES = (
    "classification.py", "classification_config.py", "classification_provenance.py", "classification_verification.py",
)
CLASSIFICATION_TESTS = (
    "test_archives.py", "test_audit.py", "test_evidence.py", "test_resolution.py", "test_splits.py",
    "test_classification_provenance.py", "test_classification_torch.py",
)


def build_bundle(root, output, *, resolution=False, classification=False):
    if resolution and classification:
        raise ValueError("Choose one source bundle version")
    config = read_json(root / CONFIG)
    frozen = verify_frozen_inputs(root, config)
    if frozen["status"] != "PASS":
        raise ValueError(f"Historical inputs did not verify: {frozen['anomalies']}")
    historical_inputs = source_inputs(config)
    notebook = CLASSIFICATION_NOTEBOOK if classification else (RESOLUTION_NOTEBOOK if resolution else NOTEBOOK)
    allowed = {CONFIG, notebook, *historical_inputs, *(f"src/milestone2/{name}" for name in MODULES)}
    if resolution or classification:
        allowed.update({RESOLUTION_CONFIG, "src/milestone2/resolution.py"})
    if classification:
        allowed.update({CLASSIFICATION_CONFIG, *(f"src/milestone2/{name}" for name in CLASSIFICATION_MODULES),
                        *(f"tests/milestone2/{name}" for name in CLASSIFICATION_TESTS)})
    files = {name: (root / name).read_bytes() for name in sorted(allowed)}
    inventory = [
        {"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in files.items()
    ]
    if any(row["sha256"] != historical_inputs[row["path"]] for row in inventory if row["path"] in historical_inputs):
        raise ValueError("A frozen input changed during source bundle preparation")
    files["bundle_inventory.json"] = (json.dumps({"schema": 1, "files": inventory}, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(f"{row['sha256']}  {row['path']}\n" for row in inventory).encode()
    if output.is_symlink():
        raise ValueError("The output ZIP path cannot be a symbolic link")
    output = output.resolve()
    if output.parent != root.resolve() / "results/milestone2" or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP filename in results/milestone2")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as bundle:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return sha256_file(output), len(files)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--resolution-v2", action="store_true", help="Package the Phase 1B.2 resolution notebook and policy")
    version.add_argument("--classification-v1", action="store_true", help="Package the Phase 1C classification pipeline")
    args = parser.parse_args()
    default = CLASSIFICATION_OUTPUT if args.classification_v1 else (RESOLUTION_OUTPUT if args.resolution_v2 else DEFAULT_OUTPUT)
    output = args.output or root / default
    fingerprint, count = build_bundle(root, output, resolution=args.resolution_v2, classification=args.classification_v1)
    print(f"{output.resolve()}\nFiles: {count}\nSHA-256: {fingerprint}")


if __name__ == "__main__":
    main()
