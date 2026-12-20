"""Build the deterministic, allowlisted Phase 2 Colab source ZIP."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .build_bundle import CLASSIFICATION_CONFIG, CLASSIFICATION_MODULES, CLASSIFICATION_TESTS, CONFIG, MODULES, RESOLUTION_CONFIG
from .build_gpu_bundle import GPU_CONFIG, GPU_MODULES, GPU_TESTS
from .files import read_json, sha256_file
from .splits import source_inputs, verify_frozen_inputs
from .training_config import CONFIG_PATH
from .training_provenance import verify_training_preprocessing


NOTEBOOK = "notebooks/milestone2/CSE480_M2_05_Training_Engine_Verification.ipynb"
OUTPUT = "results/milestone2/CSE480_M2_Phase2_Training_Source_v1.zip"
TRAINING_MODULES = ("training_config.py", "training_metrics.py", "training_checkpoints.py", "training_engine.py",
                    "training_provenance.py", "training_synthetic.py", "training_evidence.py")
TRAINING_TESTS = ("test_training_protocol.py", "test_training_torch.py", "test_training_evidence.py")


def build_training_bundle(root, output):
    root = Path(root).resolve()
    output = Path(output)
    if output.resolve().parent != root / "results/milestone2" or output.is_symlink() or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP in results/milestone2")
    config = read_json(root / CONFIG)
    historical = verify_frozen_inputs(root, config)
    if historical["status"] != "PASS":
        raise ValueError(f"Frozen source inputs failed integrity checks: {historical['anomalies']}")
    verify_training_preprocessing(root)
    frozen = source_inputs(config)
    modules = (*MODULES, *CLASSIFICATION_MODULES, "resolution.py", *GPU_MODULES, *TRAINING_MODULES)
    tests = (*CLASSIFICATION_TESTS, *GPU_TESTS, *TRAINING_TESTS)
    paths = {CONFIG, RESOLUTION_CONFIG, CLASSIFICATION_CONFIG, GPU_CONFIG, CONFIG_PATH, NOTEBOOK, *frozen,
             *(f"src/milestone2/{name}" for name in modules), *(f"tests/milestone2/{name}" for name in tests)}
    files = {name: (root / name).read_bytes() for name in sorted(paths)}
    inventory = [{"path": name, "size": len(data), "sha256": sha256(data).hexdigest()} for name, data in files.items()]
    for row in inventory:
        if row["path"] in frozen and row["sha256"] != frozen[row["path"]]:
            raise ValueError(f"Frozen input changed during bundle preparation: {row['path']}")
    files["bundle_inventory.json"] = (json.dumps({"schema": 1, "files": inventory}, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(f"{row['sha256']}  {row['path']}\n" for row in inventory).encode()
    with ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return {"size_bytes": output.stat().st_size, "sha256": sha256_file(output), "members": len(files)}


if __name__ == "__main__":
    source_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=source_root / OUTPUT)
    print(json.dumps(build_training_bundle(source_root, parser.parse_args().output), indent=2))
