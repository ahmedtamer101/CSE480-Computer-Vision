"""Build the deterministic, allowlisted Phase 1D Colab source bundle."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .build_bundle import CLASSIFICATION_CONFIG, CLASSIFICATION_MODULES, CLASSIFICATION_TESTS, CONFIG, MODULES, RESOLUTION_CONFIG
from .files import read_json, sha256_file
from .splits import source_inputs, verify_frozen_inputs


NOTEBOOK = "notebooks/milestone2/CSE480_M2_04_GPU_Environment_Verification.ipynb"
OUTPUT = "results/milestone2/CSE480_M2_Phase1D_GPU_Source_v1.zip"
GPU_CONFIG = "configs/milestone2/phase1d_gpu_v1.json"
GPU_MODULES = ("gpu_environment.py", "gpu_pipeline.py", "gpu_provenance.py", "gpu_evidence.py", "gpu_verify.py")
GPU_TESTS = ("test_gpu_environment.py", "test_gpu_evidence.py")


def build_gpu_bundle(root, output):
    root = root.resolve()
    if output.is_symlink() or output.resolve().parent != root / "results/milestone2" or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP in results/milestone2")
    config = read_json(root / CONFIG)
    locked_inputs = source_inputs(config)
    historical = verify_frozen_inputs(root, config)
    if historical["status"] != "PASS":
        raise ValueError(f"Frozen source inputs failed integrity checks: {historical['anomalies']}")
    modules = (*MODULES, *CLASSIFICATION_MODULES, "resolution.py", *GPU_MODULES)
    tests = (*CLASSIFICATION_TESTS, *GPU_TESTS)
    paths = {CONFIG, RESOLUTION_CONFIG, CLASSIFICATION_CONFIG, GPU_CONFIG, NOTEBOOK, *locked_inputs,
             *(f"src/milestone2/{name}" for name in modules), *(f"tests/milestone2/{name}" for name in tests)}
    files = {name: (root / name).read_bytes() for name in sorted(paths)}
    inventory = [{"path": name, "size": len(data), "sha256": sha256(data).hexdigest()} for name, data in files.items()]
    for row in inventory:
        name = row["path"]
        if name in locked_inputs and row["sha256"] != locked_inputs[name]:
            raise ValueError(f"Frozen input changed during bundle preparation: {name}")
    files["bundle_inventory.json"] = (json.dumps({"schema": 1, "files": inventory}, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(f"{row['sha256']}  {row['path']}\n" for row in inventory).encode()
    with ZipFile(output, "x") as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    return {"size_bytes": output.stat().st_size, "sha256": sha256_file(output), "members": len(files)}


if __name__ == "__main__":
    source_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=source_root / OUTPUT)
    print(json.dumps(build_gpu_bundle(source_root, parser.parse_args().output), indent=2))
