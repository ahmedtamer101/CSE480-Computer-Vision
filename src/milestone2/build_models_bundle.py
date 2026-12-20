"""Build an allowlisted, deterministic transfer bundle for classification verification."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .build_training_bundle import NOTEBOOK as TRAINING_NOTEBOOK, OUTPUT as TRAINING_OUTPUT
from .files import sha256_file
from .model_prior_evidence import SOURCE_SHA256


NOTEBOOK = "notebooks/milestone2/CSE480_M2_Pretrained_Classification_Models.ipynb"
OUTPUT = "results/milestone2/CSE480_M2_Phase3_Models_Source_v2.zip"
NEW_FILES = (
    NOTEBOOK, "configs/milestone2/classification_models_v1.json", "tests/milestone2/test_classification_models.py",
    *(f"src/milestone2/{name}.py" for name in (
        "classification_models", "model_weights", "model_inspection", "model_smoke", "model_prior_evidence",
        "model_evidence")),
)
MANIFESTS = {"bundle_inventory.json", "SHA256SUMS.txt"}


def build_models_bundle(root, output):
    root, output = Path(root).resolve(), Path(output).absolute()
    if output.resolve().parent != root / "results/milestone2" or output.is_symlink() or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP in results/milestone2")
    released = root / TRAINING_OUTPUT
    if sha256_file(released) != SOURCE_SHA256:
        raise ValueError("Released training source bundle fingerprint differs")
    with ZipFile(released) as prior:
        shared = {name: prior.read(name) for name in prior.namelist() if name not in MANIFESTS | {TRAINING_NOTEBOOK}}
    for name, data in shared.items():
        if (root / name).read_bytes() != data:
            raise ValueError(f"Shared runtime or frozen input differs from the released training source: {name}")
    files = shared | {name: (root / name).read_bytes() for name in NEW_FILES}
    inventory = [{"path": name, "size": len(data), "sha256": sha256(data).hexdigest()}
                 for name, data in sorted(files.items())]
    files["bundle_inventory.json"] = (json.dumps({"schema": 1, "files": inventory}, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(f"{row['sha256']}  {row['path']}\n" for row in inventory).encode()
    with ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return {"size_bytes": output.stat().st_size, "sha256": sha256_file(output), "members": len(files),
            "unchanged_shared_payloads": len(shared)}


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=source / OUTPUT)
    print(json.dumps(build_models_bundle(source, parser.parse_args().output), indent=2))
