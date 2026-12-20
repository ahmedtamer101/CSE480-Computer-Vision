"""Build the deterministic classification experiment source release."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .experiment_protocol import MANIFEST, PRIOR_SOURCE_SHA256, PRIOR_ZIP, PRIOR_ZIP_SHA256
from .experiment_results import BASELINE_CSV, BASELINE_SHA256
from .files import sha256_file


NOTEBOOK = "notebooks/milestone2/CSE480_M2_Classification_Experiments.ipynb"
OUTPUT = "results/milestone2/CSE480_M2_Phase4_Classification_Source_v2.zip"
PRIOR = "results/milestone2/CSE480_M2_Phase3_Models_Source_v2.zip"
EXCLUDED = {"bundle_inventory.json", "SHA256SUMS.txt",
            "notebooks/milestone2/CSE480_M2_Pretrained_Classification_Models.ipynb"}
NEW_FILES = (
    NOTEBOOK, MANIFEST, PRIOR_ZIP, BASELINE_CSV,
    "tests/milestone2/test_classification_experiments.py",
    *(f"src/milestone2/{module}.py" for module in ("build_experiments_bundle", "experiment_protocol",
      "experiment_storage", "experiment_results", "classification_experiments")),
)


def build_bundle(root, output):
    root, output = Path(root).resolve(), Path(output).absolute()
    if output.resolve().parent != root / "results/milestone2" or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP in results/milestone2")
    for filename, expected in ((PRIOR, PRIOR_SOURCE_SHA256), (PRIOR_ZIP, PRIOR_ZIP_SHA256),
                               (BASELINE_CSV, BASELINE_SHA256)):
        if sha256_file(root / filename) != expected:
            raise ValueError(f"Pinned release input differs: {filename}")
    with ZipFile(root / PRIOR) as archive:
        shared = {name: archive.read(name) for name in archive.namelist() if name not in EXCLUDED}
    for name, data in shared.items():
        if (root / name).read_bytes() != data:
            raise ValueError(f"Shared source or frozen input differs from the verified release: {name}")
    files = shared | {name: (root / name).read_bytes() for name in NEW_FILES}
    inventory = [{"path": name, "size": len(data), "sha256": sha256(data).hexdigest()}
                 for name, data in sorted(files.items())]
    files["bundle_inventory.json"] = (json.dumps({"schema": 1, "files": inventory}, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(f"{row['sha256']}  {row['path']}\n" for row in inventory).encode()
    with ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return {"size_bytes": output.stat().st_size, "sha256": sha256_file(output), "members": len(files),
            "unchanged_shared_payloads": len(shared)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / OUTPUT)
    print(json.dumps(build_bundle(root, parser.parse_args().output), indent=2))
