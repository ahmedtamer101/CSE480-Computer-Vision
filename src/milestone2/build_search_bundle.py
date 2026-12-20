"""Build the deterministic source ZIP for the random search notebook.

The ZIP contains every unchanged file of the verified Phase 4 release plus the new search files.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .classification_search import SEARCH_CONFIG, SEARCH_PLAN, SEARCH_SELECTION, load_plan, load_selection
from .files import sha256_file


PRIOR = "results/milestone2/CSE480_M2_Phase4_Classification_Source_v2.zip"
PRIOR_SHA256 = "8e6d30c975fd54f5177bcaa22786a4137e515bcaf02998f1ed1d5231b493bf1f"
OUTPUT = "results/milestone2/CSE480_M2_Phase5_Search_Source_v2.zip"
NOTEBOOK = "notebooks/milestone2/CSE480_M2_Hyperparameter_Search.ipynb"
EXCLUDED = {"bundle_inventory.json", "SHA256SUMS.txt",
            "notebooks/milestone2/CSE480_M2_Classification_Experiments.ipynb"}
NEW_FILES = (
    NOTEBOOK, SEARCH_CONFIG, SEARCH_PLAN, SEARCH_SELECTION,
    *(f"tests/milestone2/{name}.py" for name in ("test_classification_search", "test_search_training")),
    *(f"src/milestone2/{name}.py" for name in ("classification_search", "search_training", "search_runner",
                                               "search_results", "search_figures", "build_search_bundle")),
)


def build_bundle(root, output):
    """Write a new ZIP. An existing file is never replaced."""
    root, output = Path(root).resolve(), Path(output).absolute()
    if output.resolve().parent != root / "results/milestone2" or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP in results/milestone2")
    load_plan(root)
    load_selection(root)
    if sha256_file(root / PRIOR) != PRIOR_SHA256:
        raise ValueError("The verified Phase 4 source release differs")
    with ZipFile(root / PRIOR) as archive:
        shared = {name: archive.read(name) for name in archive.namelist() if name not in EXCLUDED}
    for name, data in shared.items():
        if (root / name).read_bytes() != data:
            raise ValueError(f"An existing file differs from the verified release: {name}")
    if set(shared) & set(NEW_FILES):
        raise ValueError("A new file would replace a file of the verified release")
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
