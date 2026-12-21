"""Build the deterministic source ZIP for the semantic segmentation notebook.

The ZIP contains every unchanged file of the verified random search release (source ZIP v2) plus
the new segmentation files. Every shared file must still equal the released bytes.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .files import sha256_file
from .segmentation_config import CONFIG_PATH, PLAN_PATH, load_plan


PRIOR = "results/milestone2/CSE480_M2_Phase5_Search_Source_v2.zip"
PRIOR_SHA256 = "5d07e6a075f57c6a10408d13e4acce1b7df3fa9d1127a16a572486b890325460"
OUTPUT = "results/milestone2/CSE480_M2_Phase6_Semantic_Source_v1.zip"
NOTEBOOK = "notebooks/milestone2/CSE480_M2_Semantic_Segmentation.ipynb"
EXCLUDED = {"bundle_inventory.json", "SHA256SUMS.txt", "notebooks/milestone2/CSE480_M2_Hyperparameter_Search.ipynb"}
NEW_FILES = (
    NOTEBOOK, CONFIG_PATH, PLAN_PATH,
    *(f"src/milestone2/{name}.py" for name in (
        "segmentation_config", "segmentation_data", "segmentation_models", "segmentation_metrics",
        "segmentation_training", "segmentation_results", "segmentation_figures", "segmentation_runner",
        "build_segmentation_bundle")),
    *(f"tests/milestone2/{name}.py" for name in (
        "segmentation_synthetic", "test_segmentation_data", "test_segmentation_model_metrics",
        "test_segmentation_training")),
)


def build_bundle(root, output):
    """Write a new ZIP. An existing file is never replaced (the ZIP is opened with mode "x")."""
    root, output = Path(root).resolve(), Path(output).absolute()
    if output.resolve().parent != root / "results/milestone2" or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP in results/milestone2")
    load_plan(root)  # The registered plan must verify before it is packaged.
    if sha256_file(root / PRIOR) != PRIOR_SHA256:
        raise ValueError("The verified random search source release differs")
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
    return {"path": str(output), "size_bytes": output.stat().st_size, "sha256": sha256_file(output),
            "members": len(files), "unchanged_shared_payloads": len(shared), "new_files": len(NEW_FILES)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / OUTPUT)
    print(json.dumps(build_bundle(root, parser.parse_args().output), indent=2))
