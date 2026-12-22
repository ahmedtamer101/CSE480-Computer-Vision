"""Build the deterministic source ZIP for the final TEST evaluation notebook.

The ZIP contains every unchanged file of the verified instance segmentation release (its source ZIP),
which already holds the classification, search and segmentation code, plus the new final evaluation
files and the small sealed VAL summaries that the tables need. Every shared file must still equal the
released bytes. The instance segmentation notebook is left out.

Run from the repository root:  python -m milestone2.build_final_test_bundle   (with PYTHONPATH=src)
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .files import sha256_file
from .final_test_registry import REGISTRATION_PATH, build_registration, load_registration


PRIOR = "results/milestone2/CSE480_M2_Phase7_Instance_Source_v1.zip"
PRIOR_SHA256 = "87ab142c071e6cf4d2fdf79b6c57b2c6f0c619b2fbdebfeb381656191071430f"
OUTPUT = "results/milestone2/CSE480_M2_Phase8_Final_Evaluation_Source_v1.zip"
NOTEBOOK = "notebooks/milestone2/CSE480_M2_Final_Test_Evaluation.ipynb"
EXCLUDED = {"bundle_inventory.json", "SHA256SUMS.txt", "notebooks/milestone2/CSE480_M2_Instance_Segmentation.ipynb"}
NEW_FILES = (
    NOTEBOOK, REGISTRATION_PATH,
    *(f"src/milestone2/{name}.py" for name in (
        "final_test_registry", "final_test_metrics", "final_test_gate", "final_test_passes", "final_test_runner",
        "final_test_tables", "build_final_test_bundle")),
    *(f"tests/milestone2/{name}.py" for name in (
        "final_synthetic", "test_final_gate", "test_final_metrics", "test_final_tables")),
    # Sealed VAL summaries and Milestone 1 results read by the registration and the tables.
    "results/milestone2/classification/comparison/comparison.csv",
    "results/milestone2/classification/comparison/completion.json",
    *(f"results/milestone2/classification/{trial}/completion.json"
      for trial in ("resnet50-lr1e-4", "vit-b16-lr1e-4", "efficientnet-b0-lr3e-4")),
    *(f"results/milestone2/classification_search/{name}" for name in ("chosen_setting.json", "search_trials.csv",
                                                                       "completion.json")),
    *(f"results/milestone2/semantic_segmentation_search/{name}" for name in (
        "chosen_setting.json", "segmentation_trials.csv", "completion.json")),
    *(f"results/milestone2/instance_segmentation_search/{name}" for name in (
        "chosen_setting.json", "instance_trials.csv", "completion.json")),
    "results/milestone1_supplementary_test_v3/table_1_3_selected_knn_test.csv",
    "features/vit_extraction_times.json",
)


def build_bundle(root, output):
    """Write a new ZIP. An existing file is never replaced (the ZIP is opened with mode "x")."""
    root, output = Path(root).resolve(), Path(output).absolute()
    if output.resolve().parent != root / "results/milestone2" or output.suffix != ".zip":
        raise ValueError("Choose a new ZIP in results/milestone2")
    if load_registration(root) != build_registration(root):  # The registration must verify before packaging.
        raise ValueError("The registration differs from the saved VAL results")
    if sha256_file(root / PRIOR) != PRIOR_SHA256:
        raise ValueError("The verified instance segmentation source release differs")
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()
    print(json.dumps(build_bundle(arguments.root, arguments.output or arguments.root / OUTPUT), indent=2))
