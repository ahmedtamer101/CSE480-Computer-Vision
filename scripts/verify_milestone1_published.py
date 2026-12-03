"""Run the original read-only evidence verifiers with their authenticated source."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from milestone1_revision_common import ROOT, digest, read_json


REVISED_SOURCES = {"src/cse480/color.py", "src/cse480/knn.py"}


def verify(annotations):
    manifest = Path("docs/milestone1_original_artifact_sha256.json")
    original = read_json(ROOT / manifest)
    sources = ROOT / "docs/milestone1_locked_sources"
    for name in REVISED_SOURCES:
        if digest(sources / name) != original[name]:
            raise ValueError(f"Historical source checksum mismatch: {name}")
        print(f"{name}: published {original[name]}, current {digest(ROOT / name)}", flush=True)

    # Keep the two frozen programs unmodified, including their path and hash
    # checks. Both are invoked in read-only mode against the published data.
    with TemporaryDirectory(prefix=".m1-verify-", dir=ROOT.parent) as temporary:
        snapshot = Path(temporary)
        paths = {manifest, *(Path(name) for name in original)}
        for directory in ("scripts", "src", "features", "results", "splits", "models"):
            paths.update(p.relative_to(ROOT) for p in (ROOT / directory).rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts)
        for path in paths:
            source = (sources if path.as_posix() in REVISED_SOURCES else ROOT) / path
            target = snapshot / path
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        for script in ("verify_milestone1_revision.py", "verify_milestone1_supplementary_results.py"):
            subprocess.run([sys.executable, "-B", str(snapshot / "scripts" / script),
                            "--annotations", str(annotations.resolve())], cwd=snapshot, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    verify(parser.parse_args().annotations)
