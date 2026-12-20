"""Read-only fingerprints and exclusive file creation."""

import hashlib
import json
from pathlib import Path
import shutil


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def regular_file(path):
    return not path.is_symlink() and path.is_file()


def copy_new(source, destination):
    with source.open("rb") as reader, destination.open("xb") as writer:
        shutil.copyfileobj(reader, writer, length=1024 * 1024)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def inside(path, boundary):
    """Require a strict descendant after resolving symlinks and junctions."""
    boundary = Path(boundary).resolve()
    path = Path(path).resolve()
    if path == boundary or not path.is_relative_to(boundary):
        raise ValueError(f"Expected a path inside {boundary}: {path}")
    return path
