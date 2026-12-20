"""Verify Oxford archives and materialize an integrity-checked runtime cache."""

import hashlib
import re
import tarfile

from .files import copy_new, read_json, regular_file, sha256_file, write_json


CACHE_SCHEMA = 1
REQUIRED_DIRECTORIES = ("images", "annotations", "annotations/trimaps")
REQUIRED_FILES = ("annotations/README", "annotations/trainval.txt", "annotations/test.txt")


def verify_archive(path, spec):
    result = {
        "path": str(path), "expected_size": spec["size"],
        "expected_sha256": spec["sha256"], "size": None, "sha256": None,
        "status": "FAILED",
    }
    try:
        if not regular_file(path):
            raise ValueError("Expected an existing, regular archive file")
        result["size"] = path.stat().st_size
        result["sha256"] = sha256_file(path)
        if (result["size"], result["sha256"]) != (spec["size"], spec["sha256"]):
            raise ValueError("Archive size or SHA-256 differs from the locked values")
    except (OSError, ValueError) as error:
        result["error"] = str(error)
    else:
        result["status"] = "PASS"
    return result


def verify_archives(directory, specs):
    return {name: verify_archive(directory / name, spec) for name, spec in specs.items()}


def compare_archive_members(archive_path, expected_root, dataset, paths):
    """Compare selected files with their members in an already verified archive."""
    reports = {path: {"status": "MISSING_ARCHIVE_MEMBER"} for path in sorted(paths)}
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if member.isdir() and member.name.rstrip("/") == ".":
                continue
            relative = _member_path(member, expected_root)
            if relative not in reports:
                continue
            if not member.isfile() or reports[relative]["status"] != "MISSING_ARCHIVE_MEMBER":
                raise ValueError(f"Expected exactly one regular archive member: {relative}")
            digest = hashlib.sha256()
            with archive.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            target = dataset / relative
            cached_sha256 = sha256_file(target) if regular_file(target) else None
            cached_size = target.stat().st_size if cached_sha256 is not None else None
            archive_sha256 = digest.hexdigest()
            reports[relative] = {
                "status": "PASS" if (cached_size, cached_sha256) == (member.size, archive_sha256) else "BLOCKED",
                "archive_sha256": archive_sha256, "archive_size": member.size,
                "cached_sha256": cached_sha256, "cached_size": cached_size,
            }
    return reports


def _member_path(member, expected_root):
    name = member.name
    if name.startswith(("/", "\\")) or "\\" in name:
        raise ValueError(f"Unsafe tar member path: {name!r}")
    while name.startswith("./"):
        name = name[2:]
    parts = name.rstrip("/").split("/")
    if (
        not parts[0] or parts[0] != expected_root
        or any(
            part in ("", ".", "..") or part.endswith((".", " "))
            or re.search(r'[<>:"|?*\x00-\x1f]', part)
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]", part.split(".")[0], re.I)
            for part in parts
        )
    ):
        raise ValueError(f"Unsafe or unexpected tar member path: {member.name!r}")
    return "/".join(parts)


def inspect_tar(archive, expected_root):
    """Inspect the entire tar before creating any of its files."""
    members = {}
    implied_directories = set()
    for member in archive:
        if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE):
            raise ValueError(f"Unsupported tar member type: {member.name!r} ({member.type!r})")
        if member.isdir() and member.name.rstrip("/") in (".", "./") and member.size == 0:
            continue
        relative = _member_path(member, expected_root)
        if member.size < 0 or (member.isdir() and member.size != 0):
            raise ValueError(f"Invalid tar member size: {member.name!r}")
        if not member.isdir() and (relative == expected_root or relative in implied_directories):
            raise ValueError(f"Tar member conflicts with a directory: {relative}")
        previous = members.get(relative)
        if previous is not None and not (previous.isdir() and member.isdir()):
            raise ValueError(f"Conflicting duplicate tar member: {relative}")
        parts = relative.split("/")
        for index in range(1, len(parts)):
            parent = "/".join(parts[:index])
            previous = members.get(parent)
            if previous is not None and not previous.isdir():
                raise ValueError(f"Tar member has a file as parent: {relative}")
            implied_directories.add(parent)
        members[relative] = member
    if expected_root not in members and expected_root not in implied_directories:
        raise ValueError(f"Tar archive lacks the expected root: {expected_root}")
    return members, implied_directories


def extract_tar(path, staging, expected_root):
    """Extract regular files and directories into a fresh archive subtree."""
    if staging.is_symlink() or not staging.is_dir():
        raise ValueError(f"Expected a dedicated staging directory: {staging}")
    with tarfile.open(path, "r:gz") as archive:
        members, directories = inspect_tar(archive, expected_root)
        directories.update(relative for relative, member in members.items() if member.isdir())
        for relative in sorted(directories, key=lambda name: (name.count("/"), name)):
            (staging / relative).mkdir()
        inventory = []
        for relative, member in members.items():
            if member.isdir():
                continue
            destination = staging / relative
            digest = hashlib.sha256()
            written = 0
            with archive.extractfile(member) as reader, destination.open("xb") as writer:
                for block in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(block)
                    digest.update(block)
                    written += len(block)
            if written != member.size:
                raise ValueError(f"Tar member byte count differs after extraction: {relative}")
            inventory.append({"path": relative, "size": written, "sha256": digest.hexdigest()})
    return {"directories": sorted(directories), "files": sorted(inventory, key=lambda row: row["path"])}


def _walk_tree(directory):
    directories, files = [], []
    pending = [directory]
    while pending:
        for child in pending.pop().iterdir():
            relative = child.relative_to(directory).as_posix()
            if child.is_symlink() or (hasattr(child, "is_junction") and child.is_junction()):
                raise ValueError(f"Unexpected link in cache: {relative}")
            if child.is_dir():
                directories.append(relative)
                pending.append(child)
            elif child.is_file():
                files.append(child)
            else:
                raise ValueError(f"Unexpected special file in cache: {relative}")
    return sorted(directories), sorted(files, key=lambda path: path.relative_to(directory).as_posix())


def _validate_tree(dataset, inventory, *, check_hashes):
    if dataset.is_symlink() or not dataset.is_dir():
        raise ValueError("Missing or unsafe extracted dataset directory")
    directories, files = _walk_tree(dataset)
    paths = [path.relative_to(dataset).as_posix() for path in files]
    if not set(REQUIRED_DIRECTORIES).issubset(directories) or not set(REQUIRED_FILES).issubset(paths):
        raise ValueError("Missing one or more required Oxford directories or annotation files")
    if directories != inventory["directories"] or paths != [row["path"] for row in inventory["files"]]:
        raise ValueError("Extracted cache paths differ from the inventory")
    for path, row in zip(files, inventory["files"]):
        if path.stat().st_size != row["size"] or (check_hashes and sha256_file(path) != row["sha256"]):
            raise ValueError(f"Extracted cache bytes differ from the inventory: {row['path']}")


def _cache_result(root, marker, inventory, status):
    return {
        "status": status, "root": str(root), "dataset": str(root / "extracted"),
        "inventory_sha256": marker["inventory_sha256"], "archives": marker["local_archives"],
        "directory_count": len(inventory["directories"]), "file_count": len(inventory["files"]),
        "directories": inventory["directories"],
    }


def inspect_cache(root, specs):
    """Return ABSENT, INCOMPLETE, INVALID, or VERIFIED without changing the cache."""
    if not root.exists() and not root.is_symlink():
        return {"status": "ABSENT", "root": str(root)}
    try:
        if root.is_symlink() or not root.is_dir() or (hasattr(root, "is_junction") and root.is_junction()):
            raise ValueError("Cache root must be a real directory")
        completion = root / "complete.json"
        if not completion.exists() and not completion.is_symlink():
            return {"status": "INCOMPLETE", "root": str(root), "error": "Missing complete.json"}
        inventory_path = root / "inventory.json"
        if not regular_file(completion) or not regular_file(inventory_path):
            raise ValueError("Missing or unsafe cache completion metadata")
        marker = read_json(completion)
        if marker["schema"] != CACHE_SCHEMA or marker["archive_specs"] != specs:
            raise ValueError("Cache archive fingerprint or schema differs from this configuration")
        if sha256_file(inventory_path) != marker["inventory_sha256"]:
            raise ValueError("Cache inventory fingerprint differs from the completion record")
        local_dir = root / "archives"
        if local_dir.is_symlink() or not local_dir.is_dir():
            raise ValueError("Missing or unsafe local archive directory")
        local = verify_archives(local_dir, specs)
        if any(row["status"] != "PASS" for row in local.values()):
            raise ValueError(f"Cached archive verification failed: {local}")
        inventory = read_json(inventory_path)
        _validate_tree(root / "extracted", inventory, check_hashes=True)
        marker["local_archives"] = local
        return _cache_result(root, marker, inventory, "VERIFIED")
    except (KeyError, TypeError, ValueError, OSError) as error:
        return {"status": "INVALID", "root": str(root), "error": str(error)}


def prepare_cache(root, archive_directory, specs, verified_archives):
    """Copy verified sources, or reuse a verified cache. Preserve incomplete work."""
    for name, spec in specs.items():
        result = verified_archives[name]
        if (
            result["status"] != "PASS"
            or result["path"] != str(archive_directory / name)
            or (result["size"], result["sha256"]) != (spec["size"], spec["sha256"])
        ):
            raise ValueError(f"Archive verification must pass before cache preparation: {name}")
    state = inspect_cache(root, specs)
    if state["status"] == "VERIFIED":
        return state
    if state["status"] != "ABSENT":
        raise ValueError(f"{state}. Choose a fresh runtime cache path and preserve this directory.")
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    write_json(root / "started.json", {"schema": CACHE_SCHEMA, "archive_specs": specs})
    local_dir = root / "archives"
    local_dir.mkdir()
    for name in specs:
        copy_new(archive_directory / name, local_dir / name)
    local = verify_archives(local_dir, specs)
    if any(row["status"] != "PASS" for row in local.values()):
        raise ValueError(f"Copied archive verification failed: {local}")
    return {"status": "STAGED", "root": str(root), "archives": local}


def complete_cache(root, specs, prepared):
    """Extract in the private cache directory and create its completion record last."""
    if prepared["root"] != str(root):
        raise ValueError("Prepared cache path differs from the requested path")
    if prepared["status"] == "VERIFIED":
        return prepared
    if prepared["status"] != "STAGED":
        raise ValueError("Expected staged or verified cache preparation")
    dataset = root / "extracted"
    dataset.mkdir()
    directories, files = [], []
    for name, spec in specs.items():
        extracted = extract_tar(root / "archives" / name, dataset, spec["root"])
        directories.extend(extracted["directories"])
        files.extend(extracted["files"])
    inventory = {"directories": sorted(directories), "files": sorted(files, key=lambda row: row["path"])}
    _validate_tree(dataset, inventory, check_hashes=False)
    inventory_path = root / "inventory.json"
    write_json(inventory_path, inventory)
    marker = {
        "schema": CACHE_SCHEMA, "archive_specs": specs, "inventory_sha256": sha256_file(inventory_path),
        "local_archives": prepared["archives"],
    }
    write_json(root / "complete.json", marker)
    return _cache_result(root, marker, inventory, "BUILT")
