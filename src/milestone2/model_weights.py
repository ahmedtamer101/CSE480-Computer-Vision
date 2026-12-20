"""Acquire official TorchVision checkpoints separately from model construction."""

from dataclasses import asdict, dataclass
from hashlib import file_digest
import os
from pathlib import Path
import re
from ssl import create_default_context
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener

from .files import copy_new, read_json, regular_file, write_json


_DOWNLOAD_ORIGINS = (
    "https://download.pytorch.org",
    "https://download-r2.pytorch.org",
)


def _validate_download_url(url, path):
    allowed = {f"{origin}{port}{path}" for origin in _DOWNLOAD_ORIGINS for port in ("", ":443")}
    if url not in allowed:
        raise ValueError("Checkpoint URL must use an approved HTTPS host and the original path")


class _CheckpointRedirectHandler(HTTPRedirectHandler):
    def __init__(self, path):
        self.path = path

    def http_error_302(self, req, fp, code, msg, headers):
        location = headers.get("location", headers.get("uri"))
        if location is not None:
            # Check the raw Location before urllib normalizes it, including empty query delimiters.
            if location.startswith("//"):
                location = "https:" + location
            elif location == self.path:
                location = req.full_url
            try:
                _validate_download_url(location, self.path)
            except ValueError:
                fp.close()
                raise
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


@dataclass(frozen=True)
class WeightSource:
    architecture: str
    enum: str
    url: str

    @property
    def filename(self):
        return self.url.rsplit("/", 1)[1]

    @property
    def digest_prefix(self):
        match = re.fullmatch(r"[A-Za-z0-9_-]+-([0-9a-f]{8})\.pth", self.filename)
        if not match:
            raise ValueError("Expected a TorchVision URL with a checkpoint hash prefix")
        _validate_download_url(self.url, f"/models/{self.filename}")
        return match[1]


@dataclass(frozen=True)
class VerifiedWeight:
    source: WeightSource
    size_bytes: int
    sha256: str
    path: Path
    resolved_url: str | None = None

    def identity(self):
        return {**asdict(self.source), "size_bytes": self.size_bytes, "sha256": self.sha256}

    def provenance(self):
        identity = self.identity()
        if self.resolved_url is not None:
            identity["resolved_url"] = self.resolved_url
        return identity


def _measure(stream, source):
    size = os.fstat(stream.fileno()).st_size
    digest = file_digest(stream, "sha256").hexdigest()
    if size <= 0 or not digest.startswith(source.digest_prefix):
        raise ValueError(f"Weight bytes fail the TorchVision hash check for {source.enum}")
    return size, digest


def _checked_file(path, source):
    if path.resolve() != path or not regular_file(path):
        raise ValueError(f"Missing or unsafe pretrained checkpoint: {path}")
    with path.open("rb") as stream:
        return _measure(stream, source)


def cached_weight(cache, source):
    entry = Path(cache).absolute() / source.filename
    path = entry / source.filename
    marker = entry / "provenance.json"
    if not regular_file(marker) or marker.resolve() != marker:
        raise ValueError(f"Missing or incomplete verified weight cache entry: {entry}")
    size, digest = _checked_file(path, source)
    record = read_json(marker)
    if not isinstance(record, dict) or type(record.get("schema")) is not int or record["schema"] not in (1, 2):
        raise ValueError(f"Invalid weight cache provenance schema: {entry}")
    resolved_url = None
    if record["schema"] == 2:
        resolved_url = record.get("resolved_url")
        if not isinstance(resolved_url, str):
            raise ValueError(f"Missing resolved URL in weight cache provenance: {entry}")
        _validate_download_url(resolved_url, f"/models/{source.filename}")
    weight = VerifiedWeight(source, size, digest, path, resolved_url)
    if record != {"schema": record["schema"], "acquired_from": "official HTTPS", **weight.provenance()}:
        raise ValueError(f"Verified weight cache fingerprint differs: {entry}")
    return weight


def acquire_weight(cache, staging, source, *, allow_download=False):
    """Reuse a verified entry, or fetch an absent entry with explicit user authorization."""
    cache, staging = Path(cache).absolute(), Path(staging).absolute()
    entry = cache / source.filename
    if entry.exists() or entry.is_symlink():
        return cached_weight(cache, source)
    if allow_download is not True:
        raise ValueError(f"No verified cached weight for {source.enum}. Run the weight acquisition cell.")
    source.digest_prefix
    if cache.resolve() != cache or staging.resolve() != staging:
        raise ValueError("Use direct cache and local staging directories")
    checkpoint_path = f"/models/{source.filename}"
    opener = build_opener(_CheckpointRedirectHandler(checkpoint_path),
                          HTTPSHandler(context=create_default_context()))
    with TemporaryDirectory(dir=staging, prefix="checkpoint-acquisition-") as work:
        candidate = Path(work) / source.filename
        with opener.open(source.url, timeout=120) as response:
            resolved_url = response.geturl()
            _validate_download_url(resolved_url, checkpoint_path)
            with candidate.open("xb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
        size, digest = _checked_file(candidate, source)
        cache.mkdir(parents=True, exist_ok=True)
        entry.mkdir()
        target = entry / source.filename
        copy_new(candidate, target)
        if _checked_file(target, source) != (size, digest):
            raise ValueError(f"Drive readback differs for {source.enum}")
        weight = VerifiedWeight(source, size, digest, target, resolved_url)
        write_json(entry / "provenance.json", {"schema": 2, "acquired_from": "official HTTPS", **weight.provenance()})
    return cached_weight(cache, source)


def stage_weight(cache, staging, source):
    weight = cached_weight(cache, source)
    path = Path(staging).absolute() / source.filename
    copy_new(weight.path, path)
    if _checked_file(path, source) != (weight.size_bytes, weight.sha256):
        raise ValueError(f"Runtime-local weight readback differs for {source.enum}")
    return VerifiedWeight(source, weight.size_bytes, weight.sha256, path, weight.resolved_url)


def load_weight(weight, source):
    import torch

    if not isinstance(weight, VerifiedWeight) or weight.source != source:
        raise ValueError(f"Explicitly verified pretrained weights required for {source.enum}")
    if weight.path.resolve() != weight.path or not regular_file(weight.path):
        raise ValueError(f"Missing or unsafe pretrained checkpoint: {weight.path}")
    with weight.path.open("rb") as stream:
        if _measure(stream, source) != (weight.size_bytes, weight.sha256):
            raise ValueError(f"Pretrained checkpoint changed before loading: {source.enum}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)
