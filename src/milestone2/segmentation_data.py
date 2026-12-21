"""Paired images and trimap masks for semantic segmentation, for TRAIN and VAL only.

Every sample goes through the same steps:
1. Read the image and the mask bytes and compare their SHA-256 with the verified dataset inventory.
2. Decode the image as RGB (four images are PNG files stored under .jpg names; their format was
   reviewed in the dataset audit and is checked again here) and the mask as raw values 1, 2, 3.
3. Map the raw values 1, 2, 3 to the labels 0 (pet), 1 (background), 2 (border).
4. Resize the image to 256 x 256 with bilinear interpolation and the mask with nearest-neighbour
   interpolation, so no new label value can appear in the mask.
5. TRAIN only: flip image and mask together with probability 0.5, then jitter the image colours.
6. Normalise the image with the ImageNet mean and standard deviation.

TEST is rejected by construction: the verified data object has no TEST field and the dataset
refuses any split other than TRAIN and VAL.
"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from .audit import decode_rgb, expected_path
from .classification_provenance import AUDIT_RUN_ID, POLICY_SHA256, open_classification_data
from .files import read_json, regular_file, sha256_file
from .resolution import CONFIG_PATH as DATASET_CONFIG, EMPTY_CODE, load_policy, verify_resolution
from .segmentation_config import CLASS_NAMES, RAW_TO_LABEL
from .training_config import fingerprint


SPLITS = ("train", "val")
LABELS = frozenset(range(len(CLASS_NAMES)))  # {0, 1, 2}


class SegmentationImageError(RuntimeError):
    """A verified image or mask could not be read, decoded or transformed."""


@dataclass(frozen=True, slots=True)
class SegmentationSample:
    """One image and its trimap, with the fingerprints of both files."""

    split: str
    matrix_row: int
    image_id: str
    image_format: str
    image_sha256: str
    mask_sha256: str


@dataclass(frozen=True)
class VerifiedSegmentationData:
    """The eligible TRAIN and VAL samples. There is deliberately no TEST field."""

    dataset_root: Path
    train: tuple
    val: tuple
    excluded: tuple  # (split, matrix_row, image_id) of the removed all-background masks

    def records(self, split):
        if split not in SPLITS:
            raise PermissionError("Semantic segmentation uses TRAIN and VAL only. TEST is locked.")
        return getattr(self, split)


# ---- Labels and transforms -----------------------------------------------------------------------

def map_trimap(raw):
    """Map raw trimap values 1, 2, 3 to labels 0, 1, 2. Any other value raises ValueError."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.dtype.kind not in "iu":
        raise ValueError(f"Expected a 2-D integer trimap, got shape {raw.shape} and dtype {raw.dtype}")
    found = {int(value) for value in np.unique(raw)}
    if not found <= set(RAW_TO_LABEL):
        raise ValueError(f"Unexpected trimap values {sorted(found - set(RAW_TO_LABEL))}; only 1, 2 and 3 are allowed")
    labels = np.zeros(raw.shape, dtype=np.uint8)
    for raw_value, label in RAW_TO_LABEL.items():
        labels[raw == raw_value] = label
    return labels


def check_labels(mask):
    """Require an int64 mask whose values are a subset of {0, 1, 2}."""
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.int64 or mask.ndim != 2:
        raise ValueError("Expected a 2-D int64 label mask")
    found = set(torch.unique(mask).tolist())
    if not found <= LABELS:
        raise ValueError(f"Mask labels {sorted(found)} are not a subset of {{0, 1, 2}}")
    return mask


class PairedTransform:
    """Resize, augment (TRAIN only) and normalise one image together with its label mask."""

    def __init__(self, config, *, train):
        settings = config["preprocessing"]
        self.size = list(settings["size"])
        self.train = train
        self.mean, self.std = settings["mean"], settings["std"]
        augmentation = config["augmentation"]["train"]
        self.flip_probability = augmentation["horizontal_flip_probability"]
        self.jitter = transforms.ColorJitter(**augmentation["color_jitter"])

    def __call__(self, image, labels):
        """image: PIL RGB image. labels: uint8 array with values 0, 1, 2 and the same size as the image."""
        if labels.dtype != np.uint8 or labels.shape != (image.height, image.width):
            raise ValueError("Image and mask sizes differ, or the mask is not uint8")
        mask = Image.fromarray(labels)  # A 2-D uint8 array becomes a single-channel ("L") image.
        image = TF.resize(image, self.size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)
        mask = TF.resize(mask, self.size, interpolation=transforms.InterpolationMode.NEAREST)
        if self.train:
            # One random draw decides the flip for both, so the mask stays aligned with the image.
            if torch.rand(1).item() < self.flip_probability:
                image, mask = TF.hflip(image), TF.hflip(mask)
            image = self.jitter(image)  # Colour changes only: the mask is not touched.
        tensor = TF.normalize(TF.to_tensor(image), self.mean, self.std)
        target = check_labels(torch.from_numpy(np.array(mask, dtype=np.int64)))
        return tensor, target


# ---- Dataset ----------------------------------------------------------------------------------------

class SemanticSegmentationDataset(Dataset):
    """Return (image float32 [3, 256, 256], mask int64 [256, 256], image_id) for TRAIN or VAL."""

    def __init__(self, verified, split, config):
        if split not in SPLITS:
            raise PermissionError("Semantic segmentation uses TRAIN and VAL only. TEST is locked.")
        if not isinstance(verified, VerifiedSegmentationData):
            raise TypeError("Semantic segmentation requires VerifiedSegmentationData")
        self._split = split
        self._root = Path(verified.dataset_root)
        self._records = verified.records(split)
        if not self._records or any(sample.split != split for sample in self._records):
            raise ValueError(f"Every {split} record must belong to {split}")
        ids = [sample.image_id for sample in self._records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{split} contains repeated image IDs")
        self.ids = frozenset(ids)
        self.transform = PairedTransform(config, train=split == "train")

    @property
    def split(self):
        return self._split

    def __len__(self):
        return len(self._records)

    def metadata(self, index):
        return self._records[index]

    def _read(self, kind, sample, expected_sha256):
        path = self._root / expected_path(kind, sample.image_id)
        if path.resolve() != path.absolute() or not regular_file(path):
            raise FileNotFoundError(f"Missing or unsafe {kind}: {path}")
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected_sha256:
            raise ValueError(f"The {kind} SHA-256 differs from the verified inventory")
        return payload

    def load_pair(self, index):
        """Decoded RGB image and mapped labels at their original size (no resizing, no augmentation)."""
        sample = self.metadata(index)
        try:
            details = {}
            with decode_rgb(BytesIO(self._read("image", sample, sample.image_sha256)), details) as rgb:
                if details["format"] != sample.image_format:
                    raise ValueError(f"Expected {sample.image_format} content, got {details['format']}")
                image = rgb.copy()
            with Image.open(BytesIO(self._read("mask", sample, sample.mask_sha256))) as opened:
                if opened.format != "PNG":
                    raise ValueError(f"Expected a PNG trimap, got {opened.format}")
                raw = np.array(opened)
            if raw.dtype != np.uint8 or raw.shape != (image.height, image.width):
                raise ValueError(f"Trimap shape {raw.shape} or dtype {raw.dtype} does not match the image")
            return image, map_trimap(raw)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            raise SegmentationImageError(f"{sample.split} row {sample.matrix_row}, {sample.image_id}: {error}") from error

    def __getitem__(self, index):
        image, labels = self.load_pair(index)
        image, mask = self.transform(image, labels)
        return image, mask, self.metadata(index).image_id


def make_loader(dataset, *, batch_size, seed):
    """TRAIN is shuffled by one private seeded generator; VAL keeps its order. One process, no workers."""
    if not isinstance(dataset, SemanticSegmentationDataset):
        raise TypeError("Expected a SemanticSegmentationDataset")
    return DataLoader(dataset, batch_size=batch_size, shuffle=dataset.split == "train",
                      generator=torch.Generator(device="cpu").manual_seed(seed),
                      num_workers=0, drop_last=False)


# ---- Verified records -------------------------------------------------------------------------------

def load_exclusions(source):
    """The all-background masks, read from the hash-checked resolution policy file (never from memory)."""
    source = Path(source)
    policy = load_policy(source, read_json(source / DATASET_CONFIG), POLICY_SHA256)
    return tuple((case["split"], case["matrix_row"], case["image_id"])
                 for case in policy["known_anomalies"] if case["code"] == EMPTY_CODE)


def select_eligible(samples, exclusions, mask_sha256):
    """Remove the excluded rows from TRAIN and VAL and attach the mask fingerprint to each kept row.

    samples: {"train": [...], "val": [...]} with split, matrix_row, image_id, image_format, image_sha256.
    exclusions: (split, matrix_row, image_id) entries. mask_sha256: image_id -> SHA-256 of its trimap.
    """
    excluded = {entry for entry in exclusions if entry[0] in SPLITS}
    kept, removed = {}, []
    for split in SPLITS:
        kept[split] = []
        for sample in samples[split]:
            key = (split, sample.matrix_row, sample.image_id)
            if key in excluded:
                removed.append(key)
                continue
            kept[split].append(SegmentationSample(split, sample.matrix_row, sample.image_id, sample.image_format,
                                                  sample.image_sha256, mask_sha256[sample.image_id]))
    if sorted(removed) != sorted(excluded):
        raise ValueError("An excluded mask is not part of the TRAIN or VAL split")
    return {split: tuple(rows) for split, rows in kept.items()}, tuple(removed)


def _sealed_file(audit_dir, completion, name):
    """Read one file of the sealed dataset audit after checking its SHA-256 against the seal."""
    path = audit_dir / name
    if sha256_file(path) != completion["files_sha256"][name]:
        raise ValueError(f"The sealed audit file changed: {name}")
    return path.read_text(encoding="utf-8")


def open_segmentation_data(source, project, cache_root, config):
    """Verify the dataset exactly as the classification trials did, then build TRAIN and VAL records.

    The shared check (open_classification_data) confirms the split files, the official lists and the
    image cache. It reads the stored list of all images, which includes TEST names, only to confirm
    that the splits are unchanged. Mask fingerprints and eligibility flags are read for TRAIN and VAL
    rows only. No TEST image or mask is opened.
    """
    source, project = Path(source), Path(project)
    audit_dir = project / f"dataset/audit/{AUDIT_RUN_ID}"
    verified, report = open_classification_data(source, audit_dir, cache_root,
                                                archive_directory=project / "dataset/archives")
    completion = verify_resolution(audit_dir)
    inventory = {row["path"]: row["sha256"] for row in json.loads(
        _sealed_file(audit_dir, completion, "archive_inventory.json"))["files"]}
    flags = {}
    for line in _sealed_file(audit_dir, completion, "eligibility.jsonl").splitlines():
        row = json.loads(line)
        if row["split"] in SPLITS:
            flags[(row["split"], row["matrix_row"], row["image_id"])] = row["semantic_supervision_available"]
    samples = {split: verified.records(split) for split in SPLITS}
    masks = {sample.image_id: inventory[expected_path("mask", sample.image_id)]
             for split in SPLITS for sample in samples[split]}
    exclusions = load_exclusions(source)
    kept, removed = select_eligible(samples, exclusions, masks)
    if {key for key, available in flags.items() if not available} != set(removed):
        raise ValueError("The sealed eligibility flags disagree with the exclusion list of the policy file")
    counts = {split: len(kept[split]) for split in SPLITS}
    expected = {split: config["data"]["expected_eligible"][split] for split in SPLITS}
    if counts != expected:
        raise ValueError(f"Eligible segmentation counts {counts} differ from the registered {expected}")
    data = VerifiedSegmentationData(Path(verified.dataset_root), kept["train"], kept["val"], removed)
    provenance = {
        "kind": "oxford-iiit-pet-trimaps",
        "audit_completion_sha256": report["completion_sha256"],
        "cache_inventory_sha256": report["cache_inventory_sha256"],
        "fixed_splits": report["splits"], "eligible_counts": counts,
        "excluded": [list(entry) for entry in removed],
        "excluded_counts_all_splits": {split: sum(entry[0] == split for entry in exclusions)
                                       for split in ("train", "val", "test")},
        "ordered_samples_sha256": {split: fingerprint([[s.image_id, s.image_sha256, s.mask_sha256] for s in kept[split]])
                                   for split in SPLITS},
        "historical_test_exposure": report["historical_test_exposure"],
    }
    provenance["dataset_sha256"] = fingerprint(provenance)
    return data, provenance
