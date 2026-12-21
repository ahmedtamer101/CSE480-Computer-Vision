"""Images and Mask R-CNN targets built from the trimaps, for TRAIN and VAL only.

Every sample goes through the same steps:
1. Read the image and the trimap bytes and compare their SHA-256 with the verified dataset inventory
   (the same checked records as the semantic segmentation task).
2. Decode the image as RGB and the trimap as raw values 1 (pet), 2 (background), 3 (border).
3. Build the target of the one pet instance:
     mask  = pixels whose raw value is 1. The border (3) is NOT merged into the mask.
     box   = tight box around the mask pixels: [x_min, y_min, x_max, y_max] with x_max = last pet
             column + 1 and y_max = last pet row + 1, so the box covers every pet pixel.
     label = 1 (pet). Mask R-CNN treats 0 as background.
4. TRAIN only: flip the image, the mask and the box together with probability 0.5.
5. Return the image as float32 in [0, 1] at its original size. Mask R-CNN normalises and resizes
   the image itself (and resizes the targets to match).

TEST is rejected by construction: the verified data object has no TEST field and the dataset
refuses any split other than TRAIN and VAL.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from .audit import decode_rgb, expected_path
from .classification_provenance import AUDIT_RUN_ID
from .files import regular_file
from .instance_config import PET_LABEL, RAW_PET_VALUE, RAW_VALUES
from .resolution import verify_resolution
from .segmentation_data import SPLITS, SegmentationImageError, VerifiedSegmentationData, _sealed_file, \
    open_segmentation_data
from .training_config import fingerprint


# ---- Targets ------------------------------------------------------------------------------------------

def pet_mask(raw):
    """Binary uint8 mask of the pet pixels (raw value 1). Values other than 1, 2, 3 raise ValueError."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.dtype.kind not in "iu":
        raise ValueError(f"Expected a 2-D integer trimap, got shape {raw.shape} and dtype {raw.dtype}")
    found = {int(value) for value in np.unique(raw)}
    if not found <= RAW_VALUES:
        raise ValueError(f"Unexpected trimap values {sorted(found - RAW_VALUES)}; only 1, 2 and 3 are allowed")
    return (raw == RAW_PET_VALUE).astype(np.uint8)


def mask_to_box(mask):
    """Tight box [x_min, y_min, x_max, y_max] of the nonzero pixels; x_max and y_max are one past the last pixel.

    Example: a mask whose pet pixels are rows 2..4 and columns 1..3 gives the box [1, 2, 4, 5]
    (width 3 and height 3, the size of the pet region). An empty mask raises ValueError.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("Expected a 2-D mask")
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("The mask has no pet pixel, so it has no instance and no box")
    return [float(columns.min()), float(rows.min()), float(columns.max() + 1), float(rows.max() + 1)]


def make_target(mask, image_id):
    """The Mask R-CNN target dictionary of one image with exactly one pet instance."""
    mask = np.asarray(mask, dtype=np.uint8)
    box = mask_to_box(mask)
    return {"boxes": torch.tensor([box], dtype=torch.float32),          # [1, 4]
            "labels": torch.tensor([PET_LABEL], dtype=torch.int64),      # [1]
            "masks": torch.from_numpy(mask.copy()).unsqueeze(0),         # [1, H, W] uint8
            "image_id": int(image_id),
            "area": torch.tensor([float(mask.sum())], dtype=torch.float32),
            "iscrowd": torch.zeros(1, dtype=torch.int64)}


def flip_horizontal(image, target):
    """Mirror the image, the masks and the boxes left to right. image: [3, H, W] tensor."""
    width = image.shape[-1]
    flipped = dict(target)
    flipped["masks"] = target["masks"].flip(-1)
    boxes = target["boxes"].clone()
    # A pixel column c moves to width - 1 - c, so the box edges x_min and x_max (one past the end) become
    # width - x_max and width - x_min.
    boxes[:, 0], boxes[:, 2] = width - target["boxes"][:, 2], width - target["boxes"][:, 0]
    flipped["boxes"] = boxes
    return image.flip(-1), flipped


class InstanceTransform:
    """TRAIN: random paired horizontal flip. VAL: nothing. Both convert the image to float32 in [0, 1]."""

    def __init__(self, config, *, train):
        self.train = train
        self.flip_probability = config["augmentation"]["train"]["horizontal_flip_probability"]

    def __call__(self, image, target):
        tensor = TF.to_tensor(image)  # [3, H, W], float32, values in [0, 1]
        if self.train and torch.rand(1).item() < self.flip_probability:  # One draw decides for all three.
            tensor, target = flip_horizontal(tensor, target)
        return tensor, target


# ---- Dataset ----------------------------------------------------------------------------------------

class InstanceSegmentationDataset(Dataset):
    """Return (image float32 [3, H, W], target dict) for TRAIN or VAL. The target's image_id is position + 1."""

    def __init__(self, verified, split, config):
        if split not in SPLITS:
            raise PermissionError("Instance segmentation uses TRAIN and VAL only. TEST is locked.")
        if not isinstance(verified, VerifiedSegmentationData):
            raise TypeError("Instance segmentation requires VerifiedSegmentationData")
        self._split = split
        self._root = Path(verified.dataset_root)
        self._records = verified.records(split)
        if not self._records or any(sample.split != split for sample in self._records):
            raise ValueError(f"Every {split} record must belong to {split}")
        names = [sample.image_id for sample in self._records]
        if len(set(names)) != len(names):
            raise ValueError(f"{split} contains repeated image IDs")
        self.ids = frozenset(names)
        self.transform = InstanceTransform(config, train=split == "train")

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
        """Decoded RGB image and binary pet mask at the original size (no augmentation)."""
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
            return image, pet_mask(raw)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            raise SegmentationImageError(f"{sample.split} row {sample.matrix_row}, {sample.image_id}: {error}") from error

    def __getitem__(self, index):
        image, mask = self.load_pair(index)
        try:
            target = make_target(mask, image_id=index + 1)
        except ValueError as error:
            sample = self.metadata(index)
            raise SegmentationImageError(f"{sample.split} row {sample.matrix_row}, {sample.image_id}: {error}") from error
        return self.transform(image, target)


def collate(batch):
    """Mask R-CNN takes lists, because the images have different sizes: (list of images, list of targets)."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def make_loader(dataset, *, batch_size, seed):
    """TRAIN is shuffled by one private seeded generator; VAL keeps its order. One process, no workers."""
    if not isinstance(dataset, InstanceSegmentationDataset):
        raise TypeError("Expected an InstanceSegmentationDataset")
    return DataLoader(dataset, batch_size=batch_size, shuffle=dataset.split == "train",
                      generator=torch.Generator(device="cpu").manual_seed(seed),
                      num_workers=0, drop_last=False, collate_fn=collate)


# ---- Verified records -------------------------------------------------------------------------------

def open_instance_data(source, project, cache_root, config):
    """Verify the dataset exactly as the semantic segmentation task does, then also check the instance flags.

    The semantic check removes the 14 all-background masks listed in the hash-checked policy file and
    compares them with the sealed semantic eligibility flags. Here the sealed instance eligibility
    flags of TRAIN and VAL must name exactly the same removed rows. No TEST image or mask is opened.
    """
    data, provenance = open_segmentation_data(source, project, cache_root, config)
    audit_dir = Path(project) / f"dataset/audit/{AUDIT_RUN_ID}"
    completion = verify_resolution(audit_dir)
    unavailable = set()
    for line in _sealed_file(audit_dir, completion, "eligibility.jsonl").splitlines():
        row = json.loads(line)
        if row["split"] in SPLITS and not row["instance_supervision_available"]:
            unavailable.add((row["split"], row["matrix_row"], row["image_id"]))
    if unavailable != set(data.excluded):
        raise ValueError("The sealed instance eligibility flags disagree with the exclusion list")
    instance = {key: value for key, value in provenance.items() if key != "dataset_sha256"}
    instance.update(kind="oxford-iiit-pet-instance-targets", instance_flags_match_exclusions=True,
                    semantic_dataset_sha256=provenance["dataset_sha256"])
    instance["dataset_sha256"] = fingerprint(instance)
    return data, instance
