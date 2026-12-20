"""PyTorch datasets and DataLoaders for the verified classification splits."""

from enum import Enum
from hashlib import sha256
from io import BytesIO
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .audit import decode_rgb, expected_path
from .classification_config import LoaderSettings
from .classification_provenance import VerifiedClassificationData
from .files import regular_file


class TestAccess(Enum):
    FINAL_EVALUATION = "final_evaluation"


class ClassificationImageError(RuntimeError):
    """A verified record could not be loaded, decoded or transformed."""


def _build_transform(split, config):
    size = config["crop_size"]
    resize_options = {"interpolation": transforms.InterpolationMode[config["interpolation"].upper()],
                      "antialias": config["antialias"]}
    if split == "train":
        train = config["train"]
        sequence = [
            transforms.RandomResizedCrop(size, scale=tuple(train["scale"]), ratio=tuple(train["ratio"]),
                                         **resize_options),
            transforms.RandomHorizontalFlip(p=train["horizontal_flip_probability"]),
            transforms.ColorJitter(**train["color_jitter"]),
        ]
    else:
        sequence = [transforms.Resize(config["evaluation"]["resize_shorter_side"], **resize_options),
                    transforms.CenterCrop(size)]
    return transforms.Compose([
        *sequence, transforms.PILToTensor(), transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(config["mean"], config["std"]),
    ])


class OxfordPetClassificationDataset(Dataset):
    """Return (RGB float32 tensor, scalar int64 label) in historical matrix order."""

    def __init__(self, verified_data, split, preprocessing, *, test_access=None):
        if split == "test" and test_access is not TestAccess.FINAL_EVALUATION:
            raise PermissionError("TEST image access requires explicit final-evaluation authorization")
        if not isinstance(verified_data, VerifiedClassificationData):
            raise TypeError("Classification requires verified sample records and cache identity")
        self._split = split
        self._root = verified_data.dataset_root
        self._class_names = verified_data.class_names
        self._records = verified_data.records(split)
        if any(not 0 <= sample.class_id < len(self._class_names) for sample in self._records):
            raise ValueError(f"Out-of-bounds breed label in {split} records")
        self._transform = _build_transform(split, preprocessing)

    @property
    def split(self):
        return self._split

    @property
    def class_names(self):
        return self._class_names

    def __len__(self):
        return len(self._records)

    def metadata(self, index):
        """Return the immutable image ID, matrix row, class and file identity."""
        return self._records[index]

    def __getitem__(self, index):
        sample = self.metadata(index)
        path = self._root / expected_path("image", sample.image_id)
        details = {}
        try:
            if path.resolve() != path or not regular_file(path):
                raise FileNotFoundError(f"Missing or unsafe classification image: {path}")
            payload = path.read_bytes()
            if sha256(payload).hexdigest() != sample.image_sha256:
                raise ValueError("Image SHA-256 differs from the verified cache inventory")
            with decode_rgb(BytesIO(payload), details) as rgb:
                if details["format"] != sample.image_format:
                    raise ValueError(f"Expected {sample.image_format} content, got {details['format']}")
                tensor = self._transform(rgb)
        except (OSError, ValueError, SyntaxError, RuntimeError, Image.DecompressionBombError) as error:
            raise ClassificationImageError(
                f"{sample.split} matrix row {sample.matrix_row}, {sample.image_id}: {error}"
            ) from error
        return tensor, torch.tensor(sample.class_id, dtype=torch.int64, device="cpu")


def _seed_worker(worker_id):
    # PyTorch seeds each worker's torch generator before calling this function.
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(seed % (2**32))


def make_classification_loader(dataset, **options):
    """Return a loader and its effective settings, with a private sampler generator."""
    if not isinstance(dataset, OxfordPetClassificationDataset):
        raise TypeError("Expected an OxfordPetClassificationDataset")
    settings = LoaderSettings.for_split(dataset.split, **options)
    generator = torch.Generator(device="cpu").manual_seed(settings.seed)
    loader = DataLoader(
        dataset, batch_size=settings.batch_size, num_workers=settings.num_workers,
        shuffle=settings.shuffle, pin_memory=settings.pin_memory, persistent_workers=settings.persistent_workers,
        drop_last=settings.drop_last, generator=generator, worker_init_fn=_seed_worker,
    )
    return loader, settings
