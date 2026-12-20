"""Validate the common preprocessing protocol and DataLoader options."""

from dataclasses import dataclass
import math
from pathlib import Path

from .files import read_json
from .splits import SPLIT_NAMESPACES


PREPROCESSING_PATH = "configs/milestone2/classification_preprocessing_v1.json"
ARCHITECTURES = ("ResNet-50", "ViT-B/16", "EfficientNet-B0")


def _numeric_vector(values, size):
    return (isinstance(values, list) and len(values) == size and
            all(type(value) in (int, float) and math.isfinite(value) for value in values))


def load_preprocessing(source):
    """Load the versioned plain-JSON proposal from a verified source workspace."""
    config = read_json(Path(source) / PREPROCESSING_PATH)
    if (config.get("schema") != 1 or config.get("protocol") != "cse480-oxford-pet-classification" or
            config.get("version") != "1.0.0" or config.get("architectures") != list(ARCHITECTURES) or
            config.get("crop_size") != 224 or config.get("interpolation") != "bilinear" or
            config.get("antialias") is not True):
        raise ValueError("Unsupported classification preprocessing protocol")
    train = config["train"]
    scale, ratio = train["scale"], train["ratio"]
    flip, jitter = train["horizontal_flip_probability"], train["color_jitter"]
    resize, mean, std = config["evaluation"]["resize_shorter_side"], config["mean"], config["std"]
    if (not _numeric_vector(scale, 2) or not 0 < scale[0] <= scale[1] <= 1 or
            not _numeric_vector(ratio, 2) or not 0 < ratio[0] <= ratio[1] or
            not _numeric_vector([flip], 1) or not 0 <= flip <= 1 or
            set(jitter) != {"brightness", "contrast", "saturation"} or
            not _numeric_vector(list(jitter.values()), 3) or any(not 0 <= value <= 1 for value in jitter.values()) or
            type(resize) is not int or resize < config["crop_size"] or
            not _numeric_vector(mean, 3) or any(not 0 <= value <= 1 for value in mean) or
            not _numeric_vector(std, 3) or any(not 0 < value <= 1 for value in std)):
        raise ValueError("Invalid classification preprocessing parameters")
    return config


@dataclass(frozen=True, slots=True)
class LoaderSettings:
    batch_size: int = 16
    num_workers: int = 0
    shuffle: bool = False
    pin_memory: bool = False
    persistent_workers: bool = False
    seed: int = 42
    drop_last: bool = False

    def __post_init__(self):
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if any(type(value) is not bool for value in (
            self.shuffle, self.pin_memory, self.persistent_workers, self.drop_last,
        )):
            raise ValueError("Loader flags must be booleans")
        if self.persistent_workers and self.num_workers == 0:
            raise ValueError("persistent_workers requires num_workers greater than zero")

    @classmethod
    def for_split(cls, split, *, shuffle=None, **options):
        if split not in SPLIT_NAMESPACES:
            raise ValueError(f"Unknown classification split: {split!r}")
        settings = cls(shuffle=(split == "train" if shuffle is None else shuffle), **options)
        if split != "train" and (settings.shuffle or settings.drop_last):
            raise ValueError("VAL and TEST require historical order and complete batches")
        return settings
