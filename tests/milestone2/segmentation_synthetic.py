"""Synthetic images and trimaps for the segmentation tests. No real dataset file is read."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from milestone2.segmentation_config import load_config
from milestone2.segmentation_data import SegmentationSample, SemanticSegmentationDataset, VerifiedSegmentationData


SOURCE = Path(__file__).resolve().parents[2]


def raw_trimap(height, width, shift=0):
    """Raw values: 2 background everywhere, a 1 (pet) rectangle and a 3 (border) frame around it."""
    raw = np.full((height, width), 2, dtype=np.uint8)
    top, left = height // 4, width // 4 + shift
    raw[top:height - top, left:width - width // 4] = 3
    raw[top + 1:height - top - 1, left + 1:width - width // 4 - 1] = 1
    return raw


def image_for(raw, seed):
    """An RGB image whose colour depends on the class, plus a little noise."""
    generator = np.random.default_rng(seed)
    colours = {1: (200, 120, 40), 2: (30, 60, 160), 3: (90, 200, 90)}
    image = np.zeros((*raw.shape, 3), dtype=np.uint8)
    for value, colour in colours.items():
        image[raw == value] = colour
    noise = generator.integers(-10, 10, size=image.shape)
    return np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)


def write_pair(root, image_id, raw, seed, image_format="JPEG"):
    """Write images/<id>.jpg (JPEG, or PNG bytes under the .jpg name) and annotations/trimaps/<id>.png."""
    image_path, mask_path = root / "images" / f"{image_id}.jpg", root / "annotations/trimaps" / f"{image_id}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = BytesIO()
    Image.fromarray(image_for(raw, seed)).save(buffer, format=image_format, **({"quality": 95} if image_format == "JPEG" else {}))
    image_path.write_bytes(buffer.getvalue())
    Image.fromarray(raw).save(mask_path, format="PNG")
    return sha256(image_path.read_bytes()).hexdigest(), sha256(mask_path.read_bytes()).hexdigest()


def synthetic_data(root, train=6, val=3, size=(20, 24)):
    """A VerifiedSegmentationData over synthetic files. The second TRAIN image is a PNG stored as .jpg."""
    root = Path(root).resolve()
    records = {}
    for split, count in (("train", train), ("val", val)):
        rows = []
        for index in range(count):
            image_id = f"{split}_pet_{index}"
            image_format = "PNG" if (split, index) == ("train", 1) else "JPEG"
            raw = raw_trimap(*size, shift=index % 3)
            image_hash, mask_hash = write_pair(root, image_id, raw, seed=index + (100 if split == "val" else 0),
                                               image_format=image_format)
            rows.append(SegmentationSample(split, index, image_id, image_format, image_hash, mask_hash))
        records[split] = tuple(rows)
    return VerifiedSegmentationData(root, records["train"], records["val"], ())


def small_config(size=32, max_epochs=3, patience=2):
    """The registered configuration with small images and few epochs, for fast CPU tests only."""
    config = deepcopy(load_config(SOURCE))
    config["preprocessing"]["size"] = [size, size]
    config["training"]["max_epochs"] = config["schedule"]["t_max_epochs"] = max_epochs
    config["training"]["early_stopping"]["patience"] = patience
    config["training"]["batch_size"] = 4
    config["examples"]["fixed_val_positions"] = [0]
    config["examples"]["highest_border_share"] = 2
    return config


def synthetic_datasets(root, config, **options):
    data = synthetic_data(root, **options)
    return tuple(SemanticSegmentationDataset(data, split, config) for split in ("train", "val"))


class TinySegmenter(nn.Module):
    """Two convolutions that output 3 logits per pixel. Fast stand-in for the U-Net."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 3, 1))
        self.provenance = {"architecture": "tiny-test-model", "pretrained_loaded": True}

    def forward(self, images):
        return self.layers(images)


def tiny_factory():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return TinySegmenter()
