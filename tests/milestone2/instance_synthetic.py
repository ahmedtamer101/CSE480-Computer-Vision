"""Synthetic images, trimaps and a tiny Mask R-CNN for the instance segmentation tests. No real dataset file is read."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.models.detection.mask_rcnn import MaskRCNNHeads, MaskRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign

from milestone2.instance_config import load_config
from milestone2.instance_data import InstanceSegmentationDataset

from segmentation_synthetic import synthetic_data  # Same synthetic files as the semantic tests.


SOURCE = Path(__file__).resolve().parents[2]


def rectangle(height, width, rows, columns):
    """A uint8 mask with ones in rows[0]:rows[1] and columns[0]:columns[1]."""
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[rows[0]:rows[1], columns[0]:columns[1]] = 1
    return mask


def small_config(min_size=64, max_size=64, max_epochs=3, patience=2):
    """The registered configuration with small images and few epochs, for fast CPU tests only."""
    config = deepcopy(load_config(SOURCE))
    config["preprocessing"]["min_size"], config["preprocessing"]["max_size"] = min_size, max_size
    config["training"]["max_epochs"] = config["schedule"]["t_max_epochs"] = max_epochs
    config["training"]["early_stopping"]["patience"] = patience
    config["training"]["batch_size"] = config["training"]["val_batch_size"] = 2
    config["schedule"]["warmup_max_iterations"] = 2
    config["examples"]["fixed_val_positions"] = [0]
    config["examples"]["smallest_pet_share"] = 1
    return config


def synthetic_datasets(root, config, **options):
    """TRAIN and VAL instance datasets over synthetic files (default 6 TRAIN and 3 VAL images of 40 x 48)."""
    options.setdefault("size", (40, 48))
    data = synthetic_data(root, **options)
    return tuple(InstanceSegmentationDataset(data, split, config) for split in ("train", "val"))


class TinyBackbone(nn.Sequential):
    """Two strided convolutions (8 channels, 1/4 of the size). Mask R-CNN needs the out_channels attribute."""

    out_channels = 8

    def __init__(self):
        super().__init__(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU())


def tiny_maskrcnn(min_size=64, max_size=64):
    """A real torchvision MaskRCNN with very small parts: same inputs, outputs and losses, fast on a CPU."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = MaskRCNN(
            TinyBackbone(), num_classes=None, min_size=min_size, max_size=max_size,
            rpn_anchor_generator=AnchorGenerator(((8, 16, 32),), ((0.5, 1.0, 2.0),)),
            rpn_pre_nms_top_n_train=100, rpn_post_nms_top_n_train=50, rpn_pre_nms_top_n_test=50,
            rpn_post_nms_top_n_test=20, rpn_batch_size_per_image=32,
            box_roi_pool=MultiScaleRoIAlign(["0"], 7, 2), box_head=TwoMLPHead(8 * 7 * 7, 32),
            box_predictor=FastRCNNPredictor(32, 2), box_batch_size_per_image=32, box_detections_per_img=10,
            mask_roi_pool=MultiScaleRoIAlign(["0"], 14, 2), mask_head=MaskRCNNHeads(8, (8,), 1),
            mask_predictor=MaskRCNNPredictor(8, 8, 2))
    model.provenance = {"architecture": "tiny-test-maskrcnn", "pretrained_loaded": True}
    return model
