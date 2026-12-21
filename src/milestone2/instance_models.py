"""Mask R-CNN (ResNet-50 FPN) pretrained on COCO, with new box and mask heads for one "pet" class.

How Mask R-CNN works, stage by stage:
    transform      normalise with the ImageNet mean/std and resize (shorter side min_size, longer side
                   at most max_size); the images of a batch are padded to one size.
    backbone       ResNet-50 (pretrained) gives feature maps at 1/4, 1/8, 1/16 and 1/32 of the size.
    FPN            the feature pyramid network mixes them into five maps with 256 channels each.
    RPN            the region proposal network scores anchor boxes at every position of every map and
                   keeps the most object-like regions (proposals).
    box branch     RoIAlign cuts a 7 x 7 window per proposal, two fully connected layers (box head)
                   and the NEW box predictor give a class score (background or pet) and a refined box.
    mask branch    RoIAlign cuts a 14 x 14 window per detected box, four 3 x 3 convolutions (mask head)
                   and the NEW mask predictor give a 28 x 28 mask per class, which is pasted into the
                   original image at the box position.

The COCO model has heads for 91 categories. They are replaced by heads for 2 classes (background and
pet). Everything else starts from the COCO weights. Every parameter is trained. The BatchNorm layers
of the backbone are FrozenBatchNorm2d (fixed statistics and no trainable parameters), as in the
COCO model, because batches of 4 images are too small for reliable BatchNorm statistics.
COCO pretraining includes the categories cat and dog: this must be disclosed in the report.
"""

from dataclasses import dataclass

import torch
import torchvision
from torchvision.models.detection import MaskRCNN, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d

from .instance_config import CLASS_NAMES, COCO_WEIGHT_ENUM
from .model_weights import VerifiedWeight, WeightSource, acquire_weight, load_weight
from .training_config import fingerprint
from .training_engine import _architecture


COCO_CLASSES = 91  # Size of the COCO heads in the pretrained file (including background and unused ids).
BLOCKS = (  # (module name, description, origin)
    ("backbone.body", "ResNet-50 body (conv1 to layer4)", "pretrained (COCO)"),
    ("backbone.fpn", "Feature pyramid network", "pretrained (COCO)"),
    ("rpn", "Region proposal network head", "pretrained (COCO)"),
    ("roi_heads.box_head", "Box head: two fully connected layers", "pretrained (COCO)"),
    ("roi_heads.box_predictor", "Box predictor: class scores and box offsets", "new"),
    ("roi_heads.mask_head", "Mask head: four 3x3 convolutions", "pretrained (COCO)"),
    ("roi_heads.mask_predictor", "Mask predictor: 2x2 transposed convolution and 1x1 convolution", "new"),
)


def coco_weight_source():
    """URL and filename hash prefix of the official COCO weights, read from the installed TorchVision (no network)."""
    member = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    source = WeightSource("maskrcnn_resnet50_fpn", str(member), member.url)
    if source.enum != COCO_WEIGHT_ENUM:
        raise ValueError(f"Installed TorchVision names the COCO weights {source.enum}")
    source.digest_prefix  # Checks HTTPS, the approved host and the 8-hex-digit filename prefix.
    return source


def acquire_coco_weight(cache, staging, *, allow_download=False):
    """Colab routine: reuse the verified cached file, or download it once when explicitly allowed.

    The download uses the existing safe path: HTTPS only, an allowlist of PyTorch hosts, checked
    redirects, and the SHA-256 must start with the 8 hexadecimal digits in the official filename.
    """
    return acquire_weight(cache, staging, coco_weight_source(), allow_download=allow_download)


def _replace_heads(model, seed):
    """New 2-class heads (background, pet). They start from the same seed in every trial."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        box_features = model.roi_heads.box_predictor.cls_score.in_features          # 1024
        mask_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels       # 256
        model.roi_heads.box_predictor = FastRCNNPredictor(box_features, len(CLASS_NAMES))
        model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_channels, 256, len(CLASS_NAMES))


def build_maskrcnn(*, min_size, max_size, weights=None, verified_weight=None, seed=42):
    """Create the model on the CPU.

    weights=None gives random weights everywhere (used by the offline tests). For training pass
    weights=COCO_WEIGHT_ENUM and the VerifiedWeight returned by acquire_coco_weight. The new heads always
    start from the same seed, so the three trials differ only in their learning rate.
    """
    source = coco_weight_source()
    if weights is None and verified_weight is not None:
        raise ValueError("Random initialization cannot take a pretrained checkpoint")
    if weights is not None and (weights != COCO_WEIGHT_ENUM or not isinstance(verified_weight, VerifiedWeight)):
        raise ValueError(f"Pretrained weights require {COCO_WEIGHT_ENUM} and a verified file")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # Same construction as torchvision's maskrcnn_resnet50_fpn with COCO weights, but with all 5 backbone
        # stages trainable: FrozenBatchNorm2d in the backbone and the 91 COCO classes, so the file loads exactly.
        backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d,
                                       trainable_layers=5)
        model = MaskRCNN(backbone, num_classes=COCO_CLASSES, min_size=min_size, max_size=max_size)
    for module in model.modules():
        if isinstance(module, FrozenBatchNorm2d):
            module.eps = 0.0  # The COCO weights were trained with eps 0 (torchvision applies the same fix).
    if weights is not None:
        state = load_weight(verified_weight, source)  # Re-checks size and SHA-256 before loading.
        model.load_state_dict(state, strict=True)
        del state
    _replace_heads(model, seed)
    model.provenance = {
        "architecture": "maskrcnn_resnet50_fpn", "torchvision": str(torchvision.__version__),
        "weight_enum": weights, "official_source_url": source.url if weights is not None else None,
        "weight_file": verified_weight.provenance() if verified_weight is not None else None,
        "pretrained_loaded": weights is not None, "num_classes": len(CLASS_NAMES),
        "min_size": min_size, "max_size": max_size, "initialization_seed": seed,
        "frozen_batchnorm_eps": 0.0, "trainable_backbone_layers": 5,
    }
    model.engine_identity = f"maskrcnn_resnet50_fpn:{fingerprint(model.provenance)}"
    model.provenance.update(_architecture(model, model.engine_identity))
    return model


@dataclass(frozen=True)
class MaskRCNNFactory:
    """Give the trainer a fresh model for every start and every resume."""

    min_size: int
    max_size: int
    weights: str | None = None
    verified_weight: VerifiedWeight | None = None

    def __call__(self):
        return build_maskrcnn(min_size=self.min_size, max_size=self.max_size, weights=self.weights,
                              verified_weight=self.verified_weight)


def factory_from_config(config, weights=None, verified_weight=None):
    settings = config["preprocessing"]
    return MaskRCNNFactory(settings["min_size"], settings["max_size"], weights, verified_weight)


# ---- Description for the report ----------------------------------------------------------------------

def _count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def parameter_report(model):
    """Total, pretrained and new parameter counts, and one row per block with its origin."""
    blocks = []
    for name, description, origin in BLOCKS:
        module = model.get_submodule(name)
        blocks.append({"block": name, "description": description, "type": type(module).__name__,
                       "parameters": _count(module), "origin": origin,
                       "trainable": all(parameter.requires_grad for parameter in module.parameters())})
    new = sum(row["parameters"] for row in blocks if row["origin"] == "new")
    total = _count(model)
    pretrained = total - new
    if sum(row["parameters"] for row in blocks) != total:
        raise ValueError("Parameter counts of the blocks do not add up to the total")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "pretrained": pretrained, "new": new, "trainable": trainable, "frozen": total - trainable,
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "buffer_bytes": sum(b.numel() * b.element_size() for b in model.buffers()), "blocks": blocks}


def block_shapes(model, height=375, width=500):
    """Output shapes of every stage for one example image, measured with forward hooks.

    The model runs in training mode (with one dummy target) without gradients, so the box and mask
    branches always receive regions. The random-number state is restored afterwards.
    """
    shapes, handles = {}, []

    def remember(name):
        def hook(module, inputs, output):
            if name == "transform":
                shapes[name] = list(output[0].tensors.shape[1:])
            elif isinstance(output, dict):
                shapes[name] = {key: list(value.shape[1:]) for key, value in output.items()}
            elif isinstance(output, tuple):
                shapes[name] = [list(part.shape) for part in output]
            elif isinstance(output, torch.Tensor):
                shapes[name] = list(output.shape)
        return hook

    names = ("transform", "backbone.body", "backbone.fpn", "roi_heads.box_roi_pool", "roi_heads.box_head",
             "roi_heads.box_predictor", "roi_heads.mask_roi_pool", "roi_heads.mask_head", "roi_heads.mask_predictor")
    for name in names:
        handles.append(model.get_submodule(name).register_forward_hook(remember(name)))
    was_training = model.training
    mask = torch.zeros(1, height, width, dtype=torch.uint8)
    mask[:, height // 4:3 * height // 4, width // 4:3 * width // 4] = 1
    target = {"boxes": torch.tensor([[width / 4, height / 4, 3 * width / 4, 3 * height / 4]]),
              "labels": torch.tensor([1]), "masks": mask}
    try:
        model.train()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            model([torch.zeros(3, height, width)], [target])
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return {"input": [3, height, width], **shapes}


def architecture_description(model, height=375, width=500):
    """A text block diagram with sizes and parameter counts, for the notebook and the report."""
    counts, shapes = parameter_report(model), block_shapes(model, height, width)
    per_block = {row["block"]: row["parameters"] for row in counts["blocks"]}
    body = shapes["backbone.body"]
    fpn = shapes["backbone.fpn"]
    resized = shapes["transform"]
    box_regions = shapes["roi_heads.box_roi_pool"][0]  # Proposals sampled for one image during training.

    def size(shape):
        return " x ".join(str(value) for value in shape)

    def line(label, shape, parameters=None, note=""):
        count = "" if parameters is None else f"{parameters:>12,} parameters"
        return f"  {label:<46}{shape:<22}{note:<12}{count}"

    lines = ["Mask R-CNN, ResNet-50 FPN backbone (pretrained on COCO), new heads for 2 classes (background, pet)",
             line("Input image (example size)", size(shapes["input"])),
             line("Transform: normalise, resize, pad to /32", size(resized), None,
                  f"min {model.transform.min_size[0]}, max {model.transform.max_size}"),
             "BACKBONE (pretrained on COCO, fine-tuned; FrozenBatchNorm2d)",
             line("ResNet-50 conv1 + layer1 to layer4", " | ".join(size(body[key]) for key in sorted(body)),
                  per_block["backbone.body"]),
             line("FPN: five maps of 256 channels", " | ".join(size(fpn[key][1:]) for key in fpn),
                  per_block["backbone.fpn"]),
             "REGION PROPOSAL NETWORK (pretrained on COCO, fine-tuned)",
             line("3x3 conv + objectness and box offsets", "3 anchors per position", per_block["rpn"]),
             "BOX BRANCH",
             line(f"RoIAlign 7x7 per region ({box_regions} in training)",
                  f"K x {size(shapes['roi_heads.box_roi_pool'][1:])}"),
             line("Box head: 2 fully connected (pretrained)", f"K x {shapes['roi_heads.box_head'][1]}",
                  per_block["roi_heads.box_head"]),
             line("Box predictor (NEW): scores + offsets",
                  f"K x {shapes['roi_heads.box_predictor'][0][1]}, K x {shapes['roi_heads.box_predictor'][1][1]}",
                  per_block["roi_heads.box_predictor"]),
             "MASK BRANCH",
             line("RoIAlign 14x14 per pet region", f"K x {size(shapes['roi_heads.mask_roi_pool'][1:])}"),
             line("Mask head: 4 x (3x3 conv + ReLU) (pretrained)", f"K x {size(shapes['roi_heads.mask_head'][1:])}",
                  per_block["roi_heads.mask_head"]),
             line("Mask predictor (NEW): 2x2 deconv + 1x1 conv", f"K x {size(shapes['roi_heads.mask_predictor'][1:])}",
                  per_block["roi_heads.mask_predictor"]),
             "OUTPUT per detected pet: box [x1, y1, x2, y2], score, label, mask pasted at the original image size",
             f"Total {counts['total']:,} parameters = pretrained {counts['pretrained']:,} + new {counts['new']:,}. "
             f"All {counts['trainable']:,} are trained."]
    return "\n".join(lines)


def checkpoint_estimate(model):
    """Bytes of one epoch checkpoint: model state plus one SGD momentum tensor per trained parameter."""
    state = sum(value.numel() * value.element_size() for value in model.state_dict().values())
    momentum = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()
                   if parameter.requires_grad)
    return {"model_state_bytes": state, "sgd_momentum_bytes": momentum, "epoch_checkpoint_bytes": state + momentum}
