"""U-Net with an ImageNet-pretrained ResNet-34 encoder and a decoder written for this project.

Encoder (pretrained, from torchvision resnet34; its average pool and 1000-class layer are removed):
    input 3 x 256 x 256
    stem    conv1 + bn1 + relu  ->  64 x 128 x 128   (skip 1)
    maxpool + layer1            ->  64 x  64 x  64   (skip 2)
    layer2                      -> 128 x  32 x  32   (skip 3)
    layer3                      -> 256 x  16 x  16   (skip 4)
    layer4                      -> 512 x   8 x   8   (bottleneck)

Decoder (new): each stage doubles the height and width with nearest-neighbour upsampling,
concatenates the encoder feature map of the same size (the skip connection), then applies two
3 x 3 convolutions, each followed by BatchNorm and ReLU. A final 1 x 1 convolution gives 3 class
scores (logits) per pixel. Every layer is trained; nothing is frozen.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision import models

from .model_weights import VerifiedWeight, WeightSource, acquire_weight, load_weight
from .segmentation_config import CLASS_NAMES
from .training_config import fingerprint
from .training_engine import _architecture


ENCODER_ENUM = "ResNet34_Weights.IMAGENET1K_V1"
DECODER_CHANNELS = (256, 128, 64, 32, 16)
ENCODER_BLOCKS = ("encoder.conv1", "encoder.bn1", "encoder.layer1", "encoder.layer2", "encoder.layer3",
                  "encoder.layer4")
DECODER_BLOCKS = tuple(f"decoder.{index}" for index in range(len(DECODER_CHANNELS)))


def encoder_weight_source():
    """URL and filename hash prefix of the official weights, read from the installed TorchVision (no network)."""
    member = models.ResNet34_Weights.IMAGENET1K_V1
    source = WeightSource("resnet34", str(member), member.url)
    if source.enum != ENCODER_ENUM:
        raise ValueError(f"Installed TorchVision names the encoder weights {source.enum}")
    source.digest_prefix  # Checks HTTPS, the approved host and the 8-hex-digit filename prefix.
    return source


def acquire_encoder_weight(cache, staging, *, allow_download=False):
    """Colab routine: reuse the verified cached file, or download it once when explicitly allowed.

    The download uses the existing safe path: HTTPS only, an allowlist of PyTorch hosts, checked
    redirects, and the SHA-256 must start with the 8 hexadecimal digits in the official filename.
    The full SHA-256 and size are returned so they can be printed and pinned in the run record.
    """
    return acquire_weight(cache, staging, encoder_weight_source(), allow_download=allow_download)


class ConvBlock(nn.Sequential):
    """Two 3 x 3 convolutions, each followed by BatchNorm and ReLU. Height and width stay the same."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )


class DecoderBlock(nn.Module):
    """Upsample by 2, concatenate the skip connection (if any), then apply a ConvBlock."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet34Encoder(nn.Module):
    """The convolutional part of torchvision's resnet34. Returns the five feature maps used by the decoder."""

    def __init__(self, resnet):
        super().__init__()
        self.conv1, self.bn1, self.relu, self.maxpool = resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4

    def forward(self, x):
        stem = self.relu(self.bn1(self.conv1(x)))       # 64 x H/2
        layer1 = self.layer1(self.maxpool(stem))         # 64 x H/4
        layer2 = self.layer2(layer1)                     # 128 x H/8
        layer3 = self.layer3(layer2)                     # 256 x H/16
        layer4 = self.layer4(layer3)                     # 512 x H/32
        return stem, layer1, layer2, layer3, layer4


class UNetResNet34(nn.Module):
    """U-Net: ResNet-34 encoder, five decoder stages and a 1 x 1 convolution to the three classes."""

    def __init__(self, resnet, num_classes=len(CLASS_NAMES)):
        super().__init__()
        self.encoder = ResNet34Encoder(resnet)
        # (input channels from below, skip channels from the encoder, output channels)
        stages = ((512, 256, 256), (256, 128, 128), (128, 64, 64), (64, 64, 32), (32, 0, 16))
        self.decoder = nn.ModuleList(DecoderBlock(i, s, o) for i, s, o in stages)
        self.head = nn.Conv2d(DECODER_CHANNELS[-1], num_classes, kernel_size=1)

    def forward(self, images):
        stem, layer1, layer2, layer3, layer4 = self.encoder(images)
        x = self.decoder[0](layer4, layer3)   # 256 x H/16
        x = self.decoder[1](x, layer2)        # 128 x H/8
        x = self.decoder[2](x, layer1)        # 64 x H/4
        x = self.decoder[3](x, stem)          # 32 x H/2
        x = self.decoder[4](x)                # 16 x H   (no skip at full size)
        return self.head(x)                   # 3 x H x W logits


def build_unet(*, weights=None, verified_weight=None, seed=42):
    """Create the model on the CPU.

    weights=None gives random weights everywhere (used by the offline tests). For training pass
    weights=ENCODER_ENUM and the VerifiedWeight returned by acquire_encoder_weight. The decoder and
    the head always start from the same seed, so the three trials differ only in their learning rate.
    """
    source = encoder_weight_source()
    if weights is None and verified_weight is not None:
        raise ValueError("Random initialization cannot take a pretrained checkpoint")
    if weights is not None and (weights != ENCODER_ENUM or not isinstance(verified_weight, VerifiedWeight)):
        raise ValueError(f"Pretrained encoder weights require {ENCODER_ENUM} and a verified file")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        resnet = models.resnet34(weights=None)
        model = UNetResNet34(resnet)
    if weights is not None:
        state = load_weight(verified_weight, source)  # Re-checks size and SHA-256 before loading.
        resnet.load_state_dict(state, strict=True)    # The full ImageNet model, including its fc layer...
        del state
    del resnet.fc, resnet.avgpool                     # ...but only the convolutional part is used.
    model.provenance = {
        "architecture": "unet_resnet34", "torchvision": str(torchvision.__version__), "encoder_weight_enum": weights,
        "official_source_url": source.url if weights is not None else None,
        "weight_file": verified_weight.provenance() if verified_weight is not None else None,
        "pretrained_loaded": weights is not None, "decoder_channels": list(DECODER_CHANNELS),
        "num_classes": len(CLASS_NAMES), "input_size": [3, 256, 256], "initialization_seed": seed,
    }
    model.engine_identity = f"unet_resnet34:{fingerprint(model.provenance)}"
    model.provenance.update(_architecture(model, model.engine_identity))
    return model


@dataclass(frozen=True)
class UNetFactory:
    """Give the trainer a fresh model for every start and every resume."""

    weights: str | None = None
    verified_weight: VerifiedWeight | None = None

    def __call__(self):
        return build_unet(weights=self.weights, verified_weight=self.verified_weight)


# ---- Description for the report ----------------------------------------------------------------------

def _count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def parameter_report(model):
    """Total, pretrained and new parameter counts, and one row per block with its origin."""
    blocks = []
    for name in (*ENCODER_BLOCKS, *DECODER_BLOCKS, "head"):
        module = model.get_submodule(name)
        blocks.append({"block": name, "type": type(module).__name__, "parameters": _count(module),
                       "origin": "pretrained (ImageNet)" if name.startswith("encoder") else "new",
                       "trainable": all(parameter.requires_grad for parameter in module.parameters())})
    pretrained = _count(model.encoder)
    new = _count(model.decoder) + _count(model.head)
    total = _count(model)
    if total != pretrained + new or sum(row["parameters"] for row in blocks) != total:
        raise ValueError("Parameter counts of the blocks do not add up to the total")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "pretrained": pretrained, "new": new, "trainable": trainable, "frozen": total - trainable,
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "buffer_bytes": sum(b.numel() * b.element_size() for b in model.buffers()), "blocks": blocks}


def block_shapes(model, size=256):
    """Output shape of every block for one input of 3 x size x size, measured with forward hooks."""
    shapes, handles = {}, []
    names = (*ENCODER_BLOCKS, "encoder.maxpool", *DECODER_BLOCKS, "head")
    for name in names:
        handles.append(model.get_submodule(name).register_forward_hook(
            lambda module, inputs, output, name=name: shapes.__setitem__(name, list(output.shape[1:]))))
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            logits = model(torch.zeros(1, 3, size, size))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return {"input": [3, size, size], **shapes, "output": list(logits.shape[1:])}


def architecture_description(model):
    """A text block diagram with sizes and parameter counts, for the notebook and the report."""
    counts, shapes = parameter_report(model), block_shapes(model)
    per_block = {row["block"]: row["parameters"] for row in counts["blocks"]}

    def line(label, shape_name, note="", parameters=None):
        channels, height, width = shapes[shape_name]
        count = "" if parameters is None else f"{parameters:>12,} parameters"
        return f"  {label:<44}{channels:>4} x {height:>3} x {width:>3}  {note:<12}{count}"

    encoder = [("conv1 7x7 stride 2 + bn1 + ReLU", "encoder.bn1", "skip S1",
                per_block["encoder.conv1"] + per_block["encoder.bn1"]),
               ("maxpool 3x3 stride 2 + layer1 (3 blocks)", "encoder.layer1", "skip S2", per_block["encoder.layer1"]),
               ("layer2 (4 residual blocks)", "encoder.layer2", "skip S3", per_block["encoder.layer2"]),
               ("layer3 (6 residual blocks)", "encoder.layer3", "skip S4", per_block["encoder.layer3"]),
               ("layer4 (3 residual blocks)", "encoder.layer4", "bottleneck", per_block["encoder.layer4"])]
    lines = ["U-Net with a ResNet-34 encoder (pretrained on ImageNet) and a new decoder",
             line("Input image", "input"), "ENCODER (pretrained on ImageNet, fine-tuned)"]
    lines += [line(*row) for row in encoder]
    lines.append("DECODER (new): upsample x2 -> concatenate skip -> [3x3 conv + BN + ReLU] x 2")
    for index, skip in enumerate(("S4", "S3", "S2", "S1", "none")):
        lines.append(line(f"stage {index + 1}", f"decoder.{index}", f"skip {skip}", per_block[f"decoder.{index}"]))
    lines += ["HEAD (new)", line("1x1 convolution to 3 classes", "head", "", per_block["head"]),
              line("Output logits (pet, background, border)", "output"),
              f"Total {counts['total']:,} parameters = pretrained {counts['pretrained']:,} + new {counts['new']:,}. "
              f"All {counts['trainable']:,} are trained."]
    return "\n".join(lines)


def checkpoint_estimate(model):
    """Bytes of one epoch checkpoint: model state plus two AdamW tensors per parameter (all are trained)."""
    state = sum(value.numel() * value.element_size() for value in model.state_dict().values())
    adamw = 8 * sum(parameter.numel() for parameter in model.parameters())
    return {"model_state_bytes": state, "adamw_state_bytes": adamw, "epoch_checkpoint_bytes": state + adamw}
