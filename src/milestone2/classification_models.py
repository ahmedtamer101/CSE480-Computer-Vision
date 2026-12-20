"""TorchVision Oxford-IIIT Pet classifiers for the injected training engine."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn
import torchvision
from torchvision import models

from .files import read_json
from .model_weights import WeightSource, VerifiedWeight, load_weight
from .training_config import fingerprint
from .training_engine import _architecture


MODEL_CONFIG_PATH = "configs/milestone2/classification_models_v1.json"
NUM_CLASSES = 37


@dataclass(frozen=True)
class Architecture:
    constructor: str
    enum_class: str
    enum_member: str
    weight_filename: str
    head_path: str
    features: int
    partial_modules: tuple[str, ...]


ARCHITECTURES = {
    "resnet50": Architecture("resnet50", "ResNet50_Weights", "IMAGENET1K_V2", "resnet50-11ad3fa6.pth",
                             "fc", 2048, ("layer4",)),
    "vit_b_16": Architecture("vit_b_16", "ViT_B_16_Weights", "IMAGENET1K_V1", "vit_b_16-c867db91.pth",
                              "heads", 768, ("encoder.layers.encoder_layer_11", "encoder.ln")),
    "efficientnet_b0": Architecture(
        "efficientnet_b0", "EfficientNet_B0_Weights", "IMAGENET1K_V1", "efficientnet_b0_rwightman-7f5810bc.pth",
        "classifier", 1280, ("features.7", "features.8")),
}


@dataclass(frozen=True)
class TransferSettings:
    policy: str = "partial"
    head_dropout: float = 0.2
    head_seed: int = 42

    def __post_init__(self):
        if self.policy not in ("head_only", "partial", "full"):
            raise ValueError("Choose head_only, partial or full fine-tuning")
        if (type(self.head_dropout) not in (float, int) or not math.isfinite(self.head_dropout)
                or not 0 <= self.head_dropout < 1):
            raise ValueError("Head dropout must be in [0, 1)")
        if type(self.head_seed) is not int or not 0 <= self.head_seed < 2**63:
            raise ValueError("Head seed must be in [0, 2**63)")


def load_model_protocol(source):
    config = read_json(Path(source) / MODEL_CONFIG_PATH)
    if (set(config) != {"version", "architectures", "transfer"} or config["version"] != "1.0.0"
            or config["architectures"] != {name: weight_source(name).enum for name in ARCHITECTURES}
            or set(config["transfer"]) != {"policy", "head_dropout", "head_seed"}):
        raise ValueError("The model configuration must identify the versioned architectures and weights")
    return TransferSettings(**config["transfer"])


def weight_source(architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unsupported architecture: {architecture}")
    spec = ARCHITECTURES[architecture]
    member = getattr(getattr(models, spec.enum_class), spec.enum_member)
    source = WeightSource(architecture, str(member), member.url)
    if (source.enum != f"{spec.enum_class}.{spec.enum_member}"
            or source.url != f"https://download.pytorch.org/models/{spec.weight_filename}"):
        raise ValueError(f"Installed TorchVision weight identity differs for {architecture}")
    return source


def _contains(name, root):
    return name == root or name.startswith(root + ".")


def _model_provenance(source, transfer, weights, verified_weight):
    return {
        "architecture": source.architecture, "torchvision": str(torchvision.__version__), "weight_enum": weights,
        "official_source_url": source.url if weights is not None else None,
        "weight_file": verified_weight.identity() if verified_weight is not None else None,
        "pretrained_loaded": weights is not None,
        "configuration": {"model_protocol_version": "1.0.0", "input_size": [3, 224, 224], "num_classes": NUM_CLASSES,
                          "feature_dimension": ARCHITECTURES[source.architecture].features, **asdict(transfer)},
        "head_initialization_seed": transfer.head_seed,
    }


class PetClassifier(nn.Module):
    """Restore evaluation mode for frozen subtrees after each recursive train() call."""

    def __init__(self, backbone, spec, transfer):
        super().__init__()
        self.backbone = backbone
        self.head_path = f"backbone.{spec.head_path}"
        self.feature_dimension = spec.features
        self.transfer = transfer
        if transfer.policy == "full":
            self.trainable_roots = ("backbone",)
        elif transfer.policy == "partial":
            self.trainable_roots = (*tuple(f"backbone.{name}" for name in spec.partial_modules), self.head_path)
        else:
            self.trainable_roots = (self.head_path,)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(any(_contains(name, root) for root in self.trainable_roots))
        self.frozen_modules = tuple(name for name, _ in self.named_modules() if name and not any(
            _contains(name, root) or _contains(root, name) for root in self.trainable_roots))
        self.train()

    def forward(self, images):
        return self.backbone(images)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for name in self.frozen_modules:
                self.get_submodule(name).training = False
        return self


def create_classifier(architecture, *, weights, verified_weight=None, transfer=TransferSettings()):
    """Construct on CPU. Use explicit None for random initialization, or the exact enum identity."""
    source = weight_source(architecture)
    if weights is None:
        if verified_weight is not None:
            raise ValueError("Offline initialization cannot accept a pretrained checkpoint")
        state = None
    else:
        if weights != source.enum:
            raise ValueError(f"Expected the explicit weight enum {source.enum}")
        state = load_weight(verified_weight, source)
    spec = ARCHITECTURES[architecture]
    model = getattr(models, spec.constructor)(weights=None)
    if weights is not None:
        model.load_state_dict(state, strict=True)
        del state
    for path in spec.partial_modules:
        model.get_submodule(path)
    old_head = model.get_submodule(spec.head_path)
    final_linear = [module for module in old_head.modules() if isinstance(module, nn.Linear)][-1]
    if (final_linear.in_features, final_linear.out_features) != (spec.features, 1000):
        raise ValueError(f"Unexpected TorchVision ImageNet head for {architecture}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(transfer.head_seed)
        head = nn.Sequential(nn.Dropout(transfer.head_dropout), nn.Linear(final_linear.in_features, NUM_CLASSES))
    setattr(model, spec.head_path, head)
    classifier = PetClassifier(model, spec, transfer)
    classifier.provenance = _model_provenance(source, transfer, weights, verified_weight)
    classifier.engine_identity = f"{architecture}:{fingerprint(classifier.provenance)}"
    if verified_weight is not None:
        classifier.provenance["weight_file"] = verified_weight.provenance()
    classifier.provenance.update(_architecture(classifier, classifier.engine_identity))
    return classifier


@dataclass(frozen=True)
class ClassifierFactory:
    architecture: str
    weights: str | None
    verified_weight: VerifiedWeight | None = None
    transfer: TransferSettings = TransferSettings()

    @property
    def architecture_id(self):
        provenance = _model_provenance(weight_source(self.architecture), self.transfer, self.weights, self.verified_weight)
        return f"{self.architecture}:{fingerprint(provenance)}"

    def __call__(self):
        return create_classifier(self.architecture, weights=self.weights, verified_weight=self.verified_weight,
                                 transfer=self.transfer)
