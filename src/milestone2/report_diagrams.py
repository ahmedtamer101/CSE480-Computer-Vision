"""Block diagrams of every network used in the project, for the report section "Network architectures".

Every number in a diagram comes from code, never from a typed value:
- the model is built with weights=None (random weights, no download, CPU only) by the same
  functions that built the trained models;
- parameter counts are summed over the model's parameters;
- the colour of a block (pretrained and frozen, pretrained and fine-tuned, or new) is read from
  `requires_grad` and from where the block comes from in the model code;
- output sizes are measured with forward hooks on one dummy input.

The diagrams are drawn with matplotlib patches and arrows only. `layout_problems` checks that every
label is inside its box and inside the figure and that no two labels overlap.
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import torch
from torch import nn
from torchvision import models

from . import instance_models, segmentation_models
from .classification_models import ARCHITECTURES, create_classifier
from .files import read_json
from .instance_config import COCO_WEIGHT_ENUM
from .search_training import build_search_model


FIG_WIDTH = 6.5          # inches: one column of an A4 report page
DPI = 200
TITLE_SIZE = 11.5
SUBTITLE_SIZE = 9
BOX_TITLE_SIZE = 9.5
BOX_TEXT_SIZE = 8.5
LEGEND_SIZE = 9

# Light tints of the first three validated categorical slots (blue, orange, aqua), with the full colour as the
# edge. Black text stays readable on every fill, and each box also names its status in words.
STATUS = {
    "frozen": ("Pretrained, frozen", "#d7e7fa", "#257de0"),
    "finetuned": ("Pretrained, fine-tuned", "#fde1d2", "#f47230"),
    "new": ("New, trained from scratch", "#c4efe4", "#00a07f"),
    "none": ("No parameters", "#ffffff", "#6b6b6b"),
    "data": ("Input / output", "#efefef", "#191919"),
}
STATUS_WORD = {"frozen": "frozen", "finetuned": "fine-tuned", "new": "new", "none": "no parameters", "data": ""}
TEXT = "#191919"
ARROW = "#444444"

# The chosen random-search setting of Table 2.4 (results/milestone2/classification_search/chosen_setting.json).
CHOSEN_SEARCH_SETTING = "results/milestone2/classification_search/chosen_setting.json"
M1_VIT_METADATA = "features/vit_model_metadata.json"
# Milestone 1 Table 1.2 (VAL columns only are read): the tuned K and distance of the ViT feature set.
M1_TABLE_1_2 = "results/milestone1_comprehensive_v3/submission_evidence/table_1_2_feature_sets.csv"


# ---- Counting parameters --------------------------------------------------------------------------------------------

def _inside(name, prefix):
    return name == prefix or name.startswith(prefix + ".")


def group_parameters(model, prefixes):
    """The (name, parameter) pairs whose name starts with one of the prefixes."""
    return [(name, parameter) for name, parameter in model.named_parameters()
            if any(_inside(name, prefix) for prefix in prefixes)]


def count(model, prefixes):
    return sum(parameter.numel() for _, parameter in group_parameters(model, prefixes))


def status(model, prefixes, *, new=False):
    """frozen, finetuned, new or none, read from requires_grad. A block must be all trainable or all frozen."""
    found = group_parameters(model, prefixes)
    if not found:
        return "none"
    flags = {parameter.requires_grad for _, parameter in found}
    if len(flags) != 1:
        raise ValueError(f"Block {prefixes} is partly frozen; split it into two blocks")
    trainable = flags.pop()
    if new:
        if not trainable:
            raise ValueError(f"New block {prefixes} must be trainable")
        return "new"
    return "finetuned" if trainable else "frozen"


def check_partition(model, groups):
    """Every parameter must belong to exactly one block, so the block counts add up to the total."""
    seen = {}
    for prefixes in groups:
        for name, _ in group_parameters(model, prefixes):
            if name in seen:
                raise ValueError(f"Parameter {name} is in two blocks")
            seen[name] = True
    missing = [name for name, _ in model.named_parameters() if name not in seen]
    if missing:
        raise ValueError(f"Parameters outside every block: {missing[:5]}")


def totals(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def output_shapes(model, names, example):
    """Output shape (without the batch dimension) of each named module for one example input."""
    shapes, handles = {}, []
    for name in names:
        handles.append(model.get_submodule(name).register_forward_hook(
            lambda module, inputs, output, name=name: shapes.__setitem__(name, tuple(output.shape[1:]))))
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            final = model(example)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    shapes["output"] = tuple(final.shape[1:])
    return shapes


def size_text(shape):
    return " × ".join(str(value) for value in shape)


def params_text(number):
    return f"{number:,} parameters"


# ---- A tiny layout engine (units are inches, origin at the bottom left) ------------------------------------------------

@dataclass
class Box:
    key: str
    x: float          # left edge
    y: float          # bottom edge
    w: float
    h: float
    title: str
    lines: list
    status: str


@dataclass
class Diagram:
    name: str
    title: str
    subtitle: list
    height: float
    boxes: list = field(default_factory=list)
    arrows: list = field(default_factory=list)   # (from "key:port", to "key:port", label or None)
    facts: dict = field(default_factory=dict)    # the row for architecture_summary.csv


def _port(box, port):
    return {"top": (box.x + box.w / 2, box.y + box.h), "bottom": (box.x + box.w / 2, box.y),
            "left": (box.x, box.y + box.h / 2), "right": (box.x + box.w, box.y + box.h / 2)}[port]


def _endpoints(boxes, start, end):
    a_key, _, a_port = start.partition(":")
    b_key, _, b_port = end.partition(":")
    a, b = boxes[a_key], boxes[b_key]
    if not a_port or not b_port:  # default: straight down the page
        a_port, b_port = ("bottom", "top") if a.y > b.y else ("top", "bottom")
    return _port(a, a_port), _port(b, b_port)


def render(diagram):
    """Draw a Diagram on a new Figure (no pyplot, so it works without a display)."""
    figure = Figure(figsize=(FIG_WIDTH, diagram.height), dpi=DPI)
    FigureCanvasAgg(figure)  # headless canvas: no display or pyplot needed
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, FIG_WIDTH)
    axis.set_ylim(0, diagram.height)
    axis.axis("off")
    figure.layout_texts = []   # (text artist, box or None), read by layout_problems

    top = diagram.height - 0.12
    title = axis.text(FIG_WIDTH / 2, top, diagram.title, ha="center", va="top", fontsize=TITLE_SIZE,
                      fontweight="bold", color=TEXT)
    figure.layout_texts.append((title, None))
    for index, line in enumerate(diagram.subtitle):
        text = axis.text(FIG_WIDTH / 2, top - 0.27 - index * 0.19, line, ha="center", va="top",
                         fontsize=SUBTITLE_SIZE, color=TEXT)
        figure.layout_texts.append((text, None))

    boxes = {box.key: box for box in diagram.boxes}
    for start, end, label in diagram.arrows:
        (x0, y0), (x1, y1) = _endpoints(boxes, start, end)
        axis.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=ARROW,
                                       linewidth=1.1, shrinkA=1, shrinkB=1, zorder=1))
        if label:
            text = axis.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.03, label, ha="center", va="bottom",
                             fontsize=BOX_TEXT_SIZE - 1, color=TEXT, zorder=3,
                             bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
            figure.layout_texts.append((text, None))

    for box in diagram.boxes:
        _, fill, edge = STATUS[box.status]
        axis.add_patch(FancyBboxPatch((box.x, box.y), box.w, box.h, boxstyle="round,pad=0,rounding_size=0.06",
                                      facecolor=fill, edgecolor=edge, linewidth=1.3, zorder=2))
        lines = [(box.title, BOX_TITLE_SIZE, "bold")] + [(line, BOX_TEXT_SIZE, "normal") for line in box.lines]
        step = [size * 1.28 / 72 for _, size, _ in lines]
        y = box.y + box.h / 2 + sum(step) / 2
        for (line, size, weight), height in zip(lines, step):
            text = axis.text(box.x + box.w / 2, y - height / 2, line, ha="center", va="center", fontsize=size,
                             fontweight=weight, color=TEXT, zorder=3)
            figure.layout_texts.append((text, box))
            y -= height

    used = []
    for box in diagram.boxes:
        if box.status not in used and box.status != "data":
            used.append(box.status)
    order = ["frozen", "finetuned", "new", "none"]
    handles = [Patch(facecolor=STATUS[key][1], edgecolor=STATUS[key][2], label=STATUS[key][0])
               for key in order if key in used]
    legend = figure.legend(handles=handles, loc="lower center", ncol=min(3, len(handles)), fontsize=LEGEND_SIZE,
                           frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.4)
    for text in legend.get_texts():
        figure.layout_texts.append((text, None))
    return figure


def layout_problems(figure, tolerance=0.5):
    """Labels outside the figure, outside their box, or overlapping another label (display pixels)."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    page = figure.bbox
    problems, extents = [], []
    for text, box in figure.layout_texts:
        extent = text.get_window_extent(renderer)
        label = repr(text.get_text())
        if (extent.x0 < page.x0 - tolerance or extent.x1 > page.x1 + tolerance
                or extent.y0 < page.y0 - tolerance or extent.y1 > page.y1 + tolerance):
            problems.append(f"{label} is clipped by the figure edge")
        if box is not None:
            axis = text.axes
            (bx0, by0), (bx1, by1) = axis.transData.transform([(box.x, box.y), (box.x + box.w, box.y + box.h)])
            if extent.x0 < bx0 + 2 or extent.x1 > bx1 - 2 or extent.y0 < by0 or extent.y1 > by1:
                problems.append(f"{label} does not fit inside box {box.key}")
        extents.append((label, extent))
    for index, (label, extent) in enumerate(extents):
        for other, other_extent in extents[index + 1:]:
            if extent.overlaps(other_extent) and (
                    min(extent.x1, other_extent.x1) - max(extent.x0, other_extent.x0) > tolerance
                    and min(extent.y1, other_extent.y1) - max(extent.y0, other_extent.y0) > tolerance):
                problems.append(f"{label} overlaps {other}")
    return problems


def save(diagram, directory):
    """Write <name>.png (200 dpi) and <name>.svg. Refuses to write a figure with a layout problem."""
    figure = render(diagram)
    problems = layout_problems(figure)
    if problems:
        raise ValueError(f"{diagram.name}: " + "; ".join(problems))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "svg"):
        path = directory / f"{diagram.name}.{suffix}"
        with matplotlib.rc_context({"svg.hashsalt": "cse480", "svg.fonttype": "path"}):
            figure.savefig(path, dpi=DPI, metadata={"Date": None} if suffix == "svg" else {"Software": None})
        paths.append(path)
    return paths


# ---- Building the column of boxes used by the classifiers ------------------------------------------------------------------

BOX_W = 5.7
BOX_H = 0.62
DATA_H = 0.42
GAP = 0.2
FOOTER = 0.42


def header(subtitle):
    """Space above the first box: the title plus one line per subtitle entry."""
    return 0.57 + 0.19 * len(subtitle)


def footer(statuses):
    """Space below the last box for the legend: one row up to three entries, two rows above that."""
    entries = len({key for key in statuses if key != "data"})
    return FOOTER if entries <= 3 else FOOTER + 0.25


def column(name, title, subtitle, rows, facts):
    """rows: (key, title, lines, status, is_data). Stacked from top to bottom with an arrow between rows."""
    heights = [DATA_H if row[4] else BOX_H for row in rows]
    total = header(subtitle) + sum(heights) + GAP * (len(rows) - 1) + footer(row[3] for row in rows)
    diagram = Diagram(name, title, subtitle, total, facts=facts)
    y = total - header(subtitle)
    for (key, box_title, lines, box_status, _), height in zip(rows, heights):
        y -= height
        diagram.boxes.append(Box(key, (FIG_WIDTH - BOX_W) / 2, y, BOX_W, height, box_title, lines, box_status))
        y -= GAP
    for upper, lower in zip(rows, rows[1:]):
        diagram.arrows.append((upper[0], lower[0], None))
    return diagram


def block_row(model, key, title, detail, prefixes, *, new=False, shape=None):
    """One box: title, a detail line with the output size, and a line with the count and status."""
    block_status = status(model, prefixes, new=new)
    number = count(model, prefixes)
    first = detail if shape is None else f"{detail}  →  {shape}"
    second = (f"{params_text(number)} · {STATUS_WORD[block_status]}" if block_status != "none"
              else "no parameters")
    return key, title, [first, second], block_status, False


def summary_line(total, trainable):
    return (f"Total {total:,} parameters · trainable {trainable:,} ({100 * trainable / total:.1f}%) · "
            f"frozen {total - trainable:,}")


def classifier_facts(network, figure, model, pretrained_weights, groups, head_text, input_text, output_text):
    """One row of architecture_summary.csv, derived from the block statuses."""
    total, trainable = totals(model)
    parts = {"frozen": [], "finetuned": [], "new": []}
    numbers = {"frozen": 0, "finetuned": 0, "new": 0}
    for label, prefixes, new in groups:
        block_status = status(model, prefixes, new=new)
        if block_status in parts:
            parts[block_status].append(label)
            numbers[block_status] += count(model, prefixes)
    if numbers["finetuned"] + numbers["new"] != trainable or numbers["frozen"] != total - trainable:
        raise ValueError(f"{network}: block statuses do not add up to the trainable count")
    return {"network": network, "figure": figure, "input": input_text, "output": output_text,
            "total_parameters": total, "trainable_parameters": trainable, "frozen_parameters": total - trainable,
            "pretrained_parameters": numbers["frozen"] + numbers["finetuned"], "new_parameters": numbers["new"],
            "pretrained_weights": pretrained_weights,
            "pretrained_parts": "; ".join(parts["frozen"] + parts["finetuned"]) or "none",
            "frozen_parts": "; ".join(parts["frozen"]) or "none",
            "fine_tuned_parts": "; ".join(parts["finetuned"]) or "none",
            "new_parts": "; ".join(parts["new"]) or "none", "head": head_text}


def _weights_name(architecture):
    spec = ARCHITECTURES[architecture]
    return f"{spec.enum_class}.{spec.enum_member}"


def _head_text(model):
    dropout, linear = model.backbone.get_submodule(model.head_path.removeprefix("backbone."))
    return f"Dropout(p={dropout.p:g}) + Linear({linear.in_features} → {linear.out_features})"


# ---- The seven networks -------------------------------------------------------------------------------------------------------

def resnet50_diagram():
    model = create_classifier("resnet50", weights=None)
    names = ["backbone.maxpool", "backbone.layer3", "backbone.layer4", "backbone.avgpool"]
    shapes = output_shapes(model, names, torch.zeros(1, 3, 224, 224))
    groups = [("stem (conv1, bn1)", ["backbone.conv1", "backbone.bn1"], False),
              ("layer1 to layer3", ["backbone.layer1", "backbone.layer2", "backbone.layer3"], False),
              ("layer4", ["backbone.layer4"], False), ("head", ["backbone.fc"], True)]
    check_partition(model, [prefixes for _, prefixes, _ in groups])
    total, trainable = totals(model)
    blocks = [len(model.backbone.get_submodule(f"layer{i}")) for i in range(1, 5)]
    rows = [
        ("input", "Input image", ["3 × 224 × 224, ImageNet normalisation"], "data", True),
        block_row(model, "stem", "Stem", "7 × 7 conv, stride 2 + BatchNorm + ReLU + 3 × 3 max pool",
                  groups[0][1], shape=size_text(shapes["backbone.maxpool"])),
        block_row(model, "layers", "Layers 1 to 3",
                  f"{blocks[0]} + {blocks[1]} + {blocks[2]} bottleneck residual blocks", groups[1][1],
                  shape=size_text(shapes["backbone.layer3"])),
        block_row(model, "layer4", "Layer 4", f"{blocks[3]} bottleneck residual blocks", groups[2][1],
                  shape=size_text(shapes["backbone.layer4"])),
        ("pool", "Global average pooling", [f"→ {shapes['backbone.avgpool'][0]} features", "no parameters"],
         "none", False),
        block_row(model, "head", "New classification head", _head_text(model), groups[3][1], new=True),
        ("output", "Output", [f"{shapes['output'][0]} breed scores (logits)"], "data", True),
    ]
    facts = classifier_facts("ResNet-50 classifier", "architecture_resnet50", model, _weights_name("resnet50"),
                             groups, _head_text(model), "3 × 224 × 224", f"{shapes['output'][0]} logits")
    return column("architecture_resnet50", "ResNet-50 classifier (convolutional)",
                  [summary_line(total, trainable), f"Pretrained weights: {_weights_name('resnet50')}"], rows, facts)


def _vit_rows(model, prefix, unfrozen, head_row, output_row):
    """Rows shared by the three ViT-B/16 diagrams. prefix is "backbone." for the classifiers, "" for Milestone 1."""
    layers = len(model.get_submodule(f"{prefix}encoder.layers"))
    frozen_layers = [f"{prefix}encoder.layers.encoder_layer_{i}" for i in range(layers - unfrozen)]
    open_layers = [f"{prefix}encoder.layers.encoder_layer_{i}" for i in range(layers - unfrozen, layers)]
    embedding = [f"{prefix}conv_proj", f"{prefix}class_token", f"{prefix}encoder.pos_embedding"]
    conv = model.get_submodule(f"{prefix}conv_proj")
    shapes = output_shapes(model, [f"{prefix}conv_proj", f"{prefix}encoder.ln"], torch.zeros(1, 3, 224, 224))
    tokens = shapes[f"{prefix}encoder.ln"]
    patches = shapes[f"{prefix}conv_proj"]
    groups = [("patch embedding, class token and position embedding", embedding, False)]
    rows = [("input", "Input image", ["3 × 224 × 224, ImageNet normalisation"], "data", True),
            block_row(model, "embed", "Patch embedding + class token + position embedding",
                      f"{conv.kernel_size[0]} × {conv.kernel_size[1]} conv, stride {conv.stride[0]}: "
                      f"{patches[1] * patches[2]} patches + 1 class token", embedding, shape=size_text(tokens))]
    if frozen_layers:
        label = f"encoder blocks 1 to {len(frozen_layers)}"
        groups.append((label, frozen_layers, False))
        rows.append(block_row(model, "frozen", f"Encoder blocks 1 to {len(frozen_layers)}",
                              "self-attention (12 heads) + MLP per block", frozen_layers, shape=size_text(tokens)))
    if open_layers:
        first = layers - unfrozen + 1
        label = f"encoder block {first}" if unfrozen == 1 else f"encoder blocks {first} to {layers}"
        groups.append((label, open_layers, False))
        rows.append(block_row(model, "open", label[0].upper() + label[1:],
                              "self-attention (12 heads) + MLP per block", open_layers, shape=size_text(tokens)))
    groups.append(("final LayerNorm", [f"{prefix}encoder.ln"], False))
    rows.append(block_row(model, "ln", "Final LayerNorm, then the class token is taken",
                          "normalise the 197 tokens and keep token 0", [f"{prefix}encoder.ln"],
                          shape=f"{tokens[1]} features"))
    return rows + [head_row, output_row], groups


def _vit_classifier_diagram(model, name, title, extra):
    head = model.head_path
    total, trainable = totals(model)
    unfrozen = sum(1 for index in range(12) if model.get_submodule(
        f"backbone.encoder.layers.encoder_layer_{index}").parameters().__next__().requires_grad)
    head_row = block_row(model, "head", "New classification head", _head_text(model), [head], new=True)
    output_row = ("output", "Output", ["37 breed scores (logits)"], "data", True)
    rows, groups = _vit_rows(model, "backbone.", unfrozen, head_row, output_row)
    groups.append(("head", [head], True))
    check_partition(model, [prefixes for _, prefixes, _ in groups])
    rows_output = output_shapes(model, [], torch.zeros(1, 3, 224, 224))["output"]
    facts = classifier_facts(title.split(" (")[0], name, model, _weights_name("vit_b_16"), groups,
                             _head_text(model), "3 × 224 × 224", f"{rows_output[0]} logits")
    return column(name, title, [summary_line(total, trainable), f"Pretrained weights: {_weights_name('vit_b_16')}"
                                + extra], rows, facts)


def vit_b16_diagram():
    model = create_classifier("vit_b_16", weights=None)
    return _vit_classifier_diagram(model, "architecture_vit_b16", "ViT-B/16 classifier (transformer)", "")


def vit_b16_tuned_diagram(source="."):
    chosen = read_json(Path(source) / CHOSEN_SEARCH_SETTING)
    trial = SimpleNamespace(**chosen["settings"])
    model = build_search_model(trial, weights=None)
    diagram = _vit_classifier_diagram(
        model, "architecture_vit_b16_tuned",
        f"ViT-B/16 tuned setting ({chosen['trial_id']}, {trial.unfrozen_blocks} unfrozen blocks)",
        f" · head dropout {trial.dropout:g}")
    diagram.facts["network"] = f"ViT-B/16 tuned classifier ({chosen['trial_id']})"
    return diagram


def efficientnet_b0_diagram():
    model = create_classifier("efficientnet_b0", weights=None)
    names = ["backbone.features.0", "backbone.features.6", "backbone.features.7", "backbone.features.8",
             "backbone.avgpool"]
    shapes = output_shapes(model, names, torch.zeros(1, 3, 224, 224))
    stages = [f"backbone.features.{i}" for i in range(1, 7)]
    groups = [("stem (features.0)", ["backbone.features.0"], False), ("features.1 to features.6", stages, False),
              ("features.7", ["backbone.features.7"], False), ("features.8", ["backbone.features.8"], False),
              ("head", ["backbone.classifier"], True)]
    check_partition(model, [prefixes for _, prefixes, _ in groups])
    total, trainable = totals(model)
    blocks = [len(model.backbone.features[i]) for i in range(1, 8)]
    rows = [
        ("input", "Input image", ["3 × 224 × 224, ImageNet normalisation"], "data", True),
        block_row(model, "stem", "Stem (features.0)", "3 × 3 conv, stride 2 + BatchNorm + SiLU", groups[0][1],
                  shape=size_text(shapes["backbone.features.0"])),
        block_row(model, "stages", "MBConv stages 1 to 6 (features.1 to features.6)",
                  f"{sum(blocks[:6])} inverted-residual blocks with squeeze-and-excitation", stages,
                  shape=size_text(shapes["backbone.features.6"])),
        block_row(model, "stage7", "MBConv stage 7 (features.7)", f"{blocks[6]} inverted-residual block",
                  groups[2][1], shape=size_text(shapes["backbone.features.7"])),
        block_row(model, "conv", "Final 1 × 1 convolution (features.8)", "1 × 1 conv + BatchNorm + SiLU",
                  groups[3][1], shape=size_text(shapes["backbone.features.8"])),
        ("pool", "Global average pooling", [f"→ {shapes['backbone.avgpool'][0]} features", "no parameters"],
         "none", False),
        block_row(model, "head", "New classification head", _head_text(model), groups[4][1], new=True),
        ("output", "Output", [f"{shapes['output'][0]} breed scores (logits)"], "data", True),
    ]
    facts = classifier_facts("EfficientNet-B0 classifier", "architecture_efficientnet_b0", model,
                             _weights_name("efficientnet_b0"), groups, _head_text(model), "3 × 224 × 224",
                             f"{shapes['output'][0]} logits")
    return column("architecture_efficientnet_b0", "EfficientNet-B0 classifier (convolutional, our choice)",
                  [summary_line(total, trainable), f"Pretrained weights: {_weights_name('efficientnet_b0')}"],
                  rows, facts)


def milestone1_knn_setting(source="."):
    """The K and distance chosen on VAL for the ViT feature set in Milestone 1 (Table 1.2)."""
    with (Path(source) / M1_TABLE_1_2).open(encoding="utf-8", newline="") as stream:
        row, = [row for row in csv.DictReader(stream) if row["feature_key"] == "vit"]
    return int(row["tuned_K"]), row["tuned_distance"]


def milestone1_vit_diagram(source="."):
    """The frozen ViT-B/16 feature extractor of Milestone 1, as recorded in features/vit_model_metadata.json."""
    metadata = read_json(Path(source) / M1_VIT_METADATA)
    if (metadata["architecture"] != "torchvision.models.vit_b_16" or metadata["classifier_head"] != "torch.nn.Identity"
            or metadata["parameters_frozen"] is not True):
        raise ValueError("features/vit_model_metadata.json does not describe a frozen ViT-B/16 without a head")
    model = models.vit_b_16(weights=None)
    model.heads = nn.Identity()
    model.requires_grad_(False)
    model.eval()
    output = output_shapes(model, [], torch.zeros(1, 3, 224, 224))["output"]
    if output[0] != metadata["output_dimension"]:
        raise ValueError("The rebuilt extractor does not give the recorded feature size")
    total, trainable = totals(model)
    k, distance = milestone1_knn_setting(source)
    head_row = ("knn", f"Cached feature vector → {distance} K-NN (K = {k}), written from scratch",
                [f"{output[0]} features per image, cached once on disk; the TRAIN vectors are the memory",
                 "no learned parameters"], "none", False)
    output_row = ("output", "Output", [f"predicted breed (majority vote of the {k} nearest TRAIN images)"], "data",
                  True)
    rows, groups = _vit_rows(model, "", 0, head_row, output_row)
    check_partition(model, [prefixes for _, prefixes, _ in groups])
    facts = classifier_facts("Milestone 1 frozen ViT-B/16 feature extractor + K-NN", "architecture_m1_vit_extractor",
                             model, metadata["pretrained_weights"], groups,
                             f"none (classifier head replaced by Identity); {distance} K-NN with K = {k} on the features",
                             "3 × 224 × 224", f"{output[0]}-dimensional feature vector (class token)")
    return column("architecture_m1_vit_extractor", "Milestone 1: frozen ViT-B/16 feature extractor + K-NN",
                  [summary_line(total, trainable), f"Pretrained weights: {metadata['pretrained_weights']} · "
                   "no training or fine-tuning"], rows, facts)


def unet_diagram():
    model = segmentation_models.build_unet(weights=None)
    report = segmentation_models.parameter_report(model)
    shapes = segmentation_models.block_shapes(model)
    origin = {row["block"]: row["origin"] for row in report["blocks"]}
    total, trainable = totals(model)
    left_x, right_x, width, height, gap = 0.12, 3.43, 2.95, 0.6, 0.17
    rows = 7
    subtitle = [summary_line(total, trainable) + " (every layer is trained)",
                f"Encoder weights: {segmentation_models.ENCODER_ENUM} · decoder and head are new",
                "Horizontal arrows: skip connections (the encoder map is concatenated in the decoder)"]
    top = header(subtitle) + 0.05
    diagram_height = top + rows * height + (rows - 1) * gap + FOOTER + 0.1

    def y(row):
        return diagram_height - top - (row + 1) * height - row * gap

    def block(key, x, row, title, prefixes, shape, detail):
        new = all(origin[prefix] == "new" for prefix in prefixes)
        block_status = status(model, prefixes, new=new)
        lines = [f"{detail}  →  {size_text(shape)}" if detail else f"→ {size_text(shape)}",
                 f"{params_text(count(model, prefixes))} · {STATUS_WORD[block_status]}"]
        return Box(key, x, y(row), width, height, title, lines, block_status)

    layer_blocks = [len(model.encoder.get_submodule(f"layer{i}")) for i in range(1, 5)]
    boxes = [
        Box("input", left_x, y(1), width, height, "Input image", ["3 × 256 × 256", "ImageNet normalisation"], "data"),
        block("stem", left_x, 2, "Encoder stem", ["encoder.conv1", "encoder.bn1"], shapes["encoder.bn1"],
              "7 × 7 conv, stride 2"),
        block("l1", left_x, 3, "Encoder layer 1", ["encoder.layer1"], shapes["encoder.layer1"],
              f"max pool + {layer_blocks[0]} blocks"),
        block("l2", left_x, 4, "Encoder layer 2", ["encoder.layer2"], shapes["encoder.layer2"],
              f"{layer_blocks[1]} residual blocks"),
        block("l3", left_x, 5, "Encoder layer 3", ["encoder.layer3"], shapes["encoder.layer3"],
              f"{layer_blocks[2]} residual blocks"),
        block("l4", left_x, 6, "Encoder layer 4 (bottleneck)", ["encoder.layer4"], shapes["encoder.layer4"],
              f"{layer_blocks[3]} residual blocks"),
        block("d1", right_x, 5, "Decoder stage 1", ["decoder.0"], shapes["decoder.0"], "up ×2, concat, 2 convs"),
        block("d2", right_x, 4, "Decoder stage 2", ["decoder.1"], shapes["decoder.1"], "up ×2, concat, 2 convs"),
        block("d3", right_x, 3, "Decoder stage 3", ["decoder.2"], shapes["decoder.2"], "up ×2, concat, 2 convs"),
        block("d4", right_x, 2, "Decoder stage 4", ["decoder.3"], shapes["decoder.3"], "up ×2, concat, 2 convs"),
        block("d5", right_x, 1, "Decoder stage 5 (no skip)", ["decoder.4"], shapes["decoder.4"], "up ×2, 2 convs"),
        block("head", right_x, 0, "New 1 × 1 conv head", ["head"], shapes["head"], "3 class scores per pixel"),
    ]
    groups = [["encoder.conv1", "encoder.bn1"], *[[f"encoder.layer{i}"] for i in range(1, 5)],
              *[[f"decoder.{i}"] for i in range(5)], ["head"]]
    check_partition(model, groups)
    diagram = Diagram("architecture_unet_resnet34", "U-Net with a ResNet-34 encoder (semantic segmentation)",
                      subtitle, diagram_height, boxes=boxes)
    chain = ["input", "stem", "l1", "l2", "l3", "l4"]
    diagram.arrows += [(a, b, None) for a, b in zip(chain, chain[1:])]
    diagram.arrows.append(("l4:right", "d1:bottom", None))
    decoder = ["d1", "d2", "d3", "d4", "d5", "head"]
    diagram.arrows += [(a, b, None) for a, b in zip(decoder, decoder[1:])]
    for encoder, decoder_key in (("l3", "d1"), ("l2", "d2"), ("l1", "d3"), ("stem", "d4")):
        # Decoder stage k concatenates the encoder map of the same height and width (same row).
        diagram.arrows.append((f"{encoder}:right", f"{decoder_key}:left", None))
    pretrained = report["pretrained"]
    diagram.facts = {
        "network": "U-Net with ResNet-34 encoder", "figure": diagram.name, "input": "3 × 256 × 256",
        "output": f"{size_text(shapes['output'])} logits (pet, background, border)",
        "total_parameters": total, "trainable_parameters": trainable, "frozen_parameters": total - trainable,
        "pretrained_parameters": pretrained, "new_parameters": report["new"],
        "pretrained_weights": segmentation_models.ENCODER_ENUM,
        "pretrained_parts": "encoder (ResNet-34 conv1, bn1, layer1 to layer4)", "frozen_parts": "none",
        "fine_tuned_parts": "encoder (ResNet-34 conv1, bn1, layer1 to layer4)",
        "new_parts": "decoder stages 1 to 5; 1 × 1 conv head",
        "head": f"Conv2d({model.head.in_channels} → {model.head.out_channels}, 1 × 1)"}
    if diagram.facts["new_parameters"] + pretrained != total:
        raise ValueError("U-Net counts do not add up")
    return diagram


def maskrcnn_diagram(min_size=512, max_size=853):
    model = instance_models.build_maskrcnn(min_size=min_size, max_size=max_size, weights=None)
    report = instance_models.parameter_report(model)
    shapes = instance_models.block_shapes(model)
    origin = {row["block"]: row["origin"] for row in report["blocks"]}
    total, trainable = totals(model)
    check_partition(model, [[name] for name, _, _ in instance_models.BLOCKS])
    full_x, full_w, height, gap = 0.4, 5.7, 0.6, 0.2
    left_x, right_x, half_w = 0.12, 3.33, 3.05
    subtitle = [summary_line(total, trainable) + " (every parameter is trained)",
                f"Pretrained weights: {COCO_WEIGHT_ENUM} (COCO includes cats and dogs)",
                "The box and mask predictors are new, for 2 classes (background and pet)"]
    top = header(subtitle) + 0.05
    rows = 8
    diagram_height = top + rows * height + (rows - 1) * gap + FOOTER + 0.1

    def y(row):
        return diagram_height - top - (row + 1) * height - row * gap

    def block(key, x, w, row, title, name, detail):
        block_status = status(model, [name], new=origin[name] == "new")
        return Box(key, x, y(row), w, height, title,
                   [detail, f"{params_text(count(model, [name]))} · {STATUS_WORD[block_status]}"], block_status)

    body, fpn = shapes["backbone.body"], shapes["backbone.fpn"]
    levels = ", ".join(f"{value[1]} × {value[2]}" for value in fpn.values())
    box_pool, mask_pool = shapes["roi_heads.box_roi_pool"], shapes["roi_heads.mask_roi_pool"]
    box_head, mask_head = shapes["roi_heads.box_head"], shapes["roi_heads.mask_head"]
    scores, deltas = shapes["roi_heads.box_predictor"]
    masks = shapes["roi_heads.mask_predictor"]
    boxes = [
        Box("input", full_x, y(0), full_w, height, "Input image and transform",
            [f"example {size_text(shapes['input'])} image → resized and padded to {size_text(shapes['transform'])}",
             f"shorter side {min_size}, longer side at most {max_size}, ImageNet normalisation · no parameters"],
            "none"),
        block("body", full_x, full_w, 1, "ResNet-50 backbone (BatchNorm frozen as FrozenBatchNorm2d)", "backbone.body",
              f"feature maps C2 to C5 with {', '.join(str(v[0]) for v in body.values())} channels"),
        block("fpn", full_x, full_w, 2, "Feature pyramid network (FPN)", "backbone.fpn",
              f"{len(fpn)} maps with {next(iter(fpn.values()))[0]} channels: {levels}"),
        block("rpn", full_x, full_w, 3, "Region proposal network (RPN)", "rpn",
              "3 × 3 conv + objectness and box offsets per anchor → proposals"),
        Box("boxpool", left_x, y(4), half_w, height, "Box RoIAlign",
            [f"proposals + FPN maps → {size_text(box_pool[1:])} per proposal", "no parameters"], "none"),
        Box("maskpool", right_x, y(4), half_w, height, "Mask RoIAlign",
            [f"boxes + FPN maps → {size_text(mask_pool[1:])} per box", "no parameters"], "none"),
        block("boxhead", left_x, half_w, 5, "Box head", "roi_heads.box_head",
              f"2 fully connected layers → {box_head[1]}"),
        block("maskhead", right_x, half_w, 5, "Mask head", "roi_heads.mask_head",
              f"4 conv 3 × 3 → {size_text(mask_head[1:])}"),
        block("boxpred", left_x, half_w, 6, "New box predictor", "roi_heads.box_predictor",
              f"{scores[1]} class scores + {deltas[1]} box offsets"),
        block("maskpred", right_x, half_w, 6, "New mask predictor", "roi_heads.mask_predictor",
              f"deconv 2 × 2 + conv 1 × 1 → {size_text(masks[1:])}"),
        Box("output", full_x, y(7), full_w, height, "Output per detected pet",
            ["box, class (pet) and score; the 28 × 28 mask is pasted into the image at its box",
             "classes: background and pet"], "data"),
    ]
    diagram = Diagram("architecture_maskrcnn_resnet50_fpn", "Mask R-CNN with a ResNet-50 FPN backbone",
                      subtitle, diagram_height, boxes=boxes)
    diagram.arrows += [("input", "body", None), ("body", "fpn", None), ("fpn", "rpn", None),
                       ("rpn:bottom", "boxpool:top", None), ("rpn:bottom", "maskpool:top", None),
                       ("boxpool", "boxhead", None), ("boxhead", "boxpred", None),
                       ("maskpool", "maskhead", None), ("maskhead", "maskpred", None),
                       ("boxpred:bottom", "output:top", None), ("maskpred:bottom", "output:top", None)]
    pretrained_parts = [name for name, _, block_origin in instance_models.BLOCKS if block_origin != "new"]
    new_parts = [name for name, _, block_origin in instance_models.BLOCKS if block_origin == "new"]
    diagram.facts = {
        "network": "Mask R-CNN ResNet-50 FPN", "figure": diagram.name,
        "input": f"RGB image of any size, resized to shorter side {min_size} (longer side at most {max_size})",
        "output": "per detected pet: box, class score and 28 × 28 mask pasted at the original size",
        "total_parameters": total, "trainable_parameters": trainable, "frozen_parameters": total - trainable,
        "pretrained_parameters": report["pretrained"], "new_parameters": report["new"],
        "pretrained_weights": COCO_WEIGHT_ENUM,
        "pretrained_parts": "; ".join(pretrained_parts), "frozen_parts": "none (only BatchNorm statistics are fixed)",
        "fine_tuned_parts": "; ".join(pretrained_parts), "new_parts": "; ".join(new_parts),
        "head": (f"FastRCNNPredictor({model.roi_heads.box_predictor.cls_score.in_features} → "
                 f"{model.roi_heads.box_predictor.cls_score.out_features} classes) and "
                 f"MaskRCNNPredictor(256 → {model.roi_heads.mask_predictor.mask_fcn_logits.out_channels} classes)")}
    return diagram


def all_diagrams(source="."):
    """The seven diagrams in report order."""
    return [vit_b16_diagram(), resnet50_diagram(), efficientnet_b0_diagram(), vit_b16_tuned_diagram(source),
            unet_diagram(), maskrcnn_diagram(), milestone1_vit_diagram(source)]
