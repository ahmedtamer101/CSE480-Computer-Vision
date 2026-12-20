"""Observe model shapes and record parameter, buffer and checkpoint costs."""

import torch
from torch import nn
from torchvision.ops import StochasticDepth


DIAGRAM_PATHS = {
    "resnet50": ("maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"),
    "vit_b_16": ("conv_proj", "encoder.dropout", "encoder.layers.encoder_layer_0",
                 "encoder.layers.encoder_layer_11", "encoder.ln", "heads"),
    "efficientnet_b0": (*(f"features.{index}" for index in range(9)), "avgpool", "classifier"),
}
DETAIL_PATHS = {
    "resnet50": ("conv1", "bn1", "relu", "layer1.0.conv1", "layer1.0.conv2", "layer1.0.conv3",
                 "layer1.0.downsample", "layer1.0"),
    "vit_b_16": ("encoder.layers.encoder_layer_0.ln_1", "encoder.layers.encoder_layer_0.self_attention",
                 "encoder.layers.encoder_layer_0.mlp.0", "encoder.layers.encoder_layer_0.mlp"),
    "efficientnet_b0": ("features.7.0.block.0", "features.7.0.block.1", "features.7.0.block.2.fc1",
                        "features.7.0.block.2.fc2", "features.7.0.block.2", "features.7.0.block.3"),
}


def parameter_counts(model):
    parameters = tuple(model.parameters())
    trainable = [value for value in parameters if value.requires_grad]
    total = sum(value.numel() for value in parameters)
    count = sum(value.numel() for value in trainable)
    return {"total": total, "trainable": count, "frozen": total - count,
            "head": sum(value.numel() for value in model.get_submodule(model.head_path).parameters()),
            "parameter_bytes": sum(value.numel() * value.element_size() for value in parameters),
            "buffer_bytes": sum(value.numel() * value.element_size() for value in model.buffers())}


def checkpoint_estimate(model, counts):
    state_bytes = sum(value.numel() * value.element_size() for value in model.state_dict().values())
    trainable_tensors = sum(value.requires_grad for value in model.parameters())
    adamw_bytes = 8 * counts["trainable"] + 4 * trainable_tensors
    generation = state_bytes + adamw_bytes
    return {"model_state_bytes": state_bytes, "adamw_state_bytes": adamw_bytes,
            "estimated_epoch_tensor_bytes": generation, "one_15_epoch_trial_bytes": 15 * generation,
            "eight_15_epoch_trials_bytes": 8 * 15 * generation, "thirty_15_epoch_trials_bytes": 30 * 15 * generation,
            "excludes": "Serialization metadata, RNG, scaler, scheduler, logs and incomplete generations"}


def _tensor_shapes(value):
    if isinstance(value, torch.Tensor):
        return [list(value.shape)]
    if isinstance(value, (tuple, list)):
        return [shape for item in value for shape in _tensor_shapes(item)]
    return []


def _stochastic_modules(model, modules):
    observations = []
    for name, module in modules:
        if isinstance(module, (nn.Dropout, StochasticDepth)):
            row = {"path": name, "type": type(module).__name__, "p": module.p,
                   "module_in_train_mode": name not in model.frozen_modules}
            if isinstance(module, StochasticDepth):
                block = model.get_submodule(name.rsplit(".", 1)[0])
                row["used_by_residual_branch"] = bool(block.use_res_connect)
            observations.append(row)
    return observations


def inspect_model(model, batch):
    """Collect actual shapes and release hooks even when the forward fails."""
    architecture = model.provenance["architecture"]
    main = DIAGRAM_PATHS[architecture]
    modules = tuple(model.named_modules())
    captured = {}
    modes = [(module, module.training) for _, module in modules]
    handles = []

    def observe(path):
        def hook(module, inputs, output):
            captured[path] = {"module": type(module).__name__, "inputs": _tensor_shapes(inputs),
                              "outputs": _tensor_shapes(output)}
        return hook

    try:
        model.eval()
        for path in (*main, *DETAIL_PATHS[architecture]):
            handles.append(model.backbone.get_submodule(path).register_forward_hook(observe(path)))
        with torch.inference_mode():
            logits = model(batch)
        if logits.shape != (len(batch), 37) or not logits.isfinite().all().item():
            raise ValueError("Expected finite [B, 37] logits in the architecture inspection")
    finally:
        for handle in handles:
            handle.remove()
        for module, mode in modes:
            module.training = mode
    counts = parameter_counts(model)
    architecture_settings = {}
    if architecture == "vit_b_16":
        vit = model.backbone
        architecture_settings = {
            "patch_size": vit.patch_size, "image_patch_count": (batch.shape[-2] // vit.patch_size)
            * (batch.shape[-1] // vit.patch_size), "class_token_shape": list(vit.class_token.shape),
            "position_embedding_shape": list(vit.encoder.pos_embedding.shape),
            "encoder_blocks": len(vit.encoder.layers),
            "attention_heads": vit.encoder.layers[0].self_attention.num_heads,
        }
    return {"status": "PASS", "model": model.provenance, "input_shape": list(batch.shape),
            "output_shape": list(logits.shape), "diagram": [{"path": name, **captured[name]} for name in main],
            "hook_observations": captured, "architecture_settings": architecture_settings,
            "module_hierarchy": str(model.backbone), "classification_head": str(model.get_submodule(model.head_path)),
            "parameters": counts, "trainable_roots": list(model.trainable_roots),
            "trainable_modules": [name for name, module in modules
                                  if any(value.requires_grad for value in module.parameters(recurse=False))],
            "stochastic_modules": _stochastic_modules(model, modules),
            "checkpoint_estimate": checkpoint_estimate(model, counts)}
