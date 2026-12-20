"""Exercise the shared engine with bounded synthetic images and optional VAL inference."""

from dataclasses import replace
import gc
from hashlib import sha256
from time import perf_counter

import torch
from torch import nn

from .model_inspection import inspect_model
from .training_config import PREPROCESSING_SHA256, fingerprint
from .training_engine import ClassificationTrainer, evaluate, train_epoch
from .training_synthetic import ToyDataset


class SyntheticImages(ToyDataset):
    def __getitem__(self, index):
        seed = index + (1 if self.split == "train" else 1001)
        images = torch.randn((3, 224, 224), generator=torch.Generator().manual_seed(seed))
        return images, torch.tensor(self.metadata(index).class_id, dtype=torch.int64)


def smoke_trainer(factory, configuration, source_sha256, device, precision, batch_size, effective):
    config = replace(configuration, precision=precision, physical_batch_size=batch_size,
                     effective_batch_size=effective, max_epochs=1, allow_fp32_fallback=False)
    trainer = ClassificationTrainer(
        config, factory, SyntheticImages("train", size=effective), SyntheticImages("val", size=1),
        architecture_id=factory.architecture_id,
        dataset_provenance={"kind": "synthetic", "dataset_sha256": fingerprint("synthetic-224-rgb-smoke-v1")},
        source_sha256=source_sha256, preprocessing_sha256=PREPROCESSING_SHA256, device=device,
        fp16_verified=precision == "fp16",
    )
    if trainer.scaler is not None:
        # Fixed conservative scale for one bounded update. Production defaults stay in the engine.
        trainer.scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
    if trainer.context["architecture"]["parameter_layout_sha256"] != trainer.model.provenance["parameter_layout_sha256"]:
        raise ValueError("Factory and trainer parameter-layout fingerprints differ")
    return trainer


def _hash(value):
    return sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _snapshot(named_tensors):
    return {name: _hash(value) for name, value in named_tensors}


def run_smoke_step(trainer):
    """Perform exactly one optimizer update and one engine validation forward."""
    model, device = trainer.model, trainer.device
    initial_scale = trainer.scaler.get_scale() if trainer.scaler is not None else None
    frozen = [(name, value) for name, value in model.named_parameters() if not value.requires_grad]
    trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    frozen_norms = [(name, module) for name, module in model.named_modules()
                    if isinstance(module, nn.modules.batchnorm._BatchNorm) and name in model.frozen_modules]
    norm_buffers = [(f"{name}.{field}", value) for name, module in frozen_norms
                    for field, value in module.named_buffers(recurse=False)]
    original_frozen, original_norms = _snapshot(frozen), _snapshot(norm_buffers)
    original_trainable = _snapshot(trainable)
    model.train()
    model.eval()
    model.train()
    model.train()
    if any(module.training for _, module in frozen_norms):
        raise ValueError("Repeated train() put a frozen BatchNorm module into train mode")

    def now():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    forwards, backwards, outputs, handles = [], [], [], []
    start_forward = start_backward = 0.0
    remaining = len(trainable)

    def before_forward(module, inputs):
        nonlocal start_forward
        start_forward = now()

    def before_backward(gradient):
        nonlocal start_backward
        start_backward = now()

    def after_forward(module, inputs, logits):
        forwards.append(now() - start_forward)
        outputs.append({"shape": list(logits.shape), "dtype": str(logits.dtype)})
        handles.append(logits.register_hook(before_backward))

    def accumulate(parameter):
        nonlocal remaining
        remaining -= 1
        if remaining == 0:
            backwards.append(now() - start_backward)
            remaining = len(trainable)

    if device.type == "cuda":
        free, capacity = torch.cuda.mem_get_info(device)
    else:
        free, capacity = None, None
    try:
        handles.extend((model.register_forward_pre_hook(before_forward), model.register_forward_hook(after_forward)))
        handles.extend(value.register_post_accumulate_grad_hook(accumulate) for _, value in trainable)
        result = train_epoch(model, trainer.train_loader, trainer.optimizer, trainer.config, device,
                             trainer.precision, trainer.scaler)
    finally:
        for handle in handles:
            handle.remove()
    try:
        changed = sum(_hash(value) != original_trainable[name] for name, value in trainable)
        frozen_ok = original_frozen == _snapshot(frozen) and all(value.grad is None for _, value in frozen)
        norm_ok = original_norms == _snapshot(norm_buffers) and all(not module.training for _, module in frozen_norms)
        before_val = _snapshot(model.state_dict().items())
        validation = evaluate(model, trainer.val_loader, device, trainer.precision)
        val_ok = before_val == _snapshot(model.state_dict().items()) and all(
            not module.training for module in model.modules())
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError("CUDA OOM after the optimizer attempt; no smaller-batch retry") from error
    if (result["attempted_steps"] != 1 or result["successful_steps"] != 1 or not changed
            or not frozen_ok or not norm_ok or not val_ok or len(backwards) != len(forwards)):
        raise ValueError(f"Unexpected synthetic step or frozen state: {result}; changed={changed}; "
                         f"frozen={frozen_ok}; batchnorm={norm_ok}; validation={val_ok}")
    expected_dtype = "torch.float16" if trainer.precision == "fp16" else "torch.float32"
    if not outputs or any(output["dtype"] != expected_dtype for output in outputs):
        raise ValueError(f"Unexpected logit dtype for {trainer.precision}: {outputs}")
    return {"status": "PASS", "optimization_data": "synthetic", "device": str(device),
            "precision": trainer.precision, "scaler_initial_scale": initial_scale,
            "physical_batch_size": trainer.config.physical_batch_size,
            "effective_batch_size": trainer.config.effective_batch_size, "microbatches": len(forwards),
            "train_outputs": outputs, "optimizer_updates": result["successful_steps"], "train_loss": result["loss"],
            "changed_trainable_parameter_tensors": changed, "frozen_parameters_unchanged": frozen_ok,
            "frozen_batchnorm_unchanged": norm_ok, "frozen_batchnorm_modules": len(frozen_norms),
            "validation_model_state_unchanged": val_ok, "synthetic_validation_loss": validation["loss"],
            "forward_seconds": sum(forwards), "backward_seconds": sum(backwards),
            "validation_forward_seconds": validation["inference_seconds"], "train_epoch_seconds": result["elapsed_seconds"],
            "gpu_free_bytes_before_step": free, "gpu_capacity_bytes": capacity,
            "peak_allocated_bytes": result["peak_allocated_bytes"], "peak_reserved_bytes": result["peak_reserved_bytes"]}


def val_preview(model, dataset, device):
    if dataset.split != "val":
        raise PermissionError("Use the verified VAL adapter for the forward-only example")
    image, _ = dataset[0]
    model.eval()
    with torch.inference_mode():
        output = model(image.unsqueeze(0).to(device))
    if output.shape != (1, 37) or not torch.isfinite(output).all().item():
        raise ValueError("VAL preprocessing smoke check expected finite [1, 37] logits")
    return {"input_shape": list(image.shape), "input_dtype": str(image.dtype),
            "output_shape": list(output.shape), "finite_logits": True, "images": 1, "split": "val"}


def verify_architecture(factory, config, source_sha256, device, *, fp16_supported=False, preview=None):
    """Limit each architecture to one FP32 and at most two successful FP16 updates."""
    device = torch.device(device)

    def attempt(precision, batch, effective, inspect):
        trainer = smoke_trainer(factory, config, source_sha256, device, precision, batch, effective)
        details = example = None
        if inspect:
            image, _ = SyntheticImages("val", size=1)[0]
            details = inspect_model(trainer.model, image.unsqueeze(0).to(device))
            if preview is not None:
                example = val_preview(trainer.model, preview, device)
        return run_smoke_step(trainer), details, example

    def run(precision, batch, effective, inspect=False):
        try:
            return attempt(precision, batch, effective, inspect)
        except torch.cuda.OutOfMemoryError as error:
            return {"status": "OOM", "precision": precision, "physical_batch_size": batch,
                    "effective_batch_size": effective, "reason": str(error)}, None, None
        except Exception as error:
            return {"status": "FAIL", "precision": precision, "physical_batch_size": batch,
                    "effective_batch_size": effective, "error_type": type(error).__name__, "reason": str(error)}, None, None
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    fp32, inspection, example = run("fp32", 2, 2, inspect=True)
    small = {"status": "NOT_RUN", "reason": "Current runtime FP16 probe did not pass"}
    feasibility = []
    if fp16_supported and device.type == "cuda" and fp32["status"] == "PASS":
        small, _, _ = run("fp16", 2, 2)
        if small["status"] == "PASS":
            for physical in (16, 8, 4, 2):
                record, _, _ = run("fp16", physical, 16)
                feasibility.append(record)
                if record["status"] != "OOM":
                    break
    amp_pass = small["status"] == "PASS" and feasibility and feasibility[-1]["status"] == "PASS"
    status = ("PASS" if fp32["status"] == "PASS" and (amp_pass or not fp16_supported) else "FAIL")
    return {"status": status, "architecture": factory.architecture, "inspection": inspection, "val_example": example,
            "fp32": fp32, "small_fp16": small, "fp16_feasibility": feasibility,
            "actual_test_tensors_loaded": 0, "actual_test_metrics_computed": 0,
            "real_training_performed": False, "smoke_models_discarded": True}
