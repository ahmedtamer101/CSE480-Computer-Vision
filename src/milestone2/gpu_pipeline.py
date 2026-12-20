"""Verify a bounded sample of the frozen TRAIN and VAL pipeline on CUDA."""

from dataclasses import asdict
from hashlib import sha256

from .gpu_environment import require


def reject_default_test_access(dataset_type, verified, preprocessing):
    try:
        dataset_type(verified, "test", preprocessing)
    except PermissionError:
        return True
    raise RuntimeError("The actual TEST adapter opened without final-evaluation access")


def check_transfers(verified, preprocessing, config, device):
    import torch

    from .classification import OxfordPetClassificationDataset, make_classification_loader
    from .classification_verification import check_batch, check_train_order

    sizes = {"train": 2944, "val": 736}
    require(len(verified.class_names) == 37 and all(len(verified.records(split)) == size for split, size in sizes.items()),
            "Classification split counts or breed count differ from the verified pipeline")
    require(config["batch_size"] == 16 and config["batches_per_split"] == 2 and config["seed"] == 42,
            "Use the frozen Phase 1D batch and seed settings")
    test_rejected = reject_default_test_access(OxfordPetClassificationDataset, verified, preprocessing)
    datasets = {split: OxfordPetClassificationDataset(verified, split, preprocessing) for split in sizes}
    device = torch.device(device)
    require(device.type == "cuda", "The transfer check requires a CUDA device")
    val = datasets["val"]
    split_reports = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["seed"])
        before, label_before = val[0]
        torch.random.default_generator.manual_seed(config["seed"] + 1)
        after, label_after = val[0]
        require(torch.equal(before, after) and torch.equal(label_before, label_after),
                "VAL preprocessing changed after reseeding")
        torch.random.default_generator.manual_seed(config["seed"])
        train_order = check_train_order(datasets["train"])
        for split, dataset in datasets.items():
            loader, settings = make_classification_loader(
                dataset, batch_size=config["batch_size"], seed=config["seed"], shuffle=False,
                num_workers=0, pin_memory=True, persistent_workers=False,
            )
            batches = []
            iterator = iter(loader)
            for batch_index in range(config["batches_per_split"]):
                images, labels = next(iterator)
                start = batch_index * settings.batch_size
                rows = [dataset.metadata(index) for index in range(start, start + settings.batch_size)]
                cpu_contract = check_batch(images, labels, rows)
                require(all(row.split == split and row.matrix_row == start + offset for offset, row in enumerate(rows)),
                        f"Unexpected dataset identity at {split} batch {batch_index}")
                require(images.is_pinned() and labels.is_pinned(), f"Pinned CPU tensors unavailable for {split}")
                gpu_images = images.to(device, non_blocking=True)
                gpu_labels = labels.to(device, non_blocking=True)
                torch.cuda.synchronize(device)
                require(gpu_images.device == gpu_labels.device == device and
                        gpu_images.shape == images.shape and gpu_labels.shape == labels.shape and
                        gpu_images.dtype == torch.float32 and gpu_labels.dtype == torch.int64 and
                        torch.isfinite(gpu_images).all().item() and
                        torch.all((gpu_labels >= 0) & (gpu_labels < len(dataset.class_names))).item(),
                        f"Invalid CUDA tensor contract at {split} batch {batch_index}")
                returned_images, returned_labels = gpu_images.cpu(), gpu_labels.cpu()
                before_digest = sha256(images.contiguous().numpy().tobytes()).hexdigest()
                after_digest = sha256(returned_images.contiguous().numpy().tobytes()).hexdigest()
                require(before_digest == after_digest and torch.equal(labels, returned_labels),
                        f"CUDA round trip changed image bytes or labels at {split} batch {batch_index}")
                batches.append({"batch_index": batch_index, "cpu_tensor_contract": cpu_contract,
                                "device": str(device), "finite": True, "pinned": True, "labels_in_bounds": True,
                                "cpu_images_sha256": before_digest, "roundtrip_images_sha256": after_digest,
                                "labels_before": labels.tolist(), "labels_roundtrip": returned_labels.tolist(),
                                "rows": [asdict(row) for row in rows]})
            split_reports[split] = {"settings": asdict(settings), "non_blocking": True,
                                    "cuda_synchronized": True, "batches": batches}
    return {"device": str(device), "val_deterministic": True, "train_sampler": train_order,
            "default_test_access_rejected": test_rejected, "actual_test_tensors_loaded": 0,
            "multi_worker": {"status": "NOT_RUN", "reason": "Zero-worker verification is the acceptance baseline"},
            "splits": split_reports}
