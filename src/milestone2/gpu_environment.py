"""Collect runtime observations and run bounded synthetic CUDA and operator probes."""

import csv
import importlib
from importlib import metadata
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess


REQUIRED_IMPORTS = {"torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "pillow": "PIL"}
OPTIONAL_IMPORTS = {
    "scikit-learn": "sklearn", "matplotlib": "matplotlib", "pandas": "pandas",
    "segmentation-models-pytorch": "segmentation_models_pytorch", "pycocotools": "pycocotools.mask",
}
MEMORY_FIELDS = ("total_bytes", "free_bytes", "allocated_bytes", "reserved_bytes")


def blocked(reason):
    return {"status": "BLOCKED", "reason": reason}


def probe(operation, *args):
    try:
        return {"status": "PASS", **operation(*args)}
    except Exception as error:
        return {"status": "FAIL", "error_type": type(error).__name__, "reason": str(error)}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inventory(packages):
    modules, reports = {}, {}
    for name, import_name in packages.items():
        def load():
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", None)
            if version is None:
                try:
                    version = metadata.version(name)
                except metadata.PackageNotFoundError:
                    pass
            modules[name] = module
            return {"version": str(version) if version is not None else None}

        reports[name] = {"module": import_name, **probe(load)}
    return modules, reports


def driver_report():
    def query():
        tool = shutil.which("nvidia-smi")
        if tool is None:
            raise FileNotFoundError("nvidia-smi is unavailable on PATH")
        options = {"capture_output": True, "text": True, "check": True, "timeout": 10}
        gpu_csv = subprocess.run([
            tool, "--query-gpu=index,name,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ], **options).stdout
        devices = []
        for index, name, driver, total, free in csv.reader(gpu_csv.splitlines(), skipinitialspace=True):
            devices.append({"index": int(index), "name": name, "driver_version": driver,
                            "total_mib": int(total) if total.isdecimal() else None,
                            "free_mib": int(free) if free.isdecimal() else None})
        banner = probe(lambda: {"text": subprocess.run([tool], **options).stdout})
        match = re.search(r"CUDA Version:\s*([\d.]+)", banner.pop("text", ""))
        return {"devices": devices, "driver_reported_cuda_version": match[1] if match else None,
                "banner_query": banner}

    result = probe(query)
    if result.get("error_type") == "FileNotFoundError":
        result["status"] = "UNAVAILABLE"
    return result


def host_ram():
    if platform.system() == "Linux":
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return {"total_bytes": int(fields["MemTotal"].split()[0]) * 1024,
                "available_bytes": int(fields["MemAvailable"].split()[0]) * 1024, "source": "/proc/meminfo"}
    if platform.system() == "Windows":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")
            ]

        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError("GlobalMemoryStatusEx failed")
        return {"total_bytes": state.total, "available_bytes": state.available, "source": "GlobalMemoryStatusEx"}
    import psutil

    memory = psutil.virtual_memory()
    return {"total_bytes": memory.total, "available_bytes": memory.available, "source": "psutil"}


def gpu_memory(cuda, index):
    def memory():
        free, total = cuda.mem_get_info(index)
        return {"free_bytes": int(free), "total_bytes": int(total)}

    capacity = probe(memory)
    allocator = probe(lambda: {"allocated_bytes": int(cuda.memory_allocated(index)),
                               "reserved_bytes": int(cuda.memory_reserved(index))})
    return {**{name: (capacity | allocator).get(name) for name in MEMORY_FIELDS},
            "status": "PASS" if capacity["status"] == allocator["status"] == "PASS" else "FAIL",
            "capacity_query": capacity, "allocator_query": allocator}


def cuda_report(torch):
    report = {"status": "BLOCKED", "available": None, "count": None, "selected_device": None,
              "devices": [], "torch_cuda_build": None, "torch_build_type": None,
              "cudnn": {"available": None, "enabled": None, "version": None}}
    if torch is None:
        return {**report, "reason": "PyTorch could not be imported"}
    cuda = torch.cuda
    report["torch_cuda_build"] = torch.version.cuda
    report["torch_build_type"] = "CUDA" if torch.version.cuda else ("ROCm" if getattr(torch.version, "hip", None) else "CPU")
    backend = torch.backends.cudnn
    report["cudnn"] = {**report["cudnn"], **probe(lambda: {
        "available": bool(backend.is_available()), "enabled": bool(backend.enabled), "version": backend.version(),
    })}
    detected = probe(lambda: {"available": bool(cuda.is_available()), "count": int(cuda.device_count())})
    report.update(detected)
    if detected["status"] != "PASS":
        return report
    if not report["available"] or not report["count"] or not report["torch_cuda_build"]:
        return {**report, **blocked("PyTorch has no usable NVIDIA CUDA device. Select a Colab GPU runtime and inspect the build and driver.")}
    for index in range(report["count"]):
        identity = probe(lambda: {"name": cuda.get_device_name(index),
                                  "compute_capability": list(cuda.get_device_capability(index))})
        report["devices"].append({"index": index, "name": None, "compute_capability": None, **identity,
                                  "memory": gpu_memory(cuda, index)})
    report["selected_device"] = "cuda:0"
    return report


def inspect_environment(runtime_directory, drive_paths):
    modules, dependencies = inventory(REQUIRED_IMPORTS)
    def disk():
        usage = shutil.disk_usage(runtime_directory)
        return {"path": str(runtime_directory), "total_bytes": usage.total, "used_bytes": usage.used,
                "free_bytes": usage.free}

    return modules, {
        "schema": 1, "python_version": platform.python_version(), "operating_system": platform.platform(),
        "architecture": platform.machine(), "cpu_count": os.cpu_count(), "host_ram": probe(host_ram),
        "disk": probe(disk), "drive_paths": {name: {"path": str(path), "directory_available": path.is_dir()}
                                          for name, path in drive_paths.items()},
        "dependencies": dependencies, "cuda": cuda_report(modules.get("torch")), "nvidia_driver": driver_report(),
    }


def cpu_tensor(torch):
    tensor = torch.tensor([1., 2.], dtype=torch.float32, device="cpu")
    result = tensor.square()
    require(result.device.type == "cpu" and result.dtype == torch.float32 and result.tolist() == [1., 4.],
            "Unexpected CPU tensor result")
    return {"device": "cpu", "dtype": str(result.dtype), "output": result.tolist(), "finite": True}


def float32_cuda(torch, device):
    left = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device="cpu").to(device).requires_grad_()
    right = torch.tensor([[2., 0.], [0., 3.]], dtype=torch.float32, device="cpu").to(device)
    product = left @ right
    product.sum().backward()
    torch.cuda.synchronize(device)
    require(left.is_cuda and right.is_cuda and product.is_cuda and product.dtype == torch.float32,
            "FP32 fixture did not run on CUDA with the expected dtype")
    require(torch.isfinite(product).all().item() and torch.isfinite(left.grad).all().item(),
            "Non-finite CUDA FP32 output or gradient")
    output, gradient = product.detach().cpu().tolist(), left.grad.cpu().tolist()
    require(output == [[2., 6.], [6., 12.]] and gradient == [[2., 3.], [2., 3.]],
            "FP32 CUDA output or autograd result differs from the expected fixture")
    return {"device": str(device), "dtype": str(product.dtype), "output": output, "gradient": gradient,
            "cpu_to_cuda": True, "cuda_to_cpu": True, "finite": True, "autograd": True, "synchronized": True}


def cudnn_conv(torch, device):
    image = torch.ones((1, 1, 4, 4), device=device, dtype=torch.float32)
    kernel = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32)
    require(torch.backends.cudnn.is_acceptable(image), "cuDNN rejected the synthetic CUDA input")
    # Call the explicit cuDNN operator so a fallback convolution cannot pass this probe.
    output = torch.ops.aten.cudnn_convolution.default(image, kernel, [0, 0], [1, 1], [1, 1], 1, False, True, False)
    torch.cuda.synchronize(device)
    require(output.is_cuda and output.shape == (1, 1, 2, 2) and torch.all(output == 9).item(),
            "Unexpected cuDNN convolution result")
    return {"device": str(device), "operator": "aten::cudnn_convolution", "shape": list(output.shape), "finite": True}


def _grad_scaler(torch):
    scaler = getattr(getattr(torch, "amp", None), "GradScaler", None)
    if scaler is not None:
        return scaler("cuda", init_scale=16.), "torch.amp.GradScaler"
    return torch.cuda.amp.GradScaler(init_scale=16.), "torch.cuda.amp.GradScaler"


def mixed_precision(torch, device, dtype, *, scale_gradients):
    weight = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device=device, requires_grad=True)
    eye = torch.eye(2, dtype=torch.float32, device=device)
    with torch.autocast(device_type="cuda", dtype=dtype):
        product = weight @ eye
        loss = product.float().sum()
    require(product.is_cuda and product.dtype == dtype and torch.equal(product.float(), weight.detach()) and
            torch.isfinite(loss).item(), "Unexpected CUDA autocast dtype or output")
    result = {"device": str(device), "output_dtype": str(product.dtype), "finite_output": True}
    if scale_gradients:
        scaler, interface = _grad_scaler(torch)
        require(scaler.is_enabled() and scaler.get_scale() > 1, "CUDA GradScaler is disabled")
        optimizer = torch.optim.SGD([weight], lr=0.25)
        scale = scaler.get_scale()
        expected = weight.detach().clone() - 0.25
        scaler.scale(loss).backward()
        require(torch.all(weight.grad == scale).item(), "Scaled FP16 gradient differs")
        scaler.unscale_(optimizer)
        require(torch.all(weight.grad == 1).item(), "Unscaled FP16 gradient differs")
        scaler.step(optimizer)
        scaler.update()
        require(torch.equal(weight.detach(), expected), "FP16 GradScaler did not apply the synthetic parameter update")
        result.update(scaler_interface=interface, initial_scale=scale, unscaled_gradient=True, synthetic_update=True)
    else:
        loss.backward()
    torch.cuda.synchronize(device)
    require(torch.isfinite(weight.grad).all().item() and torch.all(weight.grad == 1).item(),
            "Unexpected or non-finite autocast gradient")
    return {**result, "finite_gradient": True}


def bf16_native_support(torch, device):
    with torch.cuda.device(device):
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            return bool(torch.cuda.is_bf16_supported())


def run_cuda_checks(torch, cuda):
    device = cuda["selected_device"]
    if cuda["status"] != "PASS" or not device:
        reason = cuda.get("reason", "No usable CUDA device")
        return {name: blocked(reason) for name in ("fp32", "fp16", "bf16", "cudnn")}
    fp32 = probe(float32_cuda, torch, device)
    cudnn = cuda["cudnn"]
    if cudnn.get("status") == "FAIL":
        conv = cudnn
    elif cudnn["available"] and cudnn["enabled"]:
        conv = probe(cudnn_conv, torch, device)
    else:
        conv = {"status": "UNSUPPORTED", "reason": "The cuDNN backend is unavailable or disabled"}
    fp16 = probe(lambda: mixed_precision(torch, device, torch.float16, scale_gradients=True))
    support = probe(lambda: {"reported_native_support": bf16_native_support(torch, device)})
    if support["status"] != "PASS":
        bf16 = support
    elif support["reported_native_support"]:
        bf16 = {**support, **probe(lambda: mixed_precision(torch, device, torch.bfloat16, scale_gradients=False))}
    else:
        bf16 = {**support, "status": "UNSUPPORTED", "reason": "PyTorch reports no native BF16 support"}
    return {"fp32": fp32, "cudnn": conv, "fp16": fp16, "bf16": bf16}


def _nms(torch, device):
    boxes = torch.tensor([[0, 0, 2, 2], [0, 0, 2, 2], [4, 4, 6, 6]], device=device, dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device, dtype=torch.float32)
    output = torch.ops.torchvision.nms(boxes, scores, 0.5)
    require(output.device == boxes.device and output.shape == (2,) and output.dtype == torch.int64 and
            torch.isfinite(output).all().item() and output.tolist() == [0, 2], "Unexpected NMS output")
    return {"shape": list(output.shape), "values": output.tolist(), "finite": True}


def _roi_align(torch, device):
    image = torch.arange(16, dtype=torch.float32, device=device).reshape(1, 1, 4, 4)
    rois = torch.tensor([[0, 0, 0, 4, 4]], dtype=torch.float32, device=device)
    expected = torch.tensor([[[[2.5, 4.5], [10.5, 12.5]]]], dtype=torch.float32, device=device)
    # The dispatcher calls the compiled operator even if the Python wrapper has a fallback.
    output = torch.ops.torchvision.roi_align(image, rois, 1., 2, 2, 2, True)
    require(output.device == image.device and output.shape == expected.shape and output.dtype == torch.float32 and
            torch.isfinite(output).all().item() and torch.equal(output, expected), "Unexpected RoIAlign output")
    return {"shape": list(output.shape), "values": output.tolist(), "finite": True}


def run_operator_checks(torch, torchvision, device):
    results = {}
    for kind, target in (("cpu", "cpu"), ("cuda", device)):
        results[kind] = {"device": target}
        for name, operation in (("nms", _nms), ("roi_align", _roi_align)):
            if torch is None or torchvision is None or target is None:
                result = blocked("PyTorch, TorchVision, or the required device is unavailable")
            else:
                result = probe(operation, torch, target)
            results[kind][name] = result
    return results
