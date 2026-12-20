"""Run the user-controlled Phase 1D checks or reread a sealed run."""

import argparse
import io
import json
import os
from pathlib import Path
import re
import unittest

from .files import inside, read_json, write_json
from .gpu_environment import (OPTIONAL_IMPORTS, blocked, cpu_tensor, inspect_environment, inventory, probe,
                              require, run_cuda_checks, run_operator_checks)
from .gpu_evidence import GPUVerificationRun, verify_gpu_evidence


def regression_tests(source, output):
    log = io.StringIO()
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        try:
            suite = unittest.defaultTestLoader.discover(str(source / "tests/milestone2"), pattern="test_*.py")
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
        finally:
            stream.write(log.getvalue())
    failures, errors, skipped = len(result.failures), len(result.errors), len(result.skipped)
    passed = result.testsRun - failures - errors - skipped - len(result.expectedFailures) - len(result.unexpectedSuccesses)
    expected = read_json(source / "configs/milestone2/phase1d_gpu_v1.json")["regression_test_count"]
    full = result.wasSuccessful() and passed == result.testsRun == expected
    return {"status": "PASS" if full else "FAIL", "discovered": result.testsRun, "expected": expected,
            "passed": passed, "failures": failures, "errors": errors, "skipped": skipped,
            "skip_reasons": [{"test": str(test), "reason": reason} for test, reason in result.skipped],
            "unexpected_successes": len(result.unexpectedSuccesses), "expected_failures": len(result.expectedFailures)}


def validate_runtime_paths(source, milestone_root, runtime_root, cache_root):
    mount = Path("/content/drive")
    drive = mount / "MyDrive"
    require(os.path.ismount(mount) and milestone_root == drive / "CSE480/Milestone2" and
            milestone_root.resolve() == milestone_root, "Mount Google Drive in the notebook before running verification")
    require(runtime_root == Path("/content/cse480_m2") and runtime_root.resolve() == runtime_root,
            "Use the notebook runtime-local root")
    require(inside(cache_root, runtime_root / "data") == cache_root and
            inside(source, runtime_root / "source") == source, "Use direct, separate runtime-local cache and source paths")


def run_verification(source, source_sha256, milestone_root, runtime_root, cache_root):
    validate_runtime_paths(source, milestone_root, runtime_root, cache_root)
    require(re.fullmatch(r"[0-9a-f]{64}", source_sha256), "Supply the digest of the notebook-verified source bundle")

    config = read_json(source / "configs/milestone2/phase1d_gpu_v1.json")
    dataset_root = milestone_root / "dataset"
    archives = dataset_root / "archives"
    audit = dataset_root / "audit" / config["phase1b2_run_id"]
    prior_classification = dataset_root / "classification_verification" / config["phase1c_run_id"]
    run = GPUVerificationRun(milestone_root)
    print(f"EVIDENCE_DIRECTORY={run.directory}", flush=True)
    stage = "source"

    def save(name, result):
        run.write(name, result)
        print(f"Saved {name}: {result.get('status', 'details recorded')}", flush=True)

    try:
        save("source", {"status": "PASS", "bundle_sha256": source_sha256, "verification": "notebook ZIP bootstrap"})
        stage = "storage"
        storage = run.check_storage()
        save("storage", storage)
        stage = "environment"
        modules, environment = inspect_environment(runtime_root, {
            "my_drive": Path("/content/drive/MyDrive"), "milestone2": milestone_root, "archives": archives,
            "phase1b2": audit, "phase1c": prior_classification, "evidence": run.directory,
        })
        torch, torchvision = modules.get("torch"), modules.get("torchvision")
        save("environment", environment)
        stage = "synthetic capabilities"
        cuda = environment["cuda"]
        cuda_checks = run_cuda_checks(torch, cuda)
        cpu = probe(cpu_tensor, torch) if torch is not None else blocked("PyTorch could not be imported")
        save("cuda_operations", {"cpu_tensor": cpu, **{name: cuda_checks[name] for name in ("fp32", "cudnn")}})
        save("amp", {name: cuda_checks[name] for name in ("fp16", "bf16")})
        save("operators", run_operator_checks(torch, torchvision, cuda["selected_device"]))
        _, optional = inventory(OPTIONAL_IMPORTS)
        save("optional_dependencies", optional)
        stage = "previous evidence"
        def prior_evidence():
            from .gpu_provenance import verify_previous_runs

            return verify_previous_runs(source, audit, prior_classification)

        previous = probe(prior_evidence)
        save("previous_evidence", previous)

        stage = "archive and cache verification"
        reason = "Cache work requires successful CUDA FP32 computation, core imports and verified prior evidence"
        drive_archives = cache = transfer = blocked(reason)
        can_open_cache = (cuda_checks["fp32"]["status"] == previous["status"] == "PASS" and
                          all(dep["status"] == "PASS" for dep in environment["dependencies"].values()))
        if can_open_cache:
            from .archives import verify_archives
            from .classification_config import load_preprocessing
            from .classification_provenance import open_classification_data
            from .gpu_pipeline import check_transfers
            from .resolution import CONFIG_PATH as PHASE1B_CONFIG

            require(archives.resolve() == archives, "Use the original direct archive directory")
            print("Checking persistent archive fingerprints before opening the runtime-local cache", flush=True)
            specs = read_json(source / PHASE1B_CONFIG)["archives"]
            archive_reports = verify_archives(archives, specs)
            archives_ok = all(report["status"] == "PASS" for report in archive_reports.values())
            drive_archives = {"status": "PASS" if archives_ok else "FAIL", "files": archive_reports}
            cache = blocked("Pinned Drive archives did not verify")
            transfer = blocked("Runtime cache did not verify")
        save("drive_archives", drive_archives)
        if can_open_cache and archives_ok:
            def open_cache():
                nonlocal verified
                verified, provenance = open_classification_data(source, audit, cache_root, archive_directory=archives)
                return {"provenance": provenance, "recovery": provenance["cache"]["status"],
                        "inventory_sha256": provenance["cache"]["inventory_sha256"]}

            verified = None
            cache = probe(open_cache)
        save("cache", cache)
        if cache["status"] == "PASS":
            stage = "TRAIN and VAL transfer"
            transfer = probe(lambda: check_transfers(verified, load_preprocessing(source), config,
                                                    cuda["selected_device"]))
        save("data_transfer", transfer)
        stage = "regression tests"
        save("regression_tests", regression_tests(source, run.directory / "regression_tests.txt"))
        stage = "evidence sealing"
        result = run.finish()
    except (Exception, KeyboardInterrupt) as error:
        if not (run.directory / "completion.json").exists():
            write_json(run.directory / "failure.json", {"status": "INCOMPLETE", "stage": stage,
                       "error_type": type(error).__name__, "reason": str(error)})
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    for name in ("source", "milestone-root", "runtime-root", "cache-root"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--source-sha256", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--expected-sha256")
    args = vars(parser.parse_args())
    command = args.pop("command")
    result = run_verification(**args) if command == "run" else verify_gpu_evidence(**args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
