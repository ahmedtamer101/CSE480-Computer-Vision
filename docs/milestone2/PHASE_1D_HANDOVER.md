# CSE480 Milestone 2 · Phase 1D handover

The Phase 1D workflow is implemented and packaged for a user-run Colab GPU session. Local verification covered the Windows environment, prior evidence, notebook bootstrap, regression tests, and a blocked end-to-end run against temporary local storage. Classification GPU acceptance awaits the sealed results from an actual Colab GPU. Course TA approval for the proposed segmentation exclusion policy is still pending.

One read-only `git status` command was issued before the attachment's restriction was read. Subsequent inspection used the filesystem. Project writes were confined to the Milestone 2 directories.

## Prior evidence and frozen inputs

| Artifact | Local size | ZIP SHA-256 | Completion SHA-256 |
| --- | ---: | --- | --- |
| `CSE480_M2_Phase1B2_Colab_Evidence.zip` | 1,616,516 bytes | `7ea49fadaf32bbad26452a1064174c9f21d29f95490f1ebe8dec79426211f073` | `f940259957978403c1203307f313d2b7cd38ff2c10f652e1cdb7feaf36b7b3eb` |
| `CSE480_M2_Phase1C_Colab_Evidence.zip` | 1,079,758 bytes | `751d976bc23147cec0996e6f3908e4b2b28407659743f7675e6955ae7e469dbc` | `3357c62bb994c4a0cfcad59e4dd813191b139c99a72ef6f345f8f15323cfb5a6` |

The Phase 1B.2 review verified all 30 sealed files, all 36 archive-member comparisons, and all 7,349 ordered structural and eligibility records. It confirmed 37 classes, classification `READY`, and both segmentation tasks `PENDING_APPROVAL`. Phase 1C matched all 12 sealed files, all 3,680 exact TRAIN/VAL records and labels, and three reviewed TRAIN/VAL PNG cases. Its prior CPU run passed all 94 tests, loaded 184 TRAIN and 46 VAL batches, and loaded zero actual TEST tensors. The Phase 1C preprocessing protocol remains v1.0.0 with SHA-256 `0d5653e6198947ade979adba9c1a46c08fe52c13bf8637a3535a066ef0dce2f1`.

The fixed splits remain 2,944 TRAIN, 736 VAL, and 3,669 TEST rows from the original seed 42. The Milestone 1 supplementary TEST run followed an earlier observed TEST benchmark. The fixed Milestone 1 reference is frozen ViT-B/16 with cosine KNN at K=9, 92.5272% VAL accuracy and 0.925101 VAL macro-F1. Its supplementary TEST accuracy was 90.5151% and macro-F1 was 0.903743.

## Files and checks

| New file | Responsibility |
| --- | --- |
| `configs/milestone2/phase1d_gpu_v1.json` | Prior evidence fingerprints and bounded loader and regression settings. |
| `src/milestone2/gpu_environment.py` | Installed dependency imports, host and device telemetry, FP32 CUDA operations, cuDNN, AMP and compiled operators. |
| `src/milestone2/gpu_provenance.py` | Independent Phase 1C evidence validation and linkage to the pinned Phase 1B.2 audit. |
| `src/milestone2/gpu_pipeline.py` | Bounded TRAIN/VAL transfer, reproducibility and default TEST access checks using the Phase 1C adapter. |
| `src/milestone2/gpu_evidence.py` | Exclusive Drive writes, storage probe, readiness calculation, evidence seal and independent verification. |
| `src/milestone2/gpu_verify.py` | Stage orchestration, full bundled regression execution and verification CLI. |
| `src/milestone2/build_gpu_bundle.py` | Deterministic source ZIP builder using an allowlist. |
| `tests/milestone2/test_gpu_environment.py` and `test_gpu_evidence.py` | 29 additional environment, mocked CUDA, TEST restriction, readiness and evidence tests. |
| `notebooks/milestone2/CSE480_M2_04_GPU_Environment_Verification.ipynb` | User-run GPU setup, Drive mount, source verification, run and independent readback. |
| `results/milestone2/CSE480_M2_Phase1D_GPU_Source_v1.zip` | Versioned source transfer with 40 entries, including the inventory and SHA-256 manifest. |

The environment report records Python, OS, architecture, versions and import errors, CUDA build and availability, GPU name, compute capability, total and free GPU memory and PyTorch allocator counters, cuDNN, driver information, CPU count, RAM, disk, and Drive paths. The `nvidia-smi` CUDA value is the driver-reported version. The installed PyTorch CUDA build has its own field. A missing driver command is recorded explicitly.

The notebook checks a small FP32 matrix calculation, CPU-to-GPU and GPU-to-CPU transfers, exact output and gradient, and CUDA synchronization. It dispatches a small cuDNN convolution where supported. FP16 checks CUDA autocast, verifies finite output and gradients, and uses GradScaler to apply a single update to a synthetic tensor. BF16 is an optional CUDA autocast and autograd check on supported devices. The TorchVision checks dispatch compiled CPU and CUDA NMS and RoIAlign against known fixtures. `pycocotools.mask` import checks the optional native dependency. A COCO evaluation fixture was omitted.

The GPU pipeline uses the first two batches of each historical TRAIN and VAL split with batch size 16, zero workers, pinned memory, no persistent workers, and seed 42. The transfer uses `non_blocking=True` followed by CUDA synchronization. It records original row identifiers and breed labels, shape and dtype contracts, valid labels, finite images and a bitwise image hash comparison after the round trip. It checks deterministic VAL transforms across RNG seeds, repeatable shuffled TRAIN sampler order with fresh loaders, and default TEST construction rejection. Multi-worker loading is outside the Phase 1D run.

GPU runtime, FP32 classification, FP16 AMP classification, optional BF16, data transfer, both future segmentation environments and storage each have a separate result. Classification FP32 requires real GPU computation and autograd, passing TRAIN and VAL transfers, prior evidence, verified cache, Drive persistence, core imports and a complete regression run. cuDNN is reported as a capability. FP16, BF16, segmentation dependencies and segmentation operators have independent outcomes. `segmentation_models_pytorch`, `pycocotools`, scikit-learn, Matplotlib and pandas are inventoried by import. The environment fields carry no course policy authorization.

## Local reproduction

Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
.\.venv\Scripts\python.exe -B -m milestone2.gpu_provenance
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/milestone2 -p 'test_*.py' -v
Get-FileHash -Algorithm SHA256 -LiteralPath 'results/milestone2/CSE480_M2_Phase1D_GPU_Source_v1.zip'
```

The local suite discovered 123 tests. All 107 feasible cases passed, including 29 new cases. Sixteen prior Phase 1C tests skipped because PyTorch and TorchVision were unavailable in the installed project environment. There were zero failures and errors. The Windows driver identified an NVIDIA GeForce RTX 3050 6GB Laptop GPU with 6,144 MiB total memory. The genuine Windows telemetry probe reported blocked PyTorch CUDA operations. The GPU readiness cases used test doubles. Real CUDA, AMP, cuDNN, compiled TorchVision ops and real GPU data transfer await Colab.

All five code cells in the 11-cell notebook compiled. The bootstrap rejected an incorrect checksum, verified all 38 payload files in the released ZIP, and extracted into a fresh workspace. The ZIP rebuilt byte-for-byte and all 29 shared Phase 1C members matched. A local run with a temporary Drive substitute and a bypass of the Colab path check verified the CPU-blocked control flow, previous evidence linkage, regression logging, storage write/read/hash and separate-process readback. It produced no Colab evidence.

## Manual Colab run

**Source ZIP** `CSE480_M2_Phase1D_GPU_Source_v1.zip`, 156,178 bytes  
**SHA-256** `11942c4b8f21498029098d26464ff4c1d521d80d57bef6d4f5780cb79d7c7f4f`

1. Upload the intact ZIP to **My Drive → CSE480 → Milestone2 → source**. Upload `CSE480_M2_04_GPU_Environment_Verification.ipynb` into Colab using **File → Upload notebook**.
2. Select any available GPU under **Runtime → Change runtime type → Hardware accelerator**. Paste the ZIP SHA-256 into `EXPECTED_BUNDLE_SHA256` and run the setup and Drive mount cells yourself.
3. Under `/content/drive/MyDrive/CSE480/Milestone2/dataset`, retain `archives`, `audit/phase1b2-20261211T160025Z-c2aa9322e19f` and `classification_verification/phase1c-20261211T164813Z-4ec6fde7588b` with their original contents. The pinned `images.tar.gz` has 791,918,971 bytes and SHA-256 `67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d`. The pinned `annotations.tar.gz` has 19,173,078 bytes and SHA-256 `52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91`.
4. Run the rest of the notebook. The default extracted dataset is `/content/cse480_m2/data/oxford-iiit-pet/extracted`. A clean GPU runtime can restore the verified cache from Drive. If the cache is invalid or incomplete, keep its directory and set `CACHE_ROOT` to a new sibling before retrying.
5. Save the complete run directory and printed completion SHA-256. For a fresh-runtime persistence check, enter them in `PRIOR_RUN_DIRECTORY` and `PRIOR_COMPLETION_SHA256`, then run sections 1–3 and 5 on a fresh runtime. The check rereads and verifies every sealed report and prints the same completion fingerprint.

If CUDA is blocked, confirm the GPU setting and retry in a fresh Colab session. If a core dependency import or an operation fails, keep the exact error from the stage report and retry with the clean preinstalled environment. If a PyTorch and TorchVision mismatch persists, use the official PyTorch installation selector in a separate session to choose matched builds for the available runtime, apply any change manually, restart and rerun verification. A missing optional segmentation package can be addressed when that work is authorized.

## Expected Drive evidence

```text
MyDrive/CSE480/Milestone2/environment_verification/phase1d-<UTC timestamp>-<run ID>/
  started.json
  source.json
  environment.json
  previous_evidence.json
  cuda_operations.json
  amp.json
  operators.json
  optional_dependencies.json
  drive_archives.json
  cache.json
  data_transfer.json
  regression_tests.json
  regression_tests.txt
  storage.json
  storage_probe.bin
  readiness.json
  completion.json
```

An interrupted run retains available reports and may have `failure.json`. A completed run can contain blocked results. `completion.json` seals the inventory and hashes, and `readiness.json` records the separate decisions. Keep the full folder because independent readback checks the complete inventory.

## Next-session acceptance

- [x] Verify both historical evidence ZIPs, preserve the previous source bundle members, and deliver the notebook and source ZIP.
- [x] Pass all feasible local regressions, validate notebook syntax and bootstrap, and verify a blocked run and readback locally.
- [ ] Verify actual Colab `completion.json` and every referenced file using the notebook readback cell or `python -B -m milestone2.gpu_verify verify <downloaded-run-directory> --expected-sha256 <printed-completion-SHA-256>` with `src` on `PYTHONPATH`.
- [ ] Confirm GPU model, compute capability, memory, driver and build observations. Confirm FP32 on CUDA, autograd, two exact pinned transfers per split, all 123 regression results, persistent evidence, default TEST rejection and zero actual TEST tensors or model activity. Record FP16 and BF16 separately.
- [ ] Record whether a new Colab runtime can independently verify the saved evidence. Retain each failed or incomplete run and use its error and stage reports to diagnose blockers.
- [ ] Keep experimentation and Phase 2 on hold until review and subsequent approval. The proposed segmentation exclusion policy requires explicit TA approval. Architecture-specific VRAM feasibility needs a later smoke test.
