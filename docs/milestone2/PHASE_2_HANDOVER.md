# CSE480 Milestone 2 / Phase 2 handover

Phase 2 implements the shared PyTorch training and validation engine, append-only checkpointing, and a user-run verification notebook. The engine receives a model factory. ResNet-50, ViT-B/16 and EfficientNet-B0 are reserved for later integration. Phase 2 execution uses generated toy tensors and the sealed Phase 1 records. The course TA's segmentation supervision decision remains pending.

## Historical evidence

| Evidence | Local verification | Completion SHA-256 |
| --- | --- | --- |
| Phase 1B.2 | Outer ZIP matched. Verified 30 sealed files, 36 archive-member comparisons, eight frozen inputs, and 7,349 historical rows. Classification was READY. Four PNG cases and 14 unavailable segmentation annotations were confirmed. | `f940259957978403c1203307f313d2b7cd38ff2c10f652e1cdb7feaf36b7b3eb` |
| Phase 1C | Outer ZIP matched. Verified 12 sealed files and all 2,944 TRAIN and 736 VAL records. The actual prior CPU run passed all 94 cases and loaded zero actual TEST tensors. | `3357c62bb994c4a0cfcad59e4dd813191b139c99a72ef6f345f8f15323cfb5a6` |
| Phase 1D | The 19,471-byte ZIP and all 16 sealed reports matched. The actual prior Tesla T4 run passed all 123 cases, CUDA FP32, FP16 AMP, and two TRAIN and two VAL transfers. The original storage report recorded independent fresh-runtime readback as pending. | `7717b26ee528179a1e1bbdde42bf36347b65df7703e5f41a82e30bbe6a5da049` |

The original seed-42 splits contain 2,944 TRAIN, 736 VAL and 3,669 TEST records. The Phase 1C preprocessing file is v1.0.0, SHA-256 `0d5653e6198947ade979adba9c1a46c08fe52c13bf8637a3535a066ef0dce2f1`. The pinned archives and cache remain managed by `classification_provenance.open_classification_data`. Phase 2 verification needs only sealed metadata, so the verification run uses neither the archive bytes nor the runtime image cache.

The Milestone 1 reference baseline is frozen ImageNet-pretrained ViT-B/16 with cosine KNN at K=9. It recorded 92.5272% VAL accuracy and 0.925101 VAL macro-F1, with 90.5151% supplementary TEST accuracy and 0.903743 supplementary TEST macro-F1. The supplementary TEST run followed an earlier observed TEST benchmark. Phase 2 verification opened zero actual Oxford Pet pixels and computed zero actual TEST metrics. The `m1-final` reference was present at `c8dd1b4939846087981fecebe6de6d96d81c5b5b` in the filesystem.

## Files and entry points

| Path | Purpose |
| --- | --- |
| `configs/milestone2/classification_training_v1.json` | Versioned initial training proposal. |
| `src/milestone2/training_config.py` | Validation, precision policy, fingerprints, ranking and patience. |
| `src/milestone2/training_engine.py` | Identified loaders, `train_epoch`, `evaluate`, `ClassificationTrainer.fit` and `restore_best`. |
| `src/milestone2/training_metrics.py` | Fixed-label metrics and `plot_history` for epoch curves. |
| `src/milestone2/training_checkpoints.py` | Versioned storage, latest and best selection, restricted reload. |
| `src/milestone2/training_provenance.py` | Historical Phase 1D and preprocessing verification. |
| `src/milestone2/training_synthetic.py` | Toy-network walkthrough, synthetic resume, stopping and genuine CUDA AMP checks. |
| `src/milestone2/training_evidence.py` | Regression logging, readiness and independent evidence readback. |
| `src/milestone2/build_training_bundle.py` | Allowlisted deterministic source ZIP builder. |
| `tests/milestone2/test_training_protocol.py`, `test_training_torch.py`, `test_training_evidence.py` | 33 Phase 2 cases added to the 123 Phase 1 cases. |
| `notebooks/milestone2/CSE480_M2_05_Training_Engine_Verification.ipynb` | 16 sections for user-run CPU/GPU verification. |
| `results/milestone2/CSE480_M2_Phase2_Training_Source_v1.zip` | Runtime code, tests, notebook, configs, eight frozen inputs, inventory and checksum manifest. |

## Training contract and proposed settings

The engine accepts CPU float32 inputs and scalar int64 class IDs. The loader batches these to a tensor with leading dimension `B`, labels of shape `[B]` and stable image IDs. The injected model returns `[B, 37]` floating-point logits. The Phase 1C adapter normally supplies `[B, 3, 224, 224]` images. Train and validation datasets expose split, row, ID and class metadata. Their identities must be unique and disjoint. TRAIN has a private seeded shuffled sampler. VAL follows the dataset's original order, and the engine verifies labels and complete coverage.

Configuration v1.0.0 proposes 37 classes, unweighted cross-entropy, AdamW with learning rate and weight decay both 0.0001, betas (0.9, 0.999), epsilon 1e-8, AMSGrad off, physical and effective batch sizes of 16, 15 epochs, patience 4, seed 42, verified CUDA FP16 AMP, and explicit opt-in to FP32 fallback. The engine also accepts an explicit FP32 profile. These values have not been optimized.

TRAIN uses `model.train()` and computes cross-entropy directly from the logits, accumulating its sample sum. An update occurs at each effective batch boundary. A physical batch can be sliced when it crosses that boundary. Backward divides each partial loss sum by the effective size. The final short window's gradients are rescaled by effective size divided by actual window size after AMP unscaling, so the update uses the mean over its actual samples. Gradient accumulation can change BatchNorm statistics and stochastic or batch-dependent layers. The linear-model accumulation check allows `atol=1e-7` and `rtol=1e-6` for different floating-point summation order.

The engine surfaces invalid shapes, labels, samples, non-finite logits or loss, and non-finite FP32 gradients. Real AMP overflow invokes GradScaler's skip and backoff path. The epoch records attempted, successful and skipped steps. The cosine scheduler starts at the supplied learning rate, uses `T_max=max_epochs` and `eta_min=minimum_learning_rate` (default 0), with no warmup or restarts. It advances after TRAIN and VAL once per epoch with at least one successful optimizer update. An all-overflow epoch retains the previous learning rate and still counts against max epochs and patience. The checkpoint saves the next learning rate and scheduler state after the epoch's scheduling decision.

VAL uses `model.eval()`, `torch.inference_mode()`, and the Phase 1C deterministic VAL transform for future Oxford Pet use. Loss is summed then divided by sample count. Accuracy is correct divided by sample count. Confusion rows are true classes and columns are predictions. Macro-F1 is the unweighted mean of `2TP/(true count + predicted count)` over all 37 classes. A zero denominator contributes 0. The engine logs ordered image IDs, true IDs and predictions. The synchronized VAL forward timer includes host launch and CUDA synchronization and excludes transfer, loss, metrics and checkpoint operations. TRAIN wall time includes iterator work, transfers, forwards, backward and updates. CUDA allocator peaks are reset at the start of TRAIN and reported in bytes. CPU reports null GPU memory fields.

The selected model maximizes VAL accuracy, then VAL macro-F1. An exact tie retains the earlier result. Every rank improvement resets patience. Four consecutive non-improving epochs trigger the default patience stop. Patience takes precedence in the stop reason when both limits are reached together. The final report identifies the latest and the selected best checkpoint separately.

## Checkpoint and resume

For each epoch, stage `checkpoint.pt` and `history.json` locally. Copy both exclusively into a unique `epoch-000001-<id>` generation in the experiment directory, reread the copies and compare size and SHA-256. Publish `completion.json` last, then reread it and the referenced files. Historical generations are retained. The record includes parent and best references. A generation that establishes a new best serves both roles at that epoch. Later generations retain the pinned reference to the earlier best. Use a single writer per experiment. Duplicate valid heads at one epoch fail closed.

The serialized epoch contract holds model, AdamW, scheduler, scaler, completed and next epoch, RNG, loader generators and full history. The history also holds best metrics and epoch, patience state, parameters and configuration, source bundle SHA-256, architecture identity and parameter layout SHA-256, dataset and split fingerprints, preprocessing SHA-256, device, precision and software metadata. Logs include per-epoch losses, accuracies, macro-F1, learning rates, timings, memory and step counts.

Resume uses the newest intact compatible completion and loads verified bytes into a fresh trainer before constructing the next DataLoader iterator. It restores Python, NumPy, PyTorch CPU and applicable CUDA RNG states, both private loader generators, and optimization and stopping state. An incomplete newest generation is bypassed. A corrupt newest generation can fall back to the most recent valid generation. A provenance mismatch raises an error. Interruption rolls back to the last completed epoch. Exact CPU recovery was tested with one thread, stochastic augmentations, dropout, zero workers and private generators. The comparison excludes elapsed timings and compares the recovered state and metrics exactly. Worker and persistent worker RNG state are outside this contract. Cross-device or cross-version exactness is outside the test and identity changes are rejected.

Only point `CheckpointStore` at an access-controlled, project-owned directory. Its explicit trust flag is mandatory. A SHA-256 completion record detects corruption and does not authenticate authorship. For transfer, keep the completion digest in an independently trusted record. The loader verifies provenance and snapshots the matching bytes into local staging before restricted `torch.load(weights_only=True)`. The restricted format still requires trusted project files and an up-to-date runtime. Keep the complete directory so latest and best references can both be checked.

## Notebook walkthrough

The notebook displays the toy layer names and structure, input and layer output dimensions, 37 logits, an actual validation label, cross-entropy and its manual negative-log-softmax check, a gradient norm and gradient values, and an actual parameter value before and after AdamW. Mode and gradient flags show the difference between training and validation. It displays loss, accuracy, macro-F1, learning rates, saved checkpoint keys, the optimizer/scaler outcomes, and the best and latest generation references. The recovery report lists separate comparisons for model, optimizer, scheduler, RNG, sampling, selection and metrics. Section 16 contains short TA questions tied to exact source functions.

## Local commands

The Windows environment discovered 156 tests. It passed 127 and skipped 29 because PyTorch and TorchVision are absent there. The existing WSL environment passed all 156 tests from the released notebook source with zero failures, errors or skips. The notebook smoke run used a local directory in place of Drive and verified all 28 sealed artifacts. CUDA FP32 passed on an NVIDIA GeForce RTX 3050 6GB Laptop GPU with PyTorch 2.14.1+cu130 and TorchVision 0.29.1+cu130. The FP16 run completed six successful optimizer steps and restored the scaler across resume. A separate controlled overflow skipped all three attempted updates, kept the weights identical and reduced the scale from 65,536 to 8,192. The plot rendered in the Windows Matplotlib environment. The separate WSL Matplotlib build has a NumPy ABI mismatch, so its notebook smoke run used the optional text-only plot fallback.

From PowerShell at the repository root, verify the prior evidence and run the Windows suite with the existing environment.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:TMP = (Resolve-Path 'results/milestone2').Path
$env:TEMP = $env:TMP
.\.venv\Scripts\python.exe -B -m milestone2.gpu_provenance
.\.venv\Scripts\python.exe -B -m milestone2.training_provenance results/milestone2/CSE480_M2_Phase1D_Colab_Evidence.zip --staging results/milestone2
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/milestone2 -p 'test_*.py'
Get-FileHash -Algorithm SHA256 -LiteralPath 'results/milestone2/CSE480_M2_Phase2_Training_Source_v1.zip'
```

For the same assertions in WSL, use a Linux abstract Unix socket for the existing multi-worker test. This keeps temporary fixture files within the authorized Milestone 2 directory and avoids placing a socket on the Windows-mounted filesystem.

```powershell
@'
import multiprocessing.connection as connection
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

tempfile.tempdir = str(Path("results/milestone2").resolve())
original = connection.arbitrary_address
connection.arbitrary_address = lambda family: (
    b"\x00cse480-phase2-" + uuid4().hex.encode() if family == "AF_UNIX" else original(family)
)
suite = unittest.defaultTestLoader.discover("tests/milestone2", pattern="test_*.py")
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
'@ | wsl -d Ubuntu-24.04 --exec env PYTHONPATH=src /home/ahmed/.venvs/robot-yolo/bin/python -B -
```

## Manual Colab run

The release is **189,204 bytes** with 51 ZIP entries. Its SHA-256 is `9cb2f28ef9f2ab847bb81607ce773de52ff6941c33c17b10184bf2a0e6d51e26`.

1. Upload `CSE480_M2_Phase2_Training_Source_v1.zip` intact to **My Drive > CSE480 > Milestone2 > source**. Keep its name.
2. Use **File > Upload notebook** in Colab to open `CSE480_M2_05_Training_Engine_Verification.ipynb`. Choose a GPU via **Runtime > Change runtime type** and start a fresh runtime. Keep `VERIFY_CUDA=True`, `VERIFY_FP16=True` and set `FRESH_RUNTIME` to match the session. A CPU profile uses both verification flags set to False and is reported as partial.
3. Paste the released ZIP SHA-256 into `EXPECTED_BUNDLE_SHA256` in section 1. Run section 2 and authorize Drive mounting. Run section 3 to verify and extract the bundle. Leave the original sealed Phase 1B.2 audit, Phase 1C verification and Phase 1D environment directories at the Drive paths already configured in section 1.
4. Run sections 4 through 16 in order. Section 5 rereads the Phase 1D storage probe and verifies the complete seal. Section 9 checks the current runtime's FP16 capability, scaler restore and controlled overflow. Section 15 prints the Phase 2 completion digest and section 16 verifies the recorded readiness.
5. Retain the full versioned Drive run and its printed digest. For another-runtime readback, enter both in the `READBACK_PHASE2_*` fields and run sections 1 through 3 and section 16. Use the stage report reason and regression output when a gate is blocked.

The notebook writes the following structure under `/content/drive/MyDrive/CSE480/Milestone2`.

```text
training_engine_verification/phase2-<UTC timestamp>-<run ID>/
  started.json
  source.json
  prior.json
  phase1d_readback.json
  environment.json
  cpu_demo.json
  cuda_fp32.json
  cuda_amp.json
  metrics.json
  stopping.json
  recovery.json
  persistence.json
  regression.json
  regression.txt
  readiness.json
  completion.json
  synthetic_checkpoints/resumed/epoch-<epoch>-<id>/
    checkpoint.pt
    history.json
    completion.json
```

The synthetic recovery run also retains a deliberately incomplete generation with only a partial checkpoint file. The top-level evidence seal covers it. Future actual classification experiments will use a separately owned experiment directory under `experiments/classification`.

## Acceptance

- [x] Implement the shared engine, selection, logging, checkpoint integrity and epoch-boundary recovery.
- [x] Preserve the nine preceding regression test modules and eight frozen inputs byte-for-byte in the source bundle.
- [x] Compile all 16 notebook code cells, pass all 156 bundled cases, verify genuine local CUDA FP32 and FP16, and seal and reread 28 synthetic verification artifacts in a local Drive substitute.
- [x] Prepare the notebook and versioned transfer bundle.
- [x] Run and independently review actual Phase 2 Colab and Drive evidence, including current CUDA FP32, FP16 AMP, all 156 regression cases, and the persistence seal.
- [x] Record a fresh-runtime Phase 1D Drive readback and retain the Phase 2 completion digest.

## Verified Colab readiness

The authoritative Colab run is `phase2-20261211T202912Z-193fea926d5a` in `/content/drive/MyDrive/CSE480/Milestone2/training_engine_verification/`. Independent local ZIP readback matched all 28 sealed files by size and SHA-256 and found no unexpected members. All 12 verification reports passed. The 156-case regression suite ran in 4.519 seconds with zero failures, errors or skips.

- Evidence ZIP `results/milestone2/CSE480_M2_Phase2_Colab_Evidence.zip` is 116,284 bytes. ZIP SHA-256 is `de2de295e02652560a6639934c4869a146b8ce79deb3e7b72c0dadca63ef0a1e`.
- Completion SHA-256 is `3929b64aa416e22fdcf5b285f274d5e856ac4139f529543610486a76eac25c99`. The reported and local released source matched `9cb2f28ef9f2ab847bb81607ce773de52ff6941c33c17b10184bf2a0e6d51e26`.
- The Tesla T4 reported 15,360 MiB from the driver. The runtime recorded Python 3.13.18, PyTorch 2.14.1+cu130 and TorchVision 0.29.1+cu130. CUDA FP32 and FP16 AMP passed. Native BF16 was unsupported.
- Drive checkpoint persistence and the independent fresh-runtime Phase 1D readback passed. The interrupted and uninterrupted synthetic CPU runs matched exactly except timing. Zero actual TEST tensors or TEST metrics and zero planned architectures were recorded.

The earlier blocked run remains historical evidence. Its regression section ran after the final evidence seal. Classification model verification can use the authoritative run above. Segmentation approval remains `PENDING`.

One read-only `git status` was issued in the initial parallel tool batch before the attached restriction was read. Further inspection used the filesystem. Project writes were limited to authorized Milestone 2 directories. Automated approval blocked cleanup of the scratch directories from earlier interrupted WSL verification attempts. Those directories remain in `results/milestone2`.
