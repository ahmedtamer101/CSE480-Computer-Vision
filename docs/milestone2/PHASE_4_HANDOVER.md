# CSE480 Milestone 2 classification experiments

The Phase 4 implementation and local verification are complete. The academic notebook is ready for the student's Colab run. The official assignment requires three fine-tuned classifiers, fixed Milestone 1 splits, VAL-only tuning, and accuracy, macro-F1, confusion matrices and cost measurements. This release prepares the six initial learning-rate trials. Actual experiment evidence, later random search and segmentation are outside this implementation run.

## Current source release v2

The v1 notebook stopped during environment verification because the shared `probe(operation, *args)` wrapper was given the `scale_gradients` keyword directly. v2 invokes the same keyword-only FP16 check inside a callable, matching the previously verified CUDA checks. The check still validates autocast, finite gradients, scaling and unscaling, and one synthetic optimizer update. The experiment protocol and persistent checkpoint identity checks are unchanged.

Upload `results/milestone2/CSE480_M2_Phase4_Classification_Source_v2.zip` intact to **My Drive / CSE480 / Milestone2 / source**. It contains 68 entries and is **262,808 bytes**. SHA-256 is **`8e6d30c975fd54f5177bcaa22786a4137e515bcaf02998f1ed1d5231b493bf1f`**. The original v1 ZIP is preserved at its recorded digest.

The new integration test reproduced the v1 TypeError and passed with the correction. The full Milestone 2 suite passed **201/201** in 222.41 seconds in WSL, with zero failures, errors or skips. The extracted v2 notebook ran its actual FP32 and FP16 CUDA runtime checks on the RTX 3050. Both passed, and the FP16 probe verified the scaled synthetic optimizer update. The local notebook check used a temporary Drive substitute and display stubs for unavailable pandas and IPython. It compiled all 11 code cells, verified all 66 payloads, and reached the authorization gate with no dataset access, pretrained weight reads or trial artifacts. Verification records are under `results/milestone2/phase4-v2-local-verification/`. Colab readback of v2 remains pending.

1. Open the updated academic notebook and restart the Colab GPU session to clear the v1 imports. Paste the v2 digest into `EXPECTED_BUNDLE_SHA256`.
2. Run through Environment and reproducibility with `AUTHORIZE_ACTUAL_TRAINING = False`. Confirm that the FP32 and FP16 checks report `PASS`.
3. Continue with the existing dataset, architecture and storage checks. Since the reported run stopped during setup, use the original first-trial selection with start enabled and resume disabled when you authorize training.

## Prior evidence and immutable inputs

| Evidence ZIP | Locally verified sealed files | Completion SHA-256 |
| --- | ---: | --- |
| Phase 1B.2 | 30 | `f940259957978403c1203307f313d2b7cd38ff2c10f652e1cdb7feaf36b7b3eb` |
| Phase 1C | 12 | `3357c62bb994c4a0cfcad59e4dd813191b139c99a72ef6f345f8f15323cfb5a6` |
| Phase 1D | 16 | `7717b26ee528179a1e1bbdde42bf36347b65df7703e5f41a82e30bbe6a5da049` |
| Phase 2 | 28 | `3929b64aa416e22fdcf5b285f274d5e856ac4139f529543610486a76eac25c99` |
| Phase 3 | 11 | `4bf82ea03cab2ca9412e571b13c6902e21d8a0f17d93062b8e685c385cef86c8` |

All 97 completion-listed entries matched SHA-256, and sizes matched where supplied. The five archives had no unlisted members. Phase 2's independent readback confirmed its 156 passing Colab tests, CPU interruption equivalence, FP32/FP16 engine and persistent checkpoint checks. Phase 3's local ZIP measures 24,946 bytes and SHA-256 **`be43aee3be6994f6c14c5496ca9604d388a42048f14c7e2aeb4986a84d727b2b`**. The task brief transposed the characters in `e2aeb`. The authoritative Phase 3 source v2 digest is `8d47adeb8775fad7e1390760f00967c689e153d116e57d0d9829d8ac01e3272f`. Its verified run is `model_verification/models-20261211T235941Z-d2296b187b01` in the Drive project.

Phase 3 passed 183 tests in 15.0964 seconds, with zero failures, errors or skips. On a Tesla T4 with 15,360 MiB, Python 3.13.18, PyTorch 2.14.1+cu130 and TorchVision 0.29.1+cu130, each pretrained architecture passed its FP32 and FP16 synthetic optimizer checks, including physical batch 16. Frozen parameters, applicable frozen BatchNorm buffers and model state during validation were preserved. The models were discarded. No actual TEST tensors, TEST metrics or Oxford Pet optimization were involved. The experiment notebook probes its own GPU and records its actual software and device properties.

TRAIN / VAL / TEST remain 2,944 / 736 / 3,669 with seed 42. The preprocessing SHA-256 is `0d5653e6198947ade979adba9c1a46c08fe52c13bf8637a3535a066ef0dce2f1`. The runner verifies the original audit, archives or runtime cache, and exact split identities. Its dataset objects expose TRAIN and VAL only. Structural verification can read archive contents and TEST metadata without constructing TEST tensors.

Milestone 1's frozen ViT-B/16 cosine KNN at K=9 recorded 92.5272% VAL accuracy and 0.925101 VAL macro-F1. Its cached-feature prediction time was 0.232 ms per VAL image, excluding feature extraction and neighbor setup. The supplementary TEST result was 90.5151% accuracy and 0.903743 macro-F1, following an earlier observed TEST benchmark. The runner ranks initial trials solely on VAL. Milestone 1 files, evidence and the `m1-final` reference were preserved.

## Trial protocol

| Order | Trial ID | Architecture | Learning rate |
| ---: | --- | --- | ---: |
| 1 | `resnet50-lr1e-4` | ResNet-50 | 0.0001 |
| 2 | `resnet50-lr3e-4` | ResNet-50 | 0.0003 |
| 3 | `vit-b16-lr1e-4` | ViT-B/16 | 0.0001 |
| 4 | `vit-b16-lr3e-4` | ViT-B/16 | 0.0003 |
| 5 | `efficientnet-b0-lr1e-4` | EfficientNet-B0 | 0.0001 |
| 6 | `efficientnet-b0-lr3e-4` | EfficientNet-B0 | 0.0003 |

Every run creates a fresh model using the recorded TorchVision enum and verified full cache digest. Instances never carry learned parameters from earlier trials. The runner verifies the module and parameter-layout fingerprints, exact trainable roots and parameter counts before entering the shared engine. The verified partial policies train `backbone.layer4` and `backbone.fc` for ResNet-50, `backbone.encoder.layers.encoder_layer_11`, `backbone.encoder.ln` and `backbone.heads` for ViT-B/16, and `backbone.features.7`, `backbone.features.8` and `backbone.classifier` for EfficientNet-B0.

Use the original TRAIN/VAL recipes, 37 logits, cross-entropy, AdamW with weight decay 0.0001, seeds 42, and head dropout 0.2. The default is FP16 CUDA autocast with FP32 parameters and optimizer states, physical/effective batch 16/16, and cosine annealing over at most 15 epochs with no warmup and minimum learning rate zero. Patience is four non-improving epochs. Rank epochs and trials by VAL accuracy, then VAL macro-F1. Exact ties keep the earlier epoch or the predefined trial order. An optional fallback profile is explicit and must record its reason. Supported profiles are `fp16-b16`, `fp16-b8`, `fp16-b4`, `fp32-b16`, `fp32-b8`, and `fp32-b4`. Effective batch size remains 16. Physical size affects BatchNorm and other batch-dependent behavior, so report these deviations.

The shared engine uses PyTorch's default GradScaler configuration, including initial scale 65,536. The runner explicitly sets scale **1.0**, growth factor 2, backoff factor 0.5, and a 2,000-successful-update growth interval. The starting value is provisional. Earlier bounded EfficientNet-B0 smoke verification overflowed at 16, and all three bounded batch-16 smoke checks passed at scale 1.0. Overflow skips the affected step and backs off the scaler. The runner logs attempted, successful and skipped updates, fails an epoch with zero successful steps, and fails if more than 10% of updates skip in each of two consecutive epochs. The engine rejects non-finite logits and losses. No error triggers a silent configuration change.

## Checkpoint policy and capacity

The inherited full checkpoint format would require 19,227,804,360 tensor bytes at the six-trial maximum. This release uses the existing verified persistent checkpoint transaction with a compact model payload. One generation stores trainable tensors, every model buffer, the full AdamW, scheduler, AMP and RNG states, and the complete epoch history. The frozen parameter byte fingerprints and frozen BatchNorm fingerprints are checked at every commit. Loading reconstructs the full model state from the exact fresh pretrained initialization and the retained payload. The six trials keep every generation, including the latest, previous, selected best, and interrupted copies. No experiment artifact is automatically pruned.

| Architecture | Full tensors per epoch (bytes) | Compact tensors per epoch (bytes) | Preflight Drive bytes per new trial |
| --- | ---: | ---: | ---: |
| ResNet-50 | 214,872,804 | 180,699,620 | 3,641,925,358 |
| ViT-B/16 | 400,251,388 | 85,414,396 | 2,491,636,882 |
| EfficientNet-B0 | 25,802,620 | 14,289,996 | 484,786,386 |

All six compact runs require **8,412,120,360 tensor bytes** at the epoch cap, plus **908,489,912 tensor bytes** for the six complete best-model exports. The full additional Drive allowance is **13,236,697,252 bytes**. Each epoch budget adds 12% plus 8,000,000 bytes for serialization and history. Each final publication adds 12% plus 32,000,000 bytes to full model tensor size. A new trial reserves a 16th epoch generation for an abandoned write and two final packages for an abandoned publication. On resume, the preflight counts from the latest verified usable generation. A stopped history reserves final-package capacity only. Recheck remaining quota after repeated interrupted writes and before resuming. The local checkpoint staging allowance peaks at 584,169,573 bytes and is checked independently of the cache extraction and Drive quota.

The store stages new generations locally, copies files exclusively, checks sizes and hashes from Drive, publishes the shared completion marker, and rereads the generation and its selected best on the persistent path. Failed writes preserve available evidence. Resume rechecks the exact identity and uses the latest intact resumable generation. Older verified generations remain available if the freshest write is incomplete or corrupt. A first generation with a torn marker and no other valid generation may require manual inspection and quarantine before a fresh replay of that uncommitted trial. A stopped checkpoint with interrupted final publication resumes final artifacts without taking additional optimizer steps. A complete standalone `best_model_state.pt` preserves the selected weights independently of the compact checkpoint dependency on the retained verified ImageNet cache.

Use one active Colab writer. The runner creates a project-wide `.writer` lease directory under `experiments/classification`. After a hard disconnect, verify that the old runtime and any other writer have stopped, then move a stale lease aside in Drive before resuming. Leave checkpoint and result directories intact. If a trial fails before its first committed epoch and needs a different profile, confirm it has no verified epoch, preserve the full original trial directory by moving it to a separate archival location, then explicitly start the same trial with the new profile and a reason. A checkpoint with a verified epoch requires its original identity for resume, including GPU/device, engine environment, Python, PyTorch, TorchVision, source, profile and fallback reason. Recover a suitable matching Colab environment when identity checking blocks resume.

## Local verification and reproduction

WSL Ubuntu 24.04 used the installed `/home/ahmed/.venvs/robot-yolo/bin/python` with PyTorch 2.14.1+cu130 and TorchVision 0.29.1+cu130. The 183 pre-existing tests passed in 245.6038 seconds. The 17 experiment tests passed in 12.6930 seconds, including synthetic exact interrupted resume, persistent write recovery, frozen-state rejection, milestone VAL ranking, and generation and readback of all three PNG figures. Both suites reported zero failures, errors and skips. Use the installed system NumPy 1.26.4 and Matplotlib 3.6.3 for the new figure test because this WSL Matplotlib build cannot load against the virtual environment's NumPy 2.2.6. No packages were installed. The notebook's 11 code cells compiled, its bootstrap rejected a bad digest, verified all 66 payloads from the final ZIP, and the source rebuilt byte-for-byte.

From the repository root in PowerShell, this command reproduces either test group. Set `$testGroup` to `prior` or `experiment`.

```powershell
$testGroup = 'experiment'
$testPath = 'src:/usr/lib/python3/dist-packages'
if ($testGroup -eq 'prior') { $testPath = 'src' }
@'
import multiprocessing.connection as connection
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4
import os
import torch

torch.set_num_threads(2)
out = Path.cwd() / "results/milestone2/phase4-local-verification"
with tempfile.TemporaryDirectory(dir=out) as work:
    tempfile.tempdir = work
    original = connection.arbitrary_address
    connection.arbitrary_address = lambda family: (
        b"\x00cse480-" + uuid4().hex.encode() if family == "AF_UNIX" else original(family)
    )
    loader = unittest.TestLoader()
    if os.environ["CSE480_TEST_GROUP"] == "prior":
        suite = unittest.TestSuite()
        for path in sorted(Path("tests/milestone2").glob("test_*.py")):
            if path.name != "test_classification_experiments.py":
                suite.addTests(loader.discover("tests/milestone2", pattern=path.name))
    else:
        suite = loader.discover("tests/milestone2", pattern="test_classification_experiments.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful() or bool(result.skipped))
'@ | wsl -d Ubuntu-24.04 --exec env "CSE480_TEST_GROUP=$testGroup" "PYTHONPATH=$testPath" OMP_NUM_THREADS=2 CUDA_CACHE_DISABLE=1 MPLBACKEND=Agg MPLCONFIGDIR=results/milestone2/phase4-local-verification/matplotlib-cache TORCHINDUCTOR_CACHE_DIR=results/milestone2/torchinductor_ahmed /home/ahmed/.venvs/robot-yolo/bin/python -B -

$env:PYTHONPATH = 'src'
python -B -m milestone2.build_experiments_bundle --output results/milestone2/CSE480_M2_Classification_Rebuild.zip
Get-FileHash -Algorithm SHA256 results/milestone2/CSE480_M2_Phase4_Classification_Source_v1.zip
```

## User-run Colab instructions from the original v1 release

Use the v2 notebook and source ZIP above. The v1 filename and digest below document the original release. The trial and storage settings still apply to v2.

1. Upload the intact `results/milestone2/CSE480_M2_Phase4_Classification_Source_v1.zip` to **My Drive / CSE480 / Milestone2 / source**. It is **262,458 bytes**, 68 members, and has SHA-256 **`5c5664264e38800e172dfcf16f0feb36348aa9f26d9802f63cd61149b4ef1448`**.
2. Upload `notebooks/milestone2/CSE480_M2_Classification_Experiments.ipynb` through Colab's **File / Upload notebook**. Select a GPU in **Runtime / Change runtime type**. Enter the published SHA-256 in `EXPECTED_BUNDLE_SHA256`, run the Drive mount and authorize Drive, then run through environment, dataset, cache and architecture verification.
3. Keep `dataset/archives`, `dataset/audit/phase1b2-20261211T160025Z-c2aa9322e19f` and `model_weights/torchvision` in the existing project. The notebook checks official weight enum, sizes and full digests against the sealed prior evidence. Missing or altered weights block that architecture. An invalid runtime cache can be preserved and replaced with a verified cache at a new runtime-local sibling path.
4. For the first trial only, use `SELECTED_TRIALS = ("resnet50-lr1e-4",)`, `START_NEW_TRIAL = True`, `RESUME_EXISTING_TRIAL = False`, `RUN_ALL_REMAINING = False`, `EXECUTION_PROFILE = "fp16-b16"`, and `FALLBACK_REASON = ""`. Confirm at least **3,641,925,358 free Drive bytes** and set `DRIVE_FREE_BYTES` to the integer capacity you verified. Set `AUTHORIZE_ACTUAL_TRAINING = True` only when ready to run. Execute the configuration, storage and Train and validate cells in order.
5. To resume, select the original ID or IDs, set `START_NEW_TRIAL = False` and `RESUME_EXISTING_TRIAL = True`, leave `RUN_ALL_REMAINING = False`, and reverify capacity and identity. Use the original profile and fallback reason. For selected new trials, supply their IDs and enable start. To start every remaining untouched trial, use `RUN_ALL_REMAINING = True` with start enabled and resume disabled. Completed and previously started trials are skipped in that mode. An error stops the current sequence and preserves earlier completed trials and their published comparisons.
6. Run Learning curves and validation errors and Model comparison. Set `RESULT_TRIAL` to view another completed trial. Set `SAVE_COMPARISON = True` only if you want to regenerate a persistent comparison from existing sealed results. Save each printed result path and completion digest.

## Persistent evidence and acceptance

```text
MyDrive/CSE480/Milestone2/experiments/classification/
  <trial-id>/
    run.json
    attempt-<id>.json
    failure-<timestamp>-<id>.json              # only when an attempt fails
    epoch-<epoch>-<generation-id>/
      checkpoint.pt
      history.json
      completion.json
    result-<id>/
      result.json
      history.json
      per_class.csv
      val_predictions.csv
      confusion_matrix.json
      learning_curves.png
      confusion_matrix.png
      val_examples.png
      best_model_state.pt
      completion.json
  comparisons/comparison-<id>/
    comparison.csv
    comparison.json
    completion.json
```

Live output includes epoch-level TRAIN and VAL loss and accuracy, VAL macro-F1, used LR, elapsed TRAIN and VAL forward times, allocated and reserved GPU peaks, optimizer update counts, scale, best epoch, patience and persistence status. Training time sums committed TRAIN iteration, transfer and optimizer work. VAL synchronized model-forward time and complete VAL pipeline wall time have separately recorded measurement boundaries. The latter adds decoding, preprocessing, transfers and metrics and is collected by one VAL-only pass after verified best-checkpoint restore. Any prediction disagreements on replay are recorded and the original committed epoch remains the selection record. Report original ordered VAL identities, full curves, confusion matrices, class metrics, model and checkpoint sizes, and per-run hardware and precision. The comparison includes missing, incomplete and blocked statuses separately from measured rows.

Review the six trial completion markers and checkpoint references, VAL-only ranking and resource evidence after the student-run Colab session. Confirm original identities and all 736 VAL predictions per completed trial, no actual TEST tensors or metrics, and any blocked trial reasons. Initial experiment Colab verification remains pending. Segmentation anomaly-policy approval remains pending with the course TA. No pruning approval is needed for this append-only policy. The user must confirm Drive availability and authorize TRAIN execution.
