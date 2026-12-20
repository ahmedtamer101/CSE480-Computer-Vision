# CSE480 Milestone 2 / Phase 3 handover

The three classification factories, model inspection, training-engine integration, smoke verification and Colab notebook are implemented. Local verification uses randomly initialized TorchVision models. Actual ImageNet initialization, the optional VAL forward and the model-level Drive seal await the user-run Colab session.

Use the v2 downloader compatibility release below for the Colab run.

## Readiness and immutable inputs

| Prior evidence | Independent local result |
| --- | --- |
| Phase 1B.2 | Verified the pinned ZIP, all 30 sealed files, reviewed archive-member links, and the historical audit. Classification is READY. |
| Phase 1C | Verified the pinned ZIP and 12 sealed files, including all 3,680 exact TRAIN/VAL rows, 94 passing tests and zero actual TEST tensors. |
| Phase 1D | Verified the pinned 19,471-byte ZIP and 16 sealed files. The historic Tesla T4 run passed FP32 and FP16 AMP and all 123 tests. |
| Phase 2 | Verified the authoritative 116,284-byte ZIP, all 28 sealed files, the exact ZIP member inventory and the 12 passing reports. All 156 tests passed in 4.519 seconds with zero failures, errors or skips. |

The authoritative Phase 2 run is `phase2-20261211T202912Z-193fea926d5a` under `/content/drive/MyDrive/CSE480/Milestone2/training_engine_verification/`. Evidence ZIP SHA-256 is `de2de295e02652560a6639934c4869a146b8ce79deb3e7b72c0dadca63ef0a1e`. Completion SHA-256 is `3929b64aa416e22fdcf5b285f274d5e856ac4139f529543610486a76eac25c99`. The released training source matches `9cb2f28ef9f2ab847bb81607ce773de52ff6941c33c17b10184bf2a0e6d51e26`.

The Phase 2 Tesla T4 reported 15,360 MiB, Python 3.13.18, PyTorch 2.14.1+cu130 and TorchVision 0.29.1+cu130. FP32, FP16 AMP, Drive checkpoint persistence and independent fresh-runtime Phase 1D readback passed. Native BF16 was unsupported. Interrupted and uninterrupted synthetic CPU recovery matched exactly except timing. It recorded zero actual TEST tensors, TEST metrics and planned architecture instances. The earlier blocked run, where regression executed after sealing, remains historical evidence.

The preprocessing protocol is v1.0.0 with SHA-256 `0d5653e6198947ade979adba9c1a46c08fe52c13bf8637a3535a066ef0dce2f1`. The fixed split counts are 2,944 TRAIN, 736 VAL and 3,669 TEST, with historical seed 42. Milestone 1 used frozen ImageNet ViT-B/16 with cosine KNN at K=9. VAL accuracy was 92.5272% and macro-F1 was 0.925101. Supplementary TEST accuracy was 90.5151% and macro-F1 was 0.903743 after an earlier observed TEST benchmark. TEST remains excluded from selection, debugging and tuning. Segmentation approval is `PENDING`.

## Implementation and observed architecture

All heads use seeded dropout followed by a linear layer returning raw logits. The initial dropout probability is 0.2 and the head seed is 42. The partial policy trains the roots listed below plus the head. Head-only and full fine-tuning are also supported. A model wrapper restores frozen subtrees to evaluation mode after each `train()` call. Frozen parameters have gradients disabled. Repeated mode switches and synthetic engine updates verified that frozen BatchNorm means, variances and counters are protected. ViT-B/16 has no BatchNorm and its native internal dropout is zero. EfficientNet-B0 retains native stochastic depth for residual MBConv blocks. Its final MBConv changes the channel count and does not execute that residual branch under the provisional partial policy.

| Architecture | Provisional trainable backbone roots | Observed late tensor and head input | Total | Trainable | Frozen | New head | Parameter / buffer bytes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | `layer4` | `[1,2048,7,7] → [1,2048]` | 23,583,845 | 15,040,549 | 8,543,296 | 75,813 | 94,335,380 / 212,904 |
| ViT-B/16 | `encoder.layers.encoder_layer_11`, `encoder.ln` | `[1,197,768] → [1,768]` | 85,827,109 | 7,117,861 | 78,709,248 | 28,453 | 343,308,436 / 0 |
| EfficientNet-B0 | `features.7`, `features.8` | `[1,1280,7,7] → [1,1280]` | 4,054,945 | 1,176,789 | 2,878,156 | 47,397 | 16,219,780 / 168,456 |

All three accepted `[1,3,224,224]` in the FP32 inspection and produced `[1,37]`. The ViT projection produced `[1,768,14,14]`, followed by 196 image patches and one CLS token in the measured 197-position sequence. The notebook renders the measured stage diagrams, exact trainable modules, hierarchy, head, memory and stochastic-layer information.

Use `ClassifierFactory(architecture, explicit_enum, verified_weight, transfer=settings)` as the engine's zero-argument factory and `factory.architecture_id` as its architecture ID. Each constructor strictly loads the verified 1,000-class model state before replacing the head. Configuration, weight identity, file fingerprint, head seed and TorchVision version contribute to checkpoint identity. The Phase 2 engine also records its exact parameter and module layout fingerprints. Use `weights=None` explicitly for offline work. Create fresh pretrained models for actual experiments.

| Architecture | TorchVision member | Official HTTPS checkpoint |
| --- | --- | --- |
| ResNet-50 | `ResNet50_Weights.IMAGENET1K_V2` | `https://download.pytorch.org/models/resnet50-11ad3fa6.pth` |
| ViT-B/16 | `ViT_B_16_Weights.IMAGENET1K_V1` | `https://download.pytorch.org/models/vit_b_16-c867db91.pth` |
| EfficientNet-B0 | `EfficientNet_B0_Weights.IMAGENET1K_V1` | `https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth` |

The exact members and URLs were resolved in TorchVision 0.29.1+cu130. The existing WSL ViT file matched the TorchVision filename hash prefix, but its acquisition provenance was unavailable. It was left intact and unloaded. The new Drive cache records official HTTPS provenance and the measured full SHA-256 and size after checking the published filename hash prefix. Subsequent use checks the entire digest and size before and after local staging and before `torch.load(weights_only=True)`. Cache entries publish provenance last. Missing, incomplete or changed pretrained entries block verification.

## Local smoke results and storage

WSL Ubuntu 24.04, Python 3.12.3, PyTorch 2.14.1+cu130 and TorchVision 0.29.1+cu130 ran on an RTX 3050 6GB Laptop GPU with 6,144 MiB driver-reported capacity. All models passed FP32 at batch 2, FP16 at batch 2, and FP16 at physical and effective batch 16. Each condition ran one successful optimizer update, produced finite `[B,37]` logits and cross-entropy, and changed at least one trainable tensor. Frozen parameters and applicable BatchNorm buffers remained byte-identical. The synthetic VAL path left the entire model state unchanged.

The initial offline EfficientNet-B0 FP16 attempt at loss scale 16 overflowed and correctly skipped its update. The smoke protocol now starts at scale 1 for all three architectures. The setting is limited to synthetic verification. Resource measurements are single bounded observations and can vary with first-use kernels and runtime load.

| Model | Batch-16 FP16 forward / backward | Peak allocated / reserved VRAM | Free VRAM before step |
| --- | ---: | ---: | ---: |
| ResNet-50 | 34.57 / 17.16 ms | 310.58 / 348 MiB | 4,987 MiB |
| ViT-B/16 | 103.78 / 11.70 ms | 502.35 / 558 MiB | 4,721 MiB |
| EfficientNet-B0 | 293.26 / 203.03 ms | 121.55 / 178 MiB | 5,067 MiB |

| Model | Partial checkpoint per epoch | One 15-epoch trial | Eight 15-epoch trials | Thirty 15-epoch trials |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 | 204.9 MiB | 3.00 GiB | 24.01 GiB | 90.05 GiB |
| ViT-B/16 | 381.7 MiB | 5.59 GiB | 44.73 GiB | 167.74 GiB |
| EfficientNet-B0 | 24.6 MiB | 0.36 GiB | 2.88 GiB | 10.81 GiB |

These tensor-byte estimates include the complete model state, two FP32 AdamW moments and optimizer step counters. Logs, serialization, incomplete generations and weight-cache files add overhead. TorchVision metadata estimates roughly 449 MiB for all three source weight files. With maximum budgets and append-only retention, eight trials per model require about 71.6 GiB before any best-model random search. Persistent writes and integrity rereads make ViT-B/16 the largest Drive cost. Budget runtime staging space for a full generation during training and for the largest weight file during verification. Confirm Drive quota and checkpoint throughput before actual experiments. The existing retention policy is unchanged.

## Files and reproduction

| Path | Responsibility |
| --- | --- |
| `src/milestone2/classification_models.py` | Exact model identities, transfer configuration, factories and checkpoint identity. |
| `src/milestone2/model_weights.py` | User-controlled acquisition, persistent cache, staged verification and restricted loading. |
| `src/milestone2/model_inspection.py` | Actual forward-hook shapes, module inventory and checkpoint estimates. |
| `src/milestone2/model_smoke.py` | Bounded engine smoke checks, FP16 batch fallback, telemetry and optional VAL forward. |
| `src/milestone2/model_prior_evidence.py` | Local ZIP and Drive readback of the authoritative training-engine evidence. |
| `src/milestone2/model_evidence.py` | Regression report, pre-action guards, append-only reports, successful seal and independent readback. |
| `src/milestone2/build_models_bundle.py` | Deterministic allowlisted source release. |
| `configs/milestone2/classification_models_v1.json` | Initial policy, head settings and weight identities. |
| `tests/milestone2/test_classification_models.py` | Nineteen targeted regression cases. |
| `notebooks/milestone2/CSE480_M2_Pretrained_Classification_Models.ipynb` | Academic architecture walkthrough and user-run GPU verification. |
| `results/milestone2/phase3-local-verification-v3/` | Local WSL smoke and regression evidence. |
| `results/milestone2/CSE480_M2_Phase3_Models_Source_v1.zip` | Reproducible transfer bundle. |
| `docs/milestone2/PHASE_2_HANDOVER.md` | Updated authoritative Phase 2 readiness. |

The final WSL regression run passed **175/175** cases in **240.844 seconds** with zero failures, errors or skips. The initial run had one fixture error because checkpoint staging was an ancestor of the fixture experiment directory. The fixture now uses separate sibling directories. The initial regression log remains in `results/milestone2/phase3-local-verification-v2/`. All 17 notebook code cells compiled. A local Drive substitute passed source hash rejection, verified bootstrap, GPU environment checks and readback of the prior sealed runs. Missing dataset archives in that substitute exercised recorded failure, premature-seal rejection and pre-action blocking. All 57 released payload hashes matched and the package rebuilt byte-for-byte.

Run from the project root in PowerShell. The abstract Unix socket keeps the existing multiprocess fixture from binding a socket on the Windows mount.

```powershell
@'
import multiprocessing.connection as connection
from pathlib import Path
import tempfile
from uuid import uuid4
import torch
from milestone2.files import write_json
from milestone2.model_evidence import regression_report

torch.set_num_threads(2)
root = Path.cwd()
out = root / "results/milestone2" / f"classifier-regression-{uuid4().hex[:12]}"
out.mkdir()
tempfile.tempdir = str(out)
original = connection.arbitrary_address
connection.arbitrary_address = lambda family: (
    b"\x00cse480-models-" + uuid4().hex.encode() if family == "AF_UNIX" else original(family)
)
report = regression_report(root, out / "regression.txt")
write_json(out / "regression.json", report)
print(report)
raise SystemExit(report["status"] != "PASS")
'@ | wsl -d Ubuntu-24.04 --exec env PYTHONPATH=src OMP_NUM_THREADS=2 CUDA_CACHE_DISABLE=1 TORCHINDUCTOR_CACHE_DIR=results/milestone2/torchinductor_ahmed /home/ahmed/.venvs/robot-yolo/bin/python -B -

$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B -m milestone2.build_models_bundle --output results/milestone2/CSE480_M2_Phase3_Models_Rebuild.zip
Get-FileHash -Algorithm SHA256 -LiteralPath 'results/milestone2/CSE480_M2_Phase3_Models_Source_v1.zip'
```

## User-run Colab verification from the original v1 release

The source ZIP is **211,660 bytes** with **59 members**, including 57 checked payloads and two integrity manifests. It preserves 48 payloads byte-for-byte from the released training ZIP, including all prior regression modules and the frozen inputs. It contains no ImageNet checkpoint binaries. SHA-256 is `3cfca688295bc56939b387d1383d393752bd0d5062b668afdd5d06fe17b6292c`.

1. Upload the intact ZIP to **My Drive / CSE480 / Milestone2 / source**. Upload `CSE480_M2_Pretrained_Classification_Models.ipynb` through **File / Upload notebook**. Select a GPU in **Runtime / Change runtime type** and start a fresh runtime.
2. Paste the bundle SHA-256 into `EXPECTED_BUNDLE_SHA256`. Run the settings and Drive mount cells, authorize Drive, then verify the source and create the run. Retain the existing `dataset/archives`, the sealed `dataset/audit/phase1b2-20261211T160025Z-c2aa9322e19f`, `dataset/classification_verification/phase1c-20261211T164813Z-4ec6fde7588b` and `training_engine_verification/phase2-20261211T202912Z-193fea926d5a` directories in Drive.
3. Run the environment and dataset verification cells. Set `AUTHORIZE_WEIGHT_DOWNLOAD = True` in the weight cell for first acquisition and run that cell yourself. Leave it `False` when the verified cache exists. Files persist under `model_weights/torchvision/`. Preserve incomplete or invalid cache entries and use an unused project-owned cache directory for a new run.
4. Run the model sections, resource summary and full regression cell in order. Run the seal cell only after those reports pass. If physical batch 16 produces a CUDA OOM, the notebook tests smaller physical batches while targeting an effective batch of 16. Preserve failed evidence and restart the runtime for a new attempt.
5. Save the complete `/content/drive/MyDrive/CSE480/Milestone2/model_verification/models-<UTC timestamp>-<run ID>/` directory and its printed completion SHA-256. To read it independently, use a fresh runtime, run settings, mount and source verification, and then execute the optional readback cell with the saved path and digest.

Expected successful evidence is `started.json`, `source.json`, `environment.json`, `prior.json`, `dataset.json`, `weights.json`, `resnet50.json`, `vit_b_16.json`, `efficientnet_b0.json`, `regression.json`, `regression.txt` and `completion.json`. A failed stage records `failure.json` and earlier completed reports. A premature seal is rejected. Stage guards run before downloads, model execution and regression, including cell reruns after sealing.

Colab acceptance requires all three strictly loaded pretrained models, finite 37-logit output, complete FP32 and FP16 smoke reports, passing frozen-state checks, measured local GPU feasibility, all 175 regression cases passing and a successful evidence readback. Final Colab results and actual weight sizes and full digests remain pending. Local work used zero actual TEST tensors or metrics and no real classification optimization, hyperparameter search or segmentation.

## Downloader compatibility release v2

The first Colab weight acquisition received a redirect from `download.pytorch.org` to `download-r2.pytorch.org` at the unchanged ResNet-50 checkpoint path. The original exact-URL guard rejected the response. The v2 downloader validates every redirect before issuing the next request and verifies the final URL before reading the response body. Allowed targets use HTTPS on either exact hostname with the default TLS port and the original checkpoint path. Checksums, certificate and hostname verification, Drive readback, and explicit download authorization still apply.

New cache markers record the original `url` and the `resolved_url` alongside file size and the full SHA-256. Previously verified cache entries remain readable and retain their original provenance. The model checkpoint identity still binds the original weight identity and file digest independently of the download route.

The updated academic notebook points to `CSE480_M2_Phase3_Models_Source_v2.zip`. The bundle is **214,048 bytes** and has SHA-256 `8d47adeb8775fad7e1390760f00967c689e153d116e57d0d9829d8ac01e3272f`. All 57 payload hashes matched and a rebuild was byte-for-byte identical. The v1 ZIP remains at its original 211,660 bytes and SHA-256 `3cfca688295bc56939b387d1383d393752bd0d5062b668afdd5d06fe17b6292c`.

1. Upload v2 to **My Drive / CSE480 / Milestone2 / source** and open the updated notebook. In Colab use **Runtime / Restart session** to clear v1 imports. Keep the current GPU VM if available.
2. Paste the v2 SHA-256 into `EXPECTED_BUNDLE_SHA256`. Run from setup to create a fresh evidence run. The bootstrap extracts v2 to a new directory. A runtime-local dataset cache that survived the restart can be reused after the normal integrity check. An absent cache is restored from the existing Drive archives at the original path. Preserve the failed run directory.
3. Run the weight cell with `AUTHORIZE_WEIGHT_DOWNLOAD = True` to acquire any missing checkpoints. Verified cached weights are reused. Complete the remaining model and regression cells in order before sealing the new run.

The full WSL regression suite passed **183/183** cases in **272.530 seconds** with zero failures, errors or skips. The mocked downloader checks cover direct HTTPS, approved redirects, pre-request rejection of disallowed redirects, final URL validation, corrupt and interrupted transfers, and legacy and current cache entries. The checkpoint-identity check verified stability across download routes. All 17 academic notebook code cells compiled. The logs are in `results/milestone2/phase3-weight-redirect-verification-v2/`. Live pretrained acquisition and Colab model verification await the user-run notebook.
