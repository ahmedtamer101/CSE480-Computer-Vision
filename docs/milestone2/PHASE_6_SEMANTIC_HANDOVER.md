# Semantic segmentation: handover

Status on 2026-12-21: the code, the registered plan, the notebook and the source ZIP are ready and have been tested locally. **No trial has been trained.** The team runs the training on Colab.

## 1. What was registered before training

| Item | Value |
|---|---|
| Model | U-Net, ResNet-34 encoder (TorchVision `ResNet34_Weights.IMAGENET1K_V1`) and a new decoder |
| Trials | 3; only the learning rate changes |
| Plan SHA-256 | `ccbb4403649916f693d4ea1a6036d1156aa5c586dd3407f6ae27f998fcbf3052` |
| Plan file | `configs/milestone2/semantic_segmentation_plan_v1.json` |
| Configuration | `configs/milestone2/semantic_segmentation_v1.json` (SHA-256 of its content without the `plan_sha256` field: `8f073e50319ec2e72b02e2f0032850c1bc9e7f93b2a2653a7c8c829ec0f212d1`) |
| Source ZIP | `results/milestone2/CSE480_M2_Phase6_Semantic_Source_v1.zip`, 358,822 bytes |
| Source ZIP SHA-256 | `050df7cb5e1a4ee9c06d97ac654d7d125e7ec356a6c591144d061fcece617264` |

| Trial | Name | Learning rate |
|---|---|---|
| 1 | `seg-lr1e-4` | 0.0001 |
| 2 | `seg-lr3e-4` | 0.0003 |
| 3 | `seg-lr1e-3` | 0.001 |

The plan hash covers the three trials and the whole configuration. It is also written in `segmentation_config.py` (`PLAN_SHA256`), and the first authorised run copies the plan and the configuration to Drive. Any later change is rejected. The hashes are computed from the JSON content (`fingerprint` in `training_config.py`), not from the raw file bytes, so `sha256sum` on the files gives different values.

Fixed for all three trials: images and masks resized to 256 x 256 (bilinear with antialiasing for images, nearest-neighbour for masks), ImageNet mean and standard deviation, pixel-wise cross-entropy (no class weights, no label smoothing, no Dice term), AdamW with weight decay 0.0001, cosine schedule over 25 epochs, batch 16, FP16 with the loss-scale settings of the classification trials (initial scale 1.0, growth factor 2, backoff 0.5, growth interval 2,000), training seed 42, one process without data-loader workers, at most 25 epochs, early stopping after 5 epochs without a better VAL mean IoU.

TRAIN augmentation: horizontal flip with probability 0.5, decided by one random draw and applied to the image and the mask together, then colour jitter (brightness, contrast, saturation 0.1) on the image only. VAL has no augmentation.

Selection, all on VAL:

- **Best epoch of a trial**: highest mean IoU, then highest pixel accuracy, then the earlier epoch.
- **Chosen setting**: highest best-epoch mean IoU, then highest pixel accuracy, then the lower trial number.
- A failed trial stays in the table and counts towards the three.

## 2. Data

| | All images | Excluded | Used |
|---|---|---|---|
| TRAIN | 2,944 | 7 | 2,937 |
| VAL | 736 | 0 | 736 |
| TEST | 3,669 | 7 | locked, not used |

- Labels: raw trimap 1 (pet) becomes 0, 2 (background) becomes 1, 3 (border) becomes 2. Any other raw value is an error.
- The 14 all-background masks are read from `configs/milestone2/phase1b_resolution_v2.json`, whose SHA-256 is checked. On Colab they must also agree with the sealed eligibility flags of the dataset audit. This is the default decision in `SEGMENTATION_DECISIONS.md`; the TA's confirmation is pending.
- Every image and mask is compared with its SHA-256 in the verified inventory each time it is read. The four PNG images stored under `.jpg` names are decoded with their reviewed format.
- The splits come from the existing index files through the same check as the classification trials (`open_classification_data`). They are never regenerated or reshuffled.

## 3. Architecture (for the report)

```text
U-Net with a ResNet-34 encoder (pretrained on ImageNet) and a new decoder
  Input image                                    3 x 256 x 256
ENCODER (pretrained on ImageNet, fine-tuned)
  conv1 7x7 stride 2 + bn1 + ReLU               64 x 128 x 128  skip S1            9,536 parameters
  maxpool 3x3 stride 2 + layer1 (3 blocks)      64 x  64 x  64  skip S2          221,952 parameters
  layer2 (4 residual blocks)                   128 x  32 x  32  skip S3        1,116,416 parameters
  layer3 (6 residual blocks)                   256 x  16 x  16  skip S4        6,822,400 parameters
  layer4 (3 residual blocks)                   512 x   8 x   8  bottleneck    13,114,368 parameters
DECODER (new): upsample x2 -> concatenate skip -> [3x3 conv + BN + ReLU] x 2
  stage 1                                      256 x  16 x  16  skip S4        2,360,320 parameters
  stage 2                                      128 x  32 x  32  skip S3          590,336 parameters
  stage 3                                       64 x  64 x  64  skip S2          147,712 parameters
  stage 4                                       32 x 128 x 128  skip S1           46,208 parameters
  stage 5                                       16 x 256 x 256  skip none          6,976 parameters
HEAD (new)
  1x1 convolution to 3 classes                   3 x 256 x 256                        51 parameters
  Output logits (pet, background, border)        3 x 256 x 256
Total 24,436,275 parameters = pretrained 21,284,672 + new 3,151,603. All 24,436,275 are trained.
```

- **Pretrained**: the convolutional body of TorchVision's `resnet34` (conv1, bn1, layer1 to layer4). Its average pool and 1000-class layer (513,000 parameters) are removed.
- **New**: the five decoder stages and the 1 x 1 head, written in `segmentation_models.py`. They start from seed 42, so all trials start from the same weights.
- **Frozen**: nothing. Every layer is fine-tuned.
- Upsampling is nearest-neighbour by a factor of 2 and has no parameters. `segmentation_models_pytorch` is not used.

Weights: the URL and the 8-hex-digit filename prefix come from the installed TorchVision enum (`resnet34-b627a593.pth`). The download uses the existing safe path in `model_weights.py`: HTTPS only, a host allowlist, checked redirects, and the SHA-256 must start with that prefix. After the first verified download the notebook prints the full SHA-256 and size and pins them in `experiments/semantic_segmentation/pretrained_encoder_weight.json`. Every later session must find exactly the same file. No hash has been written in advance, because none has been computed yet.

## 4. Metrics

One 3 x 3 pixel confusion matrix is summed over the whole VAL split (rows are true classes, columns are predictions).

- IoU of a class = TP / (TP + FP + FN).
- Mean IoU = average of the defined class IoU values.
- Pixel accuracy = correct pixels / all pixels.
- **Rule for a class that never appears**: if TP + FP + FN = 0, the IoU is undefined. It is stored as `null`, shown as NaN, and left out of the mean. A class that is predicted but absent from the ground truth has IoU 0. On VAL all three classes are present, so this rule is not expected to apply there.

Times reported per trial:

- **Training time**: the sum of the TRAIN epoch times, without VAL, checkpoint saving and setup.
- **Inference time**: the synchronized forward time on the GPU in FP16, with batch 16, divided by the number of VAL images. It does not include reading, decoding, resizing, transfer or metrics.
- **Pipeline time**: one full VAL pass with the best weights, including file reading and preprocessing. It is reported separately.

## 5. How to run on Colab

1. Upload `CSE480_M2_Phase6_Semantic_Source_v1.zip` to **My Drive / CSE480 / Milestone2 / source**. Do not unzip it.
2. Open `notebooks/milestone2/CSE480_M2_Semantic_Segmentation.ipynb` in Colab and select a T4 GPU (**Runtime / Change runtime type**).
3. Paste the source ZIP SHA-256 from Section 1 into `EXPECTED_BUNDLE_SHA256`.
4. Run the cells from the top down to **Run controls**, with `AUTHORIZE_ACTUAL_TRAINING = False`. Check that both GPU probes say `PASS`, that TRAIN has 2,937 images and VAL 736, that the excluded table lists the 7 TRAIN images of `SEGMENTATION_DECISIONS.md`, and that the plan SHA-256 matches Section 1.
5. **First session only**: in the weights cell set `ALLOW_WEIGHT_DOWNLOAD = True` and run it once. Copy the printed full SHA-256 and size into the report or the team notes. Then set it back to `False`. Later sessions only check the pinned file.
6. Check your free space at drive.google.com / Storage and enter it in `DRIVE_FREE_BYTES`, for example `20_000_000_000`.
7. Start with `SELECTED_TRIALS = ("seg-lr1e-4",)`. Set `AUTHORIZE_ACTUAL_TRAINING = True`, then run the controls cell and the training cell.
8. After trial 1 finishes, compare its time and folder size with Section 6. Then run the other two, one at a time or with `RUN_ALL_REMAINING = True`.
9. When all three trials are completed or failed, set `SAVE_RESULTS = True` and run the two results cells. Download the new folder from `experiments/semantic_segmentation/summaries/`.

Keep only one Colab session running at a time.

### After a disconnect

1. Open a new T4 runtime and run the notebook from the top with the same ZIP.
2. The status table shows the trial as `incomplete`. Put its name in `SELECTED_TRIALS`, set `START_NEW_TRIAL = False` and `RESUME_EXISTING_TRIAL = True`, then run the controls and training cells. Training continues after the last saved epoch with the saved model, AdamW, scheduler, loss scaler and random-number states.
3. **"Writer lease exists"**: a session that crashed can leave the folder `experiments/semantic_segmentation/.writer`. Make sure that no other session is running, then move that folder elsewhere in Drive. Do not touch the trial folders.
4. **"Run identity differs"**: the GPU, driver, a library version or the source ZIP differs from the first attempt. The attempt is recorded as a failure, so the status becomes `failed`. Open a new T4 runtime and resume again. If it never matches, the trial stays failed and counts towards the three.

| Status | Meaning | What to do |
|---|---|---|
| missing | Not started | Start it |
| incomplete | Interrupted | Resume it |
| failed | An error was recorded with its text | Read the error. Resume it if the cause was outside the trial, such as Drive space or a different runtime |
| completed | Sealed | Nothing. It is never rerun or overwritten |

"Run all remaining" starts only `missing` trials. It continues after an out-of-memory or numerical error and stops after any other error.

## 6. Expected time and Drive space

| | Value | Source |
|---|---|---|
| One epoch checkpoint | 293.6 MB (293,560,911 bytes) | Measured locally (weights, AdamW state, scheduler, scaler, history) |
| Best weights per trial | about 98 MB | Model state size |
| All 3 trials, about 15 epochs each | **about 13.5 GB** | Estimate |
| All 3 trials, 25 epochs each | about 22.3 GB | Upper bound |
| `DRIVE_FREE_BYTES` required to start one new trial | 9,096,356,864 | Preflight formula (25 epochs + 12% + final files, with margin) |
| `DRIVE_FREE_BYTES` required to start all three | 27,289,070,592 | Same formula |
| T4 time | **about 1.5 to 3 hours** for all three trials | Estimate, not measured on Colab |

The time estimate comes from the local smoke test (64 synthetic images per TRAIN epoch in 2.0 s on an RTX 3050 in FP16), scaled to 2,937 images. Data loading runs in one process, which keeps the order deterministic but makes JPEG decoding a large share of each epoch. Saving 0.29 GB to Drive adds a few seconds per epoch. Expect roughly 1.5 to 2.5 minutes per epoch including VAL and saving, and 10 to 25 epochs per trial. Check the real numbers after trial 1.

A free 15 GB Google account is enough for one or two trials but probably not for all three. The preflight asks for the worst case of every trial it is about to start, so run the trials one at a time if space is limited. Options:

1. Use an account with more storage. This is the simplest option.
2. Run one trial at a time and, after each, make a full copy of the completed trial folder elsewhere. The notebook needs the folders on Drive to build the final tables and figures.
3. A completed trial needs only its best and its last epoch checkpoints for its seal. Removing the other `epoch-*` folders of completed trials would save most of the space, but it breaks the "keep everything" policy, so it needs a team decision. No code here deletes anything.

## 7. Saved results

`experiments/semantic_segmentation/<trial>/` holds `run.json` (the run identity), one `attempt-*.json` per session, one `epoch-*` folder per epoch, any `failure-*.json` or `interruption-*.json`, and one sealed `result-*` folder with:

- `result.json`: settings, parameter counts, best epoch, epochs run, stop reason, VAL mean IoU, IoU per class, pixel accuracy, VAL loss, training time, inference and pipeline time per image, peak GPU memory, AMP counts and final scale, checkpoint references, and 0 TEST tensors and metrics;
- `history.json`: every epoch (TRAIN loss and pixel accuracy; VAL loss, mean IoU, per-class IoU and pixel accuracy; learning rate; epoch time; GPU memory; AMP scale; skipped updates);
- `confusion_matrix.json`, `per_class_iou.csv`, `val_per_image.csv`;
- `val_predicted_masks.npz` (every VAL prediction, 256 x 256) and `val_examples.npz` (the fixed example images, ground truth and predictions);
- `best_model_state.pt`.

Each `summaries/summary-*/` folder is sealed and never changed: `segmentation_trials.csv` (every trial, the chosen one marked), `table_2_2.csv` (TEST columns empty and marked "filled once at final evaluation"), `chosen_setting.json` (`provisional` until no trial is missing or incomplete), and, with `SAVE_RESULTS`, four figures: `training_curves.png`, `chosen_per_class_iou.png`, `chosen_val_examples.png` and `chosen_confusion_matrix.png`.

The example images are four fixed VAL positions (0, 184, 368, 552) and the four VAL images with the largest share of border pixels. They are chosen from the ground truth only, so the same images appear for every trial.

## 8. TEST rule

**The chosen setting is evaluated on TEST only once, at the final gate, after `chosen_setting.json` says `final`.** That evaluation is a separate later task and is not part of this code. It should report the 3,662 eligible TEST images and, from the same single pass, the result with the 7 excluded TEST images included (`SEGMENTATION_DECISIONS.md`, Section 2).

**Nothing here builds a TEST dataset, prediction or score.** `VerifiedSegmentationData` has no TEST field, the dataset rejects every split except TRAIN and VAL, the evaluation loop accepts only the VAL loader, and the runner checks for exactly one TRAIN and one VAL dataset before it writes anything.

**The shared split check reads TEST names and labels only to confirm that the splits are unchanged**, exactly as for the classification trials (`open_classification_data`). The exclusion list, which names the 7 TEST images, is read from the policy file. No TEST image or mask file is opened. State this in the report.

## 9. What was checked, and what was not

Checked locally (WSL Ubuntu 24.04, Python 3.12.3, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, no network):

- The 247 earlier Milestone 2 tests still pass (182 + 18 + 47), with 0 failures and 0 skips. As before, the one earlier test that reads TEST labels was deliberately not run.
- 39 new tests pass, with 0 failures and 0 skips. They also pass from a clean copy extracted from the source ZIP.
- No existing file was changed (`git diff` is empty).
- The real U-Net ran for one epoch on an RTX 3050 with random weights, FP16, batch 16, and 64 synthetic 300 x 400 images: 4 of 4 updates were applied with none skipped, peak allocated GPU memory 1,296 MiB (1,346 MiB reserved), VAL forward 3.2 ms per image, checkpoint 293,560,911 bytes.
- Every code cell of the notebook compiles. The notebook was not executed.

Not yet verified, because it needs Colab or Drive:

- The real dataset path on Drive, the counts 2,937 and 736 against the sealed eligibility flags, and the decoding of the four PNG-in-JPG images.
- The pretrained weight download and its full SHA-256.
- The T4 time, memory and Drive space estimates, and real training results.

## 10. Running the tests

Run this in PowerShell from the repository root. It skips the test that reads TEST labels.

```powershell
$script = @'
import sys, unittest
group = sys.argv[1]
skip = "test_release_membership_order_and_exact_counts_on_synthetic_media_observations"
def cases(suite):
    for item in suite:
        yield from (cases(item) if isinstance(item, unittest.TestSuite) else [item])
def kind(name):
    if name.split(".")[0].startswith("test_segmentation"):
        return "segmentation"
    if "test_classification_search" in name or "test_search_training" in name:
        return "search"
    return "experiment" if "test_classification_experiments" in name else "prior"
found = cases(unittest.TestLoader().discover("tests/milestone2", pattern="test_*.py"))
chosen = [c for c in found if kind(c.id()) == group and not c.id().endswith(skip)]
result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(chosen))
sys.exit(not result.wasSuccessful())
'@
$python = '/home/ahmed/.venvs/robot-yolo/bin/python'
$plots = 'src:/usr/lib/python3/dist-packages'
$script | wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - prior
$script | wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=$plots PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - experiment
$script | wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=$plots PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - search
$script | wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=$plots PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - segmentation
```

Expected: 182, 18, 47 and 39 tests pass. The segmentation group is selected by module name, because one earlier test is called `test_segmentation_environment_pass_cannot_override_approval`.

## 11. New files

| File | Purpose |
|---|---|
| `configs/milestone2/semantic_segmentation_v1.json` | All fixed settings, the three trials, selection and exclusion rules |
| `configs/milestone2/semantic_segmentation_plan_v1.json` | The registered trials and the plan hash |
| `src/milestone2/segmentation_config.py` | Plan checks, label mapping and selection rules |
| `src/milestone2/segmentation_data.py` | Verified records, exclusions, paired transforms, TRAIN/VAL dataset |
| `src/milestone2/segmentation_models.py` | U-Net, weight source, parameter report, architecture diagram |
| `src/milestone2/segmentation_metrics.py` | Confusion matrix, IoU, mean IoU, pixel accuracy |
| `src/milestone2/segmentation_training.py` | TRAIN and VAL loops, append-only checkpoints, trainer with resume |
| `src/milestone2/segmentation_results.py` | Sealed trial results, trials table, Table 2.2 rows, chosen setting, summaries |
| `src/milestone2/segmentation_figures.py` | Curves, per-class IoU, examples, confusion matrix |
| `src/milestone2/segmentation_runner.py` | Start, resume, failures, writer lease, run identity, weight pin, storage |
| `src/milestone2/build_segmentation_bundle.py` | Builds the source ZIP |
| `tests/milestone2/segmentation_synthetic.py` and three `test_segmentation_*.py` files | Synthetic data helpers and 39 tests |
| `notebooks/milestone2/CSE480_M2_Semantic_Segmentation.ipynb` | Colab notebook |
| `results/milestone2/CSE480_M2_Phase6_Semantic_Source_v1.zip` | Source ZIP |

## 12. Commit plan

Nothing is committed yet. The ZIP is ignored by Git because of the `*.zip` rule, so the last commit first adds this line to `.gitignore`, below the other Milestone 2 ZIP lines:

```text
!results/milestone2/CSE480_M2_Phase6_Semantic_Source_v1.zip
```

| Commit | Message | Files |
|---|---|---|
| 1 | Add semantic segmentation source, plan and tests | Two configs, nine source files, four test files |
| 2 | Add semantic segmentation notebook and handover | Notebook and this document |
| 3 | Add semantic segmentation source ZIP | `.gitignore` and the ZIP |

Do not use `git add .` or `git add results`. The untracked PDF and the `phase3-*` and `phase4-*` verification folders are not part of this plan. Commit before training, so the history shows that the plan came first.
