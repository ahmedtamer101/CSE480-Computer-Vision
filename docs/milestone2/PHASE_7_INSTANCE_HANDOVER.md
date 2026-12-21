# Instance segmentation (Mask R-CNN): handover

Status on 2026-12-21: the code, the registered plan, the notebook and the source ZIP are ready and have been tested locally. **No trial has been trained.** The team runs the training on Colab.

## 1. What was registered before training

| Item | Value |
|---|---|
| Model | TorchVision Mask R-CNN, ResNet-50 FPN backbone, `MaskRCNN_ResNet50_FPN_Weights.COCO_V1`, new box and mask predictors for 2 classes (background, pet) |
| Trials | 3; only the learning rate changes |
| Plan SHA-256 | `a9a52be70ec35555ebf4f0f879270822e82a3aedba0d5f261fa8231568e9fd32` |
| Plan file | `configs/milestone2/instance_segmentation_plan_v1.json` |
| Configuration | `configs/milestone2/instance_segmentation_v1.json` (SHA-256 of its content without the `plan_sha256` field: `45979c1065b57004fc1678b81b8196c9d828f4b8a527d9842a043d7300dce2f9`) |
| Source ZIP | `results/milestone2/CSE480_M2_Phase7_Instance_Source_v1.zip`, 424,455 bytes |
| Source ZIP SHA-256 | `87ab142c071e6cf4d2fdf79b6c57b2c6f0c619b2fbdebfeb381656191071430f` |

| Trial | Name | Learning rate |
|---|---|---|
| 1 | `maskrcnn-lr2p5e-3` | 0.0025 |
| 2 | `maskrcnn-lr5e-3` | 0.005 |
| 3 | `maskrcnn-lr1e-2` | 0.01 |

**Why these learning rates.** The TorchVision detection recipe uses 0.02 for 16 images per batch, which is 0.00125 per image. With the linear scaling rule, a batch of 4 gives 0.005. The trials use half, exactly and twice this value.

The plan hash covers the three trials and the whole configuration. It is also written in `instance_config.py` (`PLAN_SHA256`). The first authorised run copies the plan and the configuration to Drive, and any later change is rejected. The hashes are computed from the JSON content (`fingerprint` in `training_config.py`), not from the raw file bytes, so `sha256sum` on the files gives different values.

Fixed for all three trials:

- **Images:** no resizing in the dataset. Mask R-CNN's own transform normalises with the ImageNet mean and standard deviation, and resizes so that the shorter side is 512 and the longer side is at most 853.
- **Optimiser:** SGD with momentum 0.9 and weight decay 0.0001 (no Nesterov).
- **Learning-rate schedule:** cosine over 10 epochs, starting at the trial's learning rate. In epoch 1 only, the learning rate also rises linearly from 0.1% of its value over the first min(1,000, iterations − 1) iterations, as in the TorchVision detection reference.
- **Batches:** 4 images for TRAIN and 4 for VAL.
- **Precision:** FP16, with the loss-scale settings of the earlier trials (initial scale 1.0, growth factor 2, backoff 0.5, growth interval 2,000).
- **Run length and order:** training seed 42, one process without data-loader workers, at most 10 epochs, early stopping after 3 epochs without a better VAL mask AP.
- **Loss:** the built-in multi-task loss, the plain sum of five terms: RPN objectness, RPN box, box classification, box regression and mask.

TRAIN augmentation: a horizontal flip with probability 0.5. One random draw decides it, and it is applied to the image, the mask and the box together. There is no other augmentation, and VAL has none.

Selection, all on VAL:

- **Best epoch of a trial**: highest mask AP (IoU 0.50:0.95), then highest box AP (IoU 0.50:0.95), then the earlier epoch.
- **Chosen setting**: highest best-epoch mask AP, then highest box AP, then the lower trial number.
- A failed trial stays in the table and counts towards the three.

**Image size (the PDF gives none).** The TorchVision default of 800 / 1333 was designed for COCO scenes with many small objects. Every image here contains one large pet. A shorter side of 512 processes (512 / 800)² = 41% of the default's pixels, which lowers T4 memory and time. 853 keeps the default ratio 1333 / 800 for very elongated images. AP is computed at the original image size, because Mask R-CNN maps its boxes and masks back to it.

**Batch size (measured, Section 6).** Batch 4 is the conservative choice. It needs 2.79 GB in the local measurement and about 5.6 GB in the worst padding case, against 16 GB on a T4.

## 2. Data and targets

| | All images | Excluded | Used |
|---|---|---|---|
| TRAIN | 2,944 | 7 | 2,937 |
| VAL | 736 | 0 | 736 |
| TEST | 3,669 | 7 | locked, not used |

- **One pet instance per image** (`SEGMENTATION_DECISIONS.md`, Section 4):
  - **Mask:** the pixels with raw trimap value 1 (pet). The border (3) is **not** merged into the mask, and background (2) is 0. Any other raw value is an error.
  - **Box:** the tight box of the mask pixels, `[x_min, y_min, x_max, y_max]`, with `x_max` = last pet column + 1 and `y_max` = last pet row + 1. The box therefore covers every pet pixel and always has a positive size.
  - **Label:** 1 (pet). Mask R-CNN uses 0 for the background.
  - **Area:** the number of pet pixels, with `iscrowd` = 0.
  - A mask without pet pixels is rejected with an error.
- The target dictionary has `boxes` [1, 4], `labels` [1], `masks` [1, H, W] (uint8), `image_id` (position in the split + 1, because pycocotools treats ID 0 as "no match"), `area` and `iscrowd`.
- **Excluded masks:** the 14 all-background masks are read from `configs/milestone2/phase1b_resolution_v2.json`, whose SHA-256 is checked. On Colab they must agree with **both** the semantic and the instance eligibility flags sealed by the dataset audit. The policy file's own `instance_supervision_available` counts are 2,937 / 736 / 3,662, the same as the eligible counts. This is the default decision; the TA's confirmation is pending.
- **File checks:** the image and mask records come from the same checked data path as the semantic segmentation trials (`open_segmentation_data`). Every file is compared with its SHA-256 each time it is read, and the four PNG images stored under `.jpg` names are decoded with their reviewed format.
- **Splits:** the existing index files, through the same check as the classification trials. They are never regenerated or reshuffled.

## 3. Architecture (for the report)

The diagram is measured on the real model with one example 3 x 375 x 500 input (`architecture_description`). K is the number of regions: proposals sampled during training (512 per image) or detections at test time.

```text
Mask R-CNN, ResNet-50 FPN backbone (pretrained on COCO), new heads for 2 classes (background, pet)
  Input image (example size)                    3 x 375 x 500
  Transform: normalise, resize, pad to /32      3 x 512 x 704         min 512, max 853
BACKBONE (pretrained on COCO, fine-tuned; FrozenBatchNorm2d)
  ResNet-50 conv1 + layer1 to layer4            256 x 128 x 176 | 512 x 64 x 88 | 1024 x 32 x 44 | 2048 x 16 x 22   23,454,912 parameters
  FPN: five maps of 256 channels                128 x 176 | 64 x 88 | 32 x 44 | 16 x 22 | 8 x 11                     3,344,384 parameters
REGION PROPOSAL NETWORK (pretrained on COCO, fine-tuned)
  3x3 conv + objectness and box offsets         3 anchors per position                 593,935 parameters
BOX BRANCH
  RoIAlign 7x7 per region (512 in training)     K x 256 x 7 x 7
  Box head: 2 fully connected (pretrained)      K x 1024                            13,895,680 parameters
  Box predictor (NEW): scores + offsets         K x 2, K x 8                            10,250 parameters
MASK BRANCH
  RoIAlign 14x14 per pet region                 K x 256 x 14 x 14
  Mask head: 4 x (3x3 conv + ReLU) (pretrained) K x 256 x 14 x 14                    2,360,320 parameters
  Mask predictor (NEW): 2x2 deconv + 1x1 conv   K x 2 x 28 x 28                        262,914 parameters
OUTPUT per detected pet: box [x1, y1, x2, y2], score, label, mask pasted at the original image size
Total 43,922,395 parameters = pretrained 43,649,231 + new 273,164. All 43,922,395 are trained.
```

- **Pretrained (COCO)**: the backbone, the FPN, the RPN, the box head (two fully connected layers) and the mask head (four convolutions). Together they have 43,649,231 parameters.
- **New**: the box predictor and the mask predictor, 273,164 parameters:
  - box predictor: (1024 x 2 + 2) + (1024 x 8 + 8) = 10,250;
  - mask predictor: (256 x 256 x 2 x 2 + 256) + (256 x 2 + 2) = 262,914.

  They replace the 91-category COCO heads and start from seed 42, so all trials start from the same weights. The new mask predictor also replaces the COCO 2 x 2 transposed convolution, as in the TorchVision fine-tuning tutorial. The pretrained part plus the original COCO heads is exactly the 44,401,393 parameters that TorchVision reports for the COCO model (checked in a test).
- **Frozen**: no parameter. All 43,922,395 are trained; the first ResNet stage is also unfrozen (`trainable_layers=5`), whereas TorchVision's default for COCO weights is 3. The backbone's BatchNorm layers are FrozenBatchNorm2d, as in the COCO model. Their statistics are fixed and they have no trainable parameters. TorchVision sets their `eps` to 0 when it loads these COCO weights, and `build_maskrcnn` does the same.
- **Kept TorchVision defaults**: box score threshold 0.05, box NMS 0.5, at most 100 detections per image, 256 RPN and 512 box samples per image, mask probability threshold 0.5.

**Disclosure for the report: COCO pretraining contains the categories "cat" and "dog".** The pretrained network has seen many cats and dogs, though not the Oxford-IIIT Pet images. This must be stated in the report next to the instance segmentation results.

Weights: the URL and the 8-hex-digit filename prefix come from the installed TorchVision enum (`maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth`, about 170 MB according to TorchVision's metadata). The download uses the existing safe path in `model_weights.py`: HTTPS only, a host allowlist, checked redirects, and the SHA-256 must start with that prefix. After the first verified download the notebook prints the full SHA-256 and size and pins them in `experiments/instance_segmentation/pretrained_coco_weight.json`. Every later session must find exactly the same file. No hash has been written in advance, because none has been computed yet.

## 4. Metrics

- **Box AP and mask AP** come from pycocotools (`COCOeval`, `bbox` and `segm`):
  - one category (pet), at most 100 detections per image, area range "all";
  - IoU thresholds 0.50, 0.55, …, 0.95, with 101 recall points.
- **Reported in Table 2.3 (from the PDF):** box AP and mask AP at IoU 0.5 and averaged over IoU 0.5 to 0.95, plus training and inference time. AP at 0.75, the recall values and the AP at every threshold are saved in `coco_metrics.json`, but they are not part of the table.
- **Inputs to the evaluator:**
  - predicted masks: mask probability above 0.5, at the original image size, encoded as COCO run-length (RLE) masks;
  - ground truth: the pet mask and its tight box from Section 2.
- If a split had no detection at all, every AP would be 0. pycocotools cannot read an empty result list, so this case is handled before calling it.
- Hand-computed tests go through the same function the trials use:
  - a perfect detection gives AP 1;
  - a detection without overlap gives 0;
  - IoU 0.72 gives AP50 1 and AP 0.5 (5 of 10 thresholds passed);
  - hit, false positive, hit gives AP (51 + 50 × 2/3) / 101 = 0.83498.

Times reported per trial:

- **Training time**: the sum of the TRAIN epoch times, without VAL, checkpoint saving and setup.
- **Inference time**: the synchronized forward time on the GPU in FP16 with batch 4, divided by the number of VAL images. It includes Mask R-CNN's own resizing, normalisation and the pasting of the masks at the original size. It excludes reading and decoding, transfer to the GPU, RLE encoding and the COCO evaluation.
- **Pipeline time**: one full VAL pass with the best weights, including file reading, preprocessing, RLE encoding and the COCO evaluation. It is reported separately.

**VAL loss (for the validation curve).** Mask R-CNN returns losses only in training mode. The VAL loss is computed in training mode without gradients. The random-number state is saved and restored around it, so computing the VAL loss does not change the training run (tested). The frozen BatchNorm means no statistic changes.

**Pet IoU comparison with the semantic model (PDF; built now, run only at the final TEST gate).** `pet_iou_comparison` in `instance_metrics.py`:

- **Instance pet mask:** the union of the masks of every detection with score ≥ 0.5 (mask probability above 0.5).
- **Grid:** the comparison uses the semantic model's 256 x 256 grid. The instance union mask is resized with nearest-neighbour interpolation, and the ground truth is raw value 1 resized with nearest-neighbour. The semantic pet IoU is then the same quantity as in Table 2.2.
- **Pooled IoU:** TP / (TP + FP + FN), summed over all images.
- **Also reported:** the IoU of each image, how many images each model wins, and the mean per-image difference.

`plot_pet_iou_comparison` draws the examples. Both were tested on synthetic masks only. They work on any split, but they are to be run on TEST only, once, at the final gate.

## 5. How to run on Colab

1. Upload `CSE480_M2_Phase7_Instance_Source_v1.zip` **without unzipping it**. Either put it in **My Drive / CSE480 / Milestone2 / source**, or drag it into the Colab file panel on the left (that puts it in `/content`). If it is only in `/content`, the notebook checks its SHA-256 and copies it into the Drive source folder for you. Later sessions then find it on Drive. A browser name such as `… _v1 (1).zip` is fine.
2. Open `notebooks/milestone2/CSE480_M2_Instance_Segmentation.ipynb` in Colab and select a T4 GPU (**Runtime / Change runtime type**).
3. Paste the source ZIP SHA-256 from Section 1 into `EXPECTED_BUNDLE_SHA256`.
4. Run the cells from the top down to **Run controls**, with `AUTHORIZE_ACTUAL_TRAINING = False`. Check these points:
   - both GPU probes say `PASS`;
   - pycocotools is listed with a version;
   - TRAIN has 2,937 images and VAL 736;
   - the excluded table lists the 7 TRAIN images of `SEGMENTATION_DECISIONS.md`;
   - the plan SHA-256 matches Section 1.

   If pycocotools is missing, the notebook says so. Run `!pip install pycocotools` in a new cell, restart the runtime and start again from the top.
5. **First session only**: in the weights cell set `ALLOW_WEIGHT_DOWNLOAD = True` and run it once. Copy the printed full SHA-256 and size into the report or the team notes. Then set it back to `False`. Later sessions only check the pinned file.
6. Check your free space at drive.google.com / Storage and enter it in `DRIVE_FREE_BYTES`, for example `12_000_000_000`. Colab's own number can be wrong or unavailable; the notebook then says "unknown" instead of failing.
7. Start with `SELECTED_TRIALS = ("maskrcnn-lr2p5e-3",)`. Set `AUTHORIZE_ACTUAL_TRAINING = True`, then run the controls cell and the training cell.
8. After trial 1 finishes, compare its time and folder size with Section 6. Then run the other two, one at a time (recommended, one per Colab session) or with `RUN_ALL_REMAINING = True`.
9. When all three trials are completed or failed, set `SAVE_RESULTS = True` and run the two results cells. Download the new folder from `experiments/instance_segmentation/summaries/`.

Keep only one Colab session running at a time.

### After a disconnect

1. Open a new T4 runtime and run the notebook from the top with the same ZIP.
2. The status table shows the trial as `incomplete`. Put its name in `SELECTED_TRIALS`, set `START_NEW_TRIAL = False` and `RESUME_EXISTING_TRIAL = True`, then run the controls and training cells. Training continues after the last saved epoch, with the saved model, SGD momentum, loss scaler and random-number states. The learning rate is recomputed from the epoch number. A local test checks that a resumed run gives exactly the same history as an uninterrupted one.
3. **"Writer lease exists"**: a session that crashed can leave the folder `experiments/instance_segmentation/.writer`. Make sure that no other session is running, then move that folder elsewhere in Drive. Do not touch the trial folders.
4. **"Run identity differs"**: the GPU, the driver, a library version or the source ZIP differs from the first attempt. The attempt is recorded as a failure, so the status becomes `failed`. Open a new T4 runtime and resume again. If it never matches, the trial stays failed and counts towards the three.

| Status | Meaning | What to do |
|---|---|---|
| missing | Not started | Start it |
| incomplete | Interrupted | Resume it |
| failed | An error was recorded with its text | Read the error. Resume it if the cause was outside the trial, such as Drive space or a different runtime |
| completed | Sealed | Nothing. It is never rerun or overwritten |

"Run all remaining" starts only `missing` trials. It continues after an out-of-memory or numerical error and stops after any other error.

## 6. Measured memory, expected time and Drive space

Local GPU smoke test (WSL, RTX 3050 6 GB Laptop GPU):

- the real Mask R-CNN with random weights, FP16, min_size 512 / max_size 853;
- synthetic 375 x 500 images, 48 per TRAIN epoch;
- for this smoke test only, the last BatchNorm scale of every residual block was set to 0, so that the random, unnormalised ResNet-50 stays finite in FP16. Without pretrained weights its activations overflow and the loss becomes NaN at iteration 2. Memory and time are not affected.

| Batch | Peak allocated | Peak reserved | TRAIN seconds per image |
|---|---|---|---|
| 2 | 1.67 GB (1,665,073,152 bytes) | 1.78 GB | 0.174 |
| **4 (registered)** | **2.79 GB (2,790,132,736 bytes)** | 3.08 GB | 0.132 |
| 8 | 5.10 GB (5,096,851,456 bytes) | 5.74 GB | 0.126 |

A full epoch with batch 4 (48 TRAIN and 32 VAL images) also ran: TRAIN, VAL loss, VAL AP with pycocotools and a sealed checkpoint. 12 of 12 updates were applied with none skipped, the AMP scale ended at 1.0, and the checkpoint was 351,983,719 bytes.

**Recommendation: batch 4 for a 16 GB T4.** A batch of portrait and landscape images is padded to the larger height and width, which can roughly double the memory. Batch 4 is about 5.6 GB in that worst case. Batch 8 would be about 10 GB in the worst case, and it was only 5% faster per image here.

| | Value | Source |
|---|---|---|
| One epoch checkpoint | 0.35 GB (351,804,120 bytes estimated; 351,983,719 measured) | Weights + SGD momentum + history |
| Best weights per trial | about 176 MB | Model state size |
| All 3 trials, about 8 epochs each | **about 9.5 GB** | Estimate |
| All 3 trials, 10 epochs each | about 11.7 GB | Upper bound |
| `DRIVE_FREE_BYTES` required to start one new trial | 5,200,723,335 | Preflight formula (10 epochs + 12% + final files, with margin) |
| `DRIVE_FREE_BYTES` required to start all three | 15,602,170,005 | Same formula |
| T4 time | **about 3 to 6 hours** for all three trials | Estimate, not measured on Colab |

**How the time was estimated.** On the RTX 3050, TRAIN took 0.132 s per image, about 6.5 minutes for 2,937 images. The VAL loss, the VAL prediction with the COCO evaluation and the checkpoint took about 0.25 s per VAL image, about 3 minutes for 736 images. The random-weight model kept 100 detections per image, while a trained model keeps far fewer, so the real VAL step should be faster. That gives roughly 8 to 14 minutes per epoch including the Drive save, and 4 to 10 epochs per trial. A T4 is not necessarily faster than this laptop GPU. Check the real numbers after trial 1.

**Drive.** The semantic segmentation experiment already occupies Drive space (Phase 6 estimate: 13.5 to 22 GB). A free 15 GB account will probably not hold both. The preflight asks for the worst case of every trial it is about to start, so run the trials one at a time if space is limited. The options are the same as for the semantic trials (`PHASE_6_SEMANTIC_HANDOVER.md`, Section 6): more storage, a copy of completed trial folders elsewhere, or a team decision about removing epoch checkpoints of completed trials. No code here deletes anything.

## 7. Saved results

`experiments/instance_segmentation/<trial>/` holds:

- `run.json` (the run identity);
- one `attempt-*.json` per session;
- one `epoch-*` folder per epoch;
- any `failure-*.json` or `interruption-*.json`;
- one sealed `result-*` folder with these files:
  - `result.json`:
    - settings and parameter counts;
    - best epoch, epochs run and stop reason;
    - VAL box AP and mask AP (0.50, 0.75 and 0.50:0.95) and the VAL loss;
    - training time, inference time and pipeline time per image;
    - peak GPU memory, AMP counts and final scale;
    - the largest AP difference between the recorded best epoch and its replay;
    - checkpoint references, and 0 TEST tensors and metrics;
  - `history.json`: every epoch:
    - TRAIN: total and per-term losses, learning rate, epoch time, GPU memory and skipped updates;
    - VAL: total and per-term losses, box and mask AP with all COCO statistics, number of detections and forward time;
  - `coco_metrics.json`: the full pycocotools results of the best epoch and of its replay;
  - `val_per_image.csv`: for each image, size, pet share, detections, top score, best mask IoU and the IoU of the score ≥ 0.5 union mask;
  - `val_detections.json`: every VAL detection in the COCO results format, so AP can be recomputed;
  - `val_examples.npz`: the fixed example images, the ground truth and the predictions with score ≥ 0.5;
  - `best_model_state.pt`.

Each `summaries/summary-*/` folder is sealed and never changed. It holds:

- `instance_trials.csv`: every trial, with the chosen one marked;
- `table_2_3.csv`: the TEST columns are empty and marked "filled once at final evaluation";
- `chosen_setting.json`: `provisional` until no trial is missing or incomplete;
- `chosen_coco_metrics.json`;
- with `SAVE_RESULTS`, four figures:
  - `training_curves.png`: TRAIN and VAL loss, mask loss, mask AP and box AP at 0.50 and 0.50:0.95;
  - `val_ap_bars.png`;
  - `chosen_ap_per_iou_threshold.png`;
  - `chosen_val_examples.png`: predicted masks and boxes with scores, next to the ground-truth mask and box.

The example images are four fixed VAL positions (0, 184, 368, 552) and the two VAL images whose pet covers the smallest share of the image. They are chosen from the ground truth only, so the same images appear for every trial.

## 8. TEST rule

**The chosen setting is evaluated on TEST only once, at the final gate, after `chosen_setting.json` says `final`.** That evaluation is a separate later task and is not part of this code. It should do three things:

- report box AP and mask AP on the 3,662 eligible TEST images;
- from the same single pass, compare the pet IoU with the chosen semantic model on the same TEST images, using `pet_iou_comparison` and `plot_pet_iou_comparison`;
- apply the sensitivity rule of `SEGMENTATION_DECISIONS.md`, Section 2, to the 7 excluded TEST images where it applies. They have no pet instance, so they cannot enter instance AP, but they can enter the semantic comparison.

**Nothing here builds a TEST dataset, prediction or score:**

- `VerifiedSegmentationData` has no TEST field;
- the instance dataset rejects every split except TRAIN and VAL;
- the VAL loss and the evaluation loop accept only the VAL loader;
- the runner checks for exactly one TRAIN and one VAL dataset before it writes anything.

**The shared split check reads TEST names and labels only to confirm that the splits are unchanged**, exactly as for the classification and semantic segmentation trials. The exclusion list, which names the 7 TEST images, is read from the policy file. No TEST image or mask file is opened. State this in the report.

## 9. What was checked, and what was not

Checked locally (WSL Ubuntu 24.04, Python 3.12.3, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, pycocotools 2.0.11, no network during the tests):

- The earlier Milestone 2 tests still pass: 182 + 18 + 47 + 39 = 286, with 0 failures and 0 skips. As before, the one earlier test that reads TEST labels was deliberately not run.
- 44 new tests pass, with 0 failures and 0 skips. They also pass, together with the 39 semantic segmentation tests, from a clean copy extracted from the source ZIP, whose `SHA256SUMS.txt` verifies.
- pycocotools 2.0.11 was installed by the user into the WSL test environment before this work (with `--no-deps`; only that one package was added). Nothing else was installed.
- No existing file was changed (`git status` shows only new files).
- The real Mask R-CNN ran on the RTX 3050 (Section 6).
- Every code cell of the notebook compiles. The notebook was not executed.
- The new source ZIP search of the notebook was exercised with temporary folders standing in for Drive and `/content`, using a small ZIP in the same format:
  - a ZIP present only in `/content`, with a browser-style name, is verified and copied to Drive;
  - a second run finds the Drive copy and copies nothing;
  - a wrong hash gives a clear error that lists the files it found.

Not yet verified, because it needs Colab or Drive:

- The real dataset path on Drive and the counts 2,937 and 736 against the sealed semantic and instance eligibility flags.
- The COCO weight download and its full SHA-256, and loading it with `strict=True`. The state-dict keys and shapes were not compared against the real file, because it was not downloaded.
- That Colab provides pycocotools, and which version. This is expected but was not checked; the notebook stops with an instruction if it is missing.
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
    module = name.split(".")[0]
    if module.startswith("test_instance"):
        return "instance"
    if module.startswith("test_segmentation"):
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
$script | wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=$plots PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - instance
```

Expected: 182, 18, 47, 39 and 44 tests pass. The instance group needs pycocotools in the venv (`pip install --no-deps pycocotools`). The groups are selected by module name, because one earlier test is called `test_segmentation_environment_pass_cannot_override_approval`.

## 11. New files

| File | Purpose |
|---|---|
| `configs/milestone2/instance_segmentation_v1.json` | All fixed settings, the three trials, targets, selection, exclusion and comparison rules |
| `configs/milestone2/instance_segmentation_plan_v1.json` | The registered trials and the plan hash |
| `src/milestone2/instance_config.py` | Plan checks, learning-rate schedule and selection rules |
| `src/milestone2/instance_data.py` | Pet-only masks, boxes from masks, paired flip, TRAIN/VAL dataset, instance flag check |
| `src/milestone2/instance_models.py` | Mask R-CNN with new heads, COCO weight source, parameter report, architecture diagram |
| `src/milestone2/instance_metrics.py` | COCO AP through pycocotools, pet IoU comparison with the semantic model |
| `src/milestone2/instance_training.py` | TRAIN loop, VAL loss, VAL evaluation, append-only checkpoints, trainer with resume |
| `src/milestone2/instance_results.py` | Sealed trial results, trials table, Table 2.3 rows, chosen setting, summaries |
| `src/milestone2/instance_figures.py` | Curves, AP bars, AP per IoU threshold, examples, semantic-versus-instance examples |
| `src/milestone2/instance_runner.py` | Start, resume, failures, writer lease, run identity, weight pin, storage |
| `src/milestone2/build_instance_bundle.py` | Builds the source ZIP |
| `tests/milestone2/instance_synthetic.py` and three `test_instance_*.py` files | Synthetic data helpers, a tiny Mask R-CNN and 44 tests |
| `notebooks/milestone2/CSE480_M2_Instance_Segmentation.ipynb` | Colab notebook |
| `results/milestone2/CSE480_M2_Phase7_Instance_Source_v1.zip` | Source ZIP |
| `docs/milestone2/PHASE_7_INSTANCE_HANDOVER.md` | This document |

## 12. Commit plan

Nothing is committed yet. The ZIP is ignored by Git because of the `*.zip` rule, so the last commit first adds this line to `.gitignore`, below the Phase 6 line:

```text
!results/milestone2/CSE480_M2_Phase7_Instance_Source_v1.zip
```

| Commit | Message | Files |
|---|---|---|
| 1 | Add instance segmentation source, plan and tests | Two configs, nine source files, four test files |
| 2 | Add instance segmentation notebook and handover | Notebook and this document |
| 3 | Add instance segmentation source ZIP | `.gitignore` and the ZIP |

Do not use `git add .` or `git add results`. The untracked PDF and the `phase3-*` and `phase4-*` verification folders are not part of this plan. Commit before training, so the history shows that the plan came first.
