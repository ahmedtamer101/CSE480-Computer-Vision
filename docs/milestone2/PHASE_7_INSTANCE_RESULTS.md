# Instance segmentation (Mask R-CNN): results

All numbers are VAL results from `results/milestone2/instance_segmentation_search/`. TEST was not used.

## 1. What was run

- Model: TorchVision Mask R-CNN, ResNet-50 FPN backbone (`MaskRCNN_ResNet50_FPN_Weights.COCO_V1`), new box and mask predictors for 2 classes (background, pet); 43,922,395 parameters, of which 43,649,231 pretrained and 273,164 new. All are trained.
- Three trials that differ only in the learning rate. All 3 completed; 0 failed, 0 incomplete, 0 missing.
- TRAIN 2,937 images and VAL 736 images. Batch size 4, image size min 512 / max 853, FP16, at most 10 epochs, early stopping after 3 epochs without a better VAL mask AP, training seed 42.
- Plan SHA-256 (registered before training): `a9a52be70ec35555ebf4f0f879270822e82a3aedba0d5f261fa8231568e9fd32`
- No AMP update was skipped in any trial (7,350 of 7,350 steps applied).
- The settings are described in `PHASE_7_INSTANCE_HANDOVER.md`.

## 2. Results (Table 2.3, VAL)

| Trial | Learning rate | Best epoch | Epochs run | Stop reason | VAL box AP50 | VAL box AP 0.5:0.95 | VAL mask AP50 | VAL mask AP 0.5:0.95 | Training seconds | Inference ms per image | TEST (all four AP columns) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `maskrcnn-lr2p5e-3` | 0.0025 | 10 | 10 | max_epochs | 0.9898 | 0.8411 | 0.9897 | 0.7765 | 3819.05 | 48.40 | filled once at final evaluation |
| `maskrcnn-lr5e-3` | 0.005 | 10 | 10 | max_epochs | 0.9900 | 0.8378 | 0.9899 | 0.7730 | 3821.96 | 48.43 | filled once at final evaluation |
| `maskrcnn-lr1e-2` | 0.01 | 10 | 10 | max_epochs | 0.9992 | 0.8350 | 0.9896 | 0.7730 | 3826.98 | 48.69 | filled once at final evaluation |

- **Training seconds** are the sum of the TRAIN epoch times (about 64 minutes), without VAL, checkpoint saving and setup.
- **Inference time (scope)** is the synchronized GPU forward time only, in FP16 with batch 4, divided by the number of VAL images. It includes Mask R-CNN's own resizing, normalisation and mask pasting at the original size. It excludes reading and decoding, transfer to the GPU, RLE encoding and the COCO evaluation.
- **Pipeline time**, one full VAL pass including file reading, preprocessing, RLE encoding and the COCO evaluation, was 64.92, 64.12 and 65.69 ms per image in the order of the table above (lr 0.0025, 0.005, 0.01).
- Exact values are in `instance_trials.csv`. The mask AP of `maskrcnn-lr5e-3` (0.7729516) and `maskrcnn-lr1e-2` (0.7729609) is equal at 4 decimals.
- The chosen trial's AP at each IoU threshold is in `chosen_coco_metrics.json`. Mask AP falls from 0.9897 at IoU 0.50 to 0.6790 at 0.85, 0.3156 at 0.90 and 0.0159 at 0.95; box AP falls from 0.9898 to 0.8684, 0.6485 and 0.0987 at the same thresholds.

## 3. Chosen setting

**`maskrcnn-lr2p5e-3`**: learning rate 0.0025, best epoch 10 of 10, VAL mask AP 0.7765 (AP50 0.9897), VAL box AP 0.8411 (AP50 0.9898), VAL loss 0.1837.

Selection rule, fixed before training: highest best-epoch VAL mask AP, then highest VAL box AP, then the lower trial index. Recomputing it from the three trial results gives the order `maskrcnn-lr2p5e-3`, `maskrcnn-lr1e-2`, `maskrcnn-lr5e-3`. The tie-breakers were not needed.

The mask AP margin over second place (`maskrcnn-lr1e-2`) is 0.003588 (0.36 percentage points). The margin between second and third place is 0.0000093.

Hashes of the Drive files of this trial:

- Best weights: `5a0969ac38662ef122144d7cccc7f5ba104f5fa121a0bd9f99d2cd5b82995cf5`
- Best checkpoint: `ad6f3787857b680c18bca4c8addf7021d6636d6c626f81f1a37fc12b71c2bdb0`
- Completion record: `a10ebfdefa2ed8de14d7773303b8ac915889882ec81b599500d96fb2c38a9af7`

## 4. Caveats

- One seed per trial. The effect of the seed was not measured.
- The margin between first and second place is small (0.36 percentage points of mask AP), so these results do not show that 0.0025 is reliably better than 0.01.
- The chosen learning rate is the lowest in the grid, so a lower value might do slightly better. This is the grid edge; it was not tested.
- Every trial ran to the 10-epoch limit (best epoch 10) and early stopping never triggered, so the models were still improving slowly at the end.
- VAL both selects the setting and reports its score, so the VAL figures are optimistic.
- AP at IoU 0.5 is about 0.99 for every trial: the model finds the pet. The differences between trials come from mask and box quality at strict IoU thresholds (mask AP 0.0159 at IoU 0.95 for the chosen trial).
- Per the Colab log of the run (reported by the team; not part of the imported files), the highest learning rate (0.01) was unstable in epoch 1 (mask AP 0.458) but recovered. The imported summary does not contain the per-epoch history, so this was not re-checked here.
- Epoch 1 uses a linear warm-up from 0.1% of the learning rate over the first min(1,000, iterations − 1) iterations, as in the TorchVision detection recipe; the rate then follows a cosine schedule over 10 epochs.
- The image size (min 512, max 853) was our choice, because the PDF gives none.
- **Disclosure: COCO pretraining includes the categories "cat" and "dog".** The network has seen many cats and dogs, though not the Oxford-IIIT Pet images.
- The 14 all-background masks (7 TRAIN, 0 VAL, 7 TEST) are excluded by default per `SEGMENTATION_DECISIONS.md`. TA confirmation is pending.
- The instance masks use the pet pixels only (the border is not merged), and the boxes are derived from those masks.
- The COCO weight file (`maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth`, 178,090,079 bytes, SHA-256 `bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0`) was pinned by the team on Colab. That pin is not in the imported summary, so it was not re-checked here; its first 8 hex digits do match the file name.

## 5. Drive: verify the best weights and back up the experiment

The weights and checkpoints are not in this repository. Run this in a Colab cell after mounting Drive, with no training session running. It has not been run yet.

It first checks the best weights of the chosen trial; the line must say `PASS`. It then prints the size of the backup and copies nothing. Set `DO_COPY = True` to copy. Every copy is compared by SHA-256, and existing files are never overwritten.

Each trial has about 3.5 GB of epoch checkpoints (10 x 0.35 GB). If Drive does not have enough free space, set `ALL_CHECKPOINTS = False` to copy only the best and last epoch checkpoints of each trial and every other file (for all three trials these are epoch 10). A copy in the same Drive account protects against accidental changes, not against loss of the account.

```python
import hashlib, re
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/CSE480/Milestone2")
SOURCE = ROOT / "experiments/instance_segmentation"
BACKUP = ROOT / "backups/instance_segmentation"
EXPECTED = "5a0969ac38662ef122144d7cccc7f5ba104f5fa121a0bd9f99d2cd5b82995cf5"
DO_COPY = False
ALL_CHECKPOINTS = True
KEPT_EPOCHS = {"maskrcnn-lr2p5e-3": {10}, "maskrcnn-lr5e-3": {10}, "maskrcnn-lr1e-2": {10}}

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

found = [sha256(path) for path in SOURCE.glob("maskrcnn-lr2p5e-3/result-*/best_model_state.pt")]
print("PASS" if EXPECTED in found else "FAIL", f"best weights ({len(found)} file(s) checked)")

def wanted(path):
    parts = path.relative_to(SOURCE).parts
    if ".writer" in parts:
        return False
    if ALL_CHECKPOINTS or path.name != "checkpoint.pt":
        return True
    match = re.match(r"epoch-(\d+)-", path.parent.name)
    return match is None or int(match.group(1)) in KEPT_EPOCHS.get(parts[0], set())

files = sorted(path for path in SOURCE.rglob("*") if path.is_file() and wanted(path))
print(len(files), "files,", round(sum(path.stat().st_size for path in files) / 1e9, 2), "GB")

if DO_COPY and EXPECTED in found:
    bad = []
    for path in files:
        target = BACKUP / path.relative_to(SOURCE)
        original = sha256(path)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(path.read_bytes())
            partial.rename(target)
        if sha256(target) != original:
            bad.append(str(target))
    print("BACKUP PASS" if files and not bad else f"BACKUP FAIL: {bad}")
```

## 6. TEST

TEST is evaluated only once, at the final gate, for the chosen setting. That is a separate later task. It reports box AP and mask AP on the 3,662 eligible TEST images, compares the pet IoU with the chosen semantic model on the same images, and applies the sensitivity rule of `SEGMENTATION_DECISIONS.md` to the 7 excluded images where it applies.
