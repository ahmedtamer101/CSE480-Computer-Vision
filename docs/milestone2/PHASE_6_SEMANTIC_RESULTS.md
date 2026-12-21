# Semantic segmentation: results

All numbers are VAL results from `results/milestone2/semantic_segmentation_search/`. TEST was not used.

## 1. What was run

- Model: U-Net with a ResNet-34 encoder (`ResNet34_Weights.IMAGENET1K_V1`) and a new decoder; 24,436,275 parameters, of which 21,284,672 pretrained and 3,151,603 new. All are trained.
- Three trials that differ only in the learning rate. All 3 completed; 0 failed, 0 incomplete, 0 missing.
- TRAIN 2,937 images and VAL 736 images, at 256 x 256. At most 25 epochs, early stopping after 5 epochs without a better VAL mean IoU, training seed 42, FP16.
- Plan SHA-256 (registered before training): `ccbb4403649916f693d4ea1a6036d1156aa5c586dd3407f6ae27f998fcbf3052`
- No AMP update was skipped in any trial.

The settings are described in `PHASE_6_SEMANTIC_HANDOVER.md`.

## 2. Results

| Trial | Learning rate | Best epoch | Epochs run | Stop reason | VAL mean IoU | IoU pet | IoU background | IoU border | VAL pixel accuracy | Training seconds | Inference ms per image |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `seg-lr1e-4` | 0.0001 | 19 | 24 | patience | 0.813881 | 0.898131 | 0.949052 | 0.594461 | 0.940583 | 1711.80 | 3.099 |
| `seg-lr3e-4` | 0.0003 | 25 | 25 | max_epochs | 0.810417 | 0.894214 | 0.946181 | 0.590855 | 0.938474 | 1762.23 | 3.113 |
| `seg-lr1e-3` | 0.001 | 23 | 25 | max_epochs | 0.791933 | 0.876086 | 0.938326 | 0.561388 | 0.930343 | 1762.20 | 3.132 |

- **Inference time** is the synchronized GPU forward time only, in FP16 with batch 16, divided by the number of VAL images. It excludes reading, decoding, resizing, transfer and metrics.
- **Pipeline time**, one full VAL pass including file reading and preprocessing, was 19.08, 19.04 and 18.52 ms per image in the same order.
- **Training seconds** are the sum of the TRAIN epoch times, without VAL, checkpoint saving and setup.

## 3. Chosen setting

**`seg-lr1e-4`**: learning rate 0.0001, best epoch 19 of 24, VAL mean IoU 0.813881, VAL pixel accuracy 0.940583, VAL loss 0.177574.

Selection rule, fixed before training: highest best-epoch VAL mean IoU, then highest VAL pixel accuracy, then the lower trial index. Recomputing it from the three trial results gives the same order.

The margin over `seg-lr3e-4` is 0.003465 in VAL mean IoU (0.35 percentage points). The tie-breakers were not needed.

Hashes of the Drive files of this trial:

- Best weights: `0653af785d8d086ff076d58212401f1f1e9a8df2299e98bd18e8cb3e7f6c7e7a`
- Best checkpoint: `ca8578d56d063fc26fd73b4fb852d527588821c4b250226036f82dd72178c8ae`
- Completion record: `918b418c9059787332fe1e8a77b165622cbf47ba76d3ee80baee61fbadafe48a`

## 4. Caveats

- One seed per trial. The effect of the seed was not measured.
- The margin between first and second place is small, so these results do not show that 0.0001 is reliably better than 0.0003.
- VAL both selects the setting and reports its score, so the VAL figures are optimistic.
- The border class is the weakest in every trial (IoU 0.56 to 0.59). In the chosen trial, 73.1% of true border pixels are predicted as border, 13.8% as pet and 13.1% as background.
- The two higher learning rates ran to the 25-epoch limit, while the lowest stopped early. `seg-lr3e-4` had its best epoch at the limit (25), so it might still have improved with more epochs. This was not tested.
- The 14 all-background masks (7 TRAIN, 0 VAL, 7 TEST) are excluded by default per `SEGMENTATION_DECISIONS.md`. TA confirmation is pending.

## 5. Drive: verify the best weights and back up the experiment

The weights and checkpoints are not in this repository. Run this in a Colab cell after mounting Drive, with no training session running. It has not been run yet.

It first checks the best weights of the chosen trial; the line must say `PASS`. It then prints the size of the backup and copies nothing. Set `DO_COPY = True` to copy. Every copy is compared by SHA-256, and existing files are never overwritten.

The full folder is estimated at about 22 GB, mostly epoch checkpoints. If Drive does not have that much free space, set `ALL_CHECKPOINTS = False` to copy only the best and last epoch checkpoints of each trial and every other file. A copy in the same Drive account protects against accidental changes, not against loss of the account.

```python
import hashlib, re
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/CSE480/Milestone2")
SOURCE = ROOT / "experiments/semantic_segmentation"
BACKUP = ROOT / "backups/semantic_segmentation"
EXPECTED = "0653af785d8d086ff076d58212401f1f1e9a8df2299e98bd18e8cb3e7f6c7e7a"
DO_COPY = False
ALL_CHECKPOINTS = True
KEPT_EPOCHS = {"seg-lr1e-4": {19, 24}, "seg-lr3e-4": {25}, "seg-lr1e-3": {23, 25}}

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

found = [sha256(path) for path in SOURCE.glob("seg-lr1e-4/result-*/best_model_state.pt")]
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

TEST is evaluated only once, at the final gate, for the chosen setting. That is a separate later task. It reports the 3,662 eligible TEST images and, from the same single pass, the result with the 7 excluded images included.
