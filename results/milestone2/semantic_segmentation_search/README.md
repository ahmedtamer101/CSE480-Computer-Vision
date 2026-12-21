# Semantic segmentation search results (VAL only)

Source summary folder: `summary-4e911c6f9a044a969fc6d6b13b4801da`, copied byte-for-byte from the Google Drive download `summary-4e911c6f9a044a969fc6d6b13b4801da-20261221T160832Z-1-001.zip`. No checkpoints or weights are included. TEST was not used.

## Files

| File | Bytes | SHA-256 | Content |
|---|---|---|---|
| `chosen_confusion_matrix.json` | 348 | `a8b33de0894e68c151fa4159f3c997cfb244f7cf34997ae6bef794af73dae3a5` | VAL pixel confusion matrix of the chosen trial (numbers). |
| `chosen_confusion_matrix.png` | 71166 | `b64131a7f6e2426257f0abf295618be4d881c08b124acf193d250219efb021ce` | Figure: row-normalised VAL confusion matrix of the chosen trial. |
| `chosen_per_class_iou.csv` | 112 | `63bb60e3c2f71cdf9adb78528a88f36b615f8e3332423c85b691917b2815ca11` | VAL IoU per class of the chosen trial. |
| `chosen_per_class_iou.png` | 42387 | `54092d9c509b886ecaf9fe58232c1aa26167f49a60b593bd25272a428cd1269c` | Figure: VAL IoU per class of the chosen trial. |
| `chosen_setting.json` | 1312 | `231103127516ee19b8e2b817626859b39764f699e15e9ae57da22212a56bc2bf` | The chosen setting and its hashes. |
| `chosen_val_examples.png` | 1491832 | `0a22780c28e4358d908b1bfcf274a449144775bb87d3ede3d689169eba2a80fd` | Figure: fixed VAL examples with ground truth, prediction and wrong pixels. |
| `completion.json` | 1491 | `7f29bee2812823566ef72b253a00a0cfa395cba198442131f977bd60115b083c` | Seal: size and SHA-256 of the other 9 files. |
| `segmentation_trials.csv` | 2182 | `0850a63d44c9caa41e3fea911d148b7fffd2cd94cda2a626dce15b2def36762b` | All 3 trials with settings, results, costs and hashes. |
| `table_2_2.csv` | 864 | `37b7b094db197871a1c18b73ffd2ea75345f76dff33222b4994bb3829d499644` | Rows for the course's Table 2.2 (TEST columns empty). |
| `training_curves.png` | 452052 | `f5b9bc306c4b09707fd90c2733dfa2cfb738194c95fefeacedad08dd83e0f06c` | Figure: TRAIN and VAL curves of all 3 trials. |

## The three trials

Read from `segmentation_trials.csv`. Values are rounded to 6 decimals.

| Rank | Trial | Learning rate | Status | Best epoch | Epochs run | VAL mean IoU | VAL pixel accuracy |
|---|---|---|---|---|---|---|---|
| 1 | `seg-lr1e-4` (chosen) | 0.0001 | completed | 19 | 24 | 0.813881 | 0.940583 |
| 2 | `seg-lr3e-4` | 0.0003 | completed | 25 | 25 | 0.810417 | 0.938474 |
| 3 | `seg-lr1e-3` | 0.001 | completed | 23 | 25 | 0.791933 | 0.930343 |
