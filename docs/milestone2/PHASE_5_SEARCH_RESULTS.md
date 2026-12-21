# ViT-B/16 random search: results

All numbers are VAL results from `results/milestone2/classification_search/`. TEST was not used.

## 1. What was run

- Model: ViT-B/16, `ViT_B_16_Weights.IMAGENET1K_V1`.
- 20 random trials (course limit 30), plus the initial trial `vit-b16-lr1e-4` as candidate 0. The initial trial was not trained again. All 20 trials completed and none failed.
- Sampler seed 42; training seed 42; at most 15 epochs with patience 4.
- Six tuned hyper-parameters, ranges from `configs/milestone2/classification_search_v1.json`:

| Hyper-parameter | Range |
|---|---|
| Learning rate | 5e-05 to 0.0005, log-uniform |
| Weight decay | 1e-05 to 0.01, log-uniform |
| Effective batch size | one of 16, 32 |
| Head dropout | one of 0, 0.1, 0.2, 0.3, 0.5 |
| Unfrozen encoder blocks | one of 1, 2, 4 |
| Label smoothing | one of 0, 0.05, 0.1, 0.2 |

- Selection rule, fixed before training: highest VAL accuracy, then highest VAL macro-F1, then lowest trial index.
- Plan SHA-256 (registered before training): `4cf4c203c416262ea0329595f6e81fa54d0c503322d1ff466a634c23bd9fdca7`
- Selection SHA-256 (registered before training): `254a90d4d2c25d5253753d6dbff2c13dbb478d538aa8888ff8f8f54df4dca2e5`
- FP16 with the same loss scaler as the six initial trials: initial scale 1, growth factor 2, backoff factor 0.5, growth interval 2,000 updates.

## 2. Results

**Chosen setting: `search-13`.** Learning rate 0.000241, weight decay 2.63e-05, effective batch size 32, dropout 0.0, unfrozen blocks 4, label smoothing 0.0.

- VAL accuracy 0.9619565217391305 and VAL macro-F1 0.9623740332497227, best epoch 11 of 15.
- Against the initial trial: 708 versus 703 correct of 736 VAL images, 5 more (0.68 percentage points).

Best five:

| Rank | Trial | Learning rate | Weight decay | Batch | Dropout | Blocks | Smoothing | VAL accuracy | VAL macro-F1 | Correct of 736 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 13 | 0.000241 | 2.63e-05 | 32 | 0.0 | 4 | 0.0 | 0.961957 | 0.962374 | 708 |
| 2 | 2 | 6.21e-05 | 0.00845 | 32 | 0.3 | 4 | 0.2 | 0.960598 | 0.961301 | 707 |
| 3 | 12 | 0.00034 | 0.0026 | 32 | 0.1 | 4 | 0.05 | 0.960598 | 0.960974 | 707 |
| 4 | 17 | 0.000216 | 0.000458 | 16 | 0.2 | 4 | 0.05 | 0.959239 | 0.959768 | 706 |
| 5 | 9 | 0.000106 | 0.000129 | 16 | 0.2 | 4 | 0.0 | 0.957880 | 0.958691 | 705 |

Worst: trial 16 with VAL accuracy 0.947011 (697 correct) and macro-F1 0.947756.

## 3. Observations

- All five best trials use 4 unfrozen blocks. This is not sufficient by itself: 6 candidates used 4 blocks, and their ranks were 1, 2, 3, 4, 5, 19.
- Cost of the initial and the chosen trial:

| Measure | Initial trial | search-13 |
|---|---|---|
| Trainable parameters | 7,117,861 | 28,381,477 |
| Epochs run | 13 | 15 |
| Training seconds | 572.6 | 700.8 |
| Seconds per epoch | 44.0 | 46.7 |
| Peak allocated GPU memory (bytes) | 593,247,232 | 1,202,616,320 |

  Training seconds also depend on the number of epochs and on the Colab session, so they are not an exact speed comparison.
- No AMP update was skipped in any of the 21 candidates (0 skipped steps in total).

## 4. Caveats

- One seed per trial. The effect of the seed was not measured.
- Differences are small. The chosen trial is 1 VAL image ahead of the second best and 5 ahead of the initial trial.
- VAL both selects the setting and reports its score, so the VAL figures are optimistic.
- TEST was not used. The chosen setting will be evaluated on TEST only once, at the final gate.

## 5. Drive-only files still to check before the final TEST

The weights and checkpoints are not in this repository. Expected hashes for `search-13`:

- Best weights: `61c7205aed209e6e31f374f824531a2fa7bb60e2270ed1f04bd28d4ca2ae876d`
- Best checkpoint: `ae63032f736fbd26f93af3b33451879e7e930eae7013e5cb1f2b9b7bb3391182`
- Completion record: `eed2b123ba4080eff59652bd6e3531accfed8c0059e4d6a75d08af0dfbaee2c4`

Expected best-weight hashes of the six initial trials (from their local `completion.json`):

| Trial | SHA-256 of best_model_state.pt |
|---|---|
| `efficientnet-b0-lr1e-4` | `46ed2b9787677fa13bf06f265107677f4ea9d6799e1d70ebce0a9d0c018b00a7` |
| `efficientnet-b0-lr3e-4` | `ae54ec94461b3a1cc86fcd5f555872803d14a28f46ec1d5b381343afbf380d4b` |
| `resnet50-lr1e-4` | `d50015303731b281106890935eaaed6fcb390cfbdbc5987a368e438e0492aa4c` |
| `resnet50-lr3e-4` | `8afde5f4e5da5a7a64ed479551211e98d05457bfea398d50959c55eac648aca3` |
| `vit-b16-lr1e-4` | `3aae819b8a423070195f6b1a98eea08f937086742a93676cc218c561046a60b0` |
| `vit-b16-lr3e-4` | `fe11c5ea5878e3c64d4f12ea57d49ac4d5ee0421eb54ff3ddd2a4883d5429f83` |

Run this in a Colab cell after mounting Drive. All nine lines must say `PASS`. It only reads files. This snippet has not been run yet.

```python
import glob, hashlib

ROOT = "/content/drive/MyDrive/CSE480/Milestone2/experiments"

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

expected = {
    ("classification_search/search-13", "result-*/best_model_state.pt"):
        "61c7205aed209e6e31f374f824531a2fa7bb60e2270ed1f04bd28d4ca2ae876d",
    ("classification_search/search-13", "epoch-*/checkpoint.pt"):
        "ae63032f736fbd26f93af3b33451879e7e930eae7013e5cb1f2b9b7bb3391182",
    ("classification_search/search-13", "result-*/completion.json"):
        "eed2b123ba4080eff59652bd6e3531accfed8c0059e4d6a75d08af0dfbaee2c4",
    ("classification/efficientnet-b0-lr1e-4", "result-*/best_model_state.pt"):
        "46ed2b9787677fa13bf06f265107677f4ea9d6799e1d70ebce0a9d0c018b00a7",
    ("classification/efficientnet-b0-lr3e-4", "result-*/best_model_state.pt"):
        "ae54ec94461b3a1cc86fcd5f555872803d14a28f46ec1d5b381343afbf380d4b",
    ("classification/resnet50-lr1e-4", "result-*/best_model_state.pt"):
        "d50015303731b281106890935eaaed6fcb390cfbdbc5987a368e438e0492aa4c",
    ("classification/resnet50-lr3e-4", "result-*/best_model_state.pt"):
        "8afde5f4e5da5a7a64ed479551211e98d05457bfea398d50959c55eac648aca3",
    ("classification/vit-b16-lr1e-4", "result-*/best_model_state.pt"):
        "3aae819b8a423070195f6b1a98eea08f937086742a93676cc218c561046a60b0",
    ("classification/vit-b16-lr3e-4", "result-*/best_model_state.pt"):
        "fe11c5ea5878e3c64d4f12ea57d49ac4d5ee0421eb54ff3ddd2a4883d5429f83",
}

for (trial, pattern), wanted in expected.items():
    found = [sha256(path) for path in glob.glob(f"{ROOT}/{trial}/{pattern}")]
    print("PASS" if wanted in found else "FAIL", trial, pattern, f"({len(found)} file(s) checked)")
```
