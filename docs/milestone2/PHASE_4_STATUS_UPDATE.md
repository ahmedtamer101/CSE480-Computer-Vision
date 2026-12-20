# Phase 4 status update (2026-12-20)

This note updates `PHASE_4_HANDOVER.md`, which was written before the Colab runs and still says Colab verification is pending. The handover itself is unchanged.

## Completed

All six predefined trials ran on Colab (Tesla T4, FP16, batch 16, source bundle v2 `8e6d30c975fd54f5177bcaa22786a4137e515bcaf02998f1ed1d5231b493bf1f`). All stopped by early stopping. The audit recomputed every VAL metric from the saved VAL predictions and they match. No TEST tensors or TEST metrics were used.

| Rank | Trial | Correct / 736 | VAL accuracy | VAL macro-F1 | Best epoch |
|---|---|---|---|---|---|
| 1 | vit-b16-lr1e-4 | 703 | 0.955163 | 0.955914 | 9 |
| 2 | resnet50-lr1e-4 | 701 | 0.952446 | 0.953489 | 8 |
| 3 | vit-b16-lr3e-4 | 701 | 0.952446 | 0.953282 | 10 |
| 4 | resnet50-lr3e-4 | 699 | 0.949728 | 0.949731 | 8 |
| 5 | efficientnet-b0-lr3e-4 | 694 | 0.942935 | 0.943445 | 9 |
| 6 | efficientnet-b0-lr1e-4 | 694 | 0.942935 | 0.943259 | 6 |

The top three differ by 2 images out of 736, with one seed each.

## Evidence

- Archive: `results/milestone2/CSE480_M2_Phase4_Colab_Evidence.zip`, 20,451,469 bytes, SHA-256 `013d6dcda8c665b28b93d406ff6640e66d416303c1791d85c7878c6b5834083d`. It is git-ignored and too large for the planned commit, so keep a backup copy outside this folder.
- Exported CSV, JSON and PNG files with their hashes: `results/milestone2/classification/`.
- Details of the checks: `docs/milestone2/AUDIT_REPORT.md`, Section 6.

## Still open: weight files are on Drive only

The evidence ZIP does not contain any `best_model_state.pt` or `checkpoint.pt`. They have **not** been hash-verified. On Drive, compare each file under `experiments/classification/<trial>/result-*/` with:

| Trial | Expected SHA-256 of `best_model_state.pt` |
|---|---|
| resnet50-lr1e-4 | `d50015303731b281106890935eaaed6fcb390cfbdbc5987a368e438e0492aa4c` |
| resnet50-lr3e-4 | `8afde5f4e5da5a7a64ed479551211e98d05457bfea398d50959c55eac648aca3` |
| vit-b16-lr1e-4 | `3aae819b8a423070195f6b1a98eea08f937086742a93676cc218c561046a60b0` |
| vit-b16-lr3e-4 | `fe11c5ea5878e3c64d4f12ea57d49ac4d5ee0421eb54ff3ddd2a4883d5429f83` |
| efficientnet-b0-lr1e-4 | `46ed2b9787677fa13bf06f265107677f4ea9d6799e1d70ebce0a9d0c018b00a7` |
| efficientnet-b0-lr3e-4 | `ae54ec94461b3a1cc86fcd5f555872803d14a28f46ec1d5b381343afbf380d4b` |

## Not started

Random search, semantic segmentation, instance segmentation, TEST evaluation, report and demo. The TA decision on the 14 all-background masks is still pending.
