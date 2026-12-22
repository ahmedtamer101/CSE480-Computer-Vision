# Final TEST evaluation results

Source summary folder: `summary-80f21b82518841649b77052756c16506`, copied from the Google Drive download `summary-80f21b82518841649b77052756c16506-20261222T013219Z-1-001.zip` (`final_test_evaluation/summaries/` on Drive). Only CSV, JSON and PNG files are included, each under 5 MB. No weights, checkpoints, predicted-mask archives or detection files are included.

**TEST was evaluated exactly once per model, after all selections were finished on VAL.** The registration (SHA-256 `287a92b7438fab3596d596f4d20eecc4e4f9201cd719bac594c7e7567a7399a8`, equal to `sources.json`) fixed the chosen models before TEST was read. Results note: `docs/milestone2/PHASE_8_FINAL_TEST_RESULTS.md`.

`completion.json` is the seal of the source folder. All 17 files it lists matched their recorded size and SHA-256, and the folder held no other file. `completion.json` itself is not listed in its own seal.

## The seven evaluations

| Evaluation | Table | TEST images | Headline TEST result |
|---|---|---|---|
| `resnet50-lr1e-4` | 2.1 | 3,669 | accuracy 0.922322 (3,384 correct), macro-F1 0.920977 |
| `vit-b16-lr1e-4` | 2.1 | 3,669 | accuracy 0.930226 (3,413), macro-F1 0.929154 |
| `efficientnet-b0-lr3e-4` | 2.1 | 3,669 | accuracy 0.922595 (3,385), macro-F1 0.921343 |
| `search-13` (tuned ViT-B/16) | 2.4 | 3,669 | accuracy 0.940583 (3,451), macro-F1 0.939865 |
| `seg-lr1e-4` (U-Net) | 2.2 | 3,662 (and 3,669) | mean IoU 0.811351 (0.809717 on 3,669), pet 0.889372, background 0.942489, border 0.602192, pixel accuracy 0.936044 |
| `maskrcnn-lr2p5e-3` | 2.3 | 3,662 | mask AP 0.764802, mask AP50 0.988247, box AP 0.841020, box AP50 0.989422 |
| `pet-iou-comparison` | PDF section 3 | 3,662 | mean per-image pet IoU 0.874634 (U-Net) and 0.876939 (Mask R-CNN); pooled 0.889372 and 0.886207 |

Note: the Table 2.1 K-NN row is the Milestone 1 result (accuracy 0.905151, macro-F1 0.903743), reported, not recomputed.

The imported folder contains no status table file and no per-model records; the "7 entries, each evaluated once" status was reported by the notebook output and is not part of the files below (see the results note).

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `completion.json` | 2529 | `52c1500c787cc91c58487dc0d8c61246c358fc523b934436c2a4a8a74fba95cd` |
| `pet_iou_comparison.csv` | 751 | `0229554482c31c10f867076c3e8097f6c3d3e2357a03f5814d790fda8e25746d` |
| `sources.json` | 742 | `24ce9fb85de3c2ca6b155906ce11a3b63a3a867747915b8abb03840e2d1eaad4` |
| `table_2_1.csv` | 3058 | `48a6a7b020fe145f210c1e04192ea59e16212676796f7392a4612089051a0482` |
| `table_2_2.csv` | 1233 | `3ef0b389a6c7a5bcff8e551912f96cf0f008c7d50bb4095a100cb0cc012baa07` |
| `table_2_3.csv` | 1049 | `9fc1cf82a8bcfe3f5627ef7e543f7d57df18f77a87e521c7673d3e783f9e9100` |
| `table_2_4.csv` | 3606 | `04f7e0abe325afecdd7865ea5c122492dac9b5daa30ca63d38f858af4b873545` |
| `test_confusion_efficientnet-b0-lr3e-4.png` | 220693 | `ae0e7f844328d88ad69e2cf9df3eb01045888a8b4048a2104d3c9755ab5e0f24` |
| `test_confusion_resnet50-lr1e-4.png` | 218814 | `2bd8f37cbb2ef29d7e77af979148f51ab3011b596f2b301c823fc5e4b40693fb` |
| `test_confusion_search-13.png` | 219734 | `e42149b87983afbe002d4cc2616e80aee17ffa5a25ee57c1697795f5816e457b` |
| `test_confusion_vit-b16-lr1e-4.png` | 218539 | `4d61bdbb26b72f20dc1743768fd315b7a9272d5cae490e3e62114f60bac9f1a7` |
| `test_examples_efficientnet-b0-lr3e-4.png` | 2647963 | `28418ae571d1a6978793505f8864d90ecb81e11b58d5e6f43c87b3b45c682e00` |
| `test_examples_resnet50-lr1e-4.png` | 2648206 | `dc534d6e986e274c98a86f413f9ef434c4932650fec7c992b29c3301e8d11ef1` |
| `test_examples_search-13.png` | 2648473 | `37ec0436c46b365b25908b2898830f7fc3464eed47d6634acfddb525ff17e75b` |
| `test_examples_vit-b16-lr1e-4.png` | 2647550 | `f56b5a44e4589fca84eda6fe888c5583d7df4606137fda50035f16c24a001921` |
| `test_per_class_iou.png` | 45622 | `3165ad23c47ce88b96275aa7ea13ec7882bf3ea4188e54fac1be6afe35d68517` |
| `test_pet_iou_comparison.png` | 3664370 | `9974e389ee2c220c5b649fddbb058d3b4c218aa2d3ecd43840daba261e14702d` |
| `test_semantic_examples.png` | 2441695 | `b967606432edc54d67f3276025712daf4edd4354d8d4aaebff3f18821df28405` |
