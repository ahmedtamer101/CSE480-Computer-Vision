# ViT-B/16 random search results (VAL only)

Source summary folder: `summary-dff67ea89a3e443ebb32810d12c7dda4`, copied byte-for-byte from the Google Drive download. No checkpoints or weights are included. TEST was not used.

## Files

| File | Bytes | SHA-256 | Content |
|---|---|---|---|
| `all_trials_val_accuracy.png` | 167117 | `5838bf06fb0b558da69ea2bfc73e4280fbd44cf81ad880045e59befd4c91dd73` | Figure: VAL accuracy of all trials per epoch. |
| `chosen_confusion_matrix.json` | 13623 | `007b48595fc86b3c2d81011bf4084d57bf47d2a00ab022b570b7877e863ad2bf` | VAL confusion matrix of the chosen trial (numbers). |
| `chosen_confusion_matrix.png` | 263482 | `dd5a87d41cad583bf3354dddfa3a59488c1b0fda7ec4329c6a8b44a3f56772cf` | Figure: VAL confusion matrix of the chosen trial. |
| `chosen_per_class.csv` | 1851 | `627e69c5b2f9247e5de06cd932d602cffd1a1fc39118957641aebb0d9445d43e` | Per-breed VAL results of the chosen trial. |
| `chosen_per_class_f1.png` | 129102 | `50b7b3f087db64228b180d5eca83d024d95ee7b08c8e16b61f7618d301e28aaf` | Figure: VAL F1 per breed of the chosen trial. |
| `chosen_setting.json` | 1873 | `2aa4f9798cbdf33860aea1c0c86071f2acdd60d46455910165e0f9f16216de16` | The chosen setting and its hashes. |
| `chosen_trial_curves.png` | 149133 | `9f68804f1fd7d065014f7741a5a0534e8615135a26e1fab6622844e7db9b3b4f` | Figure: training and VAL curves of the chosen trial. |
| `completion.json` | 1791 | `a759117cf5911206f39ebc31dc11499d072ddc433b8fc2b912374b9dbf5de12e` | Seal: size and SHA-256 of the other 11 files. |
| `search_trials.csv` | 10212 | `eb069475f3cd0659c07c71ea6df7b4233238c0e1f76b42b21fe08cf0ccd43698` | All 21 candidates with settings, results, costs and hashes. |
| `table_2_4.csv` | 2086 | `2191ca4bbe9076fa9f1abada20684195b6dd2b611336fe0c17692c648b1c907f` | Rows for the course's Table 2.4 (TEST columns empty). |
| `trial_table.png` | 288943 | `334a8bd1629fb7d1e1f28872109b6a2b0f1cd640966f4d632bf492d036fc771a` | Figure: table of all trials. |
| `val_accuracy_vs_hyperparameters.png` | 163504 | `1676b182a5badd4a5be16e781a07db6672079300f6e042514f7ad0a7211d36d9` | Figure: VAL accuracy against each hyper-parameter. |

## The 21 candidates

Read from `search_trials.csv`. Trial 0 is the initial trial, not one of the 20 searched trials. Accuracy and macro-F1 are rounded to 6 decimals.

| Rank | Trial | Learning rate | Weight decay | Batch | Dropout | Blocks | Smoothing | VAL accuracy | VAL macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 0 (initial) | 0.0001 | 0.0001 | 16 | 0.2 | 1 | 0.0 | 0.955163 | 0.955914 |
| 13 | 1 | 0.000297 | 0.000207 | 16 | 0.5 | 1 | 0.1 | 0.956522 | 0.957208 |
| 2 | 2 | 6.21e-05 | 0.00845 | 32 | 0.3 | 4 | 0.2 | 0.960598 | 0.961301 |
| 18 | 3 | 6.72e-05 | 0.000224 | 32 | 0.1 | 1 | 0.2 | 0.952446 | 0.953273 |
| 6 | 4 | 0.00022 | 0.00294 | 32 | 0.2 | 2 | 0.0 | 0.957880 | 0.958653 |
| 16 | 5 | 0.000179 | 1.55e-05 | 32 | 0.5 | 1 | 0.1 | 0.955163 | 0.955776 |
| 10 | 6 | 0.000286 | 0.000116 | 16 | 0.5 | 2 | 0.2 | 0.956522 | 0.957317 |
| 17 | 7 | 0.0003 | 3.84e-05 | 16 | 0.2 | 2 | 0.0 | 0.953804 | 0.954609 |
| 7 | 8 | 7.13e-05 | 0.00112 | 32 | 0.3 | 2 | 0.2 | 0.957880 | 0.958621 |
| 5 | 9 | 0.000106 | 0.000129 | 16 | 0.2 | 4 | 0.0 | 0.957880 | 0.958691 |
| 14 | 10 | 6.74e-05 | 0.000267 | 16 | 0.1 | 2 | 0.1 | 0.955163 | 0.956051 |
| 11 | 11 | 0.000137 | 0.00315 | 32 | 0.3 | 1 | 0.05 | 0.956522 | 0.957302 |
| 3 | 12 | 0.00034 | 0.0026 | 32 | 0.1 | 4 | 0.05 | 0.960598 | 0.960974 |
| 1 | 13 | 0.000241 | 2.63e-05 | 32 | 0.0 | 4 | 0.0 | 0.961957 | 0.962374 |
| 12 | 14 | 0.000306 | 0.000988 | 16 | 0.3 | 1 | 0.2 | 0.956522 | 0.957219 |
| 8 | 15 | 0.000144 | 0.000508 | 16 | 0.0 | 1 | 0.0 | 0.957880 | 0.958280 |
| 21 | 16 | 0.000233 | 0.000259 | 32 | 0.2 | 1 | 0.2 | 0.947011 | 0.947756 |
| 4 | 17 | 0.000216 | 0.000458 | 16 | 0.2 | 4 | 0.05 | 0.959239 | 0.959768 |
| 20 | 18 | 5.37e-05 | 0.000204 | 32 | 0.1 | 1 | 0.05 | 0.949728 | 0.950600 |
| 19 | 19 | 0.000357 | 5.03e-05 | 32 | 0.0 | 4 | 0.05 | 0.951087 | 0.952209 |
| 9 | 20 | 9.83e-05 | 0.000968 | 16 | 0.2 | 2 | 0.2 | 0.956522 | 0.957358 |
