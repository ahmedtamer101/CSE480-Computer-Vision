# Final TEST evaluation: results

TEST was evaluated once per model, after every selection was finished on VAL. All numbers come from `results/milestone2/final_test_evaluation/` (source summary `summary-80f21b82518841649b77052756c16506`; SHA-256 values in its `README.md`). Registration SHA-256: `287a92b7438fab3596d596f4d20eecc4e4f9201cd719bac594c7e7567a7399a8`. The VAL columns equal the VAL values of the earlier results folders (checked for all four tables). No TEST value exists for any model outside the registration: only the seven registered evaluations have TEST cells.

## 1. Table 2.1: classification (TEST 3,669 images)

| Model | VAL acc. | VAL macro-F1 | TEST acc. | TEST macro-F1 | TEST correct | Drop acc. | Drop macro-F1 | VAL fwd ms/img | TEST fwd ms/img |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 (`resnet50-lr1e-4`) | 0.952446 | 0.953489 | 0.922322 | 0.920977 | 3,384 | 0.030123 | 0.032512 | 1.812 | 2.217 |
| ViT-B/16, untuned (`vit-b16-lr1e-4`) | 0.955163 | 0.955914 | 0.930226 | 0.929154 | 3,413 | 0.024937 | 0.026760 | 3.489 | 3.260 |
| EfficientNet-B0 (`efficientnet-b0-lr3e-4`) | 0.942935 | 0.943445 | 0.922595 | 0.921343 | 3,385 | 0.020340 | 0.022102 | 1.141 | 2.306 |
| Milestone 1 K-NN (frozen ViT-B/16, cosine, K=9) | 0.925272 | 0.925101 | 0.905151 | 0.903743 | n/a | 0.020120 | 0.021358 | 0.232 (cached KNN step only) | not recomputed |

The K-NN TEST result was reported in Milestone 1 and is only referenced. Its feature extraction costs 11.614 ms per VAL image (T4, batch 16) in addition to the 0.232 ms KNN step. Cost columns (parameters, model size, training time) are in `table_2_1.csv`; the K-NN row has none, see AUDIT_REPORT MAJOR-4.

## 2. Table 2.2: semantic segmentation (U-Net, ResNet-34 encoder, `seg-lr1e-4`)

| Metric | VAL | TEST (3,662 eligible) | Drop | TEST (all 3,669) |
|---|---|---|---|---|
| Mean IoU | 0.813881 | 0.811351 | 0.002530 | 0.809717 |
| IoU pet | 0.898131 | 0.889372 | 0.008759 | see `test_per_class_iou.png` |
| IoU background | 0.949052 | 0.942489 | 0.006563 | see figure |
| IoU border | 0.594461 | 0.602192 | -0.007731 (TEST higher) | see figure |
| Pixel accuracy | 0.940583 | 0.936044 | 0.004539 | 0.935069 |

The other two learning rates (`seg-lr3e-4`, `seg-lr1e-3`) have no TEST value.

**Sensitivity check, 7 excluded images.** Seven TEST images have an all-background mask and are excluded by default (`SEGMENTATION_DECISIONS.md`). Adding them changes mean IoU from 0.811351 to 0.809717 (-0.001634) and pixel accuracy from 0.936044 to 0.935069 (-0.000975). The conclusion does not change. The per-class values on 3,669 images are only in the figure; they are not in the CSV, so they are not quoted here.

## 3. Table 2.3: instance segmentation (Mask R-CNN, `maskrcnn-lr2p5e-3`, TEST 3,662 images)

| Metric | VAL | TEST | Drop |
|---|---|---|---|
| Mask AP (IoU 0.50:0.95) | 0.776548 | 0.764802 | 0.011747 |
| Mask AP50 | 0.989723 | 0.988247 | 0.001475 |
| Box AP (IoU 0.50:0.95) | 0.841113 | 0.841020 | 0.000093 |
| Box AP50 | 0.989813 | 0.989422 | 0.000391 |

The other two trials have no TEST value. 4,165 detections were produced on TEST (as reported by the notebook; the count is not in the imported CSV files).

## 4. Table 2.4: tuned ViT-B/16 (`search-13`, TEST 3,669 images)

| | VAL | TEST | Drop |
|---|---|---|---|
| Accuracy | 0.961957 | 0.940583 (3,451 correct) | 0.021373 |
| Macro-F1 | 0.962374 | 0.939865 | 0.022509 |

TEST forward time 3.321 ms per image. Gain of the tuned model on TEST: over the untuned ViT-B/16 +0.010357 accuracy (+38 images, 3,451 vs 3,413) and +0.010711 macro-F1; over the Milestone 1 K-NN +0.035432 accuracy and +0.036122 macro-F1. The other 20 trials have no TEST value.

## 5. Pet IoU comparison (PDF section 3)

| | U-Net | Mask R-CNN |
|---|---|---|
| Mean per-image pet IoU | 0.874634 | 0.876939 |
| Pooled pet IoU | 0.889372 | 0.886207 |
| Images won | 1,834 | 1,825 (3 ties) |

Difference of the means (Mask R-CNN minus U-Net): +0.002306. The two methods are practically equal. The mean favours Mask R-CNN by a small margin and the pooled value favours U-Net; no significance test was run.

**How it was computed** (from the "Grid and ground truth" column and the handover). Same 3,662 TEST images, same 256 x 256 grid, same ground truth for both models. Ground truth: the pet label of the semantic TEST mask (raw trimap value 1, resized to 256 x 256 with nearest-neighbour); the border is not pet. Semantic prediction: pixels whose argmax class is pet. Instance prediction: the union of the masks (probability > 0.5) of every detection with score >= 0.5, built at the original image size, then resized to 256 x 256 with nearest-neighbour. Per image IoU = intersection / union; the mean is over images; the pooled IoU sums intersections and unions first. The U-Net pooled value equals its Table 2.2 pet IoU, as it should. No new prediction was made for this comparison.

Figure `test_pet_iou_comparison.png` shows, for 6 fixed images, the image, the ground-truth pet, the U-Net prediction and the Mask R-CNN union mask. This is the only figure that places Mask R-CNN output next to ground truth; it shows the merged pet mask, not individual instances or boxes.

## 6. Timing scopes

- Table 2.1 and the VAL columns of all tables: VAL, synchronized GPU forward only, FP16, Tesla T4, batch 16 (batch 4 for Mask R-CNN); excludes reading, decoding, transfer and metrics.
- TEST forward times (ms per image, as reported by the notebook; they are not in the imported CSV files and were not re-checked): ResNet-50 2.217, ViT-B/16 3.260, EfficientNet-B0 2.306, `search-13` 3.321. They were measured in a different Colab session than the VAL times, so differences from VAL are not a model property (EfficientNet-B0: 1.141 on VAL, 2.306 on TEST).
- The Mask R-CNN time includes the detector's own resizing, normalisation and mask pasting at the original size. The imported files hold no TEST time for U-Net or Mask R-CNN.

## 7. Caveats

- **VAL to TEST drops.** Every classifier is lower on TEST (accuracy 2.0 to 3.0 points). The tuned model drops by 2.14 points. The VAL numbers were used for selection and are optimistic; the TEST numbers are the unbiased estimate. Mask AP drops 1.17 points; U-Net mean IoU drops 0.25 points.
- **ResNet-50 and EfficientNet-B0 are one image apart** on TEST (3,384 vs 3,385 correct; macro-F1 0.920977 vs 0.921343). They cannot be ranked. EfficientNet-B0 is much smaller (4.05 M parameters, 16.5 MB, against 23.6 M and 94.7 MB).
- **ViT-B/16 was evaluated twice on TEST**: the untuned checkpoint (`vit-b16-lr1e-4`) for Table 2.1 and the tuned one (`search-13`) for Table 2.4. Both evaluations happened after all selection and each exactly once. They are two different registered models, but the reader should know that TEST saw two ViT-B/16 checkpoints.
- **The seven excluded images are in TEST.** They are excluded from the segmentation and instance scores by default, pending TA confirmation; Section 2 shows the effect on the U-Net.
- One seed per model; no confidence intervals. The 0.2 to 1 point differences between some models are within what a different seed or split could change.
- The Mask R-CNN backbone was pretrained on COCO, which contains cats and dogs.
- The imported folder has no separate evaluation-status table, attempt log or per-model record; "seven evaluations, each once" and the 4,165 detections are from the notebook output relayed by the team, not from these files.
- Figures: no per-instance (boxes or separate masks) prediction figure for Mask R-CNN exists in the folder.
