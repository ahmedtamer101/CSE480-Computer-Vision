# Segmentation decisions (recorded before any segmentation code)

Status of every decision below: **default decision; TA confirmation pending**.

## 1. All-background trimap masks

The 14 images whose trimap is background everywhere are:

- **kept** in classification (the original splits are unchanged);
- **excluded** from training and metrics of both semantic and instance segmentation.

From `configs/milestone2/phase1b_resolution_v2.json` (7 TRAIN, 0 VAL, 7 TEST):

| Split | Row index | Image |
|---|---|---|
| TRAIN | 208 | `Egyptian_Mau_165` |
| TRAIN | 553 | `saint_bernard_108` |
| TRAIN | 1412 | `leonberger_18` |
| TRAIN | 1420 | `Egyptian_Mau_162` |
| TRAIN | 1427 | `Egyptian_Mau_196` |
| TRAIN | 1518 | `saint_bernard_15` |
| TRAIN | 1531 | `miniature_pinscher_14` |
| TEST | 1093 | `Egyptian_Mau_20` |
| TEST | 1690 | `japanese_chin_199` |
| TEST | 1858 | `keeshond_7` |
| TEST | 2292 | `Persian_259` |
| TEST | 2837 | `saint_bernard_60` |
| TEST | 2856 | `saint_bernard_78` |
| TEST | 3473 | `wheaten_terrier_195` |

Resulting segmentation counts (they equal the expected counts in the same file):

| Split | All images | Excluded | Eligible |
|---|---|---|---|
| TRAIN | 2,944 | 7 | 2,937 |
| VAL | 736 | 0 | 736 |
| TEST | 3,669 | 7 | 3,662 |

## 2. TEST sensitivity check

Segmentation TEST metrics are reported on the 3,662 eligible images, and also with the 7 excluded TEST images included in the evaluation set. Both come from the same single TEST pass. There is no extra TEST evaluation.

## 3. Trimap mapping

| Raw value | Meaning | Training label |
|---|---|---|
| 1 | pet | 0 |
| 2 | background | 1 |
| 3 | border | 2 |

Masks are resized to 256x256 with nearest-neighbour interpolation.

## 4. Instance masks

The instance mask contains pet pixels only (raw trimap value 1). The border is not merged. The bounding box is derived from that mask. There is one class (pet) plus background.

## 5. TA question

A message to the TA was prepared. No reply is recorded. If the TA answers differently, this document must be updated and the change of decision disclosed in the report.

## 6. TEST rule

TEST stays locked until the final evaluation gate.
