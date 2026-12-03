# Milestone 1 supplementary TEST plan

This is the earlier scope proposal. The comprehensive 30-case experiment is now sealed separately. Use the [current Stage A record and manifest](milestone1_comprehensive_stage_a.md).

**Status:** Prepared for scope review. A supplementary run requires explicit owner authorization. The existing six-case TEST bundle is a one-time historical benchmark, with validated lock SHA-256 `94c5ae325dde22f46d8eb320c049f4acec3b593e1c05fe4714ebf4bf08cb53a8`. The TEST set has already been seen. Any additional exposure is a disclosed supplement or methodological revision.

## Scope questions for the TA

1. Does p. 2 §2's example list allow the verified 40-D GLCM, or is entropy specifically expected for grading?
2. Does independently ranking the three methods replace the written ALL clause in p. 3 §6 and Table 1.4? Can the legacy ALL-3176 mRMR VAL sweep be submitted in a clearly marked supplement? It provides historical VAL evidence and has no TEST scores. The PDF's ALL cache and full-feature row (pp. 2–3) are distinct obligations.
3. In Table 1.4, does evaluation once mean the VAL-selected k per method, or is each k in 20/50/100 expected on TEST? Does the “every feature set” wording extend 1-NN or a fresh grid to mRMR subsets? Table 1.4 directly names the previously chosen KNN setting.
4. Are all nine full-set 1-NN and tuned KNN TEST rows and their confusion matrices in Tables 1.2–1.3 assessed under the clarified scope? Confirm that any needed missing rows can be reported as a separately approved supplement.
5. Are the fixed-LBP ablation and hand-built filters using generic OpenCV convolution accepted, and does the pretrained resize-to-256 then crop-to-224 path meet the 224×224 input requirement? What additional cost or demo evidence is assessed? May the revised VAL results accompany the archived TEST benchmark as a separate study?

## A. Missing comparisons on the archived feature definition

Page 3 Table 1.2 asks for Euclidean 1-NN and tuned KNN VAL/TEST accuracy and macro-F1 plus a confusion matrix for nine full sets. Table 1.3 chooses K/distance on the eight-point VAL grid and evaluates the chosen setting on TEST once. The table below specifies the fixed archived method for any **newly approved missing** cell. The original NumPy implementation and TRAIN-only standardization would be used for an archived-definition supplement. New method validation uses a separate track below.

In this table, `features/X_{train,test}_<suffix>.npy` and matching `y_{train,test}_<suffix>.npy` are the exact source pattern. “New” indicates that additional predictions would be needed if the cell remains mandatory and authentic prior evidence cannot be recovered.

| Full set | Source suffix | 1-NN on TEST (K=1 Euclidean) | VAL-selected tuned KNN | Tuned KNN TEST |
|---|---|---|---|---|
| Color | `color` | New | K=3 cosine | New |
| LBP | `lbp` | New | K=5 Euclidean | New |
| GLCM | `glcm` | New | K=9 Euclidean | New |
| Standard HOG | `hog` | New | K=5 cosine | New |
| Pooled HOG | `hog_pooled` | New | K=9 cosine | New |
| All handcrafted | `all_handcrafted` | New | K=15 cosine | Saved. Reuse the archived metrics and confusion matrix. |
| Frozen ViT-B/16 | `vit` | New | K=9 cosine | Saved. Reuse the archived metrics and confusion matrix. |
| SIFT-BoVW-200 | `sift_bovw_200` | New | K=15 cosine | Saved. Reuse the archived metrics and confusion matrix. |
| ALL concatenated | `all_features` | New | K=15 cosine | New |

## B. mRMR TEST cases pending scope confirmation

Use matching original full-set matrices above, slice the stored TRAIN-selected ranking in order, then fit scaling on the selected TRAIN columns. The revised classifier must use the revised lock if it is evaluated.

| Design | Matrices and ranking source | Fixed KNN | Archived TEST evidence | If TA requires missing cells |
|---|---|---|---|---|
| Independent handcrafted | `all_handcrafted`, `results/mrmr_handcrafted_selected_features.json` | K=15 cosine | k=100 | New for k=20/50 |
| Independent ViT | `vit`, `results/mrmr_vit_selected_features.json` | K=9 cosine | k=100 | New for k=20/50 |
| Independent SIFT-200 | `sift_bovw_200`, `results/mrmr_sift_bovw_selected_features.json` | K=15 cosine | k=100 | New for k=20/50 |
| Legacy ALL-3176 | `all_features`, `results/mrmr_selected_features.json` | K=15 cosine | None | New for the k values the TA explicitly requires |

Both VAL ranking designs remain archived. The legacy ALL sweep is exploratory supplemental evidence pending TA acceptance. The two Table 1.4 interpretations have different scope and should be tallied separately.

## C. Separate evaluation protocol if the revision is tested

The scientific revision uses center-subtracted RIU2 LBP, the VAL-selected histogram equalization, and deterministic, numerically stable NumPy neighbors. Use the [revised VAL lock](../results/milestone1_revision_v2/validation_lock.json) SHA-256 `cb2dd5504dd308f005137baabfe9f9d355805439f06137c9d5159342af0c4fa8` and [revised ordered rankings](../results/milestone1_revision_v2/independent_rankings.json). The nine full-set winning K/distance pairs are the same as in the archived grid. The revised TEST feature arrays already exist for `lbp`, `all_handcrafted` and `all_features`. Their exact inputs are `features/milestone1_revision_v2/X_train_<suffix>.npy` and `features/milestone1_revision_v2/test_only/X_test_<suffix>.npy`, with shared `y_train.npy` and `test_only/y_test.npy` in the respective directories. Other representations use the archived caches. Any revised evaluation uses `cse480.knn_v2.Neighbors` and unchanged TRAIN-only standardization; an approved 1-NN row uses K=1 Euclidean. Independent mRMR uses source-specific prefixes and the full-set winning K/distance. The three revised winners are k=100. Revised legacy ALL mRMR would first require its own TRAIN ranking and VAL lock if the TA specifically asks for it. Historical TEST scores apply to the archived feature and arithmetic definitions.

Approve an exact method list first, including which tables and k values it fills. Then preflight class IDs, shapes, dtype, shared input hashes, split fingerprints and the new VAL lock. Require an explicit separate confirmation, refuse collisions with the historical results, and write a versioned output directory such as `results/milestone1_supplementary_test_v2/`. Record 37-class accuracy, macro-F1, numeric and plotted confusion matrices, reproducibility metadata, and inference timing scope. Compare historical and revised results as distinct protocols. Run the new metrics only once per approved configuration. Generate no extra exploratory TEST results.
