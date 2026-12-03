# Milestone 1 comprehensive Stage A

This record documents the pre-execution state. The owner subsequently authorized the sealed 30-case manifest. Stage B completed and was verified. [Tables 1.1–1.5 evidence](../results/milestone1_supplementary_test_v3/submission_evidence/evidence_summary.md).

December 2, 2026. The owner selected the expanded scope. The assignment's Table 1.2 has nine full feature sets (p. 3). Table 1.4 calls for ALL at k=20, 50 and 100 using the full-set Table 1.3 setting. The owner added the same three sizes independently for handcrafted, ViT and SIFT-200, and requires all twelve subset results on VAL and TEST. The nine full-set rows and twelve mRMR rows cover the requested scope. The earlier 75-row audit is a historical snapshot before these decisions.

## Revisions and integrity

The original GLCM, feature caches, rankings and six TEST outcomes remain frozen. The [original file manifest](milestone1_original_artifact_sha256.json) checks all 186 original files. The [v3 GLCM](../src/cse480/glcm_v3.py) retains contrast, dissimilarity, homogeneity, energy and correlation and adds entropy `-Σ p log₂(p)` for each of eight distance/angle combinations. It uses the symmetric, normalized, 16-level GLCM, with zero probabilities contributing zero. It accumulates entropy in float64 and writes float32 feature columns. The existing correlation convention for zero variance remains `1.0`. Fixture entropies are 0 for a point mass, 1.5 for probabilities `0.5, 0.25, 0.25`, and 8 bits for a uniform 16×16 matrix. Independent pair counts verify all eight extraction offsets.

The three affected arrays are in `features/milestone1_comprehensive_v3/` with `X_<split>_<feature_key>.npy`, shared `y_<split>.npy`, full dictionaries and ordered Oxford image IDs. Their dimensions are 48 for GLCM, 2,216 for handcrafted and 3,184 for ALL, each with 2,944 TRAIN, 736 VAL and 3,669 TEST rows. All retained GLCM columns reproduce the corresponding 40 historical columns bit for bit at every row. The composites use the verified equalized LBP from v2, with Color, both HOG variants, ViT and SIFT-200 reused from frozen inputs. The [feature manifest](../features/milestone1_comprehensive_v3/feature_manifest.json) records the files, original JPEG/annotation checksums, split digests and measured preprocessing and GLCM stages. The TEST matrices were extracted as features only.

### LBP reproducibility investigation

The original archived 1-NN baseline is 12.5000% on its cached 170-D LBP data. With canonical JPEGs and ordered Oxford IDs, the legacy raw extraction reproduced 2,763/2,944 TRAIN and 692/736 VAL rows exactly. The maximum absolute component differences were about 0.002016 in both splits. The previous isolated check with historical OpenCV 5.0.0 and NumPy 2.4.6 on Windows gave the same counts. The new all-image diagnostic found Pillow and OpenCV decoded all 3,680 TRAIN/VAL images to the same RGB pixels. Turning off OpenCV optimizations gave identical grayscale/area-resize outputs. Using Pillow luminance changed some pixels but resolved none of the 225 disagreements. The stabilized LBP sampler deliberately changes the descriptor and is covered by tie/rotation/affine-invariance fixtures. It reproduced just two archived rows when applied with the old baseline preprocessing. The fresh GLCM comparison supports the image order and 16-level quantized grayscale used by that descriptor. Exact historical grayscale bytes and per-pixel LBP labels are unavailable, so the specific upstream or arithmetic cause of the remaining legacy discrepancies cannot be proven. The revised method is independently tested and has its own cache, hashes and validation results. [Controlled diagnostic](../results/milestone1_lbp_reproducibility_v3.json), [v2 revision log](milestone1_experiment_revision_log.md).

## TRAIN/VAL evidence

Six unchanged full representations reuse v2 measurements after verifying exact TRAIN/VAL file hashes and classifier source. GLCM-48, Handcrafted-2216 and ALL-3184 have newly measured 1-NN and complete KNN grids. mRMR runs independently on each source matrix with `mrmr-selection==0.2.8`, ANOVA F relevance and mean absolute Pearson redundancy combined by quotient. Handcrafted and ALL were ranked on their new TRAIN matrices. ViT and SIFT-200 reuse authenticated TRAIN rankings. One top-100 ranking supplies all three ordered prefixes per representation. All four methods selected k=100 on VAL.

| Representation | k=20 VAL accuracy / macro-F1 | k=50 VAL accuracy / macro-F1 | k=100 VAL accuracy / macro-F1 | TRAIN ranking |
|---|---:|---:|---:|---:|
| Handcrafted-2216 | 10.7337% / 0.103042 | 15.7609% / 0.146816 | 17.5272% / 0.163439 | 35.626 s, measured |
| ViT-B/16 | 81.5217% / 0.811050 | 89.6739% / 0.895934 | 90.3533% / 0.902913 | 43.901 s, archived |
| SIFT-BoVW-200 | 6.1141% / 0.057892 | 8.8315% / 0.079100 | 9.1033% / 0.082773 | 8.605 s, archived |
| ALL-3184 | 82.3370% / 0.820745 | 89.1304% / 0.890815 | 89.5380% / 0.894731 | 51.290 s, measured |

The [nine-set comparison](../results/milestone1_comprehensive_v3/submission_evidence/table_1_2_feature_sets.csv), [72-point grid](../results/milestone1_comprehensive_v3/knn_grid_val.csv), [four mRMR sweeps](../results/milestone1_comprehensive_v3/mrmr_val.csv) and [ranked column mappings](../results/milestone1_comprehensive_v3/rankings.json) are versioned. Cost records separate extraction timing, full and subset prediction, shared TRAIN selector time and scope-defined peak resident memory. Historical profiling gaps include ViT GPU peak, ALL raw-image end-to-end time and an original same-run SIFT detection-plus-encoding total. [Table 1.5](../results/milestone1_comprehensive_v3/submission_evidence/table_1_5_cost.csv).

## Sealed supplementary TEST manifest

SHA-256 `3e504421dedeb1a4571f105ac2f1620d737ff9985391525df9656fd82f687689`. The [lock](../results/milestone1_comprehensive_v3/validation_lock.json) fixes each case's feature/label file paths, numeric settings, source hashes and selected columns. The [30-case CSV](../results/milestone1_comprehensive_v3/expected_test_cases.csv) lists the matrix without the long ranking vectors. It contains 9 Euclidean 1-NN, 9 VAL-selected KNN and 12 mRMR subset comparisons. The runner validates all hash, shape, label-order, prefix and VAL selection constraints before execution. TRAIN-only standardization occurs after any column slicing. The six historical outcomes are preserved and separately reportable. None qualifies for exact reuse because the old pipeline used different nearest-neighbor arithmetic, and historical handcrafted used a different matrix as well.

Stage B awaits explicit owner approval of this exact lock and 30 cases. A successful execution will publish `results/milestone1_supplementary_test_v3/` with comparison and supplementary table CSVs, 30 measured case records, 30 numeric and plotted 37×37 confusion matrices and reproducibility metadata. The runner reserves the results path before inference, rejects existing outputs and requires separate approval to examine a failed partial execution. The held-out split was previously evaluated. All new outputs would be labeled supplementary.

## Current compliance status

| Evidence | Stage A status |
|---|---|
| Table 1.1 and preprocessing figures | Complete. Nine one-factor LBP cases and actual TRAIN images. Revised winner is histogram equalization, 13.4511% VAL accuracy. |
| Tables 1.2 and 1.3 | Complete VAL tables and locks for nine full sets. TEST cells and 18 confusion matrices await Stage B. |
| Table 1.4 | Complete VAL results and four independent TRAIN rankings, with twelve selected-dimension maps. Twelve TEST cells and related confusion matrices await Stage B. |
| Table 1.5 and figures | Available measured costs and CPU memory documented, with historical/unavailable entries named. Supplementary TEST inference time awaits Stage B. |
| Repository and written submission | This copy lacks Git metadata. Team repository status and `m1-final` are unverified. Report, roster/contribution verification and demonstration rehearsal are pending. |

The unit suite passed 91/91 and `pip check` passed. Supplementary preflight passed for all 30 cases. The original final-evaluation switch remains `False`. The final PDF and Milestone 2 were left for later.
