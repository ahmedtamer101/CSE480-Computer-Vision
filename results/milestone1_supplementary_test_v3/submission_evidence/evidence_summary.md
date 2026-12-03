# Milestone 1 Tables 1.1–1.5 evidence

Supplementary run for the 30 cases under SHA-256 `3e504421dedeb1a4571f105ac2f1620d737ff9985391525df9656fd82f687689`. The six earlier TEST outcomes retain their own historical protocol. All scores and measured costs below come from saved artifacts.

## Table 1.1 · Preprocessing

Euclidean 1-NN over 170 LBP features. The fixed descriptor and classifier isolate each preprocessing alternative. Timing covers TRAIN/VAL preprocessing and extraction as separate stages.

| Variant | VAL accuracy | VAL macro-F1 | Preprocess + extract (ms/image) |
|---|---:|---:|---:|
| Baseline 128x128 | 11.9565% | 0.112898 | 2.665 |
| Mean filter 3x3 | 13.1793% | 0.128338 | 2.671 |
| Gaussian filter 5x5 | 12.5000% | 0.123126 | 2.709 |
| Median filter 3x3 | 10.0543% | 0.097893 | 3.811 |
| Histogram equalization (selected) | 13.4511% | 0.128018 | 2.699 |
| Contrast stretching | 11.9565% | 0.114488 | 2.660 |
| Intensity normalization | 11.9565% | 0.112898 | 2.639 |
| Resize 96x96 | 12.6359% | 0.122204 | 2.238 |
| Resize 64x64 | 8.0163% | 0.079225 | 1.986 |

[Complete Table 1.1](table_1_1_preprocessing.csv) · [Before/after examples](../../../features/milestone1_revision_v2/figures/preprocessing_before_after.png) · [Histograms](../../../features/milestone1_revision_v2/figures/preprocessing_histograms_by_units.png) · [VAL ablation plot](../../../docs/milestone1_assets/revision_v2/preprocessing_ablation_val_accuracy.png)

## Table 1.2 · Full feature sets

Scores are accuracy / macro-F1. Each TEST case has a 37×37 integer confusion matrix and a labeled visualization.

| Feature set | Width | 1-NN VAL | 1-NN TEST | KNN VAL | KNN TEST |
|---|---:|---:|---:|---:|---:|
| Color | 90 | 12.7717% / 0.121039 | 5.2058% / 0.052541 | 13.7228% / 0.131761 | 5.4783% / 0.055675 |
| LBP | 170 | 13.4511% / 0.128018 | 7.4952% / 0.075548 | 14.4022% / 0.138422 | 7.6588% / 0.077000 |
| GLCM | 48 | 6.6576% / 0.067394 | 5.9962% / 0.059947 | 8.5598% / 0.076363 | 6.0507% / 0.056502 |
| Standard HOG | 1764 | 6.3859% / 0.064699 | 6.1597% / 0.059711 | 12.7717% / 0.120175 | 9.6757% / 0.093741 |
| Pooled HOG | 144 | 8.8315% / 0.088448 | 5.6964% / 0.057472 | 9.5109% / 0.092638 | 7.1682% / 0.071360 |
| All handcrafted | 2216 | 11.5489% / 0.111020 | 8.2856% / 0.081329 | 15.8967% / 0.150537 | 11.2565% / 0.111135 |
| Frozen ViT-B/16 | 768 | 91.1685% / 0.912557 | 89.6975% / 0.895891 | 92.5272% / 0.925101 | 90.5151% / 0.903743 |
| SIFT-BoVW-200 | 200 | 7.2011% / 0.069702 | 5.8327% / 0.058916 | 12.2283% / 0.113521 | 10.0845% / 0.091176 |
| ALL (concatenated) | 3184 | 73.0978% / 0.722541 | 72.0087% / 0.706591 | 83.9674% / 0.837634 | 81.9024% / 0.815221 |

[Complete Table 1.2](table_1_2_feature_sets.csv) · [Confusion matrices and PNGs](../confusion)

## Table 1.3 · KNN grid

Each full feature set has 8 measured VAL rows (Euclidean and cosine at K=3, 5, 9 and 15), for 72 total. The nine preselected winners have paired TEST scores. Selection used VAL accuracy followed by macro-F1.

| Feature set | K | Distance | Selected VAL accuracy | TEST accuracy |
|---|---:|---|---:|---:|
| Color | 3 | cosine | 13.7228% | 5.4783% |
| LBP | 5 | euclidean | 14.4022% | 7.6588% |
| GLCM | 15 | cosine | 8.5598% | 6.0507% |
| Standard HOG | 5 | cosine | 12.7717% | 9.6757% |
| Pooled HOG | 9 | cosine | 9.5109% | 7.1682% |
| All handcrafted | 15 | cosine | 15.8967% | 11.2565% |
| Frozen ViT-B/16 | 9 | cosine | 92.5272% | 90.5151% |
| SIFT-BoVW-200 | 15 | cosine | 12.2283% | 10.0845% |
| ALL (concatenated) | 15 | cosine | 83.9674% | 81.9024% |

[All 72 grid rows and the nine selected TEST rows](table_1_3_knn_grid.csv) · [VAL accuracy versus K](../../milestone1_comprehensive_v3/submission_evidence/knn_val_accuracy_all_feature_sets.png) · [VAL macro-F1 versus K](../../milestone1_comprehensive_v3/submission_evidence/knn_val_macro_f1_all_feature_sets.png)

## Table 1.4 · mRMR

Four independent TRAIN rankings supply the ordered k=20, 50 and 100 prefixes. Every prefix used its full feature set’s VAL-selected KNN setting. VAL selected k=100 for all four families.

| Feature set | k | VAL accuracy / macro-F1 | TEST accuracy / macro-F1 | TEST µs/image |
|---|---:|---:|---:|---:|
| All handcrafted | 20 | 10.7337% / 0.103042 | 8.9943% / 0.088259 | 158.0 |
| All handcrafted | 50 | 15.7609% / 0.146816 | 11.0657% / 0.108187 | 158.9 |
| All handcrafted | 100 | 17.5272% / 0.163439 | 13.4914% / 0.132327 | 167.2 |
| Frozen ViT-B/16 | 20 | 81.5217% / 0.811050 | 81.4391% / 0.806731 | 155.8 |
| Frozen ViT-B/16 | 50 | 89.6739% / 0.895934 | 88.1984% / 0.879497 | 156.4 |
| Frozen ViT-B/16 | 100 | 90.3533% / 0.902913 | 89.7247% / 0.895276 | 163.6 |
| SIFT-BoVW-200 | 20 | 6.1141% / 0.057892 | 7.0319% / 0.064241 | 154.8 |
| SIFT-BoVW-200 | 50 | 8.8315% / 0.079100 | 7.9586% / 0.069987 | 158.0 |
| SIFT-BoVW-200 | 100 | 9.1033% / 0.082773 | 8.7490% / 0.079204 | 166.9 |
| ALL (concatenated) | 20 | 82.3370% / 0.820745 | 81.5754% / 0.807684 | 158.9 |
| ALL (concatenated) | 50 | 89.1304% / 0.890815 | 87.7078% / 0.874484 | 160.9 |
| ALL (concatenated) | 100 | 89.5380% / 0.894731 | 89.0706% / 0.888303 | 163.2 |

[Complete Table 1.4](table_1_4_mrmr.csv) · [Ordered rankings](../../milestone1_comprehensive_v3/rankings.json) · [Four sweep plots](../../milestone1_comprehensive_v3/submission_evidence/mrmr_val_accuracy_four_representations.png)

## Table 1.5 · Cost

Across the 30 cases, the measured TEST prediction intervals total **146.974 s**. The supplementary process peaked at **771.7 MiB** resident memory, including imports, inputs and figure rendering. Per-case timings separate scaling, neighbor setup and prediction. The table also records the available extraction measurements, four shared TRAIN ranking durations, VAL inference and VAL worker peaks. Unavailable raw-image and GPU measurements are labeled.

[Complete Table 1.5](table_1_5_cost.csv) · [TEST accuracy versus cost](supplementary_test_accuracy_vs_cost.png) · [Reproducibility metadata](../reproducibility.json) · [Verification record](verification.json)
