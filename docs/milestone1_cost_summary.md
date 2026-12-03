# Milestone 1 timing and memory evidence

The first three tables use historical measurements from the named exports and on-disk `.npy` sizes. The final section adds separately measured TRAIN/VAL costs for the scientific revision. Historical process peak memory and GPU peak memory remain unavailable.

## Extraction and cache storage

Times are the recorded mean milliseconds per image for each split. Cache storage is the exact file-byte sum for the three feature and three label arrays, displayed in MiB (1 MiB = 1,048,576 bytes). File headers are included. The sizes cover the artifacts on disk. They cannot establish peak RAM or GPU memory.

| Feature set | TRAIN ms/image | VAL ms/image | TEST ms/image | Cache bytes | Cache MiB | Measurement scope |
|---|---:|---:|---:|---:|---:|---|
| Color | Unavailable | Unavailable | Unavailable | 2,705,200 | 2.58 | No Color timing export |
| LBP | 12.731 | 13.290 | 12.734 | 5,056,880 | 4.82 | Original LBP extraction |
| GLCM | 9.393 | 8.622 | 9.232 | 1,235,400 | 1.18 | Original 40-D GLCM extraction |
| Standard HOG | 12.083 | 11.893 | 12.278 | 51,914,104 | 49.51 | Standard HOG extraction |
| Pooled HOG | 11.040 | 10.922 | 11.302 | 4,292,584 | 4.09 | Pooled HOG extraction |
| All handcrafted | Unavailable | Unavailable | Unavailable | 64,965,928 | 61.96 | No end-to-end measurement |
| Frozen ViT-B/16 | 10.791 | 11.614 | 11.781 | 22,635,688 | 21.59 | Batched extraction on Tesla T4 |
| SIFT-BoVW-200 | 1.407 | 1.224 | 1.142 | 5,938,760 | 5.66 | Histogram encoding from cached descriptors |
| ALL (concatenated) | Unavailable | Unavailable | Unavailable | 93,421,256 | 89.09 | No end-to-end measurement |

The 200-word vocabulary metadata records **1.220223 s** of TRAIN vocabulary fitting on the sampled descriptors. SIFT keypoint detection, descriptor construction and I/O cost for the 200-word workflow are unavailable. The legacy 64-word timing export belongs to a different pipeline. ViT used a Tesla T4 and batch size 16. The locked KNN run records Windows, Python and NumPy versions with batch size 128. Processor model, RAM capacity, and historical non-ViT extraction hardware details are unavailable in the consulted export records.

Sources: [saved extraction timing](../results/final_test_evaluation/extraction_timing.csv), [ViT metadata](../features/vit_model_metadata.json), [SIFT vocabulary metadata](../models/sift_bovw_vocabulary_200_required_224_max200_metadata.json), and the feature cache sizes in `features/`.

## Saved KNN prediction times for the six benchmark configurations

These are distance-and-voting times on already scaled vectors. The archived VAL and TEST runs are separate measurements. TEST total covers 3,669 images. Selected-feature values are sliced from full caches, so the mRMR variants have no separate persisted feature matrices to count as storage.

| Configuration | Features | VAL ms/image | TEST ms/image | TEST total s |
|---|---:|---:|---:|---:|
| Handcrafted full | 2,208 | 0.825 | 0.315 | 1.157 |
| Handcrafted mRMR-100 | 100 | 0.155 | 0.040 | 0.149 |
| ViT full | 768 | 0.374 | 0.104 | 0.380 |
| ViT mRMR-100 | 100 | 0.162 | 0.046 | 0.169 |
| SIFT-BoVW-200 full | 200 | 0.194 | 0.056 | 0.207 |
| SIFT-BoVW-200 mRMR-100 | 100 | 0.160 | 0.054 | 0.199 |

Sources: [saved inference timing](../results/final_test_evaluation/inference_timing.csv), [measurement notes](../results/final_test_evaluation/reproducibility_metadata.json), and [accuracy versus prediction cost for the six saved points](milestone1_assets/saved_test_accuracy_vs_prediction_cost.png). The plot covers the available one-time inference results. End-to-end time and the cost of unmeasured configurations remain unavailable.

## mRMR selection and per-k inference

Each selection measurement is one TRAIN-only top-100 ranking. The same ranking supplies prefixes 20, 50 and 100. Separate selector durations for individual prefixes are unavailable. VAL inference is independently timed for each evaluated prefix.

| mRMR family | Shared TRAIN ranking s | VAL ms/image k=20 | k=50 | k=100 |
|---|---:|---:|---:|---:|
| Handcrafted | 148.044 | 0.149 | 0.162 | 0.155 |
| ViT-B/16 | 43.901 | 0.156 | 0.149 | 0.162 |
| SIFT-BoVW-200 | 8.605 | 0.152 | 0.158 | 0.160 |
| Legacy ALL-3176 (exploratory) | 51.838 | 0.201 | 0.053 | 0.046 |

Sources: [independent mRMR runs](../results/mrmr_independent_summary.csv) and [legacy ALL runs](../results/mrmr_all_val.csv).

## New measurements on the corrected pipeline

Windows 11, Intel Core i7-13650HX and 16,873,545,728 bytes of system RAM. The extraction sample used one warmup followed by 32 original TRAIN images at saved matrix rows 1–32. It used one OpenCV thread and one BLAS thread. Timings below start at decoded RGB and exclude file I/O. The handcrafted stage includes the Color cost and concatenates all five blocks. SIFT used the required 224×224 input and at most 200 descriptors of 128 values each. The sampled SIFT stage excludes encoding, so the separate archived encoder time cannot establish a same-run end-to-end total. The process peaked at 198.35 MiB, including imports and decoded sample images. [Per-image timings](../results/milestone1_train_cost_v2/train_extraction_by_image.csv), [benchmark metadata](../results/milestone1_train_cost_v2/reproducibility.json).

| Measured stage | Mean ms/image | Median ms/image |
|---|---:|---:|
| Color preprocessing and extraction | 2.706 | 2.692 |
| Handcrafted preprocessing, extraction and concatenation | 15.592 | 15.674 |
| SIFT grayscale and resize | 1.767 | 1.793 |
| SIFT keypoint detection and descriptor extraction | 10.627 | 10.690 |

For selected equalized LBP, preprocessing and descriptor extraction respectively averaged 1.696 and 1.008 ms/image on 2,944 TRAIN rows, and 1.656 and 1.026 ms/image on 736 VAL rows. The isolated feature-only TEST cache averaged 1.934 and 1.067 ms/image in the same stages. It ran after the VAL lock and generated no TEST inference or metrics. All nine preprocessing variants have separate phase timings. [TRAIN/VAL timings](../features/milestone1_revision_v2/feature_manifest.json), [feature-only cache timings](../features/milestone1_revision_v2/test_only/feature_manifest.json).

| Full set | Revised peak worker MiB | Selected revised KNN VAL ms/image |
|---|---:|---:|
| Color | 162.7 | 0.210 |
| LBP | 169.2 | 0.557 |
| GLCM | 159.8 | 0.228 |
| Standard HOG | 357.1 | 0.347 |
| Pooled HOG | 166.8 | 0.168 |
| All handcrafted | 410.4 | 0.404 |
| ViT-B/16 | 240.4 | 0.232 |
| SIFT-BoVW-200 | 174.2 | 0.172 |
| ALL concatenated | 524.1 | 0.509 |

The Windows peak working set includes one isolated worker's imports, memory-mapped arrays, all classifier settings and any selection or ablation that worker ran. It is a process-level peak. The revised grid records separate setup and measured inference for each of 72 K/distance cases on 736 VAL queries. It also records revised independent k=20/50/100 inference timings and one new 35.307 s TRAIN ranking for handcrafted. ViT and SIFT reused their prior rankings. Historical per-setting classifier timings, historical peak RAM, GPU peak and full raw-image ViT/SIFT/ALL timing are unavailable. Cache storage, descriptor extraction, vocabulary fitting, feature selection and distance-and-vote costs have distinct scopes and should stay separate in Table 1.5. [Per-setting grid](../results/milestone1_revision_v2/knn_grid_val.csv), [mRMR timings](../results/milestone1_revision_v2/independent_mrmr_val.csv), [worker peaks](../results/milestone1_revision_v2/cost_memory.csv), [VAL accuracy-versus-cost plot](milestone1_assets/revision_v2/knn_val_accuracy_vs_prediction_cost.png).
