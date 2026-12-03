# CSE480 Milestone 1 requirements audit

This file records the v2 audit snapshot. The owner's expanded scope and the current Stage A evidence are documented in the [comprehensive revision status](milestone1_comprehensive_stage_a.md).

**Assessment as of December 2, 2026:** The archived six-case benchmark is verified. The corrected pipeline is locked on VAL, with all revised split caches and both evidence tracks preserved. The submission is **not ready for final report writing** until the TA resolves the remaining held-out and methodology scope. [Experiment revision log](milestone1_experiment_revision_log.md), [supplementary TEST plan](milestone1_supplementary_test_plan.md).

## Authority and scope

- The [assignment PDF](../../../../Project%20Description_Fall%2026.pdf) has five pages numbered in physical order. Page 1 gives the dataset and protocol, pp. 2–3 specify Milestone 1, and p. 5 specifies the shared submission requirements. Page 4 and the Milestone 2 portions of p. 5 are outside the audit. The cross-milestone accuracy-versus-cost bullet on p. 5 is included for its Milestone 1 portion.
- **User-supplied TA clarification:** Rank handcrafted (2,208), ViT (768) and SIFT-BoVW (200) independently using TRAIN. Compare 20, 50 and 100 features within each method. This instruction conflicts directly with p. 3 §6, which says “Apply it to ALL,” and with the selection target specified in Table 1.4. The independent VAL protocol passes under the stated clarification. No external TA message was supplied for independent verification.
- **Separate written obligations:** The PDF still calls for saving concatenated ALL matrices (p. 2 §5) and includes ALL in the full-feature classifier comparison (p. 3 Table 1.2). The caches exist. The TA clarification as supplied does not expressly waive ALL in Table 1.2, classifier coverage for the individual handcrafted blocks, or the requirement to report TEST values for each k in Table 1.4.
- **Audit limits:** The review used source code, saved artifacts, test output, and read-only integrity checks. The user authorized this audit only. Deadline planning uses Thursday, December 3, 2026, supplied previously by the user. The PDF gives qualitative individual assessment criteria and contains no explicit deadline, upload platform, numeric grading weights, or required commit-host URL.

## Compliance matrix

[Detailed 75-row matrix](milestone1_compliance_matrix.csv). The initial audit recorded 35 PASS, 24 PARTIAL, 12 FAIL and 4 NOT VERIFIABLE. The current counts below include the safe follow-up. The matrix records A (must fix), B (TA clarification) or C (documentation or optional improvements) and the VAL, TEST and locked-result consequences for every open item. Its counts include three separately labeled user/TA rows and individual report sections. They measure coverage rather than a weighted grade.

| Status | Count | Meaning |
|---|---:|---|
| PASS | 47 | Direct evidence covers the checked requirement within its stated scope. |
| PARTIAL | 14 | Implementation or evidence exists, with incomplete coverage, documentation or a plausible interpretation difference. |
| FAIL | 11 | A required deliverable or evidence item is absent. Several FAIL rows reflect the intentionally deferred report. |
| NOT VERIFIABLE | 3 | The evidence needed to establish the claim was unavailable in the audited workspace. |

## Exact GLCM wording and decision

Page 2, Milestone 1 §2, Family B (texture) reads:

> GLCM statistics such as contrast, homogeneity, energy, correlation, and entropy; choose the distances and angles.

“Such as” introduces illustrative examples. That sentence does not explicitly require every listed statistic or state a minimum statistic count. Entropy is **one of several illustrative examples in the wording**. Whether the TA expects it for grading remains unconfirmed. The existing descriptor uses contrast, dissimilarity, homogeneity, energy and correlation at distances 1 and 2 and angles 0°, 45°, 90° and 135°. Entropy is absent. Dissimilarity is a different statistic.

If entropy is mandatory, first obtain approval for a versioned correction:

1. Define entropy on nonzero probabilities of each normalized GLCM. Add unit tests for known distributions and update the versioned dictionary. Appending eight entropy values gives 48 GLCM columns, 2,216 handcrafted columns and 3,184 ALL columns. Replacing dissimilarity keeps widths but changes values.
2. For the fixed sample order, recompute the GLCM feature cache from original images for each required split. The saved five summaries cannot reconstruct the co-occurrence distribution. Rebuild the dependent handcrafted and ALL cache blocks, dictionaries and checksums. Verify dataset row alignment. Reuse unchanged Color, LBP, both HOGs, ViT and SIFT inputs and fixed labels.
3. On the new TRAIN/VAL features, refit scalers and redo affected 1-NN and full KNN VAL comparisons and setting selection for GLCM, handcrafted and ALL where required. Refit the independent handcrafted mRMR ranking and rerun k=20/50/100 VAL comparisons. Refit concatenated ALL mRMR only if that versioned comparison is required. The independent ViT and SIFT rankings and the fixed-LBP ablation have no dependency on GLCM.
4. Preserve the current results under their original settings. If revised-feature TEST scores are required, get separate authorization for a newly locked protocol before predicting. The existing handcrafted full and handcrafted mRMR TEST scores apply to the 40-D GLCM representation. Generating a revised TEST feature cache and evaluating a revised model are distinct operations and both would be outside this audit.

## Classifier coverage for Tables 1.2–1.4

The [21-row classifier matrix](milestone1_classifier_coverage.csv) enumerates the nine full sets and the twelve mRMR subset cases (three historical ALL cases and nine independent cases). Full-set rows give 1-NN VAL and TEST, the tuned KNN VAL setting, tuned KNN TEST and the confusion evidence. The source column identifies each saved result. Scores are copied from authentic outputs; missing entries remain text. The CSV renders saved ratios as percentages for accuracy.

- **Table 1.2, p. 3 §8:** Nine full sets. Required per set are feature count, Euclidean 1-NN and tuned KNN accuracy/macro-F1 on VAL and TEST, plus confusion evidence. The two original 1-NN VAL rows and the seven archived-cache VAL additions now cover all nine. There are zero saved 1-NN TEST rows and three saved full-set KNN TEST rows. [Archived-cache 1-NN supplement](../results/milestone1_archived_cache_1nn_v1/one_nn_val.csv).
- **Table 1.3, p. 3 §§7–8:** All nine full sets have the eight VAL K/distance combinations. The three saved full-set KNN TEST runs cover all handcrafted, ViT and SIFT-200. The other six full-set TEST results are missing. [All nine KNN accuracy curves](milestone1_assets/knn_val_accuracy_all_feature_sets.png) and [macro-F1 curves](milestone1_assets/knn_val_macro_f1_all_feature_sets.png) reproduce the saved grid values. Individual panels use their own y scales.
- **Table 1.4, p. 3 §§6–8:** The PDF says apply mRMR to ALL and lists VAL and TEST accuracy for each k using the Table 1.3 KNN setting. The legacy ALL run contains three VAL rows and no TEST outcome. The user-supplied TA clarification calls for three independent sweeps; all nine VAL rows exist, and the k=100 winner for each method has a saved TEST outcome. Under that clarification the need for k=20/50 TEST is unconfirmed. No separate 1-NN or new grid is specified in Table 1.4 itself. The broader “every feature set” language is listed for TA confirmation.
- **Search boundary:** Reviewed local result CSVs, per-method JSONs, notebook outputs 01–09, downloaded copies of notebooks 01–02, the starter archive, project/Drive exports and candidate dataset archives. The seven new 1-NN rows use authentic archived features. The older SIFT-64 results describe separate settings. No additional prior TEST measurements were located.

## Completed safe submission work

- The [cached descriptor figure](milestone1_assets/cached_train_descriptor_examples.png) displays saved RGB/Hue and LBP histograms, GLCM values and pooled HOG orientation glyphs. The [original TRAIN image figure](milestone1_assets/revision_v2/train_original_descriptor_examples.png) illustrates revised LBP, pooled HOG and capped SIFT on three verified source JPEGs. The [revised histograms](../features/milestone1_revision_v2/figures/preprocessing_histograms_by_units.png) include both resize cases and a separate z-score scale.
- The [cost summary](milestone1_cost_summary.md) separates historical extraction, encoding, selection and KNN inference from new TRAIN/VAL measurements. New evidence includes all per-K times, CPU working-set peaks and original-TRAIN sample costs for Color, handcrafted and SIFT. Missing historical costs and GPU memory are marked explicitly.
- The [read-only demo](../notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb) rebuilds archived Table 1.1 and the ViT Table 1.3 panel, and reads the revised preprocessing winner. All six code cells ran from both launch locations without fitting or predicting. Rehearse once in the intended Jupyter interface.
- The [README](../README.md) documents dependencies, review instructions and artifact scope. `pip check` passed. This working directory is outside a Git checkout. The submission repository and `m1-final` tag could not be verified. No Git action was taken.

## Technical evidence

| Area | Audit finding |
|---|---|
| Splits and leakage | Notebook 01 uses torchvision Oxford-IIIT Pet, an 80/20 breed-stratified split of the official trainval partition, and seed 42. TRAIN and VAL indices are disjoint and partition all 3,680 rows. The ordered TEST index covers the separate 3,669-image official partition. All 37 labels appear in every split. Cached count ranges by breed are 74–80 TRAIN, 19–20 VAL and 88–100 TEST. The three fingerprints match the final provenance. Code fits the scalers, vocabulary and selector on TRAIN. |
| Alignment and caches | Official Oxford annotations independently matched all 7,349 cached labels in order and the 37 confusion-axis names. Revised LBP and composites have exact row manifests and verified block composition for every split. The unchanged historical blocks lack extraction-time image IDs to independently rule out same-class permutations. |
| Preprocessing | Both runs tested nine one-factor variants with fixed-LBP Euclidean 1-NN. The historical mean-filter winner was 13.7228%, while the archived benchmark uses original unfiltered LBP. The revised equalization winner is 13.4511%, and it feeds revised handcrafted and ALL. Mean and Gaussian kernels are manual with OpenCV applying convolution. The revision log records the legacy baseline reproduction limit. |
| Handcrafted | Color has 90 features, LBP 170, GLCM 40, HOG 1,764 and pooled HOG 144. All extractors use hand-written descriptor logic. GLCM uses contrast, dissimilarity, homogeneity, energy and correlation over two distances and four angles. Entropy appears in the PDF's examples and is absent in the implementation and all current cached GLCM columns. |
| ViT | Frozen torchvision ViT-B/16 uses `IMAGENET1K_V1`, an Identity head and one 768-D pre-head vector. The checkpoint transform uses resize to 256 then center crop to 224 with ImageNet normalization, an exact recipe worth documenting against the PDF's resize wording. |
| SIFT-BoVW | Corrected model uses OpenCV SIFT on 224×224 images, at most 200 descriptors per image, a shared TRAIN sample and MiniBatchKMeans. Best saved VAL accuracy per vocabulary is 11.1413% (100), 12.2283% (200) and 11.0054% (500). The 200-word model won with cosine and K=15. Cached 200-D rows are all nonnegative and L1-normalized within tolerance. The 200-word model metadata exists locally. The original fitted centers are not present locally. The 64-word artifacts are historical. |
| Classifiers | All nine archived full-set 1-NN results and 72 tuned VAL cases exist. The revision repairs Euclidean cancellation and makes distance ties deterministic, then records all nine 1-NN and 72 tuned VAL rows separately. Full-set TEST lacks nine Euclidean 1-NN and six tuned KNN rows. |
| mRMR | `mrmr-selection==0.2.8` ranks on TRAIN with 20/50/100 prefixes. Revised handcrafted has a new ranking and still chooses 100. The unchanged ViT and SIFT-200 ranks were verified and reused. All original rankings and the separate legacy ALL run are preserved. |
| Cost | New per-setting VAL prediction times, scope-defined process peaks and sampled TRAIN extraction supplement the historical evidence. Total original raw-image processing and GPU peak memory remain unavailable. |

## Saved final results

Source: [saved final comparison](../results/final_test_evaluation/final_val_vs_test.csv). Accuracy values below use percentage display. Prediction time measures K-NN distance calculation and voting for the full TEST split after feature extraction and scaling.

| Locked configuration | VAL accuracy | TEST accuracy | VAL macro-F1 | TEST macro-F1 | TEST prediction |
|---|---:|---:|---:|---:|---:|
| Handcrafted full | 15.2174% | 11.0112% | 0.146294 | 0.108777 | 1.157 s |
| Handcrafted mRMR-100 | 18.3424% | 14.0093% | 0.175602 | 0.137858 | 0.149 s |
| ViT full | 92.5272% | 90.5151% | 0.925101 | 0.903743 | 0.380 s |
| ViT mRMR-100 | 90.3533% | 89.7247% | 0.902913 | 0.895276 | 0.169 s |
| SIFT-BoVW-200 full | 12.2283% | 10.0845% | 0.113521 | 0.091176 | 0.207 s |
| SIFT-BoVW-200 mRMR-100 | 9.1033% | 8.7490% | 0.082773 | 0.079204 | 0.199 s |

- Exactly six method JSONs and CSV rows agree with the lock and each other. Each saved confusion array has shape 37×37, uses numeric order 0–36, contains nonnegative counts, and sums to 3,669 with matching per-class row support. All 16 final PNGs are readable. The audit did not recalculate TEST accuracy or F1 from the matrices.
- Lock SHA-256: `94c5ae325dde22f46d8eb320c049f4acec3b593e1c05fe4714ebf4bf08cb53a8`. The three ranking file hashes matched both the lock and reproducibility metadata. Read-only preflight produced the expected `final_results_exist` protection for the completed run, with no other errors. The saved pre-run report still documents the original pass. `FINAL_EVALUATION_ENABLED` is `False`.
- `python -B -m unittest discover -s tests -q` passed **86/86**. Nine new independent fixtures cover stable neighbors, LBP ties and invariance, analytical GLCM properties, Color moments, HOG interpolation, histogram equalization and BoVW assignment. `pip check` passed.

**Validity decision:** The six saved outcomes document the precise feature definitions and classifier used for the archived evaluation. Two numerical implementation defects were corrected in a separate revision, with supervised experiments ending at VAL. The revision has a different feature definition and search arithmetic. Its TEST evidence is limited to feature arrays. Any new held-out scores require an explicit scope decision and separate authorization.

See the [prioritized issues](milestone1_remaining_issues.md) and the [submission checklist](milestone1_submission_checklist.md).
