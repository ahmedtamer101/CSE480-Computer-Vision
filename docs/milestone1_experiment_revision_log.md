# Milestone 1 experiment revision log

December 2, 2026. This log distinguishes the original one-time benchmark, the archived-cache classifier control and the corrected feature pipeline. Both later classifier runs used TRAIN and VAL. The original six TEST result files describe the archived benchmark and were verified against the saved CSV, lock and per-method JSONs.

## Preservation and defects

- The [original SHA-256 manifest](milestone1_original_artifact_sha256.json) lists 186 original files. All match on disk and in the read-only backup `D:\s7\vision\project\CSE480_milestone1_original_94c5ae32.zip`. The [original lock](../results/final_locked_configurations.json) SHA-256 is `94c5ae325dde22f46d8eb320c049f4acec3b593e1c05fe4714ebf4bf08cb53a8`.
- **KNN numerical error.** The archived float32 expanded squared-distance expression can rank a one-ULP difference ahead of an exact Euclidean match. The [revised classifier](../src/cse480/knn_v2.py) subtracts before squaring in float64, clips no distances, sorts exact distance ties by TRAIN row order and reuses the original distance-ordered majority vote. Cosine uses float64 normalized dot products. The grid still uses Euclidean and cosine at K=3, 5, 9, 15 and TRAIN-only scaling. On the archived matrices, 71 of 72 VAL grid rows reproduced both metrics at the published six-decimal precision. The control's Color/cosine/K=15 changed in macro-F1 by about 0.000021, with accuracy and the selected K/distance unchanged. The three original independent mRMR sweeps matched at published precision. The [control grid](../results/milestone1_knn_numeric_v2/knn_grid_val.csv) separates arithmetic effects from changed inputs.
- **LBP numerical error.** The legacy float interpolation can flip mathematically tied bits after a 90° rotation or positive affine intensity change. The [revised circular RIU2 implementation](../src/cse480/lbp_v2.py) uses fixed offsets, center-subtracted bilinear interpolation and a float64 roundoff tolerance. It retains 170 columns across 17 L1-normalized histograms. The revised intensity-normalization case uses float64 pixel z-scores and reproduces the revised baseline scores, as expected for positive affine intensity changes. Independent fixtures cover exact ties and transformation invariance over the valid interior.
- **GLCM and HOG.** The five 40-D GLCM statistics passed analytical fixtures, and the PDF introduces entropy with “such as.” The GLCM implementation and cache remain the historical 40-D descriptor. The revised HOG dictionaries and illustrations identify the actual centers `0°, 20°, …, 160°` and the positive image y direction. The underlying HOG matrices and extractor had the correct voting behavior.

## Source and affected artifacts

The Oxford images and annotations were independently checked against the archive MD5s recorded by TorchVision. The fixed split fingerprints and ordered cached labels matched all 2,944 TRAIN, 736 VAL and 3,669 TEST records. The 37 archived confusion-axis breed names match the annotation class IDs. The [original baseline export](../results/preprocessing_ablation_lbp_metadata.json) records an exact historical cache match. The archived 1-NN control reproduced 12.5000% accuracy and 0.118632 macro-F1 directly on the archived cache. Re-extracting with the legacy algorithm on the current local stack matched 2,763/2,944 TRAIN and 692/736 VAL rows bit for bit. The new build used OpenCV 5.1.0, NumPy 2.5.5 and Pillow 13.0.0. An isolated Windows check with original recorded OpenCV 5.0.0 and NumPy 2.4.6 and the same Pillow reproduced the same match counts. Maximum absolute per-column differences were 0.0020161420 on TRAIN and 0.0020161308 on VAL. Matching those two historical versions alone did not resolve byte-for-byte reproducibility. Extraction-time image IDs for unaffected historical caches are unavailable, so official class order and original cache digests are stronger evidence than independent pixel-level provenance for those blocks.

New TRAIN/VAL outputs cover the nine preprocessing cases and the selected 170-D LBP, 2,208-D handcrafted and 3,176-D ALL features. The corresponding TEST arrays were built only after the revised VAL lock so that the assignment's feature-cache requirement can be met. The TEST cache build applied the frozen preprocessing and concatenated verified existing blocks. It generated no predictions or scores. Color, GLCM, both HOG variants, frozen ViT and SIFT-200 were reused unchanged. The [feature manifest](../features/milestone1_revision_v2/feature_manifest.json), [feature-only TEST manifest](../features/milestone1_revision_v2/test_only/feature_manifest.json) and [VAL lock](../results/milestone1_revision_v2/validation_lock.json) record the sources, fixed row identities and checksums. The VAL lock SHA-256 is `cb2dd5504dd308f005137baabfe9f9d355805439f06137c9d5159342af0c4fa8`.

## New VAL evidence

- [Seven missing archived-cache Euclidean 1-NN rows and the original LBP baseline check](../results/milestone1_archived_cache_1nn_v1/one_nn_val.csv). The original Color result was already in notebook 02.
- Corrected pipeline [1-NN results](../results/milestone1_revision_v2/one_nn_val.csv), [72 KNN VAL settings](../results/milestone1_revision_v2/knn_grid_val.csv) and [selected full-set configurations](../results/milestone1_revision_v2/knn_selected_val.csv). Values below are the highest accuracy then macro-F1 for each distance.

| Full set | Best Euclidean K, VAL accuracy / macro-F1 | Best cosine K, VAL accuracy / macro-F1 |
|---|---:|---:|
| Color | 9, 13.5870% / 0.126079 | **3, 13.7228% / 0.131761** |
| LBP | **5, 14.4022% / 0.138422** | 3, 11.4130% / 0.108936 |
| GLCM | **9, 8.4239% / 0.084114** | 15, 7.8804% / 0.067372 |
| Standard HOG | 5, 6.9293% / 0.068638 | **5, 12.7717% / 0.120175** |
| Pooled HOG | 3, 8.9674% / 0.089923 | **9, 9.5109% / 0.092638** |
| Handcrafted | 3, 11.5489% / 0.109562 | **15, 15.4891% / 0.146624** |
| ViT-B/16 | 3, 91.7120% / 0.916245 | **9, 92.5272% / 0.925101** |
| SIFT-BoVW-200 | 15, 9.5109% / 0.088776 | **15, 12.2283% / 0.113521** |
| ALL | 15, 77.4457% / 0.760916 | **15, 84.1033% / 0.838968** |

At fixed normalized input semantics, Euclidean outperformed cosine for LBP and GLCM. Cosine led on the other seven sets, with its largest absolute gains on ALL and standard HOG. These are comparisons on the fixed split. The near ties for Color, GLCM and pooled HOG give limited evidence of a general distance preference.

- [Nine revised ablations](../results/milestone1_revision_v2/preprocessing_ablation_val.csv). Revised baseline accuracy was 11.9565%. Histogram equalization led at **13.4511% / 0.128018**, and its LBP columns feed both revised composites. The original ablation selected 3×3 mean filtering at 13.7228%, while the archived benchmark retained the original LBP baseline. Revised before/after figures use original TRAIN photo `Sphynx_179`, include both resize histograms and give normalization its own z-score axis. [Example images](../features/milestone1_revision_v2/figures/preprocessing_before_after.png), [histograms](../features/milestone1_revision_v2/figures/preprocessing_histograms_by_units.png).
- [Nine revised independent mRMR rows](../results/milestone1_revision_v2/independent_mrmr_val.csv) and [ranked column metadata](../results/milestone1_revision_v2/independent_rankings.json). Only handcrafted needed a new TRAIN ranking. Its 100 selected features comprise 32 LBP, 32 HOG, 16 Color, 11 pooled HOG and 9 GLCM. The original ranking contained 33 LBP, 33 HOG, 16 Color, 10 pooled HOG and 8 GLCM. The modified LBP block therefore changed selected columns across the composite, while textures and gradients still account for most selected features. ViT and SIFT-200 reused their verified original 100 indices in order. At k=100, revised VAL results are 17.5272% / 0.163439 (handcrafted), 90.3533% / 0.902913 (ViT) and 9.1033% / 0.082773 (SIFT-200). The 100-feature choice won for each family. The separate [legacy ALL sweep](../results/mrmr_all_val.csv) still describes the original concatenation.

## Checks and submission boundary

The [artifact verifier](../scripts/verify_milestone1_revision.py) checked original hashes, the archived six saved score pairs, 16 archived PNGs, 37×37 confusion shapes and per-class support, revised cache hashes, class order, composite columns and both VAL locks. Read-only preflight returned the expected `final_results_exist` guard for the archived path, with no other errors or warnings. The TEST switch stays disabled. The [timing and memory evidence](milestone1_cost_summary.md), [coverage matrix](milestone1_classifier_coverage.csv) and [supplementary TEST plan](milestone1_supplementary_test_plan.md) describe the remaining evidence and scope. The plan was prepared for review only.

## Constant-channel and TRAIN-scaling corrections

**2 December 2026. GO for generating the Milestone 1 report using the authenticated feature caches and published scores.** At the numerical-fix checkpoint, the available SIFT evidence covered the cached histograms and downstream results. The subsequent [SIFT-200 recovery verification](#sift-200-recovery-verified) extends that evidence to exact raw-image extraction on TRAIN under Linux. This decision closes the two numerical findings from the [independent technical review](milestone1_final_technical_review.md).

### Numerical fixes and source provenance

- **Color moments.** Reducing 16,384 identical normalized float32 intensities could round the mean away from the repeated value. The resulting false standard deviation, about `5.96e-8` for mid-gray 100, exceeded the old `1e-8` cutoff and gave skewness −1 and excess kurtosis −2. The extractor now tests equality of channel extrema first. For a constant channel it returns the observed mean and exact zero standard deviation. Skewness and Fisher excess kurtosis involve division by zero in this case, so the descriptor encodes each as zero by convention. Nonconstant normalized uint8 channels keep their published arithmetic. Other nonconstant floating-point channels use float64 moments after shifting and scaling to the unit interval. The 90 columns and histogram definitions are preserved. [Active Color source](../src/cse480/color.py)
- **TRAIN standardization.** Float32 accumulation across 2,944 identical TRAIN entries of 0.4 could give a mean of about 0.4000119 and a spurious population standard deviation of about 0.00001189. Dividing the rounding error by that deviation yielded coordinates near −1. The fitter now identifies constant columns from equal TRAIN extrema, computes population moments from bounded float64 offsets and retains the small residual when the mean lies between two representable floats. The transform receives the TRAIN mask and gives constant columns exact zero in every split, including when a query value differs from TRAIN. Near-constant columns keep their actual scale. The existing fit/transform call form works with the returned mean and scale object. Pass the full fitted scale to preserve the mask and residual. [Active standardization source](../src/cse480/knn.py)

| Source | Published SHA-256 | Corrected SHA-256 |
|---|---|---|
| `src/cse480/color.py` | `63f4e2126205cbb8078fd6048acc7ed43b34f3402b81f5a6260bac5874d95ee1` | `c4b055962882c7e1982531917a67b0735bcba88b55d79507dd6a998701899d8d` |
| `src/cse480/knn.py` | `2acaa058907898116c2c7645780538bfc2cfe47066d92af7ae97fd9c9fac32aa` | `cd25caeb61406b3211d6c4e9a0cc9e008137a99fd9411cc9ac9a178f0d625b4e` |

The two published files are preserved byte for byte under [locked sources](milestone1_locked_sources/src/cse480). Notebook 02 also contains the original inline arithmetic and is part of the historical checksum manifest. Use the active Python modules for corrected extraction and scaling. The [published-evidence verifier](../scripts/verify_milestone1_published.py) checks the two source digests and runs the original verifiers against the corresponding files in a temporary checkout. The [README](../README.md) identifies the current and historical entry points.

### Verification on synthetic and real inputs

| Check | Result |
|---|---|
| Complete project suite | **103/103 passed**. The [independent regression file](../tests/test_final_verification.py) passed **12/12**, including the two previously failing fixtures and six additional cases. They cover black, white, mid-gray, individual RGB and HSV channels, SciPy and analytical reference moments, constant zero and nonzero TRAIN columns, neighboring floating-point values, ordinary variation, float32/float64, fixed TRAIN statistics applied to VAL and rejection of nonfinite input. Dependency check passed. |
| Color on every original image | All **7,349 × 90 = 661,410** corrected output values were bit-identical to the published extractor on the same decoded input. Published-extractor versus cache discrepancies already existed in 37 TRAIN, 12 VAL and 52 TEST rows. Their largest absolute differences were respectively `4.77e-7`, `4.77e-7` and `9.54e-7`. All rows passed the recorded cache comparison tolerance. |
| Standardization on real TRAIN and VAL | No exactly constant TRAIN column occurred in the audited matrices. Higher precision changed some in-memory coordinates by at most `3.37600708e-4`. Maximum absolute error against independent float64 reference standardization was `1.57703572e-6` after casting to float32. |
| Fixed VAL decisions and scores | **75,072/75,072** old/new decisions agreed across 736 images and 102 configurations. All **102/102** accuracy and 37-class macro-F1 pairs matched the saved values to absolute tolerance `2e-15`. The comparison used the 9 baselines, 72 fixed KNN settings, 12 locked mRMR subsets and 9 preprocessing cases. It reused the original rankings, columns and selections. [Read-only numerical verifier](../scripts/verify_milestone1_numerical_fixes.py) |
| Saved TEST evidence | **30/30** supplementary accuracy and macro-F1 pairs matched their stored confusion counts. The original six cases and all 186 historical file checksums also passed using the archived sources. TEST verification used saved evidence. |
| Features and preservation | All 27 matrices passed shape, finite-value, ordered-label and dictionary checks. Both composites matched their source columns on all three splits. Before/after path sets and SHA-256 digests agreed for **389/389** files under `features/` (138), `models/` (3), `results/` (245) and `splits/` (3). The earlier full-image reproduction of corrected LBP remains applicable. |

To reproduce the numerical and historical evidence checks, set `$images` to the complete original Oxford JPEG archive and `$annotations` to the Oxford annotation archive. The numerical verifier stops on the first newly changed Color value, changed VAL decision or inconsistent score.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B scripts/verify_milestone1_numerical_fixes.py --images $images --annotations $annotations
.\.venv\Scripts\python.exe -B scripts/verify_milestone1_published.py --annotations $annotations
```

### SIFT-200 recovery and verification

Notebook 08 saves a joblib dictionary containing the fitted `vocabulary` and its `metadata`. Its exact Colab path is `/content/drive/MyDrive/CSE480/models/sift_bovw_vocabulary_200_required_224_max200.joblib`. The authenticated sidecar records 224×224 grayscale input, up to 200 SIFT descriptors per image, 128 dimensions per descriptor and 100,000 sampled descriptors from the 2,944 TRAIN images. The original MiniBatchKMeans configuration used 200 centers, seed 42, batch size 1,024 and three initializations. It ran under OpenCV 5.0.0 and scikit-learn 1.6.1. [Notebook 08](../notebooks/CSE480_08_SIFT_BoVW_Required_Vocabularies.ipynb) · [Original sidecar](../models/sift_bovw_vocabulary_200_required_224_max200_metadata.json)

| Integrity evidence | SHA-256 |
|---|---|
| Metadata sidecar file | `7cfcda6ff0193f0e2376bc602bc0b0db4004d1f2b08efbe7f9118c8842f24132` |
| Ordered TRAIN indices as little-endian int64 | `b00d574a21730a74d4752d81a2ca4680f28b1c213a97c7586969223463003347` |
| Sampled TRAIN descriptors recorded at fitting | `82610fec46cbdf3c20f865d6e644604d188aef1176adf590bd075f6ff9cc24c2` |

The search covered accessible files on C: and D:, including Downloads, OneDrive, project copies and course export archives. It found the sidecar and the earlier 64-word joblib. No fitted 200-word file was found in the readable listings. Several unrelated archives could not be listed, and the team's Google Drive was unavailable locally. The sidecar contains no digest of the serialized model or ordered centers.

1. In the team's Google Drive, open `My Drive/CSE480/models/` and download the original file named above. If needed, inspect Drive version history, Trash and team backups of that folder. Retain the original file version and any independently archived model SHA-256.
2. Verify the trusted download before placing it in the project. Set `$candidate` to the downloaded joblib and `$images` to the original JPEG archive. Use the recorded extraction library versions for historical reproduction. Include `--expected-sha256` if the backup contains an original model digest.

   ```powershell
   .\.venv\Scripts\python.exe -B scripts/verify_milestone1_sift_vocabulary.py --candidate $candidate --images $images
   ```

3. The [recovery verifier](../scripts/verify_milestone1_sift_vocabulary.py) checks lock and input digests, exact embedded metadata, fitted parameters, TRAIN attributes and the finite 200×128 center array. It then encodes all 2,944 original TRAIN images and requires exact equality with every cached histogram. After it passes, preserve the file under its original name in `models/` and record its Drive version and reported SHA-256. A matching independent original file digest establishes byte identity. Without one, document the provenance and the TRAIN encoding agreement separately.

At this checkpoint, the verifier correctly reported the missing expected file and rejected the available 64-word model. The follow-up below records the result after recovery.

### SIFT-200 recovery verified

**2 December 2026. The SIFT-200 training-cache reproducibility blocker is resolved.** The project owner recovered the fitted Notebook 08 joblib from Google Drive. The browser download metadata identifies `drive.usercontent.google.com` as the download host. The Downloads and local preflight export copies were byte-identical. The verified copy is now at [models/sift_bovw_vocabulary_200_required_224_max200.joblib](../models/sift_bovw_vocabulary_200_required_224_max200.joblib) and has SHA-256 `a0d1b88987cd9482f6eaa7f3b454ef58632515cdc01792bac7a01126051d4680` (504,908 bytes). This digest identifies the recovered file. The historical sidecar does not contain a pre-recovery digest of the model bytes.

The existing verifier loaded the joblib with a restricted loader and authenticated the original input archive, validation lock, sidecar, TRAIN indices, row manifest and cached TRAIN matrix. The joblib's embedded metadata matched the sidecar exactly. Its MiniBatchKMeans estimator contained 200 finite float32 centers of 128 dimensions, fitted on the 100,000-descriptor TRAIN sample with seed 42, three initializations and batch size 1,024. Extraction used 224×224 grayscale inputs and up to 200 SIFT descriptors per image. Under Ubuntu 24.04 with Python 3.12, OpenCV 5.0.0, scikit-learn 1.6.1, NumPy 2.4.6, Pillow 13.0.0 and joblib 1.6.0, **all 2,944 TRAIN histograms matched bit for bit**. The verifier used the 200-word model exclusively.

The equivalent Windows run reproduced 2,805/2,944 rows exactly. Each of the 139 remaining cached histograms was consistent with selecting different orientations among keypoints tied at the 200-descriptor cutoff. The maximum absolute bin difference was about 0.005. Use the verified Linux environment for exact cache reproduction. The verification covered TRAIN and supplied no new same-run SIFT timing or TEST scores.

From the project root in that Linux environment, set `images` to the original Oxford JPEG archive and run:

```bash
python -B scripts/verify_milestone1_sift_vocabulary.py \
  --candidate models/sift_bovw_vocabulary_200_required_224_max200.joblib \
  --images "$images" \
  --expected-sha256 a0d1b88987cd9482f6eaa7f3b454ef58632515cdc01792bac7a01126051d4680
```
