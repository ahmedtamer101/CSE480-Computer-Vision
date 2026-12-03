# CSE480 Milestone 1 team handover audit

2 December 2026

## Scientific findings

| Area | Evidence and disposition |
|---|---|
| Color | Ubuntu 24.04 reproduced all 7,349 rows bit for bit. The two Windows environments each had the same 101 residual rows and 102 affected skewness or kurtosis cells. Maximum absolute error was 9.54e-7 and maximum relative error was 3.17e-6. The Linux and Windows standardized pixel arrays matched in all 102 affected cells. The first divergence was NumPy's float32 exponentiation before reduction. The published cache remains the benchmark reference. |
| Color impact | In-memory substitution of fresh Color in the three affected feature sets produced 0 changes across 24,288 decisions from 33 fixed VAL cases. The two extractors emitted the same Color values for all 7,349 images. This audit made no numerical source change. |
| LBP | Corrected histogram-equalized LBP reproduced every final row (2,944 TRAIN, 736 VAL, 3,669 TEST). Both authoritative composites include those exact columns. The 225 residual rows are from the archived legacy baseline TRAIN and VAL comparison. Legacy float bilinear interpolation can flip ties. Available pixel-stage experiments do not identify the original trigger for these 225 rows. |
| SIFT-200 | The original fitted vocabulary has SHA-256 `a0d1b88987cd9482f6eaa7f3b454ef58632515cdc01792bac7a01126051d4680`. The Linux reference reproduced 2,944/2,944 TRAIN histograms. Windows reproduced 2,805/2,944. In all 139 mismatches a different subset of equal-response cutoff descriptors can account for the archived bins. Independent float64 assignments agreed with the restored estimator in all 139 rows. |

The detailed evidence identifies each Color image, row and column and each Windows SIFT mismatch. The original extractors, feature caches and experimental results keep their recorded checksums. The geometric tie-order probe produced identical histograms across Linux and Windows for all 2,944 TRAIN rows. It would change 144 published TRAIN rows. Adopting it would require a separately versioned feature representation, new caches and new VAL evaluation. The production SIFT ordering is preserved. [Detailed cache and cutoff evidence](milestone1_handover_evidence/README.md) · [Earlier numerical fixes and SIFT provenance](milestone1_experiment_revision_log.md)

## Scientific validation

- **103/103** complete unit tests and **12/12** independent numerical fixtures passed.
- Verified 27 feature matrices, 37 labels, three disjoint image-ID sets, contiguous dictionaries and exact handcrafted/ALL component slices. All 390 protected paths and SHA-256 digests matched the established snapshot, including the restored SIFT-200.
- **102/102 VAL score pairs** reproduced, with **75,072/75,072** decisions preserved under the prior standardization fix. The separate Color substitution compared fixed columns and KNN settings and fitted each scaler on TRAIN only.
- Published-evidence checks verified all 186 historical hashes, the six original cases, the 30 supplementary TEST confusion matrices and score pairs, and the original and revised VAL locks. TEST checks used the saved artifacts. The dataset/split audit confirmed ordered labels and disjoint image IDs. Source and tests checked TRAIN-only fitting for scaling and SIFT. The mRMR records use TRAIN rankings and the same locked VAL selectors.

## Handover package

| Item | Verified value |
|---|---|
| ZIP path | `D:\s7\vision\project\CSE480_Starter_Project\CSE480_Milestone1_Team_Handover_v1.0.zip` |
| ZIP size | 485,674,261 bytes (463.18 MiB) |
| Uncompressed entry size | 639,692,624 bytes (610.06 MiB) |
| ZIP SHA-256 | `4af842c6145c55df0394311f25ff1682ffcab13318b0f862a8b4c08925904df7` |
| Entries | 494 project files and `SHA256SUMS.txt` |

The ZIP contains the source, tests, ten notebooks, extraction and verification scripts, fixed split indices and labels, feature caches and dictionaries, fitted SIFT-200 model and metadata, KNN and mRMR locks and settings, saved results and figures, pinned dependency lists, and the team setup guide. The historical matrices retain their original paths for audit coverage. The setup guide distinguishes them from the authoritative caches. The ZIP excludes the raw dataset archives, local virtual environments, bytecode, Git metadata and temporary work files. This distribution audit is stored alongside the source so it can record the ZIP's final digest and size.

For raw reproduction, teammates need the official Oxford JPEG and annotation archives. Cached checks and Notebook 10 use the files in the ZIP. Obtain the course assignment PDF through the course. [Team setup and data instructions](../TEAM_SETUP.md)

## Clean extraction

Extracted the completed ZIP into a new directory and compared every packaged path and digest against its project source. Installed all 27 pinned Windows dependencies in an empty Python 3.14.7 virtual environment using uv. The dependency check, 103 unit tests, 12 independent fixtures, package manifest, authoritative cache verifier and archived-results verifier all passed from that extraction. The cached demo executed its seven code cells in order in a shared Python namespace. Interactive Jupyter is optional.

The existing SIFT verifier ran from the extracted directory under Ubuntu 24.04 with a fresh Python 3.12 environment installed from the Linux pins. OpenCV and BLAS ran with one thread. The packaged vocabulary path resolved and the original SHA-256, metadata and all 2,944 TRAIN histograms matched.

**GO for team handover.** Use the documented Linux environment for exact raw Color and SIFT reproduction. The Windows deviations and the unresolved legacy LBP baseline differences are documented with their scope. The published metrics, locks and feature caches retain their authenticated bytes.
