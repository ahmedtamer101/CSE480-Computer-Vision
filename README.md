# CSE480 Machine Vision — Milestone 1

Oxford-IIIT Pet classification with 2,944 TRAIN, 736 VAL and 3,669 official TEST images across 37 breeds. The comprehensive revision uses 2,216 handcrafted features including 48 GLCM values, a 768-D frozen ImageNet ViT-B/16 embedding, a 200-word SIFT bag of visual words and their 3,184-D concatenation. It uses fixed split indices, NumPy nearest neighbors, and TRAIN-only scaling, vocabulary fitting and feature selection.

## Local review and demonstration

For a fresh teammate setup, use [TEAM_SETUP.md](TEAM_SETUP.md). It identifies the authoritative caches, installs the verified environments and runs the package checks and cached demo.

The [handover evidence](docs/milestone1_handover_evidence/README.md) covers raw-image Color, corrected LBP and SIFT-200 reproduction, including platform-dependent behavior.

From the repository root, use the project's Python environment. The review was verified on Python 3.14.7. The review generator and demo use Python 3.11 or later.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Open the [cached demonstration notebook](notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb) with Python 3.11+, NumPy, and threadpoolctl. It covers all five result tables. Table 1.3a recomputes all 72 VAL accuracy and macro-F1 pairs using cached TRAIN and VAL vectors. The other tables display saved report evidence, including supplementary TEST scores, confusion-matrix paths, and scoped timing and memory measurements. For Colab, select a CPU runtime and set the working directory to a project copy with the Git LFS caches downloaded. Historical extraction notebooks 01–09 may require Colab/Drive, Torch and TorchVision.

The [interactive inference notebook](notebooks/CSE480_11_Interactive_Live_Inference_Demo.ipynb) explains a cached VAL prediction or classifies one new photo. Mode A runs offline with the project caches, NumPy, Pillow, Matplotlib, and threadpoolctl. An optional Oxford image directory or archive supplies thumbnails. Mode B adds PyTorch, TorchVision, and the official ViT-B/16 IMAGENET1K_V1 checkpoint. In Colab, set `PROJECT_DIR` to the extracted project or Git LFS checkout and select **Colab upload** in the Mode B controls.

To regenerate the review CSV and figures from the saved inputs, run:

```powershell
.\.venv\Scripts\python.exe -B scripts/prepare_milestone1_review_assets.py
```

Review outputs land under `docs/`. The generator reads saved metrics and feature values and prepares descriptor illustrations from TRAIN examples. With `--images <official-images.tar.gz>` it can also render examples from the original JPEGs. It fits no model and performs no TEST inference.

## Artifact map

| Path | Contents |
|---|---|
| `src/cse480/` and `tests/` | Handwritten descriptors, NumPy classifiers, mRMR integration, integrity checks and tests |
| `splits/` and `features/` | Original index files, cached matrices and labels, feature JSON dictionaries and provenance |
| `models/` | The recovered Notebook 08 SIFT-200 vocabulary and metadata, plus the legacy SIFT-64 model. See the [SIFT-200 recovery verification](docs/milestone1_experiment_revision_log.md#sift-200-recovery-verified) for the model checksum and Linux reproduction environment. |
| `results/` | Original VAL grids, rankings, ablation artifacts and the frozen configuration |
| `results/final_test_evaluation/` | Completed one-time six-configuration results, confusion matrices, timings and provenance |
| `results/milestone1_archived_cache_1nn_v1/` | Seven supplemental Euclidean 1-NN VAL results and the archived LBP baseline check |
| `features/milestone1_revision_v2/` | Revised LBP, handcrafted and ALL caches and row manifests. `test_only/` holds feature arrays for the frozen VAL-selected preprocessing. |
| `results/milestone1_revision_v2/` | Revised VAL lock, full classifier grids, preprocessing ablation, independent mRMR and measured VAL costs |
| `features/milestone1_comprehensive_v3/` | GLCM-48, handcrafted-2216 and ALL-3184 caches on three fixed splits, dictionaries and row manifests |
| `results/milestone1_comprehensive_v3/` | Current VAL lock, all four ranking maps and Stage A tables and figures under `submission_evidence/` |
| `results/milestone1_supplementary_test_v3/` | Completed 30-case supplementary TEST results, confusion matrices, timing metadata and verified Tables 1.1–1.5 |
| `docs/` | Compliance audit, coverage CSV, timing and storage summary, review figures and submission checklist |

The project owner chose four independent rankings for the comprehensive submission, including ALL-3184. The authorized supplementary run is complete. The original six TEST outcomes and original selection rankings are preserved, and the original TEST switch is disabled. [Stage A record](docs/milestone1_comprehensive_stage_a.md) · [Verified Tables 1.1–1.5](results/milestone1_supplementary_test_v3/submission_evidence/evidence_summary.md).

## Verify the saved supplementary results

Point `$annotations` at the original Oxford `annotations.tar.gz`. The command runs both historical read-only verifiers in a temporary checkout with the byte-exact Color and standardization sources used by the published runs. It verifies the six original and 30 supplementary cases and their evidence. The active numerical fixes and SIFT recovery procedure are recorded in the [experiment revision log](docs/milestone1_experiment_revision_log.md#constant-channel-and-train-scaling-corrections).

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_milestone1_published.py --annotations $annotations
```

## Verify comprehensive Stage A

The historical reproduction commands below require the published source version. In a separate reproduction copy, use the original team commit or copy the two files under `docs/milestone1_locked_sources/src/cse480/` into that copy's `src/cse480/`. In a fresh copy before supplementary execution, the following command runs the read-only preflight. The completed checkout already contains the supplementary directory, so its runner will reject a new run.

```powershell
.\.venv\Scripts\python.exe -B scripts/run_milestone1_supplementary_test.py --annotations $annotations --lock-sha256 3e504421dedeb1a4571f105ac2f1620d737ff9985391525df9656fd82f687689
```

To reproduce Stage A in a fresh copy with the v2 inputs in place, point `$images` at the original Oxford `images.tar.gz` and run the following in order. The commands refuse to overwrite published bundles.

```powershell
.\.venv\Scripts\python.exe -B scripts/diagnose_milestone1_lbp.py --annotations $annotations --images $images
.\.venv\Scripts\python.exe -B scripts/build_milestone1_comprehensive_features.py --annotations $annotations --images $images
.\.venv\Scripts\python.exe -B scripts/run_milestone1_comprehensive_val.py --annotations $annotations
.\.venv\Scripts\python.exe -B scripts/prepare_milestone1_comprehensive_evidence.py --annotations $annotations --images $images
```

## Verify and reproduce the previous numerical revision

The [experiment revision log](docs/milestone1_experiment_revision_log.md) records the two numerical corrections, provenance and new VAL results. The archived TEST scores describe the configurations in the original lock. Resolve any additional held-out requirements using the [supplementary TEST plan](docs/milestone1_supplementary_test_plan.md).

Point `$annotations` at the official Oxford `annotations.tar.gz`. The verifier checks archive provenance, the 186 original files, the six saved TEST results, revised features and both VAL locks. The verification does no inference.

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_milestone1_published.py --annotations $annotations
```

For a fresh reproduction copy, point `$images` at the official `images.tar.gz` and use these commands in order. The builders refuse to overwrite existing output bundles. The last feature build requires and checks the revised VAL lock. It saves arrays without invoking a TEST classifier.

```powershell
.\.venv\Scripts\python.exe -B scripts/complete_milestone1_archived_1nn_val.py --annotations $annotations
.\.venv\Scripts\python.exe -B scripts/run_milestone1_val_v2.py --annotations $annotations --archived-features
.\.venv\Scripts\python.exe -B scripts/build_milestone1_lbp_v2.py --annotations $annotations --images $images
.\.venv\Scripts\python.exe -B scripts/run_milestone1_val_v2.py --annotations $annotations
.\.venv\Scripts\python.exe -B scripts/build_milestone1_lbp_v2.py --annotations $annotations --images $images --test-cache-only
.\.venv\Scripts\python.exe -B scripts/measure_milestone1_train_cost.py --annotations $annotations --images $images
```

## Milestone 1 submission

The [final report](report/CSE480_Milestone1_Final_Report.pdf) includes the team roster, proposed individual attributions for team confirmation, and shared responsibilities. See the [report build instructions](report/README.md) and [submission checklist](docs/milestone1_submission_checklist.md).

The submission uses the annotated `m1-final` tag. Compare the remote `main` commit with the commit resolved by the tag using `git ls-remote origin refs/heads/main 'refs/tags/m1-final^{}'`. A fresh checkout requires Git LFS for the tracked scientific artifacts.

