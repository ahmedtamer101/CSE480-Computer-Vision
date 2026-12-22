# CSE480 Machine Vision — Milestones 1 and 2

Oxford-IIIT Pet: breed classification (37 breeds), semantic segmentation and instance segmentation, on the fixed Milestone 1 splits (TRAIN 2,944, VAL 736, TEST 3,669). Milestone 2 comes first below; the Milestone 1 material follows unchanged under [Milestone 1](#milestone-1).

# Milestone 2 (advanced classification and segmentation)

- **Report:** [report/CSE480_M2_Report_v2.pdf](report/CSE480_M2_Report_v2.pdf), the final version, organised by task, with cover page and table of contents. Source [report/report_m2_by_task.md](report/report_m2_by_task.md), built by [report/build_report_m2_by_task.py](report/build_report_m2_by_task.py); every number is traced in [report/REPORT_CHECK_v2.md](report/REPORT_CHECK_v2.md). The earlier layout with the same content and numbers, grouped by section type, is still tracked: [report/CSE480_M2_Report.pdf](report/CSE480_M2_Report.pdf) (source `report/report_m2.md`, check `report/REPORT_CHECK.md`). Build instructions: [report/README.md](report/README.md).
- **Tables 2.1 to 2.4 and TEST figures:** [results/milestone2/final_test_evaluation/](results/milestone2/final_test_evaluation/) (`table_2_1.csv` to `table_2_4.csv`, `pet_iou_comparison.csv`, TEST confusion matrices and prediction examples).
- **Figures:** [results/milestone2/figures/](results/milestone2/figures/) (architecture diagrams of every network, the accuracy-against-cost figure of both milestones, the K-NN cost row). VAL learning curves and confusion matrices are in [results/milestone2/classification/](results/milestone2/classification/), [classification_search/](results/milestone2/classification_search/), [semantic_segmentation_search/](results/milestone2/semantic_segmentation_search/) and [instance_segmentation_search/](results/milestone2/instance_segmentation_search/).
- **Demo notebook:** [notebooks/milestone2/CSE480_M2_Demo_Table_2_4.ipynb](notebooks/milestone2/CSE480_M2_Demo_Table_2_4.ipynb) rebuilds Table 2.4 from the saved results. Open it from inside the repository and run all cells with a Python kernel that has Matplotlib: it runs on a CPU in seconds, needs no GPU and no network, and reads VAL results only (no TEST data).
- **Demo notebook, all four tables:** [notebooks/milestone2/CSE480_M2_Demo_Tables_2_1_to_2_4.ipynb](notebooks/milestone2/CSE480_M2_Demo_Tables_2_1_to_2_4.ipynb) rebuilds the VAL parts of Tables 2.1 to 2.4 from the saved results (CPU, no GPU, no network, about a second) and shows the TEST columns copied from the sealed final tables, without opening any TEST image, label or prediction.
- **Colab notebooks used for training and final evaluation** (in `notebooks/milestone2/`): [classification experiments](notebooks/milestone2/CSE480_M2_Classification_Experiments.ipynb), [hyper-parameter search](notebooks/milestone2/CSE480_M2_Hyperparameter_Search.ipynb), [semantic segmentation](notebooks/milestone2/CSE480_M2_Semantic_Segmentation.ipynb), [instance segmentation](notebooks/milestone2/CSE480_M2_Instance_Segmentation.ipynb) and the one-time [final TEST evaluation](notebooks/milestone2/CSE480_M2_Final_Test_Evaluation.ipynb). Notebooks `CSE480_M2_01` to `CSE480_M2_05` and `CSE480_M2_Pretrained_Classification_Models` are the earlier data and environment checks.
- **Results notes** (in `docs/milestone2/`): [final TEST results](docs/milestone2/PHASE_8_FINAL_TEST_RESULTS.md), [random search](docs/milestone2/PHASE_5_SEARCH_RESULTS.md), [semantic segmentation](docs/milestone2/PHASE_6_SEMANTIC_RESULTS.md), [instance segmentation](docs/milestone2/PHASE_7_INSTANCE_RESULTS.md) and the [segmentation decisions](docs/milestone2/SEGMENTATION_DECISIONS.md).
- **Tests:** see [docs/milestone2/TESTING.md](docs/milestone2/TESTING.md) (Milestone 2 needs PyTorch, TorchVision and Matplotlib; the command above under Milestone 1 runs only the Milestone 1 tests).

## Headline TEST results

TEST was evaluated once per model, after all selection was finished on VAL.

| Task | Model | TEST result |
|---|---|---|
| Classification (3,669 images) | ResNet-50 (`resnet50-lr1e-4`) | accuracy 0.922322, macro-F1 0.920977 |
| | ViT-B/16 (`vit-b16-lr1e-4`) | accuracy 0.930226, macro-F1 0.929154 |
| | EfficientNet-B0 (`efficientnet-b0-lr3e-4`) | accuracy 0.922595, macro-F1 0.921343 |
| | ViT-B/16 tuned (`search-13`) | accuracy 0.940583, macro-F1 0.939865 |
| | Milestone 1 K-NN (frozen ViT-B/16 features, cosine, K=9), reported in Milestone 1 | accuracy 0.905151, macro-F1 0.903743 |
| Semantic segmentation (3,662 images) | U-Net, ResNet-34 encoder (`seg-lr1e-4`) | mean IoU 0.8114, pixel accuracy 0.9360 |
| Instance segmentation (3,662 images) | Mask R-CNN ResNet-50-FPN (`maskrcnn-lr2p5e-3`) | mask AP 0.7648 (AP50 0.9882), box AP 0.8410 (AP50 0.9894) |

Sources: [table_2_1.csv to table_2_4.csv](results/milestone2/final_test_evaluation/) and [PHASE_8_FINAL_TEST_RESULTS.md](docs/milestone2/PHASE_8_FINAL_TEST_RESULTS.md). The segmentation tasks exclude the 7 TEST masks that contain no pet pixel (see the report, Section 2).

## Team

Ahmed Tamer Abdelmomum (23P0345), Mohamed Haitham Salah (22P0156), Islam Amir Mahmoud (23P0348).

AI assistance: Claude (Anthropic) was used as a coding and writing assistant; the full statement is in the report's Discussion and Individual contributions sections.

## Tags

- `m1-final`: Milestone 1 submission (unchanged).
- `m2-final`: Milestone 2 submission (to be created).

# Milestone 1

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

Open the [cached demonstration notebook](notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb) with Python 3.11+ and NumPy. The notebook rebuilds archived Table 1.1 and the ViT panel of Table 1.3, compares the two preprocessing choices, and shows the current nine-set Table 1.2 VAL evidence with the saved TEST scores. It shows how split indices, feature rows, ranked columns and the saved validation grid fit together. Jupyter or an editor-provided notebook kernel is optional for the command-line tests. Historical extraction notebooks 01–09 may require Colab/Drive, Torch and TorchVision.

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

