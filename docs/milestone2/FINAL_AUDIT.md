# Milestone 2 final audit (Phase 11, read-only)

Audit date: 2026-12-22. Branch `main`, HEAD `a1fa35efcd00b61fe6571d3c64b271182805d3e3`. Authority: `Project Description_Fall 26.pdf` (Milestone 2 and Submission sections). No file was changed except this one, and Git state was not changed. No TEST prediction or label file was opened: TEST evidence was checked only through the sealed summary in `results/milestone2/final_test_evaluation/` and the gate code.

## Verdict

| # | Check | Result |
|---|---|---|
| 1 | Git state | PASS (one extra untracked file, non-blocking) |
| 2 | Milestone 1 preserved | PASS with exceptions (5 shared files modified; no M1 result, source or report changed) |
| 3 | Required deliverables | PASS |
| 4 | TEST discipline | PASS |
| 5 | Reproducibility | PASS |
| 6 | Headline numbers | PASS (0 differences) |
| 7 | Hygiene | FAIL: README does not lead a grader to Milestone 2 |
| 8 | AI-assistance statement | PASS |

**Blocking:** 1 item (B1). **Non-blocking:** 10 items (N1 to N10).

## Blocking problems

**B1. `README.md` covers Milestone 1 only.** Its title is "CSE480 Machine Vision — Milestone 1". It does not link the Milestone 2 report, Tables 2.1 to 2.4, the Milestone 2 notebooks, the demo notebook, or the Milestone 2 test commands. A grader who opens the repository cannot find Milestone 2 from the front page. Proposed text to add, as a new section placed directly under the opening paragraph:

````markdown
## Milestone 2 (advanced classification and segmentation)

- **Report:** [report/CSE480_M2_Report.pdf](report/CSE480_M2_Report.pdf) (8 sections, 26 pages). Source `report/report_m2.md`, built by `report/build_report_m2.py`; every number is traced in [report/REPORT_CHECK.md](report/REPORT_CHECK.md).
- **Tables 2.1 to 2.4 (CSV) and TEST figures:** [results/milestone2/final_test_evaluation/](results/milestone2/final_test_evaluation/) (`table_2_1.csv` to `table_2_4.csv`, `pet_iou_comparison.csv`). Results note: [docs/milestone2/PHASE_8_FINAL_TEST_RESULTS.md](docs/milestone2/PHASE_8_FINAL_TEST_RESULTS.md).
- **VAL results, curves and confusion matrices:** `results/milestone2/classification/`, `classification_search/`, `semantic_segmentation_search/`, `instance_segmentation_search/`. Architecture diagrams and the accuracy-vs-cost figure: `results/milestone2/figures/`.
- **Notebooks:** `notebooks/milestone2/` (Colab training notebooks for classification, the random search, semantic and instance segmentation, and the one-time TEST evaluation).
- **Demo (Table 2.4, under a minute on CPU, no GPU, no network, no TEST data):** open [notebooks/milestone2/CSE480_M2_Demo_Table_2_4.ipynb](notebooks/milestone2/CSE480_M2_Demo_Table_2_4.ipynb) from the repository and run all cells with a Python 3.11+ kernel that has Matplotlib.
- **Tests:** Milestone 2 tests need PyTorch, TorchVision and Matplotlib and `PYTHONPATH=src`: `python -B -m unittest discover -s tests/milestone2` (see [docs/milestone2/TESTING.md](docs/milestone2/TESTING.md)).
- **Submission tag:** `m2-final`. The Milestone 1 tag `m1-final` is unchanged.
````

Also consider renaming the title to "CSE480 Machine Vision — Milestones 1 and 2". If the Tests line is used, check the plain `discover` command first: the handover scripts deliberately leave out one test that reads TEST labels (see N5).

## Non-blocking problems

- **N1. Untracked build output.** `report/CSE480_M2_Report.html` (50,127 bytes) is untracked and not ignored. It is the intermediate HTML written by `build_report_m2.py` and is not among the known untracked items. It does not affect the tag. Add it to `.gitignore` or delete it.
- **N2. Milestone 1 shared files modified after `m1-final`.** `.gitattributes`, `.gitignore` and `README.md` gained additions only. `TEAM_SETUP.md` had one sentence reworded about the kernel. `notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb`: all 14 cell sources, cell types and cell IDs are identical to `m1-final`; only JSON key order and the kernel metadata changed (`"Python 3"` became `".venv (3.14.7)"`, and a version field was added). No Milestone 1 result, source, feature, split or report file was modified or deleted. 0 deletions, 0 renames.
- **N3. Stale or missing test documentation.** No Phase 9 handover document exists; the Phase 9 report tests (`test_report_assets`, `test_report_demo`, `test_report_diagrams`, 26 tests) run in the `prior` group of the Phase 8 script. That script runs `prior` with `PYTHONPATH=src` only, which **skips 16 of them** ("Matplotlib is required", "PyTorch, TorchVision and Matplotlib are required"). With the `$plots` path all 208 pass. `docs/milestone2/TESTING.md` still says "The full suite has 201 tests"; there are now 383 (382 run + 1 deliberately not run).
- **N4. `report/README.md` describes only the Milestone 1 build.** The Milestone 2 build command, and its requirement for Microsoft Edge in headless mode, appear only in the docstring of `build_report_m2.py`.
- **N5. Seven TEST evaluations, "each once", rest on the summary seal and the notebook output.** `sources.json` lists exactly six model record hashes and one comparison hash, and all 17 files match `completion.json`. The per-model `record.json`, `completion.json` and `attempts/` files stayed on Drive and are not in the repository, as `PHASE_8_FINAL_TEST_RESULTS.md` discloses. A grader cannot re-check the attempt log from the repository.
- **N6. Training curves exist for each of the 6 initial classifiers, the chosen search trial, and the 3 + 3 segmentation trials,** and Figure 22 shows VAL accuracy per epoch for all 21 search candidates. The 20 non-chosen search trials have no individual training-loss curves in the repository. This is reasonable for a random search, but say so if asked at the oral.
- **N7. Personal absolute paths in documentation.** `/home/ahmed/.venvs/robot-yolo/bin/python` and `D:/s7/vision/...` appear in `docs/milestone2/` handovers, `AUDIT_REPORT.md` and `TESTING.md`. Milestone 1 JSON locks (`results/milestone1_*/validation_lock.json`, `reproducibility.json`) also contain `D:\s7\...` paths; those are hash-locked and should stay as they are. None appear in `src/`, `tests/` or the notebooks. They are cosmetic, not secrets.
- **N8. Demo notebook TEST columns are labels.** The demo rebuilds every VAL column of Table 2.4 and re-applies the selection rule; the two TEST cells read "evaluated once at the final gate", by design. The TEST values are in `final_test_evaluation/table_2_4.csv`.
- **N9. ViT-B/16 was evaluated twice on TEST** (two different registered checkpoints, `vit-b16-lr1e-4` and `search-13`). This is disclosed in the results note and in the report.
- **N10. `origin/main` was compared from the local remote-tracking ref only** (no network was used). Run `git fetch` and recheck before tagging.

## 1. Git state: PASS

- `main` = `origin/main` = `a1fa35e` (the local tracking ref, not fetched).
- Working tree: no modified or staged files. Untracked: the known `Project Description_Fall 26.pdf`, `results/milestone2/phase3-local-verification/`, `-v2/`, `-v3/`, `phase3-weight-redirect-verification-v2/`, `phase4-local-verification/`, `phase4-v2-local-verification/`; **plus `report/CSE480_M2_Report.html` (N1)**.
- `m1-final` is an annotated tag; it peels to `7222eb18fc3a3a3945c300b3d9f71818c5ca6da6` (matches). `m2-final` does not exist.

## 2. Milestone 1 preserved: PASS with exceptions

`git diff m1-final..HEAD --name-status`: 310 entries, of which 305 are additions, 5 modifications, 0 deletions and 0 renames. The 5 modifications are listed in N2.

## 3. Required deliverables: PASS

| Requirement (PDF) | Satisfied by |
|---|---|
| Table 2.1 classifiers + best M1 K-NN | `results/milestone2/final_test_evaluation/table_2_1.csv`; K-NN cost row `results/milestone2/figures/table_2_1_knn_cost_row.csv` |
| Table 2.2 semantic segmentation | `final_test_evaluation/table_2_2.csv` (also `semantic_segmentation_search/table_2_2.csv`, VAL) |
| Table 2.3 instance segmentation | `final_test_evaluation/table_2_3.csv` (also `instance_segmentation_search/table_2_3.csv`, VAL) |
| Table 2.4 tuning, every trial | `final_test_evaluation/table_2_4.csv` (21 rows: trial 0 + 20 searched), `classification_search/search_trials.csv` |
| Training and validation curves, every model | `classification/<6 trials>/learning_curves.png`, `classification_search/chosen_trial_curves.png` and `all_trials_val_accuracy.png`, `semantic_segmentation_search/training_curves.png`, `instance_segmentation_search/training_curves.png` (report Figures 8 to 13, 20, 22, 25, 29). See N6. |
| VAL accuracy vs each tuned hyper-parameter | `classification_search/val_accuracy_vs_hyperparameters.png` (Figure 21; six hyper-parameters) |
| Confusion matrices | TEST: `final_test_evaluation/test_confusion_*.png` (4); VAL: `classification/*/confusion_matrix.png`, `classification_search/chosen_confusion_matrix.png`, `semantic_segmentation_search/chosen_confusion_matrix.png`; K-NN: `results/milestone1_supplementary_test_v3/confusion/vit__knn.png` |
| Predictions next to ground truth | `final_test_evaluation/test_examples_*.png` (4), `test_semantic_examples.png`, `test_pet_iou_comparison.png`; `instance_segmentation_search/chosen_val_examples.png` (Figure 30, boxes and masks, VAL) |
| Accuracy vs cost, both milestones | `results/milestone2/figures/accuracy_vs_cost.png` and `.csv` (Figure 32) |
| Architecture diagram per network | `results/milestone2/figures/architecture_*.png/.svg` (7 diagrams; Figures 1 to 7) |
| Pet IoU comparison, semantic vs instance | `final_test_evaluation/pet_iou_comparison.csv`, `test_pet_iou_comparison.png` |
| Report PDF in `report/` with the eight sections | `report/CSE480_M2_Report.pdf` (26 pages): 1 Summary (one page), 2 Data and splits, 3 Methods, 4 Network architectures, 5 Protocol, 6 Results, 7 Discussion, 8 Individual contributions |
| Demo notebook reproducing one table in a few minutes | `notebooks/milestone2/CSE480_M2_Demo_Table_2_4.ipynb` (Table 2.4; 0.6 s, see check 5) |
| Repository folders | `src/`, `tests/`, `features/`, `results/`, `notebooks/`, `report/` all present |
| `m2-final` tag | not yet created (expected) |

## 4. TEST discipline: PASS

- **Gate.** `src/milestone2/final_test_gate.py` refuses without `AUTHORIZE_TEST_EVALUATION = True` (line 225) and refuses a model that already has a sealed record ("already has a sealed TEST record. TEST is evaluated only once.", lines 226 to 227); `target.mkdir()` never overwrites (line 275). Covered by `test_refuses_without_authorization` and `test_one_evaluation_is_sealed_and_a_second_is_refused` (`tests/milestone2/test_final_gate.py`), which pass.
- **Seven evaluations, each once.** `sources.json` names the registration (`287a92b7…99a8`, equal to the fixed `REGISTRATION_SHA256`), one record hash each for `resnet50-lr1e-4`, `vit-b16-lr1e-4`, `efficientnet-b0-lr3e-4`, `search-13`, `seg-lr1e-4`, `maskrcnn-lr2p5e-3`, and one `comparison` hash. All 17 files listed in `completion.json` match their size and SHA-256, and the folder holds no other file except `README.md` and the seal itself. See N5.
- **No TEST number in selection or tuning files.** The TEST fields of the three `chosen_setting.json` files are `null` ("filled once at final evaluation"). A search of all tracked files for the TEST values (6 and 8 decimals) finds them only in `final_test_evaluation/`, `PHASE_8_FINAL_TEST_RESULTS.md`, `report/report_m2.md` and `report/REPORT_CHECK.md`, and not in any notebook.
- **Order.** Every selection record was committed once, and each commit is an ancestor of the registration commit `f2e99c6` (2026-12-22 02:52), which precedes the TEST results commit `510508a` (03:38):

| File | Commit | Date |
|---|---|---|
| `classification/comparison/comparison.csv` | `b1cd2b9` | 2026-12-20 19:25 |
| `configs/milestone2/classification_search_selection_v1.json` | `9182eee` | 2026-12-20 20:20 |
| `classification_search/chosen_setting.json` | `739553e` | 2026-12-21 14:57 |
| `docs/milestone2/SEGMENTATION_DECISIONS.md` | `39885b0` | 2026-12-21 14:57 |
| `semantic_segmentation_search/chosen_setting.json` | `7e4d5c4` | 2026-12-21 18:13 |
| `instance_segmentation_search/chosen_setting.json` | `cb40bd0` | 2026-12-22 01:55 |
| `configs/milestone2/final_test_evaluation_v1.json` (registration) | `f2e99c6` | 2026-12-22 02:52 |
| Final TEST results | `510508a` | 2026-12-22 03:38 |

## 5. Reproducibility: PASS

| Environment | Group | Run | Passed | Failed | Skipped |
|---|---|---|---|---|---|
| Windows `.venv`, Python 3.14.7 | Milestone 1 `tests/` | 103 | 103 | 0 | 0 |
| WSL Ubuntu 24.04, Python 3.12.3, network disabled (`unshare -rn`), Phase 8 commands | prior (`PYTHONPATH=src`) | 208 | 192 | 0 | 16 (N3) |
| same, with `$plots` path | prior | 208 | 208 | 0 | 0 |
| same | experiment | 18 | 18 | 0 | 0 |
| same | search | 47 | 47 | 0 | 0 |
| same | segmentation | 39 | 39 | 0 | 0 |
| same | instance | 44 | 44 | 0 | 0 |
| same | final | 26 | 26 | 0 | 0 |

Total: **485 passed, 0 failed** (103 Milestone 1 + 382 Milestone 2). One test is deliberately not run because it parses TEST labels (`test_release_membership_order_and_exact_counts_on_synthetic_media_observations`).

**Demo notebook.** All code cells were run as one script on CPU (`CUDA_VISIBLE_DEVICES` empty, no PyTorch import), in WSL with the network disabled, with an audit hook recording every opened file. It completed with every assertion passing. Reported run time **0.6 s**. Repository files opened: `classification/vit-b16-lr1e-4/val_predictions.csv`, `classification_search/chosen_confusion_matrix.json`, `chosen_setting.json`, `search_trials.csv` and `table_2_4.csv`. No TEST path was opened. It re-selects `search-13` and its VAL columns equal the saved `table_2_4.csv`.

## 6. Headline numbers: PASS

The report has a one-page Summary (no section called "Abstract"). Its text, extracted from the PDF with `pdftotext`, was compared with `final_test_evaluation/table_2_1.csv` to `table_2_4.csv` and with the `chosen_setting.json` files of the VAL folders.

| Quantity | PDF Summary | Source | Match |
|---|---|---|---|
| ViT-B/16 VAL acc / macro-F1 | 0.955163 / 0.955914 | `table_2_1.csv` | yes |
| ViT-B/16 TEST acc / macro-F1 | 0.930226 / 0.929154 | `table_2_1.csv` | yes |
| Tuned `search-13` VAL acc / macro-F1 | 0.961957 (708/736) / 0.962374 | `table_2_4.csv`, `classification_search/chosen_setting.json` | yes |
| Tuned TEST acc / macro-F1 | 0.940583 (3,451/3,669) / 0.939865 | `table_2_4.csv` | yes |
| M1 K-NN VAL / TEST acc, macro-F1 | 0.925272, 0.925101 / 0.905151, 0.903743 | `table_2_1.csv` | yes |
| U-Net VAL mean IoU / pixel acc | 0.8139 / 0.9406 | `table_2_2.csv`, `semantic_segmentation_search/chosen_setting.json` | yes |
| U-Net TEST mean IoU / pixel acc (3,662) | 0.8114 / 0.9360 | `table_2_2.csv` | yes |
| Mask R-CNN VAL mask AP / box AP | 0.7765 / 0.8411 | `table_2_3.csv`, `instance_segmentation_search/chosen_setting.json` | yes |
| Mask R-CNN TEST mask AP (AP50) / box AP (AP50) | 0.7648 (0.9882) / 0.8410 (0.9894) | `table_2_3.csv` | yes |
| Gains: VAL 3.0, TEST 2.5, tuning +1.0 points | 2.99, 2.51, 1.04 | derived | yes |

The 3,669-image sensitivity value (mean IoU 0.8097) appears correctly in Section 2. `report/REPORT_CHECK.md` reports 173 further checks against `report_m2.md` with 0 mismatches; they were not repeated.

## 7. Hygiene: FAIL (README only)

- **Sizes.** No tracked file is over 50 MB. The largest are `features/milestone1_comprehensive_v3/X_test_all_features.npy` (46.7 MB, Milestone 1, Git LFS) and `report/CSE480_M2_Report.pdf` (37.2 MB, as expected). Total tracked: 718 MB.
- **Weights.** No `.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.h5` or `.bin` file is tracked.
- **Secrets.** No API keys, tokens, passwords or private keys were found. `.gitignore` excludes `.env*`, `*.pem` and `*.key`.
- **Absolute paths.** Only in docs and in Milestone 1 locks (N7).
- **`.gitignore`.** Sensible: environments, caches, archives (with 12 explicit exceptions for the evidence and source ZIPs the code needs), raw datasets and Milestone 2 scratch folders. It does not cover `report/CSE480_M2_Report.html` (N1) or the known `phase3-*` and `phase4-*` local verification folders.
- **README.** Fails (B1).

## 8. AI-assistance statement: PASS

Section 8 (Individual contributions, page 25) ends with "Claude (Anthropic) was used as a coding and writing assistant; the team ran all experiments and is responsible for the results." Section 7 (Discussion) also has a fuller "AI assistance (disclosure)" paragraph. Not changed.

## Tagging (only after B1 is resolved; not run by this audit)

```
git tag -a m2-final -m "Milestone 2 final submission"
git push origin m2-final
```

`m1-final` must stay untouched: do not move, re-create, delete or force-push it.
