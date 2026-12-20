# CSE480 Milestone 2 audit: Phases 0 to 4 (read-only)

Audit date: 2026-12-20. Repository root: `D:/s7/vision/project/CSE480_Starter_Project/CSE480_Starter_Project`, branch `main`, HEAD `968eb1e`. Authority: `Project Description_Fall 26.pdf` (read in full).

Status labels: PASS, FAIL, PARTIAL, NOT VERIFIED, NOT YET IMPLEMENTED. Paths starting with `experiment_*`, `training_*` or `classification*` are in `src/milestone2/`.

## 1. Verdict

1. The completed work is consistent with the PDF and the handoff record. All six Colab results reproduce exactly from sealed VAL predictions.
2. No TEST use in fitting or selection was found in the Milestone 2 code or evidence.
3. Milestone 2 as a whole is incomplete: random search, both segmentation tasks, TEST evaluation, most comparison figures, report and demo remain.
4. It is scientifically safe to proceed to the random search, with ViT-B/16 as the best classifier (ahead by 2 of 736 VAL images).
5. The current code cannot run a random search: it accepts only the six predefined trials and the fixed training protocol (MAJOR-5).
6. Fix first: all Milestone 2 work is uncommitted, `*.zip` evidence is git-ignored, and an uncommitted change reverts a Milestone 1 notebook (MAJOR-1, MAJOR-2).

Findings: **0 CRITICAL, 6 MAJOR, 8 MINOR.**

## 2. Requirement matrix

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | PyTorch; team-written training and evaluation loops | PASS | `training_engine.py:137` (`train_epoch`), `:192` (`evaluate`), `:360` (`fit`). No Lightning or HF Trainer in the code read. |
| 2 | Same splits as Milestone 1 | PASS | Three split hashes match (Section 6). Loaded at `splits.py:270`, checked against the official lists and M1 row manifests; no regeneration or reshuffling code found in `src/` or `scripts/` for M2. TRAIN 74 to 80 and VAL 19 to 20 images per breed. |
| 3a | Three ImageNet-pretrained classifiers: convolutional, transformer, other | PASS | ResNet-50 (`IMAGENET1K_V2`), ViT-B/16 (`IMAGENET1K_V1`), EfficientNet-B0 (`IMAGENET1K_V1`): `configs/milestone2/classification_models_v1.json`. |
| 3b | 224x224 input, 37 outputs | PASS | `configs/milestone2/classification_preprocessing_v1.json`; head `Dropout(0.2)` + `Linear(.,37)` at `classification_models.py:153`; logit shape enforced by the engine. |
| 3c | Frozen and trainable layers, parameter counts | PASS | Trainable: ResNet `layer4` + head; ViT encoder layer 11 + `encoder.ln` + head; EfficientNet `features.7`, `features.8` + head (`classification_models.py:109`). Frozen modules stay in eval (`:114`, `:121`). Totals/trainable in the Colab `result.json` files: 23,583,845 / 15,040,549; 85,827,109 / 7,117,861; 4,054,945 / 1,176,789. All match the expected values. |
| 4 | Same augmentation, loss, optimiser, epoch budget, early stopping | PASS | All six recorded identities have the same configuration apart from learning rate: cross-entropy, AdamW wd 1e-4, batch 16/16, 15 epochs max, cosine, patience 4, seed 42, one preprocessing hash. Code: `classification.py:28-48`, `training_config.py:91-113`. Train: RandomResizedCrop 224 scale [0.8,1.0] ratio [0.75,1.333], flip 0.5, jitter 0.1. Eval: resize 256, center crop 224, bilinear antialias, ImageNet mean/std. |
| 5 | At most 8 trials per model | PASS | Exactly 2 per model, enforced by `experiment_protocol.py:32`. |
| 6 | Parameters, size, training time, inference time | PASS for the three networks | `experiment_results.py:149-155`, `:179`. Scopes documented at `:16-18`; training time excludes VAL; inference is not mixed with training or KNN time. See MAJOR-4 and MINOR-3. |
| 7 | Comparison with best M1 K-NN | PARTIAL | Accuracy and macro-F1 compared (`experiment_results.py:21`, `:201`). ViT cosine K=9 is the top row of `knn_grid_val.csv`: 0.925272 / 0.925101. Cost columns missing (MAJOR-4). |
| 8 | Early stopping and best checkpoint use VAL only | PASS | `training_config.py:91-113` ranks `(correct, macro_f1)`, earliest epoch on ties. Recomputed best epochs and patience match all six trials. |
| 9 | TEST never used for fitting or selection | PASS (metadata is read, see Appendix C) | `classification_experiments.py:43` builds only TRAIN and VAL; `:240`, `classification.py:54`, `training_engine.py:33` reject TEST. All results record 0 TEST tensors and 0 TEST metrics. M1's earlier repeated TEST exposure is disclosed in the protocol files. |
| 10a | Architecture diagrams per network | NOT YET IMPLEMENTED | Notebook cell 9 prints layer and shape tables, not block diagrams. |
| 10b | Training and validation curves for every model | PARTIAL | Six `learning_curves.png` inside the Phase 4 evidence ZIP; not in `results/` as files; no curves yet for segmentation. |
| 10c | Confusion matrices | PARTIAL | Same: PNG and JSON per trial, VAL only, inside the ZIP. |
| 10d | Predictions next to ground truth | PARTIAL | `val_examples.png` per trial (classification only), inside the ZIP. |
| 10e | Accuracy-vs-cost figure covering both milestones | NOT YET IMPLEMENTED | No plotting code found. |
| 10f | VAL accuracy vs each tuned hyper-parameter | NOT YET IMPLEMENTED | |
| 10g | Random search (5+ hyper-parameters, up to 30 trials) | NOT YET IMPLEMENTED | MAJOR-5. |
| 10h | Semantic segmentation (256x256, nearest masks, mIoU, per-class IoU, pixel accuracy, VAL and TEST) | NOT YET IMPLEMENTED | MAJOR-6. |
| 10i | Instance segmentation (Mask R-CNN, box and mask AP, IoU comparison) | NOT YET IMPLEMENTED | |
| 10j | Tables 2.1 to 2.4 | NOT YET IMPLEMENTED | A VAL comparison CSV (in the ZIP) is a partial precursor of 2.1. |
| 10k | TEST evaluation | NOT YET IMPLEMENTED | The engine forbids TEST by design; a separate final-evaluation module is needed. |
| 10l | M2 report PDF with all required sections and contributions | NOT YET IMPLEMENTED | `report/` holds only the M1 report. |
| 10m | Demo notebook reproducing a table in minutes | NOT YET IMPLEMENTED | The experiments notebook needs Colab, a GPU and the Drive project. |
| 10n | `m2-final` tag | NOT YET IMPLEMENTED | Tag absent, as expected. |

## 3. Findings

### CRITICAL
None.

### MAJOR

**MAJOR-1. Milestone 2 is not under version control, and key inputs are ignored by Git.**
- Where: `git status` shows `configs/`, `docs/milestone2/`, `notebooks/milestone2/`, `results/milestone2/`, `src/milestone2/`, `tests/milestone2/` as untracked; `.gitignore:26` ignores `*.zip`. Three M1-era commits are also ahead of `origin/main`.
- Code depends on ignored files: `experiment_protocol.py:15` and `:81` require the Phase 3 evidence ZIP; `build_experiments_bundle.py` requires Phase 3 source and evidence ZIPs.
- Why it matters: a single disk failure loses the work; a fresh clone cannot run the experiment code even after committing; the PDF grades the repository.
- Suggested fix: commit source, configs, tests, notebooks and docs; add explicit `.gitignore` exceptions (or `git add -f`) for the small required ZIPs; keep the scratch folders out (MINOR-7).

**MAJOR-2. Uncommitted change reverts the Milestone 1 demo notebook.**
- Where: `notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb` (modified 2026-12-04). Its 14 cell sources are identical to the `m1-final` version. HEAD holds a 20-cell version from `819ee41` and `61450fc`, which `README.md:19` and `TEAM_SETUP.md:38` describe.
- Why it matters: `git commit -a` would silently discard the five-table demo; as it stands, the docs describe a notebook that is not on disk.
- Suggested fix: the team decides which version is wanted, then either restores HEAD's copy or commits the revert deliberately and corrects the docs.

**MAJOR-3. Results and trained weights are not available as repository artifacts.**
- Where: `results/milestone2/` has no M2 CSV tables or figures outside ZIPs. The Phase 4 ZIP omits `best_model_state.pt` (listed in each trial's seal) and all `checkpoint.pt` files.
- Why it matters: the PDF requires tables as CSV and figures in `results/`. TEST evaluation, segmentation comparison and the demo depend on weights that exist, if at all, only on Drive.
- Suggested fix: export the small CSV/PNG/JSON files into `results/milestone2/classification/`; confirm the six best-weight files on Drive against their sealed SHA-256 and keep a second copy.

**MAJOR-4. The K-NN row cannot yet fill Table 2.1.**
- Where: `experiment_results.py:21-38`; `comparison.csv` leaves parameters, size, training time and neural-scope inference time empty for `milestone1-vit-knn`.
- Why it matters: the PDF requires these for the three networks and the best K-NN. The 0.232 ms figure is cached-feature KNN only. `features/vit_extraction_times.json` records a further 11.6 ms per VAL image for ViT extraction (T4, batch 16). Plotted side by side, K-NN would look about 5 to 17 times cheaper than the network forwards when it also runs a full ViT.
- Suggested fix: report K-NN end-to-end cost (extraction + KNN), backbone parameters and size, size of the stored TRAIN features, and fit time; state each timing scope. Add `confusion matrix` for the K-NN from saved M1 VAL evidence, or state which split Table 2.1 uses.

**MAJOR-5. The current code cannot run the random search.**
- Where: trials are fixed (`experiment_protocol.py:32`); any configuration other than the default except learning rate, precision and physical batch is rejected (`:73-79`); non-default transfer settings are rejected (`classification_experiments.py:119`); loss has no label smoothing (`training_engine.py:144`); augmentation is pinned by hash (`training_engine.py:288`).
- Why it matters: the PDF requires at least five tuned hyper-parameters and every trial reported.
- Suggested fix: add a separate search module with a seeded, pre-registered sampler and its own configuration schema, leaving the six sealed trials and their identities unchanged. Note that changing shared files changes the source-bundle hash and the resume identity.

**MAJOR-6. Segmentation exclusion policy still awaits TA approval.**
- Where: `configs/milestone2/phase1b_resolution_v2.json:290-293` (`PENDING`). 14 all-background masks (7 TRAIN, 0 VAL, 7 TEST); proposed: exclude from both segmentation tasks. Eligibility would be 2,937 / 736 / 3,662.
- Why it matters: it changes the TEST population for reported segmentation metrics. No code applies the exclusion to training yet; classification correctly keeps all images.
- Suggested fix: obtain a written TA decision before segmentation work and disclose it in the report.

### MINOR

1. **AMP loss scale starts at 1.0** (`experiment_protocol.py:20`, default is 65,536). With growth every 2,000 steps the scale reached only 1 to 2, so FP16 gradient underflow protection was effectively off. No steps were skipped and accuracy is high; be ready to explain it at the oral, and consider the default with backoff for the search.
2. **Selection margins are tiny.** The top three trials differ by 2 of 736 images (703, 701, 701), with one seed each. VAL both selects and reports, so VAL figures are optimistic. Say so in the report.
3. **Inference time is amortised batch-16 FP16 forward time on a T4**, not single-image latency (`experiment_results.py:153`). Label the column accordingly.
4. **Cross-trial tie rule** is accuracy, macro-F1, then manifest order (`experiment_results.py:204`), not earlier epoch. Within a trial it is the earlier epoch. The notebook documents this; no result is affected.
5. **Different pretrained recipes.** ResNet-50 uses V2 weights, the others V1, and the trainable parameter counts differ greatly. Allowed by the PDF; disclose it as a comparison caveat.
6. **Test setup is fragile.** `README.md:16` (`discover -s tests`) does not reach `tests/milestone2`; M2 tests need `PYTHONPATH=src`; `requirements*.txt` list no `torch`/`torchvision`.
7. **Scratch output in `results/milestone2/`**: `phase2-notebook-smoke-bwxgo4r2/` (includes split-file copies and paths too long for Git on Windows), `pymp-*`, `tmp*`, `torchinductor_ahmed`. A plain `git add results` would sweep up what it can.
8. **Stale or incomplete records.** `PHASE_4_HANDOVER.md` still says Colab verification is pending; the Phase 4 evidence ZIP has no recorded SHA-256. `test_resolution.py:55-57` parses the real TEST row manifest (labels) inside a unit test.

Code review notes with no finding: sample-weighted loss and partial-window accumulation (`training_engine.py:108-121`, `:137`), fixed-37-class macro-F1 with zero-division handling (`training_metrics.py:18`), scheduler stepping (`:387`), checkpoint contents and resume (`training_checkpoints.py:129-221`), frozen-state reconstruction (`experiment_storage.py:66`, `:127`), `weights_only=True` loading, and weight download restricted to HTTPS on `download.pytorch.org` and `download-r2.pytorch.org` with redirect checks (`model_weights.py:15-52`). The download-time check covers only the 8-hex-digit prefix; the experiment then pins the full SHA-256 against the sealed Phase 3 record. The one bare `pass` found (`gpu_environment.py:47-48`) only guards a version lookup. The `full` and `head_only` transfer policies are unused. No hard-coded result values were found; the K-NN baseline is read from a hash-checked CSV.

## 4. Test results

No package was installed and no test was edited. `git status` was the same before and after.

| Environment | Scope | Run | Passed | Failed/errors | Skipped | Time |
|---|---|---|---|---|---|---|
| Windows `.venv`, Python 3.14.7, NumPy 2.5.5, no torch/torchvision/pytest | M1 `tests/` | 103 | 103 | 0 | 0 | 1.0 s |
| Same, `PYTHONPATH=src` | M2 (discovered 184) | 183 | 139 | 1 error | 43 | 14.8 s |
| WSL Ubuntu-24.04, Python 3.12.3, torch 2.14.1+cu130, torchvision 0.29.1+cu130, RTX 3050, network disabled | M2 except experiments | 182 | 182 | 0 | 0 | 7.3 s |
| Same | M2 experiments | 18 | 18 | 0 | 0 | 2.2 s |

- Headline: **303 passed, 0 failed** (103 M1 on Windows, 200 M2 in WSL). M2 total is 201 as expected; **1 deliberately not run**.
- Not run: `test_release_membership_order_and_exact_counts_on_synthetic_media_observations`, because it parses TEST labels.
- Windows-only problems, blocked by missing dependency: `ModuleNotFoundError: No module named 'torch'` for `test_classification_experiments`; skips read "PyTorch is unavailable", "PyTorch and TorchVision are required" or "Missing local dependency: torch, torchvision".
- The documented command without `PYTHONPATH=src` gives 13 import errors (`No module named 'milestone2'`).
- CUDA-dependent tests ran in WSL with CUDA available.
- The expected Phase 2 count (156) and Phase 3 count (183) are historical suite sizes; they were not re-run separately.

Commands (runner scripts live in the session scratchpad and only wrap `unittest` discovery and the one deselection):

```text
.venv/Scripts/python.exe -B run_tests.py <repo>                    # M1, then M2 with <repo>/src on sys.path
wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=src ... /home/ahmed/.venvs/robot-yolo/bin/python -B run_wsl.py prior
wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=src:/usr/lib/python3/dist-packages ... python -B run_wsl.py experiment
```

## 5. Notebook review

`notebooks/milestone2/CSE480_M2_Classification_Experiments.ipynb`: 22 cells, not executed. All 11 code cells compile. **No stored outputs or execution counts**, so the file alone does not prove it ran; the sealed evidence does.

| Cell | Type | Purpose |
|---|---|---|
| 0 | md | Title, objective, protocol, AI-assistance disclosure |
| 1 | md | Environment instructions |
| 2 | code | Paths; `EXPECTED_BUNDLE_SHA256 = ""` |
| 3 | code | Mount Drive |
| 4 | code | Verify and unpack the source ZIP by hash |
| 5 | code | Imports, build the runner, GPU report |
| 6 | md | Dataset and cache verification |
| 7 | code | Prepare data, verify weights, TRAIN preview |
| 8 | md | Architecture description |
| 9 | code | Layer/shape and parameter tables |
| 10 | md | Configuration and selection |
| 11 | code | Launch controls and trial status |
| 12 | md | Storage preflight |
| 13 | code | Storage plan |
| 14 | md | Training instructions |
| 15 | code | `experiments.execute(...)` |
| 16 | md | Resume instructions |
| 17 | md | Reading curves and errors |
| 18 | code | Show one trial's curves, confusion matrix, examples, 10 worst breeds |
| 19 | md | Comparison and timing scopes |
| 20 | code | Comparison table |
| 21 | md | Reproducibility and evidence |

Current values (cell 11): `SELECTED_TRIALS = ("resnet50-lr1e-4",)`, `START_NEW_TRIAL = True`, `RESUME_EXISTING_TRIAL = False`, `RUN_ALL_REMAINING = False`, `EXECUTION_PROFILE = "fp16-b16"`, `AUTHORIZE_ACTUAL_TRAINING = False`, `DRIVE_FREE_BYTES = None`, `FALLBACK_REASON = ""`.

| Output | Generated by | Displayed by | Retraining needed | Stored proof it ran |
|---|---|---|---|---|
| Learning curves | cell 15, `experiment_results.py:96` | cell 18 | No | Evidence ZIP |
| Comparison table | `experiment_results.py:201` | cell 20 | No | `comparison.csv` in ZIP |
| Confusion matrix | cell 15 | cell 18 | No | Evidence ZIP |
| Per-class report | cell 15 | cell 18 (10 worst) | No | Evidence ZIP |
| Predictions vs truth | cell 15 | cell 18 | No | Evidence ZIP |
| Cost plots | none | none | No | Code does not exist |

- Headings read as an academic notebook, with no phase numbers or agent commentary. Cell 0 carries an AI-assistance disclosure; keep it unless the course rules say otherwise.
- Training cannot start without `AUTHORIZE_ACTUAL_TRAINING = True` (`classification_experiments.py:228`). A rerun cannot overwrite a completed trial: completed trials are skipped (`:67`), a new trial directory must not exist (`:167`), and results are append-only and sealed.
- Cell 18 shows only one trial at a time (`RESULT_TRIAL`).

## 6. Evidence and checksum table

| Artifact | SHA-256 | Result |
|---|---|---|
| TRAIN indices (2,944) | `d76e09cfaa5043fc418ffa199790d486f8ab3fa5cfd31c0fa6d0fc7aae647f99` | Verified |
| VAL indices (736) | `b8cece2fc4fdfa5d31b5cd72460f47f17af36894a59fe8c87d804a118fea6bea` | Verified |
| TEST indices (3,669) | `f745792ffd2896bb588345d6261ff62f0a7c7ac2721533ba61d691e59d5a162a` | Verified |
| Phase 1B2 evidence | `7ea49fadaf32bbad26452a1064174c9f21d29f95490f1ebe8dec79426211f073` | Matches; 30 sealed files OK |
| Phase 1C evidence | `751d976bc23147cec0996e6f3908e4b2b28407659743f7675e6955ae7e469dbc` | Matches; 12 OK |
| Phase 1D evidence | `b110f948c4ac8eb2914eac5a6f4281d956d28bcbd63978d42f798172b8df357a` | Matches; 16 OK |
| Phase 2 evidence | `de2de295e02652560a6639934c4869a146b8ce79deb3e7b72c0dadca63ef0a1e` | Matches; 28 OK |
| Phase 3 evidence | `be43aee3be6994f6c14c5496ca9604d388a42048f14c7e2aeb4986a84d727b2b` | Matches; 11 OK |
| Phase 4 evidence | `013d6dcda8c665b28b93d406ff6640e66d416303c1791d85c7878c6b5834083d` | Present; no recorded hash, not "verified" as an archive |
| Phase 4 source v2 | `8e6d30c975fd54f5177bcaa22786a4137e515bcaf02998f1ed1d5231b493bf1f` | Matches handover and all six run identities; every member equals the working tree |

No listed archive is missing. Phase 4 internal checks: for each of the six trials, 8 of 9 sealed result files are present and match (the ninth, `best_model_state.pt`, is absent); every epoch `history.json` matches its completion record and parent chain; the comparison files match their seal.

Cross-check of Colab results, recomputed from `val_predictions.csv` against the VAL row manifest:

| Rank | Trial | Correct / 736 | VAL acc | VAL macro-F1 | Best epoch | Epochs | Train s | Forward ms | Pipeline ms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | vit-b16-lr1e-4 | 703 | 0.955163 | 0.955914 | 9 | 13 | 572.6 | 3.49 | 10.68 |
| 2 | resnet50-lr1e-4 | 701 | 0.952446 | 0.953489 | 8 | 12 | 466.2 | 1.81 | 9.85 |
| 3 | vit-b16-lr3e-4 | 701 | 0.952446 | 0.953282 | 10 | 14 | 617.6 | 3.90 | 10.75 |
| 4 | resnet50-lr3e-4 | 699 | 0.949728 | 0.949731 | 8 | 12 | 465.8 | 1.81 | 9.69 |
| 5 | efficientnet-b0-lr3e-4 | 694 | 0.942935 | 0.943445 | 9 | 13 | 430.0 | 1.14 | 8.27 |
| 6 | efficientnet-b0-lr1e-4 | 694 | 0.942935 | 0.943259 | 6 | 10 | 329.4 | 1.14 | 8.32 |

All values, the order and the tie-breaks match the pasted table. All six ran on a Tesla T4 in FP16, stopped by patience, with no AMP-skipped steps and no prediction changes on best-checkpoint replay.

## 7. Not verified (needs Colab or Drive)

| Item | Check to run there |
|---|---|
| Six best-weight files | In each `experiments/classification/<trial>/result-*/`, compare SHA-256 of `best_model_state.pt` with its `completion.json`. |
| Epoch checkpoints | Compare each `epoch-*/checkpoint.pt` size and SHA-256 with its `completion.json`. |
| Drive copy equals the local ZIP | Hash the Drive result files and compare with the ZIP seals. |
| Leftover `.writer` lease | Confirm `experiments/classification/.writer` is absent. |
| Drive dataset archives and pretrained cache | Run notebook cells 2 to 7 with authorization off. |
| Free Drive space before the search | Check account quota; the six trials budget up to about 13.2 GB. |
| Replay of a trained model on VAL | Load each best state on a GPU and reproduce the recorded correct count. |

Not checked locally either: Milestone 1 results themselves, and the contents of TEST images (deliberately).

## 8. Recommended next actions

1. Decide what to do with the Notebook 10 change. **Needs user approval** (files, Git).
2. Back up Drive weights and verify their hashes. **Needs user approval** (files).
3. Commit Milestone 2 code, configs, tests, notebooks and docs; handle ignored ZIPs and scratch folders. **Needs user approval** (files, Git).
4. Export CSV tables and figures from the Phase 4 evidence into `results/milestone2/`. **Needs user approval** (files).
5. Ask the TA about the 14 masks. No file change.
6. Pre-register the random search (ViT-B/16; hyper-parameters, ranges, seed, at most 30 trials) and implement it separately from the sealed trials. **Needs user approval** (files; training).
7. Complete the K-NN cost row and the accuracy-vs-cost figure. **Needs user approval** (files).
8. Then segmentation, instance segmentation, one-time TEST evaluation, report, demo, `m2-final`. **Needs user approval** (files, Git, training).

## Appendix A. Repository and Git state

- Top level: `configs docs features models notebooks report results scripts splits src tests tmp`, plus README, setup and requirements files, and the untracked PDF. All six required folders exist.
- Last commits: `968eb1e`, `61450fc`, `819ee41`, `7222eb1`, `b5bb874`. Ahead of `origin/main` by 3.
- Tags: only `m1-final`, peeled commit `7222eb18fc3a3a3945c300b3d9f71818c5ca6da6` (matches). No `m2-final`.
- `git diff m1-final --stat` (includes the working tree), from the post-tag commits `819ee41`, `61450fc`, `968eb1e`:
  - `README.md`, `TEAM_SETUP.md`: demo descriptions updated.
  - `notebooks/CSE480_11_Interactive_Live_Inference_Demo.ipynb`: new.
  - `notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb`: committed changes, then reverted in content by the uncommitted edit; the remaining difference is file formatting (MAJOR-2).
  - The tag itself is untouched.

## Appendix B. Split checks

Sizes 2,944 / 736 / 3,669, int64, no duplicates; TRAIN and VAL disjoint and together exactly 0..3679; TEST equals 0..3668 in order.

## Appendix C. TEST references

Reachable from the Phase 4 notebook (identity verification only; no TEST tensor, prediction or metric):

| Location | What is read |
|---|---|
| `classification_provenance.py:75-76` | TEST row manifest, including labels |
| `classification_provenance.py:88`, `:120-128` | TEST audit rows; builds `VerifiedClassificationData.test` |
| `classification_provenance.py:179-197` | Runtime cache holding TEST images (hashed as bytes, extracted if absent), official `test.txt`, split verification |
| `splits.py:103` | Hashes TEST indices and manifest |
| `splits.py:143-152` | Parses official `test.txt` |
| `splits.py:270` | Loads TEST indices |

Not reachable from the training path: `audit.py:146-208` (Phase 1B decodes all images and masks, including TEST, for integrity); `gpu_pipeline.py:9-14` (attempts TEST access and requires rejection); `classification.py:54` (guard). Milestone 1 code that handles TEST (`src/cse480/final_evaluation.py`, `feature_combination.py`, and the `scripts/complete_*`, `run_milestone1_*`, `verify_milestone1_*` family) is not imported by the Milestone 2 experiment code.

## Appendix D. Planned-but-undecided items (current assumptions only)

- Segmentation eligibility: the 14 all-background masks are marked unavailable for segmentation in the policy, pending approval.
- Trimap mapping: raw values 1, 2, 3 (`audit.py:13`), meaning pet, background, border; 1 = pet foreground (`audit.py:138`). No 0-based training mapping exists yet.
- Mask resizing: no training transform for masks exists. The only nearest-neighbour use found is a preview plot (`audit.py:237`).
- Instance masks and boxes: no helper exists. Whether border pixels merge into the pet mask is undecided.
