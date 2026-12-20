# ViT-B/16 random search: handover

Status on 2026-12-20: code, plan, notebook and source ZIP are ready and tested locally. **No trial has been trained.** The team runs the training on Colab.

## 1. What was registered before training

| Item | Value |
|---|---|
| Model | ViT-B/16, TorchVision `IMAGENET1K_V1` |
| Searched trials | 20 (the course allows at most 30) |
| Candidates for the final choice | 21: the 20 searched trials plus trial 0, the initial trial |
| Sampler | `numpy.random.default_rng(42)`, all trials drawn at once, exact duplicates drawn again |
| Plan SHA-256 | `4cf4c203c416262ea0329595f6e81fa54d0c503322d1ff466a634c23bd9fdca7` |
| Plan file | `configs/milestone2/classification_search_plan_v1.json` |
| Configuration | `configs/milestone2/classification_search_v1.json` |
| Selection configuration | `configs/milestone2/classification_search_selection_v1.json` |
| Selection SHA-256 | `254a90d4d2c25d5253753d6dbff2c13dbb478d538aa8888ff8f8f54df4dca2e5` |
| Selection | Highest VAL accuracy, then highest VAL macro-F1, then lower trial number |
| Source ZIP | `results/milestone2/CSE480_M2_Phase5_Search_Source_v2.zip`, 302,131 bytes |
| Source ZIP SHA-256 | `5d07e6a075f57c6a10408d13e4acce1b7df3fa9d1127a16a572486b890325460` |

The plan hash covers every trial value and the whole search configuration. The plan and selection hashes are also written in `classification_search.py`, and the first authorized run copies both files to Drive. Any later change is rejected. Both hashes are computed from the JSON content, not from the raw file bytes, so `sha256sum` on the files gives different values.

Use only source ZIP **v2**. ZIP v1 was never used for training and does not include trial 0 as a candidate.

### Trial 0: the initial trial is a candidate

The team decided this before any searched trial was trained.

- Trial 0 is `vit-b16-lr1e-4`, with VAL accuracy 0.955163 and VAL macro-F1 0.955914. It appears everywhere as "trial 0 (initial trial, not part of the 20 searched trials)".
- It is **not** trained again. Its sealed result is read from `experiments/classification/vit-b16-lr1e-4/` on Drive. The SHA-256 of its completion record must be `a3428d5491db62fd70e6416bea130ddc739d3f64f47f6e1c31a577e22f7248a8`. If it differs, training and reporting stop with an error.
- The rule is unchanged: VAL accuracy, then VAL macro-F1, then lower trial number. Trial 0 has the lowest number, so it wins an exact tie. This is the conservative choice: the original setting is replaced only if a searched trial is strictly better on VAL.
- If trial 0 wins, `chosen_setting.json` says: "The original setting was kept. Tuning did not beat it." This is a valid result and should be reported as it is.

`classification_search_v1.json` still contains the line "reference only, not candidates for the chosen setting". It was left unchanged on purpose, because the plan hash covers that file. The selection configuration replaces that line and says so in its `replaces` field.

## 2. Search space and reasons

| Hyper-parameter | Range | Why |
|---|---|---|
| Learning rate | 5e-5 to 5e-4, log scale | Contains both initial values (1e-4 and 3e-4) with room on each side |
| Weight decay | 1e-5 to 1e-2, log scale | Contains the initial 1e-4 and reaches the PyTorch AdamW default of 1e-2 |
| Effective batch size | 16, 32 | 32 gives smoother gradients. The GPU still processes 16 images at a time. The learning rate is not rescaled |
| Head dropout | 0, 0.1, 0.2, 0.3, 0.5 | From no dropout to a strong value, with the initial 0.2 in the middle |
| Unfrozen encoder blocks | 1, 2, 4 of 12 | More trainable blocks adapt more, but overfit more easily and cost more time and space |
| Label smoothing | 0, 0.05, 0.1, 0.2 | 0 is the initial setting and 0.1 is a common default |

The final encoder layer norm and the head are always trainable. Trainable parameters: 7,117,861 (1 block), 14,205,733 (2 blocks) and 28,381,477 (4 blocks), out of 85,827,109.

Learning rate and weight decay are rounded to 3 significant digits, so the plan is identical on every computer.

### The plan

| Trial | Learning rate | Weight decay | Batch | Dropout | Blocks | Smoothing |
|---|---|---|---|---|---|---|
| 1 | 0.000297 | 0.000207 | 16 | 0.5 | 1 | 0.1 |
| 2 | 0.0000621 | 0.00845 | 32 | 0.3 | 4 | 0.2 |
| 3 | 0.0000672 | 0.000224 | 32 | 0.1 | 1 | 0.2 |
| 4 | 0.00022 | 0.00294 | 32 | 0.2 | 2 | 0 |
| 5 | 0.000179 | 0.0000155 | 32 | 0.5 | 1 | 0.1 |
| 6 | 0.000286 | 0.000116 | 16 | 0.5 | 2 | 0.2 |
| 7 | 0.0003 | 0.0000384 | 16 | 0.2 | 2 | 0 |
| 8 | 0.0000713 | 0.00112 | 32 | 0.3 | 2 | 0.2 |
| 9 | 0.000106 | 0.000129 | 16 | 0.2 | 4 | 0 |
| 10 | 0.0000674 | 0.000267 | 16 | 0.1 | 2 | 0.1 |
| 11 | 0.000137 | 0.00315 | 32 | 0.3 | 1 | 0.05 |
| 12 | 0.00034 | 0.0026 | 32 | 0.1 | 4 | 0.05 |
| 13 | 0.000241 | 0.0000263 | 32 | 0 | 4 | 0 |
| 14 | 0.000306 | 0.000988 | 16 | 0.3 | 1 | 0.2 |
| 15 | 0.000144 | 0.000508 | 16 | 0 | 1 | 0 |
| 16 | 0.000233 | 0.000259 | 32 | 0.2 | 1 | 0.2 |
| 17 | 0.000216 | 0.000458 | 16 | 0.2 | 4 | 0.05 |
| 18 | 0.0000537 | 0.000204 | 32 | 0.1 | 1 | 0.05 |
| 19 | 0.000357 | 0.0000503 | 32 | 0 | 4 | 0.05 |
| 20 | 0.0000983 | 0.000968 | 16 | 0.2 | 2 | 0.2 |

## 3. What stays the same as in the six initial trials

- Data split, preprocessing and augmentation hash, AdamW, cosine schedule, at most 15 epochs, patience 4, training seed 42 and head seed 42.
- **FP16 loss scale:** initial scale 1.0, growth factor 2, backoff factor 0.5, growth interval 2,000 updates. FP16 numbers have a small range, so the loss is normally multiplied by a scale to protect tiny gradients. The PyTorch default starts at 65,536. The initial trials started at 1.0, so this protection was mostly off, yet no update was skipped and accuracy was high. The search keeps 1.0 so that its results remain comparable with Table 2.1.
- With batch 32 there are half as many updates per epoch. The loss scale therefore grows after about 22 epochs instead of 11, which means it stays at 1.0 in those trials.

Label smoothing changes only the loss used for training. The logs, curves and VAL loss use plain cross-entropy, so trials can be compared. The smoothed value is saved as `objective_loss`.

## 4. How to run on Colab

1. Upload the source ZIP to **My Drive / CSE480 / Milestone2 / source**. Do not unzip it.
2. Open `notebooks/milestone2/CSE480_M2_Hyperparameter_Search.ipynb` in Colab and select a T4 GPU (**Runtime / Change runtime type**).
3. Paste the source ZIP SHA-256 from Section 1 into `EXPECTED_BUNDLE_SHA256`.
4. Run the cells from the top to **Run controls**, with `AUTHORIZE_ACTUAL_TRAINING = False`. Check that both GPU probes say `PASS`, the six earlier trials are "sealed and verified", the trial 0 completion hash is verified, and the plan and selection hashes match Section 1.
5. Check your free space at drive.google.com / Storage. Enter it in `DRIVE_FREE_BYTES`, for example `20_000_000_000`.
6. Start with `SELECTED_TRIALS = ("search-01",)`. Set `AUTHORIZE_ACTUAL_TRAINING = True`, then run the controls cell and the training cell.
7. After trial 1 finishes, compare its time and folder size with Section 5. Then select a few more trials, for example `("search-02", "search-03")`, or set `RUN_ALL_REMAINING = True`.
8. When all 20 trials are completed or failed, set `SAVE_RESULTS = True` and run the two results cells. Download the new folder from `experiments/classification_search/summaries/`.

Keep one Colab session running at a time.

### After a disconnect

1. Open a new T4 runtime and run the notebook from the top with the same ZIP.
2. The status table shows the trial as `incomplete`. Put its name in `SELECTED_TRIALS`, set `START_NEW_TRIAL = False` and `RESUME_EXISTING_TRIAL = True`, then run the controls and training cells.
3. If you see "Writer lease exists", make sure no other session is running. Then move `experiments/classification_search/.writer` elsewhere in Drive. Do not touch the trial folders.
4. "Run identity differs" means Colab gave you a different GPU, driver or library version. Try a new T4 runtime. If it never matches, the trial stays in the table as failed and counts towards the 20.

### Trial status

| Status | Meaning | What to do |
|---|---|---|
| missing | Not started | Start it |
| incomplete | Interrupted | Resume it |
| failed | An error was recorded with its text | Read the error. Resume it if the cause was outside the trial, such as Drive space |
| completed | Sealed | Nothing. It is never rerun or overwritten |

"Run all remaining" starts only `missing` trials. It continues after an out-of-memory or numerical error and stops after any other error.

## 5. Expected time and Drive space

These are estimates based on the initial T4 runs (about 56 seconds per ViT epoch including VAL and saving, and an average of 12.3 epochs per trial). Trials with 2 or 4 unfrozen blocks are assumed to need about 62 and 74 seconds per epoch. The notebook recalculates the space from the real files on Drive.

| | 1 block | 2 blocks | 4 blocks | All 20 trials |
|---|---|---|---|---|
| Number of trials | 8 | 6 | 6 | 20 |
| Expected space per trial | 1.4 GB | 2.5 GB | 4.6 GB | **about 53 GB** |
| If every trial runs 15 epochs | | | | about 63 GB |
| `DRIVE_FREE_BYTES` required to start one trial | 2,491,636,882 | 4,015,812,882 | 7,064,164,866 | 86,412,961,544 |

Expected time: **about 5 to 6 hours** of T4 time in total, so plan for several sessions.

**A free 15 GB Google account is not enough.** The required values in the last row include a safety margin. "Run all remaining" asks for the full amount for every trial it will start, so select trials in small groups if space is limited. Options:

1. Use an account with about 100 GB of storage. This is the simplest option.
2. Run a few trials at a time and, after each group, make a full copy of the completed trial folders elsewhere. The notebook needs those folders on Drive to build the final tables.
3. After a trial is completed, its tables, seal and best weights need only the checkpoints of its best and its last epoch. Removing the other `epoch-*` folders of completed trials would reduce the total to about 14.5 GB. This breaks the "keep everything" policy of the initial trials, so it needs a team decision. No code here deletes anything.

## 6. Results that are saved

`experiments/classification_search/search-XX/` has the same structure as the initial trials: run identity, every epoch checkpoint, and one sealed result folder with metrics, VAL predictions, figures and best weights.

Each `summaries/summary-.../` folder is sealed and never changed:

- `search_trials.csv`: trial 0 and all 20 searched trials with settings, parameters, best epoch, epochs run, stop reason, VAL scores, time, GPU memory, scaler counts, checkpoint hashes and error text.
- `table_2_4.csv`: rows for the course's Table 2.4, with trial 0 in the first row and marked as the initial trial. The TEST columns are empty and marked "filled once at final evaluation".
- `chosen_setting.json`: the best of the 21 candidates and whether tuning beat the original setting. It says `provisional` until no searched trial is missing or incomplete.
- Six figures (only when `SAVE_RESULTS` is used): VAL accuracy against each hyper-parameter, curves of the chosen trial, VAL accuracy of all trials per epoch, confusion matrix, F1 per breed, and the trial table. Trial 0 is marked as the initial trial in the comparison figures and the table.

## 7. TEST rule

**The chosen setting may be evaluated on TEST only once, at the final gate, after `chosen_setting.json` says `final`.** That evaluation is a separate later task and is not part of this code.

**The search never builds a TEST dataset, prediction or score.** It builds TRAIN and VAL datasets only, and every other split is rejected before any file is written.

**The shared split check reads TEST names and labels only to confirm that the splits are unchanged, exactly as it did for the six initial trials.** This check is the existing function `open_classification_data`. It compares the stored image lists of all three splits with the official lists and verifies the bytes of the image cache. The team decided to keep this one shared check and not to write a separate one. State this in the report.

## 8. What was checked, and what was not

Checked locally (WSL, PyTorch 2.14.1+cu130, no network):

- 200 earlier Milestone 2 tests and 47 new tests pass, with 0 failures and 0 skips. One earlier test was deliberately not run because it reads TEST labels.
- The 47 new tests also pass from a clean copy extracted from the source ZIP.
- With label smoothing 0, the new training loop gives bit-identical weights to the existing engine on a toy model.
- Trial 0 was read from its real sealed JSON files in `results/milestone2/classification/`, and its hash and settings matched. Tables and figures were built from it together with invented scores for the searched trials, once with trial 0 winning and once with a searched trial winning.
- The real ViT-B/16 code path ran for one epoch on an RTX 3050 with random weights and 64 synthetic images (4 blocks, batch 32, FP16). Peak allocated GPU memory was 1.1 GB and the checkpoint was 340,691,365 bytes.

Not yet verified, because it needs Colab or Drive:

- The notebook itself. Every code cell compiles, but it was not executed.
- The pretrained weights, image cache and six initial trials on Drive.
- The time and space estimates, and real training results.

## 9. Running the tests

Run this in PowerShell from the repository root. It skips the test that reads TEST labels.

`TESTING.md` was written before these tests existed. Its `prior` group now also finds the new files and reports missing Matplotlib errors for them. Use the version below.

```powershell
$script = @'
import sys, unittest
group = sys.argv[1]
skip = "test_release_membership_order_and_exact_counts_on_synthetic_media_observations"
def cases(suite):
    for item in suite:
        yield from (cases(item) if isinstance(item, unittest.TestSuite) else [item])
def kind(name):
    if "test_classification_search" in name or "test_search_training" in name:
        return "search"
    return "experiment" if "test_classification_experiments" in name else "prior"
found = cases(unittest.TestLoader().discover("tests/milestone2", pattern="test_*.py"))
chosen = [c for c in found if kind(c.id()) == group and not c.id().endswith(skip)]
result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(chosen))
sys.exit(not result.wasSuccessful())
'@
$python = '/home/ahmed/.venvs/robot-yolo/bin/python'
$plots = 'src:/usr/lib/python3/dist-packages'
$script | wsl -d Ubuntu-24.04 --exec env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - prior
$script | wsl -d Ubuntu-24.04 --exec env PYTHONPATH=$plots PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - experiment
$script | wsl -d Ubuntu-24.04 --exec env PYTHONPATH=$plots PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - search
```

Expected: 182, 18 and 47 tests pass.

## 10. New files

| File | Purpose |
|---|---|
| `configs/milestone2/classification_search_v1.json` | Search space, fixed protocol and reasons |
| `configs/milestone2/classification_search_plan_v1.json` | The 20 registered trials and their hash |
| `configs/milestone2/classification_search_selection_v1.json` | The 21 candidates and the selection rule |
| `src/milestone2/classification_search.py` | Sampler, plan checks and selection rule |
| `src/milestone2/search_training.py` | Dropout and unfreezing depth, label smoothing, training loop |
| `src/milestone2/search_runner.py` | Start, resume, failure records, storage checks |
| `src/milestone2/search_results.py` | Tables, chosen setting and sealed summaries |
| `src/milestone2/search_figures.py` | Figures from saved results |
| `src/milestone2/build_search_bundle.py` | Builds the source ZIP |
| `tests/milestone2/test_classification_search.py`, `test_search_training.py` | 47 tests |
| `notebooks/milestone2/CSE480_M2_Hyperparameter_Search.ipynb` | Colab notebook |

## 11. Commit plan

Nothing is committed yet. The source ZIP is ignored by Git because of the `*.zip` rule, so the last commit first adds this line to `.gitignore`, below the other Milestone 2 ZIP lines:

```text
!results/milestone2/CSE480_M2_Phase5_Search_Source_v2.zip
```

| Commit | Message | Files |
|---|---|---|
| 1 | Add ViT-B/16 random search source, plan and tests | Three `classification_search*` configs, six source files, two test files |
| 2 | Add random search notebook and handover | Notebook and this document |
| 3 | Add random search source ZIP | `.gitignore` and ZIP v2 |

Do not use `git add .` or `git add results`. The untracked PDF and the `phase3-*` and `phase4-*` verification folders are not part of this plan. Commit before training, so the history shows that the plan and the selection rule came first.
