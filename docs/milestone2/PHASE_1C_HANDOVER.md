# CSE480 Milestone 2 · Phase 1C handover

The Oxford-IIIT Pet classification adapter, DataLoader factory, tests and CPU Colab notebook are implemented. All 78 tests supported by the local dependencies passed. Final Phase 1C acceptance requires the user's Colab run and its sealed evidence. The earlier Phase 1B.2 `classification: READY` certifies image eligibility and provenance.

## Previous evidence

The local `results/milestone2/CSE480_M2_Phase1B2_Colab_Evidence.zip` matched the expected size of 1,616,516 bytes and SHA-256 `7ea49fadaf32bbad26452a1064174c9f21d29f95490f1ebe8dec79426211f073`. The verified audit was `phase1b2-20261211T160025Z-c2aa9322e19f`, with completion SHA-256 `f940259957978403c1203307f313d2b7cd38ff2c10f652e1cdb7feaf36b7b3eb`.

- All 30 completion-listed files and 36 archive-member comparisons matched. The archive-member reports were checked against the sealed extraction inventory. The eight historical inputs and split snapshot also matched.
- The 7,349 eligibility rows and 7,349 structural rows matched each historical `(split, matrix_row, image_id, class_id)` in order. All image IDs were unique. Both the eligibility manifest and the recomputed policy result accepted every original image for classification.
- The evidence records four reviewed PNG warnings and 14 unavailable segmentation annotations. Dataset identity and structure passed, classification was `READY`, and both segmentation tasks were `PENDING_APPROVAL`.
- Milestone 1’s reference baseline used frozen ImageNet-pretrained ViT-B/16 and cosine KNN with K=9. VAL accuracy was 92.5272% and macro-F1 was 0.925101. Supplementary TEST accuracy was 90.5151% and macro-F1 was 0.903743. The supplementary TEST run followed an earlier observed TEST benchmark. Phase 1C uses actual TEST records only for structural provenance.

| Split | Rows | Original split SHA-256 |
| --- | ---: | --- |
| TRAIN | 2,944 | `d76e09cfaa5043fc418ffa199790d486f8ab3fa5cfd31c0fa6d0fc7aae647f99` |
| VAL | 736 | `b8cece2fc4fdfa5d31b5cd72460f47f17af36894a59fe8c87d804a118fea6bea` |
| TEST | 3,669 | `f745792ffd2896bb588345d6261ff62f0a7c7ac2721533ba61d691e59d5a162a` |

## Interfaces and files

| File | Responsibility |
| --- | --- |
| `src/milestone2/classification_provenance.py` | Pins and revalidates the reviewed audit. Checks the original row manifests, official splits, archive inventory and runtime cache identity. Returns frozen records and a provenance report. |
| `src/milestone2/classification_config.py` | Reads and validates the versioned preprocessing proposal and the effective loader settings. |
| `src/milestone2/classification.py` | PyTorch dataset, transform definitions, explicit TEST access gate and seeded DataLoader factory. |
| `src/milestone2/classification_verification.py` | CPU tensor checks, metadata-only TorchVision compatibility verification, row coverage and sealed run output. |
| `configs/milestone2/classification_preprocessing_v1.json` | Common preprocessing proposal for ResNet-50, ViT-B/16 and EfficientNet-B0. |
| `tests/milestone2/test_classification_provenance.py` | Synthetic archive and evidence gates, frozen identity, settings and shared Pillow decoder tests. |
| `tests/milestone2/test_classification_torch.py` | Synthetic tensors, batch ordering, seeding, workers, image failures, TEST access and TorchVision compatibility. |
| `notebooks/milestone2/CSE480_M2_03_Classification_DataPipeline.ipynb` | User-run verification on a CPU Colab runtime. |
| `src/milestone2/build_bundle.py` | Existing builder extended with `--classification-v1`. |
| `results/milestone2/CSE480_M2_Phase1C_Classification_Source_v1.zip` | Versioned transfer bundle. |

`open_classification_data(source, audit_dir, cache_root, archive_directory=…)` verifies the sealed evidence and frozen inputs first. It reuses a verified cache or restores an absent one from the pinned archives. Existing invalid and incomplete cache directories are preserved and rejected. The runtime inventory SHA-256 must match the audit. Original official lists and split arrays are verified against the historical CSVs. The split seed remains 42.

`OxfordPetClassificationDataset(verified, split, preprocessing)` returns a CPU `(image, label)` pair. `image` has shape `[3, 224, 224]` and dtype `torch.float32`. `label` is a scalar `torch.int64` containing a zero-based breed ID from 0 through 36. `metadata(index)` returns a frozen record with the original image ID, matrix row, breed ID and media identity. Each access checks the captured bytes against the sealed image hash and uses the shared strict Pillow decoder to fully decode JPEG or PNG content and convert it to RGB. A missing, corrupt, changed or unexpected image produces an error identifying its row. No image is substituted or dropped.

`make_classification_loader(dataset, **options)` returns a DataLoader and its effective settings. Defaults are batch size 16, zero workers, seed 42, `drop_last=False`, `pin_memory=False` and `persistent_workers=False`. TRAIN shuffles by default. VAL preserves historical order and retains all rows. TRAIN coverage uses `shuffle=False` to match each result against its historical row. Batched image and label shapes are `[B, 3, 224, 224]` and `[B]`. Pinning is configurable for future GPU callers, and persistent workers require a positive worker count. The private Torch generator controls sampler order and worker seeds. Worker initialization seeds Python and NumPy from the Torch worker seed. With zero workers, use `torch.manual_seed` to reproduce augmentation in the calling process. These settings establish fresh-run seeding. Exact training resume is outside this phase.

Actual TEST has no default adapter access. A future final-evaluation caller must explicitly supply `test_access=TestAccess.FINAL_EVALUATION`. The CPU notebook checks default rejection using actual structural metadata. Only the synthetic fixtures exercise the opt-in branch. Actual TEST images are excluded from preview, coverage, preprocessing choices and evaluation.

## Preprocessing proposal v1.0.0

| Split | Geometry and augmentation |
| --- | --- |
| TRAIN | `RandomResizedCrop(224)` with scale `[0.8, 1.0]` and ratio `[0.75, 1.333333]`. Horizontal flip probability `0.5`. Brightness, contrast and saturation jitter `0.1` each. |
| VAL and future TEST | Resize the shorter side to `256`, then center-crop to `224 × 224`. Deterministic. |

Both recipes use bilinear interpolation with `antialias=True` on Pillow RGB images. Pillow applies antialiasing for bilinear resizing. After the crop and any augmentation, convert to float32 in `[0, 1]` and normalize using ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. The local Milestone 1 record documents the same ViT-B/16 evaluation geometry and normalization. The notebook compares the installed TorchVision weight-enum transform metadata for all three planned architectures, including crop size and normalization. It records the preset resize and interpolation, which can vary by weight enum. The run needs no network downloads, model instances or pretrained weights. These are initial settings awaiting any later experimental selection.

## Local reproduction

Run from `D:/s7/vision/project/CSE480_Starter_Project/CSE480_Starter_Project` in PowerShell.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
.\.venv\Scripts\python.exe -B -m milestone2.classification_provenance results/milestone2/CSE480_M2_Phase1B2_Colab_Evidence.zip
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/milestone2 -p 'test_*.py' -v
Get-FileHash -Algorithm SHA256 -LiteralPath 'results/milestone2/CSE480_M2_Phase1C_Classification_Source_v1.zip'
```

The project environment had Python 3.14.7, NumPy 2.5.5, Pillow 13.0.0 and Matplotlib 3.11.2. PyTorch and TorchVision were unavailable. Of 94 discovered cases, 78 test bodies executed and passed, including all 60 prior tests and 18 new non-Torch tests. There were zero failures and zero errors. The 16 skips are the 16 tests blocked by those missing dependencies. The notebook has 19 cells and all nine code cells compiled. The ZIP bootstrap verified the released bundle and rejected a wrong outer checksum. The original bundles matched their recorded release fingerprints. The new ZIP rebuilt byte-for-byte.

One read-only `git status` command was issued before the attached restriction was read. Subsequent work used filesystem inspection. Project writes were restricted to the authorized Milestone 2 paths.

## Manual CPU Colab run

The source bundle is **134,799 bytes**, with 32 entries including both integrity manifests. It contains the required runtime code, configurations, notebook, tests and eight frozen inputs.

**Source ZIP SHA-256** `a54b3a7f833d9ac92acd58e7bcf015cb1efed9adde34be1d6cf60cf9391d5b6b`

1. Upload `results/milestone2/CSE480_M2_Phase1C_Classification_Source_v1.zip` intact to **My Drive → CSE480 → Milestone2 → source**. Keep the original filename.
2. In Colab choose **File → Upload notebook** and open `notebooks/milestone2/CSE480_M2_03_Classification_DataPipeline.ipynb`. Select a CPU runtime in **Runtime → Change runtime type**.
3. Paste the ZIP SHA-256 above into `EXPECTED_BUNDLE_SHA256` in section 1. Run section 2 yourself and authorize Drive. Run section 3 to verify the bundle.
4. Leave the archives at `/content/drive/MyDrive/CSE480/Milestone2/dataset/archives` and the entire audited evidence folder at `/content/drive/MyDrive/CSE480/Milestone2/dataset/audit/phase1b2-20261211T160025Z-c2aa9322e19f`. Run sections 4 through 9 in order. The default runtime dataset directory is `/content/cse480_m2/data/oxford-iiit-pet/extracted`. If an existing cache fails verification, preserve it and use an unused sibling `CACHE_ROOT` in section 1 before restarting the notebook run.
5. Retain the complete new `/content/drive/MyDrive/CSE480/Milestone2/dataset/classification_verification/phase1c-<UTC timestamp>-<run ID>/` directory. A successful run prints `Phase 1C classification pipeline READY`, row counts and the completion SHA-256. If it stops, retain its evidence directory and `failure.json` when available.

The final directory includes `completion.json`, `summary.json`, `coverage.json`, `per_image.jsonl`, `smoke.json`, `protocol.json`, `provenance.json`, `environment.json`, synthetic test results and a TRAIN preview. Hashes in `completion.json` cover the persisted evidence. Both original data and sealed Phase 1B.2 evidence remain at their existing Drive locations.

## Acceptance and next-session review

- [x] Verify the prior seal, historical rows, original fingerprints and classification eligibility.
- [x] Implement the class mapping, cache gate, preprocessing, loaders and TEST opt-in. Pass all feasible local tests and verify the notebook and source bundle.
- [ ] Review actual Colab evidence. Verify all completion-listed hashes and confirm 2,944 TRAIN rows and 736 VAL rows, original identities and labels, CPU finite float32 RGB tensors, scalar int64 labels, batch shapes, seed evidence and deterministic VAL transforms. Confirm all 94 tests pass in the bundled environment.
- [ ] Confirm that `Egyptian_Mau_186` and `Egyptian_Mau_14` load as reviewed TRAIN PNGs and that `Egyptian_Mau_156` loads as a reviewed VAL PNG. Compare `per_image.jsonl` to the historical TRAIN and VAL manifests. At batch size 16, expect 184 TRAIN batches and 46 VAL batches. The synthetic tests exercise the incomplete batch case.
- [ ] Check the actual TEST rejection in `smoke.json`, the zero actual TEST tensors and absence of training and inference in `summary.json`, and the saved persistent evidence. If the run failed, begin with `failure.json` and the latest completed stage.

This handover stops at Phase 1C. The earlier segmentation policy still requires an explicit course TA decision. Phase 1D and Phase 2 are outside this handover.
