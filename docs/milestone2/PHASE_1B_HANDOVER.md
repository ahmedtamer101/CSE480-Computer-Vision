# CSE480 Milestone 2 · Phase 1B handover

The dataset integrity implementation and local verification are complete. Phase 1B acceptance is pending the user-run CPU Colab audit of the original Oxford-IIIT Pet archives. The user previously reported successful Drive archive recovery and SHA-256 verification. Colab will independently check the stored bytes before extraction.

## Authorized scope and historical evidence

This phase covers archive checks, safe extraction, the runtime cache, official annotation verification, fixed-split identity, and full image and trimap integrity. Milestone 1 files were read as evidence. All project writes were made within the isolated Milestone 2 directories. Both the active and archived Milestone 1 Color and KNN sources were preserved. An initial read-only `git status` was issued before the attached restriction was read. No further Git commands were issued.

The Milestone 1 supplementary TEST run followed an earlier observed TEST benchmark. In this phase, TEST access is for official annotation verification and structural integrity. The optional notebook preview uses TRAIN. The original split seed is 42 and all input split bytes are preserved.

| Split | Rows | Index namespace | Original split SHA-256 | Historical row manifest SHA-256 |
| --- | ---: | --- | --- | --- |
| TRAIN | 2,944 | `trainval` | `d76e09cfaa5043fc418ffa199790d486f8ab3fa5cfd31c0fa6d0fc7aae647f99` | `e849f2bc5801e7059d1de04abb16be81fa7a5f78d0a92c2a33c9e74d9c1b7120` |
| VAL | 736 | `trainval` | `b8cece2fc4fdfa5d31b5cd72460f47f17af36894a59fe8c87d804a118fea6bea` | `b8d0654daf1ae8f08c567da6d531f00bb38a7213270d84e8abf5a934f1486123` |
| TEST | 3,669 | `test` | `f745792ffd2896bb588345d6261ff62f0a7c7ac2721533ba61d691e59d5a162a` | `1ed2edba3497386265627f9b44f0df6f4eee3191749ff519221ad527c22cf482` |

The recorded manifest schema is `matrix_row,oxford_image_id,class_id`. The three observed CSV fingerprints match the comprehensive feature manifest. The historical validation lock pins that manifest, the 37 breed names, the split sizes and fingerprints, and the annotations archive fingerprint.

## Files and responsibilities

| Path | Responsibility |
| --- | --- |
| `src/milestone2/__init__.py` | Runtime package. |
| `src/milestone2/files.py` | Streaming SHA-256, guarded paths, and exclusive file creation. |
| `src/milestone2/archives.py` | Read-only Drive verification, verified copies, tar inspection, staging, cache completion and cache revalidation. |
| `src/milestone2/splits.py` | Official rows, historical lock and manifest verification, namespace and ordering checks, breed counts, and split snapshot. |
| `src/milestone2/audit.py` | README policy, non-official archive inventory, exact file matching, native JPEG/trimap checks, summary statistics, and TRAIN preview. |
| `src/milestone2/evidence.py` | Versioned runs, partial record retention, artifact hashes, and the completion gate. |
| `src/milestone2/build_bundle.py` | Reproducible allowlisted source ZIP builder. |
| `configs/milestone2/phase1b.json` | Archive pins, 37-breed class mapping, split pins, and trimap policy. |
| `notebooks/milestone2/CSE480_M2_01_Dataset_Integrity.ipynb` | Ordered CPU Colab workflow. |
| `tests/milestone2/test_{archives,splits,audit,evidence}.py` | Synthetic archive, split, structural audit and evidence tests. |
| `results/milestone2/CSE480_M2_Phase1B_Source_v1.zip` | Transfer bundle verified against local source and historical inputs. |

## Verification design

- **Archives and cache.** The notebook reads the original Drive files and records both sizes and streaming SHA-256 hashes. It copies the verified bytes to runtime storage and verifies both copies. Tar inspection rejects absolute and traversing paths, unexpected roots, links, special files, and conflicting entries. Exclusive writes stage the extraction. A completion record is created after the required Oxford layout and inventory checks. Reuse checks the archive specifications, copies, extracted path inventory, and every extracted file hash. Non-official paths are inventoried separately, including archive extras and required annotation metadata.
- **Split identity.** TRAIN and VAL must jointly cover the 3,680 official TRAINVAL rows with no common indices. TEST must cover its 3,669 official rows in order. The notebook loads the original `int64` arrays with pickle disabled, compares each indexed official row to its historical ID and zero-based breed label in sequence, checks all 37 breeds in each split, and records pairwise image ID overlaps. It writes a fresh split snapshot containing byte-identical indices, manifests, and historical provenance. The snapshot is immutable by workflow and verified by hashes. Future tools should check `split_snapshot/identity.json` before use.
- **JPEG and trimap integrity.** Each exact Oxford ID must resolve to its own JPEG and trimap PNG. Both are fully decoded. Images must convert to RGB. Masks are read in their native mode without palette conversion, rotation, resizing or relabeling. Evidence records dimensions, dtype, raw values, per-value counts, paths and anomalies. The expected README policy is raw 1 pet, raw 2 background and raw 3 border or unclassified boundary. The proposed future semantic target mapping is 1 to 0, 2 to 1 and 3 to 2. The proposed future instance foreground is raw 1, with border excluded. These policies are documented for later phases.
- **Readiness.** A structurally complete run may still be blocked if it finds an unresolved pair or README anomaly. A prerequisite error preserves available stage evidence in a versioned directory. An interruption can leave partial JSON Lines. Only a valid `completion.json` with matching evidence hashes certifies a finished audit.

## Local verification

The local Windows run used Python 3.14.7, NumPy 2.5.5, Pillow 13.0.0 and Matplotlib 3.11.2. All 50 Phase 1B automated tests ran and passed. There were 0 failures, 0 skips and 0 blocked local tests. Separate checks verified all eight frozen historical inputs, the official namespace index coverage, each manifest's 37-class coverage and zero image-ID overlaps. The 27-cell notebook passed structural checks and all 13 code cells compiled. The notebook loaded the actual source bundle in a temporary local directory. A synthetic six-record run then exercised the audit notebook on fresh and verified caches without an external Colab session.

Run from the local repository root in PowerShell.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/milestone2 -p 'test_*.py' -v
Get-FileHash -Algorithm SHA256 -LiteralPath 'results/milestone2/CSE480_M2_Phase1B_Source_v1.zip'
```

## Source transfer and CPU Colab run

The delivered ZIP contains 18 entries and is 92,050 bytes. It contains six runtime Python files, the notebook, the locked configuration, the three original split files, three historical row manifests, the historical validation lock and feature inventory, and `bundle_inventory.json` plus `SHA256SUMS.txt`. A local rebuild reproduced the exact ZIP fingerprint.

**ZIP SHA-256** `8a976a17019bc79a55e9dd12328ac16ddfc271145599cb28b28e19858923da8a`

1. In Google Drive, open **My Drive → CSE480 → Milestone2** and create **source** if needed. Upload the intact ZIP from `D:/s7/vision/project/CSE480_Starter_Project/CSE480_Starter_Project/results/milestone2/CSE480_M2_Phase1B_Source_v1.zip` into that folder. Keep the exact filename.
2. In Google Colab, use **File → Upload notebook** and select `D:/s7/vision/project/CSE480_Starter_Project/CSE480_Starter_Project/notebooks/milestone2/CSE480_M2_01_Dataset_Integrity.ipynb`. Select a CPU runtime under **Runtime → Change runtime type**.
3. Run section 2 and authorize Drive mounting. Leave the original verified archives under `MyDrive/CSE480/Milestone2/dataset/archives/`. Run section 3, verify the paths, and paste the ZIP fingerprint when prompted.
4. Run sections 4 through 9 to verify the source, check the archives, build or reuse the runtime cache, and verify the official lists and exact split identities.
5. Run sections 10 and 11. Wait for the audit to reach 7,349 records. Section 12 is the optional TRAIN preview. Run sections 13 and 14 to finalize evidence and print the outcome and Drive directory.
6. Retain `completion.json`, `summary.json`, `anomalies.json`, `splits.json` and `trimap_readme.json` for review. If a prerequisite fails, retain `failure.json` and the stage report when available. If the cache is incomplete or invalid, choose an unused runtime-local sibling such as `/content/cse480_m2/data/oxford-iiit-pet-recovery-1`, preserve the old directory, and rerun from section 3.

## Expected Drive output

The following layout is expected after a completed Colab run. Failed or interrupted runs can contain a subset.

```text
MyDrive/CSE480/Milestone2/dataset/audit/phase1b-<UTC time>-<run ID>/
  started.json
  environment.json
  source.json
  frozen_inputs.json
  drive_archives.json
  cache_preparation.json
  cache.json
  archive_inventory.json
  inventory_classification.json
  official_lists.json
  trimap_readme.json
  splits.json
  split_snapshot/
    identity.json
    splits/
    features/milestone1_comprehensive_v3/
    results/milestone1_comprehensive_v3/
  per_image.jsonl
  anomalies.json
  summary.json
  completion.json
```

## Acceptance and next session

| Check | Current status |
| --- | --- |
| Historical split and manifest fingerprints, class mapping, index structure | Verified locally. |
| Milestone 1 preservation and Phase 1B-only execution | Existing project files were read. Project writes were isolated. Model work was outside the run. |
| Original Drive archive fingerprints | User-reported Phase 1A verification. Independent Phase 1B check pending in Colab. |
| Safe extraction and archive extras | Synthetic tests passed. Actual Oxford layout and runtime cache are pending. |
| Official row identity and README policy | Validator locally tested. Official rows and README from the recovered archives are pending. |
| All 7,349 JPEG and trimap records, pairing and anomaly review | Pending the user-run audit and review. |
| Persistent evidence and final readiness | Synthetic export passed. Drive export and final readiness are pending. |

The next review needs the actual Colab completion and summary, the anomaly report, and any stage failure report if the notebook stopped. Archive layout, README wording, Colab runtime dependencies and disk capacity, and real data anomalies remain unverified. If the data is blocked, record the affected IDs and review the anomaly policy with the user before any later phase.
