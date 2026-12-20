# CSE480 Milestone 2 · Phase 1B.2 handover

## Status

The anomaly resolution implementation and local verification are complete. The user-run CPU Colab verification is pending. The proposed semantic and instance supervision policy awaits approval from the course TA.

The user reported that the original Phase 1B run `phase1b-20261211T151605Z-43a2af7b00b0` finished `COMPLETE / BLOCKED`. It covered 7,349 records and reported 18 row anomalies, zero dataset-level anomalies, and passing split and trimap README checks. Four `.jpg` files encoded PNG content. Fourteen masks contained only native raw value `2` and supplied zero pet or border pixels. The historical cause of the annotation contents is unknown. These observations came from the user’s actual Colab audit and subsequent investigation. The local Phase 1B.2 tests used synthetic media and the frozen historical row inputs.

Milestone 1’s reference baseline is frozen ViT-B/16 with cosine KNN at K=9, 92.5272% VAL accuracy and 90.5151% supplementary TEST accuracy. The supplementary TEST run followed an earlier observed TEST benchmark. Phase 1B.2 limits TEST use to structural integrity and native annotation eligibility.

## Policy and evidence

- Policy `cse480-oxford-iiit-pet-phase1b-resolution`, version `2.0.0`, binds the original audit, archive SHA-256 and sizes, split arrays, row manifests, validation lock and class mapping evidence. The policy SHA-256 is `fcd15c13d3d8125b83effefbd06da72e9c2a0067828f8315c662f0d6be184092`.
- The shared Pillow decoder verifies structure, loads the native pixels and uses `Image.convert("RGB")` for JPEG and PNG, including RGBA. The original format observation stays visible. Each reviewed PNG becomes a warning only after the record identity, native mode, expected paths, mask labels, dimensions and archive byte checks all pass. Its classification and both supervision flags are true.
- The fourteen reviewed all-background trimaps retain their images, labels, split positions and original annotations. When verified, they have classification eligibility and unavailable supervision for both segmentation tasks. Under the proposal, exclude them before predictions and from training loss and evaluation metrics. They supply no negative detection target. A native trimap with even one valid pet pixel retains supervision when its integrity checks pass.
- An unexpected anomaly or an unconfirmed reviewed case is fatal. Per-row image classification eligibility is recorded independently of mask availability. Final readiness for any task requires a complete, sealed audit with no fatal findings. Verified tasks report `PASS` for dataset identity and structural integrity and `READY` for classification. Semantic and instance training and evaluation report `PENDING_APPROVAL` when the structural gates pass.
- The v2 verifier reads the original completion marker, verifies each referenced evidence hash, compares the original row evidence with the policy, and records the original completion SHA-256. It also compares 36 cached files with the verified archive members and re-audits every official pair. The new run saves the raw observations in `per_image.jsonl`, the all-row manifest in `eligibility.jsonl`, severities in `anomalies.json`, counts in `summary.json`, and task and approval states in `readiness.json` and `approval.json`. The run creates files exclusively and writes `completion.json` last with their SHA-256 digests.

| Expected outcome | TRAIN | VAL | TEST | Total |
| --- | ---: | ---: | ---: | ---: |
| Original membership | 2,944 | 736 | 3,669 | 7,349 |
| Classification eligibility | 2,944 | 736 | 3,669 | 7,349 |
| Proposed semantic supervision | 2,937 | 736 | 3,662 | 7,335 |
| Proposed instance supervision | 2,937 | 736 | 3,662 | 7,335 |

## Local verification and transfer

The Windows virtual environment ran 60 Milestone 2 tests, including all 50 original tests and 10 additional tests. All 60 passed, with zero failures, skips or blocked local tests. Python was 3.14.7, NumPy 2.5.5 and Pillow 13.0.0. A separate smoke check compiled the five notebook code cells, exercised the verified ZIP bootstrap locally, rejected a wrong ZIP fingerprint, and rebuilt the 20-member ZIP with an identical digest. The eight frozen inputs, original Phase 1B config and original notebook matched the v1 ZIP payload. The v1 ZIP matched its historical hash `8a976a17019bc79a55e9dd12328ac16ddfc271145599cb28b28e19858923da8a`.

Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/milestone2 -p 'test_*.py' -v
Get-FileHash -Algorithm SHA256 -LiteralPath 'results/milestone2/CSE480_M2_Phase1B_Resolution_Source_v2.zip'
```

The v2 ZIP is 99,571 bytes. Its SHA-256 is `3bc809a720d4c648731d04da2f0b0592331f5139308102df2b74caa0c4ef160b`. The inventory contains the required runtime modules, v2 notebook, Phase 1B configuration, proposed policy, eight frozen inputs and two bundle integrity files.

1. Upload `results/milestone2/CSE480_M2_Phase1B_Resolution_Source_v2.zip` to **My Drive → CSE480 → Milestone2 → source**. Keep the filename and upload the ZIP intact.
2. In Colab choose **File → Upload notebook** and select `notebooks/milestone2/CSE480_M2_02_Dataset_Anomaly_Resolution_v2.ipynb`. Choose CPU in **Runtime → Change runtime type**.
3. Run sections 1 through 3 in order. Authorize the Drive mount and enter the v2 ZIP SHA-256 above. Keep both archive files in `MyDrive/CSE480/Milestone2/dataset/archives` and the complete original audit in `MyDrive/CSE480/Milestone2/dataset/audit/phase1b-20261211T151605Z-43a2af7b00b0`.
4. Run section 4 for archive and evidence verification and the full native-media audit. If the runtime-local cache is incomplete or invalid, preserve it and set `CACHE_ROOT` in section 2 to an unused sibling before rerunning from section 2.
5. Run section 5 to verify the saved output. Retain the complete new `MyDrive/CSE480/Milestone2/dataset/audit/phase1b2-<UTC timestamp>-<run ID>` directory. If the run stops, retain `failure.json` and its accompanying evidence.

## Next-session acceptance

- [x] Preserve the v1 ZIP, original notebook and config, and frozen inputs. Synthetic tests verified that resolution preserves original audit output, archive files and a verified cache.
- [x] Implement and locally test anomaly severity, eligibility, full row retention and pending approval. Prepare the versioned notebook and source ZIP.
- [ ] Receive and review the user-run Colab directory. Verify `completion.json` and its SHA-256 inventory, `original_audit.json`, `archive_comparison.json`, `summary.json`, `eligibility.jsonl`, `readiness.json` and `approval.json`. Confirm all 18 reviewed observations and 36 archived file matches, zero unresolved fatal findings, all 7,349 rows and matching task counts. If the run stopped, review `failure.json` first.
- [ ] Obtain an explicit course TA decision for the native all-background rule and the proposed loss and metric exclusions for both segmentation tasks. Record a separate dated decision with the approver and role, a source reference and SHA-256 of the decision evidence, the policy ID, version and SHA-256, and the tasks and uses covered. Tie it to the verified v2 completion digest. The delivered phase publishes `PENDING` with null approval provenance and preserves the sealed result for future review.

Stop before Phase 1C and model work while the Colab evidence and TA decision are pending.
