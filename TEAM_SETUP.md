# CSE480 Milestone 1 team setup

The project classifies 37 Oxford-IIIT Pet breeds with handcrafted descriptors, frozen ViT-B/16 embeddings and SIFT bag of visual words. It compares 1-NN, KNN and mRMR-selected features on fixed splits of 2,944 TRAIN, 736 VAL and 3,669 TEST images. The packaged caches and saved results let you run the tests and demonstration before downloading the dataset.

## Project layout and authoritative evidence

| Path | Contents |
|---|---|
| `src/cse480/`, `tests/`, `scripts/` | Feature extraction, preprocessing, classifiers, selection, unit tests, historical builders and read-only verifiers. |
| `notebooks/` | Historical workflows 01–09 and local cached demo 10. Notebooks 01–09 use the original Colab/Drive paths and contain archived generation cells. |
| `splits/` | Fixed ordered split indices. Use the comprehensive row manifests to map a row to its image and class. |
| `features/` | Authoritative Color, HOG, pooled HOG, ViT and SIFT-200 matrices at the top level. Root-level LBP, GLCM-40 and old composite matrices are historical. |
| `features/milestone1_revision_v2/` | Corrected LBP TRAIN and VAL. Corrected LBP TEST is under `test_only/`. The corrected HOG dictionaries are here too. |
| `features/milestone1_comprehensive_v3/` | Authoritative GLCM-48, handcrafted-2216 and ALL-3184 matrices, dictionaries and row manifests. |
| `models/` | Verified SIFT-200 vocabulary and metadata. The 64-word vocabulary is historical. |
| `results/milestone1_comprehensive_v3/` | Authoritative VAL lock, 1-NN, selected KNN and mRMR, and full VAL evidence. |
| `results/milestone1_supplementary_test_v3/` | Authoritative saved TEST scores, timing, confusion matrices and [Tables 1.1–1.5](results/milestone1_supplementary_test_v3/submission_evidence/evidence_summary.md). |
| `docs/`, `SHA256SUMS.txt` | Technical evidence, historical locked sources and packaged file checksums. |

Use `paths_for` in `scripts/milestone1_comprehensive_common.py` or the comprehensive lock to resolve files. The final column order is Color (90), corrected LBP (170), GLCM (48), standard HOG (1,764), pooled HOG (144), ViT (768), SIFT-200 (200). Handcrafted stops after pooled HOG. Historical files retain their original paths so independent checksum and archive verification can cover both protocols.

## Install and run

The tested general-purpose environment uses **Windows and Python 3.14.7**. Open PowerShell in the extracted project root:

```powershell
py -3.14 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-team-windows.txt
& $py -m pip check
& $py -B -m unittest discover -s tests -v
& $py -B -m unittest discover -s tests -p test_final_verification.py -v
& $py -B scripts/verify_milestone1_team_handover.py --manifest --demo
```

You can install the same pinned files with `uv pip install --python $py -r requirements-team-windows.txt` if you use uv.

The package verifier authenticates the listed files and checks 27 canonical matrices, ordered labels, dictionaries, composite blocks and the SIFT digest. The demo command runs Notebook 10, which covers Tables 1.1–1.5. It recomputes the Table 1.3a VAL grid from cached TRAIN and VAL features and loads the remaining results from saved evidence. For an interactive session, open `notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb` and run all cells with Python 3.11+, NumPy, and threadpoolctl. For a source checkout without the package manifest, omit `--manifest`. Historical notebooks may need Torch and TorchVision and project-specific Colab directories.

## Obtain the Oxford data

Download the official JPEG and annotation archives from Oxford using the provided direct links or Academic Torrents. Put them under `data/` and leave them compressed for the commands below. The Oxford page provides dataset attribution and CC BY-SA 4.0 terms and identifies the original image owners as copyright holders. The ZIP includes derived coursework figures, feature caches and results. [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

| Archive | SHA-256 |
|---|---|
| `images.tar.gz` (791,918,971 bytes) | `67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d` |
| `annotations.tar.gz` | `52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91` |

```powershell
Get-FileHash .\data\images.tar.gz,.\data\annotations.tar.gz
& $py -B scripts/verify_milestone1_published.py --annotations data/annotations.tar.gz
& $py -B scripts/verify_milestone1_numerical_fixes.py --annotations data/annotations.tar.gz --images data/images.tar.gz
& $py -B scripts/audit_milestone1_image_caches.py --annotations data/annotations.tar.gz --images data/images.tar.gz
```

The published verification covers 186 historical digests, the six original TEST cases and the 30 supplementary TEST cases using saved outputs. The numerical audit compares all 102 VAL score pairs, and the image-cache audit checks raw-to-cache Color and corrected LBP with frozen VAL settings. Raw TEST images are used only for descriptor comparisons. TEST classification is already closed.

## Verify SIFT-200

Use **Ubuntu 24.04 (including WSL2) and Python 3.12** for exact raw TRAIN reproduction. Install the OS-provided `python3.12-venv` package if needed.

```bash
python3.12 -m venv .venv-sift
.venv-sift/bin/python -m pip install -r requirements-team-linux-sift.txt
.venv-sift/bin/python -B scripts/verify_milestone1_sift_vocabulary.py \
  --images data/images.tar.gz \
  --expected-sha256 a0d1b88987cd9482f6eaa7f3b454ef58632515cdc01792bac7a01126051d4680
```

The default joblib path is `models/sift_bovw_vocabulary_200_required_224_max200.joblib`. Check the published digest before loading. The command re-encodes 2,944 TRAIN images and requires bit-exact histograms. Windows differed on 139 rows where the detector returned equally ranked keypoints at the 200-descriptor cutoff. Exact historical LBP baseline reproduction is also limited. The final corrected LBP representation was independently reproduced on the complete dataset. [Scientific evidence](docs/milestone1_handover_evidence/README.md)

The same Linux environment reproduces the Color cache bit for bit. The Windows image-cache audit reproduces it within the recorded numerical tolerance. To repeat exact Color extraction on Linux:

```bash
.venv-sift/bin/python -B scripts/audit_milestone1_image_caches.py --color-only \
  --annotations data/annotations.tar.gz --images data/images.tar.gz
```

## Read the project module by module

| Topic | Start here |
|---|---|
| Data, splits and leakage | Notebook 01 and `milestone1_revision_common.py`. TRAIN supplies fitted scalers, rankings and vocabulary. VAL selects hyperparameters. |
| Preprocessing and Color | Notebook 02 for the archived workflow, `color.py` and `preprocessing.py` for current code, Notebook 09 for the LBP ablation. |
| Texture and gradients | Notebooks 03–05 and `lbp_v2.py`, `glcm_v3.py`, `hog.py`. Match descriptor indices to their dictionaries. |
| SIFT and ViT | Notebook 08 and `sift_bovw.py` for the 200-word model. Notebook 06 covers the 64-word prototype. Notebook 07 and `features/vit_model_metadata.json` cover frozen ViT. |
| Nearest neighbors and selection | Notebook 10, `knn.py`, `knn_v2.py`, `feature_selection.py` and the VAL lock. |

The course distributes the assignment PDF separately. Consult the [revision log](docs/milestone1_experiment_revision_log.md) for provenance and [cost summary](docs/milestone1_cost_summary.md) for timing scope.
