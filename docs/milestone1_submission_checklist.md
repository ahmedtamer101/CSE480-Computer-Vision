# Milestone 1 submission checklist

Deadline Thursday, December 3, 2026. The [comprehensive Stage A record](milestone1_comprehensive_stage_a.md) describes the owner's scope decision, current checksums and remaining submission evidence.

## Stage A complete

- [x] Verify all 37 breed names, ordered Oxford split IDs, fixed fingerprints and all 186 historical files.
- [x] Append entropy in bits at the eight GLCM offsets. Rebuild TRAIN/VAL/TEST feature caches and the dictionaries for GLCM-48, Handcrafted-2216 and ALL-3184.
- [x] Investigate the historical LBP mismatch. Document the independently verified v2 descriptor and remaining limit on exact legacy raw reproduction.
- [x] Table 1.1 has nine preprocessing variants with scores, timings and example histograms. Revised equalized LBP is used in the new combined caches.
- [x] Tables 1.2–1.3 have feature counts, all nine 1-NN VAL pairs, 72 tuned grid rows and all nine locked K/distance settings.
- [x] Table 1.4 has all twelve mRMR VAL rows, mapped ordered prefixes and actual shared ranking and inference times. Verify the four selected k values and distinguish the two newly fitted from the two reused TRAIN rankings.
- [x] Table 1.5 records available measured extraction, inference, ranking and peak resident memory. Historical and unavailable costs are marked.
- [x] Verify descriptor, preprocessing, KNN and mRMR figures and the cached read-only demo. Rehearse in the actual presentation kernel.
- [x] Verify all 30 locked cases with the supplementary runner's read-only preflight. Keep the original TEST switch off.
- [x] Complete dependency check and unit suite, 91/91.

## Stage B complete

- [x] Owner authorized the exact Stage A lock and 30-case manifest. Stage B completed once in its separate output directory.
- [x] Independently verify all 30 score pairs, 37×37 confusion arrays and PNGs, timings and reproducibility metadata. The [Tables 1.1–1.5 evidence](../results/milestone1_supplementary_test_v3/submission_evidence/evidence_summary.md) discloses prior TEST exposure and keeps the six historical outcomes separate.
- [x] Re-run the full unit suite and dependency check after execution. All 91 tests passed.

## Packaging after experimental work

- [ ] Locate the actual team Git checkout and verify its branch, cleanliness, tracked cached artifacts and final `m1-final` tag. This copy has no `.git`. Confirm artifact access from a clean clone. No tag or push is authorized as part of Stage A.
- [ ] Confirm the five team members, factual contributions and oral demonstration readiness.
- [ ] Write the required Milestone 1 report under `report/` when the experimental stage and publication scope are complete. Include the summary, data and splits, methods and dictionary schema, frozen ViT architecture, protocol, results with interpretations, discussion, and individual contributions.
