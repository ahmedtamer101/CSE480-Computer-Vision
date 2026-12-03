# CSE480 Milestone 1 report source

Edit **manuscript.md** for the report text and shared responsibilities. **contributors.json** supplies the three members' names and student IDs for the cover and the proposed individual attributions for team confirmation. **build_report.py** sets page layout, reads the verified project results, creates the PDF, and writes the figures under **figures/**. Each manuscript page begins with an @page directive, so the executive summary always occupies one page.

Run from the project root with Python 3.14.7:

    python -m pip install -r report/requirements.txt
    python -B report/build_report.py

The build reads the existing project artifacts and renders the report. It fits no benchmark model and executes no TEST predictions. The authoritative inputs are results/milestone1_comprehensive_v3, results/milestone1_supplementary_test_v3 and the comprehensive hash-checked feature metadata.

| Figures | Source |
|---|---|
| 1 and 7 | System and ViT architecture diagrams drawn in the report builder from project code and the cited TorchVision architecture. |
| 2–4 | Saved corrected LBP preprocessing illustrations and VAL ablation plot. |
| 5–6 | Verified descriptor values and overlays from Oxford TRAIN examples. |
| 8–10 | Saved comprehensive VAL KNN and mRMR evidence figures. |
| 11a and 11b | Regenerated plots from 102 saved VAL cases and 30 supplementary TEST cases. |
| 12–19 | Row-normalized displays of the 30 saved integer confusion matrices. Class IDs remain in the published order. |

The builder checks SHA-256 digests of the frozen results and submission evidence. It verifies table coverage against the VAL lock, checks ranked prefixes, and independently recomputes every supplementary TEST accuracy and macro-F1 from the saved confusion counts. Cost values are either exact scoped timings from the evidence or unit conversions of those timings.
