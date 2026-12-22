# Report consistency check (Milestone 2)

The PDF `report/CSE480_M2_Report.pdf` is built from `report/report_m2.md` by `report/build_report_m2.py`. The Markdown started as a copy of the assistant-written draft `report_m2_draft.md`. Every number below was compared with the repository result files. No TEST prediction data was opened, only the imported summaries in `results/milestone2/final_test_evaluation/`.

## Differences between the draft and the repository, and how they were fixed

| # | Draft text | Problem | Fix in the report |
|---|---|---|---|
| 1 | "On TEST the same forward pass took 2.22, 3.26 and 2.31 ms per image" (Table 2.1) | Not in any result CSV or JSON. `PHASE_8_FINAL_TEST_RESULTS.md` says these come from notebook output and were not re-checked. | Removed. Only the VAL forward times from `table_2_1.csv` are reported. |
| 2 | "The forward time on TEST was 3.33 ms per image" (U-Net) | Not in the imported files ("The imported files hold no TEST time for U-Net or Mask R-CNN"). | Removed. |
| 3 | "The forward time on TEST was 46.7 ms per image" (Mask R-CNN) | Same as 2. | Removed. |
| 4 | "(4,165 detections)" | Not in the imported CSV files (notebook output only). | Removed. |
| 5 | Sensitivity per-class IoU on 3,669 images: "pet 0.8867, background 0.9408, border 0.6016" | Not in `table_2_2.csv`. The only source is the bar labels of `test_per_class_iou.png`, which show 3 decimals (0.887, 0.941, 0.602), so the 4-decimal values cannot be traced. | Removed. Table 2.2 (b) points to Figure 26. Mean IoU 0.8097 and pixel accuracy 0.9351 (both in the CSV) are kept. |
| 6 | Accuracy-vs-cost paragraph: Milestone 1 K-NN "2.5 to 3.5 points less accurate on TEST" | The gaps in `table_2_1.csv` / `table_2_4.csv` run from 1.72 (ResNet-50) to 3.54 (search-13) points. | Changed to "1.7 to 3.5 points". |
| 7 | Same paragraph: "1 to 3.5 ms of GPU forward time" | The six initial trials run from 1.136 to 3.900 ms (`accuracy_vs_cost.csv`, `comparison.csv`; vit-b16-lr3e-4 is 3.900). | Changed to "1.1 to 3.9 ms". |
| 8 | Summary: "the pet and background classes are above 0.89" | TEST pet IoU is 0.889372 (below 0.89). | Changed to "reach 0.889 to 0.949". |
| 9 | Table 2.4: "3.55 points over the Milestone 1 K-NN" | 0.940583 - 0.905151 = 0.035432, i.e. 3.54 points. | Changed to 3.54. |
| 10 | Discussion: "The highest learning rates were noisier in both segmentation tasks" | `instance_segmentation_search/training_curves.png` shows the highest Mask R-CNN learning rate starting lowest, then converging. It is not noisier. | Changed to "unstable in semantic segmentation and started slowest in instance segmentation". |
| 11 | Hardware: "NVIDIA T4-class GPU (15,360 MiB)" | `run.json` records `"gpu": "Tesla T4"` and `total_mib` 15360. | "NVIDIA Tesla T4 (15,360 MiB)". |
| 12 | Mask R-CNN frozen parts: "none" | `architecture_summary.csv`: "none (only BatchNorm statistics are fixed)". | Added the BatchNorm note. |
| 13 | Table 2.4 showed only the top five trials | The assignment asks for every trial, and `table_2_4.csv` has 21 rows. | All 21 rows, with Chosen / TEST accuracy / TEST macro-F1 columns. |
| 14 | Tables 2.2 and 2.3 had no TEST columns | The CSVs carry TEST columns for the chosen setting. | Added part (b) TEST tables. |
| 15 | Table 2.1 model size in bytes (94,656,181 B) | `table_2_1.csv` column is "Model size (MB, saved weights)" = 94.656181. | MB to two decimals. The K-NN cost row is filled from `table_2_1_knn_cost_row.csv`. |
| 16 | Data audit: "No image was corrupt or missing" | The repository records full decoding and classification eligibility for all 7,349 records (`PHASE_1B_HANDOVER.md`, `PHASE_1C_HANDOVER.md`), not a "corrupt" count. | Reworded to "All 7,349 images and masks were fully decoded and every image is eligible for classification". |
| 17 | "[[FILL: exact sum of training seconds from search_trials.csv]]" | Placeholder. | 11,025.6 s over the 20 search trials (trial 0 not counted again). |
| 18 | "(scope to be confirmed from the Milestone 1 timing record)" | Placeholder. | Scope from `table_2_1_knn_cost_row.csv`: VAL, batched ViT-B/16 forward on a Tesla T4 with input processing and transfer inside the timed loop. |
| 19 | "[[path from the final evaluation]]" | Placeholder. | `results/milestone2/final_test_evaluation/`. |

Every other draft number matched its source.

## Headline numbers

Source paths are relative to `results/milestone2/`. "Report value" is the source value rounded the way the report rounds it. "Found in report" means that exact text appears in `report/report_m2.md`.

| Section | Quantity | Report value | Source file | Source value | Found in report |
|---|---|---|---|---|---|
| Table 2.1 (a) / Summary | ResNet-50 VAL accuracy | 0.952446 | `final_test_evaluation/table_2_1.csv` | 0.9524456521739131 | yes |
| Table 2.1 (a) / Summary | ResNet-50 VAL macro-F1 | 0.953489 | `final_test_evaluation/table_2_1.csv` | 0.9534885939718886 | yes |
| Table 2.1 (a) / Summary | ResNet-50 TEST accuracy | 0.922322 | `final_test_evaluation/table_2_1.csv` | 0.9223221586263287 | yes |
| Table 2.1 (a) / Summary | ResNet-50 TEST macro-F1 | 0.920977 | `final_test_evaluation/table_2_1.csv` | 0.9209769199498518 | yes |
| Table 2.1 (b) | ResNet-50 total parameters | 23,583,845 | `final_test_evaluation/table_2_1.csv` | 23583845 | yes |
| Table 2.1 (b) | ResNet-50 trainable parameters | 15,040,549 | `final_test_evaluation/table_2_1.csv` | 15040549 | yes |
| Table 2.1 (b) | ResNet-50 model size (MB) | 94.66 | `final_test_evaluation/table_2_1.csv` | 94.656181 | yes |
| Table 2.1 (b) | ResNet-50 training time (s) | 466.2 | `final_test_evaluation/table_2_1.csv` | 466.24570117400026 | yes |
| Table 2.1 (b) | ResNet-50 inference (ms/img) | 1.812 | `final_test_evaluation/table_2_1.csv` | 1.811552570652739 | yes |
| Table 2.1 (a) | ResNet-50 best epoch | 8 | `classification/comparison/comparison.csv` | 8 | yes |
| Table 2.1 (a) / Summary | ViT-B/16 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_1.csv` | 0.9551630434782609 | yes |
| Table 2.1 (a) / Summary | ViT-B/16 VAL macro-F1 | 0.955914 | `final_test_evaluation/table_2_1.csv` | 0.9559141677163928 | yes |
| Table 2.1 (a) / Summary | ViT-B/16 TEST accuracy | 0.930226 | `final_test_evaluation/table_2_1.csv` | 0.9302262196783865 | yes |
| Table 2.1 (a) / Summary | ViT-B/16 TEST macro-F1 | 0.929154 | `final_test_evaluation/table_2_1.csv` | 0.9291539490015053 | yes |
| Table 2.1 (b) | ViT-B/16 total parameters | 85,827,109 | `final_test_evaluation/table_2_1.csv` | 85827109 | yes |
| Table 2.1 (b) | ViT-B/16 trainable parameters | 7,117,861 | `final_test_evaluation/table_2_1.csv` | 7117861 | yes |
| Table 2.1 (b) | ViT-B/16 model size (MB) | 343.37 | `final_test_evaluation/table_2_1.csv` | 343.371293 | yes |
| Table 2.1 (b) | ViT-B/16 training time (s) | 572.6 | `final_test_evaluation/table_2_1.csv` | 572.5530657969994 | yes |
| Table 2.1 (b) | ViT-B/16 inference (ms/img) | 3.489 | `final_test_evaluation/table_2_1.csv` | 3.488672377717767 | yes |
| Table 2.1 (a) | ViT-B/16 best epoch | 9 | `classification/comparison/comparison.csv` | 9 | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 VAL accuracy | 0.942935 | `final_test_evaluation/table_2_1.csv` | 0.9429347826086957 | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 VAL macro-F1 | 0.943445 | `final_test_evaluation/table_2_1.csv` | 0.9434448345444811 | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 TEST accuracy | 0.922595 | `final_test_evaluation/table_2_1.csv` | 0.92259471245571 | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 TEST macro-F1 | 0.921343 | `final_test_evaluation/table_2_1.csv` | 0.9213427452721217 | yes |
| Table 2.1 (b) | EfficientNet-B0 total parameters | 4,054,945 | `final_test_evaluation/table_2_1.csv` | 4054945 | yes |
| Table 2.1 (b) | EfficientNet-B0 trainable parameters | 1,176,789 | `final_test_evaluation/table_2_1.csv` | 1176789 | yes |
| Table 2.1 (b) | EfficientNet-B0 model size (MB) | 16.52 | `final_test_evaluation/table_2_1.csv` | 16.522765 | yes |
| Table 2.1 (b) | EfficientNet-B0 training time (s) | 430.0 | `final_test_evaluation/table_2_1.csv` | 430.0069251349996 | yes |
| Table 2.1 (b) | EfficientNet-B0 inference (ms/img) | 1.141 | `final_test_evaluation/table_2_1.csv` | 1.1407225638520133 | yes |
| Table 2.1 (a) | EfficientNet-B0 best epoch | 9 | `classification/comparison/comparison.csv` | 9 | yes |
| Table 2.1 (a) / Summary | M1 K-NN VAL accuracy | 0.925272 | `final_test_evaluation/table_2_1.csv` | 0.9252717391304348 | yes |
| Table 2.1 (a) / Summary | M1 K-NN VAL macro-F1 | 0.925101 | `final_test_evaluation/table_2_1.csv` | 0.9251010235443834 | yes |
| Table 2.1 (a) / Summary | M1 K-NN TEST accuracy | 0.905151 | `final_test_evaluation/table_2_1.csv` | 0.9051512673753066 | yes |
| Table 2.1 (a) / Summary | M1 K-NN TEST macro-F1 | 0.903743 | `final_test_evaluation/table_2_1.csv` | 0.9037428908288461 | yes |
| Table 2.1 (b) | K-NN inference (ms/img, cached search) | 0.232 | `final_test_evaluation/table_2_1.csv` | 0.23173260869359932 | yes |
| Table 2.1 (b) | K-NN feature extraction (ms/img) | 11.614 | `final_test_evaluation/table_2_1.csv` | 11.613999999999999 | yes |
| Table 2.1 (b) | K-NN end-to-end (ms/img) | 11.846 | `figures/table_2_1_knn_cost_row.csv` | 11.845868478258819 | yes |
| Table 2.1 (b) | K-NN frozen backbone parameters | 85,798,656 | `figures/table_2_1_knn_cost_row.csv` | 85798656 | yes |
| Table 2.1 (b) | K-NN backbone float32 bytes | 343,194,624 | `figures/table_2_1_knn_cost_row.csv` | 343194624 | yes |
| Table 2.1 (b) | K-NN TRAIN feature extraction (s) | 31.8 | `figures/table_2_1_knn_cost_row.csv` | 31.767704 | yes |
| Table 2.4 | vit-b16-lr1e-4 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_4.csv` | 0.9551630434782609 | yes |
| Table 2.4 | vit-b16-lr1e-4 VAL macro-F1 | 0.955914 | `final_test_evaluation/table_2_4.csv` | 0.9559141677163928 | yes |
| Table 2.4 | search-01 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes |
| Table 2.4 | search-01 VAL macro-F1 | 0.957208 | `final_test_evaluation/table_2_4.csv` | 0.9572078123676694 | yes |
| Table 2.4 | search-02 VAL accuracy | 0.960598 | `final_test_evaluation/table_2_4.csv` | 0.9605978260869565 | yes |
| Table 2.4 | search-02 VAL macro-F1 | 0.961301 | `final_test_evaluation/table_2_4.csv` | 0.9613011026113141 | yes |
| Table 2.4 | search-03 VAL accuracy | 0.952446 | `final_test_evaluation/table_2_4.csv` | 0.9524456521739131 | yes |
| Table 2.4 | search-03 VAL macro-F1 | 0.953273 | `final_test_evaluation/table_2_4.csv` | 0.9532732664979053 | yes |
| Table 2.4 | search-04 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes |
| Table 2.4 | search-04 VAL macro-F1 | 0.958653 | `final_test_evaluation/table_2_4.csv` | 0.9586533112297986 | yes |
| Table 2.4 | search-05 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_4.csv` | 0.9551630434782609 | yes |
| Table 2.4 | search-05 VAL macro-F1 | 0.955776 | `final_test_evaluation/table_2_4.csv` | 0.9557764004315019 | yes |
| Table 2.4 | search-06 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes |
| Table 2.4 | search-06 VAL macro-F1 | 0.957317 | `final_test_evaluation/table_2_4.csv` | 0.9573168745762434 | yes |
| Table 2.4 | search-07 VAL accuracy | 0.953804 | `final_test_evaluation/table_2_4.csv` | 0.9538043478260869 | yes |
| Table 2.4 | search-07 VAL macro-F1 | 0.954609 | `final_test_evaluation/table_2_4.csv` | 0.9546085324234266 | yes |
| Table 2.4 | search-08 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes |
| Table 2.4 | search-08 VAL macro-F1 | 0.958621 | `final_test_evaluation/table_2_4.csv` | 0.958621002031153 | yes |
| Table 2.4 | search-09 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes |
| Table 2.4 | search-09 VAL macro-F1 | 0.958691 | `final_test_evaluation/table_2_4.csv` | 0.9586912957130077 | yes |
| Table 2.4 | search-10 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_4.csv` | 0.9551630434782609 | yes |
| Table 2.4 | search-10 VAL macro-F1 | 0.956051 | `final_test_evaluation/table_2_4.csv` | 0.9560510712770607 | yes |
| Table 2.4 | search-11 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes |
| Table 2.4 | search-11 VAL macro-F1 | 0.957302 | `final_test_evaluation/table_2_4.csv` | 0.9573023510434606 | yes |
| Table 2.4 | search-12 VAL accuracy | 0.960598 | `final_test_evaluation/table_2_4.csv` | 0.9605978260869565 | yes |
| Table 2.4 | search-12 VAL macro-F1 | 0.960974 | `final_test_evaluation/table_2_4.csv` | 0.9609738415358766 | yes |
| Table 2.4 | search-13 VAL accuracy | 0.961957 | `final_test_evaluation/table_2_4.csv` | 0.9619565217391305 | yes |
| Table 2.4 | search-13 VAL macro-F1 | 0.962374 | `final_test_evaluation/table_2_4.csv` | 0.9623740332497227 | yes |
| Table 2.4 | search-14 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes |
| Table 2.4 | search-14 VAL macro-F1 | 0.957219 | `final_test_evaluation/table_2_4.csv` | 0.9572186375074717 | yes |
| Table 2.4 | search-15 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes |
| Table 2.4 | search-15 VAL macro-F1 | 0.958280 | `final_test_evaluation/table_2_4.csv` | 0.9582803449870801 | yes |
| Table 2.4 | search-16 VAL accuracy | 0.947011 | `final_test_evaluation/table_2_4.csv` | 0.9470108695652174 | yes |
| Table 2.4 | search-16 VAL macro-F1 | 0.947756 | `final_test_evaluation/table_2_4.csv` | 0.9477560326485465 | yes |
| Table 2.4 | search-17 VAL accuracy | 0.959239 | `final_test_evaluation/table_2_4.csv` | 0.9592391304347826 | yes |
| Table 2.4 | search-17 VAL macro-F1 | 0.959768 | `final_test_evaluation/table_2_4.csv` | 0.959767847595277 | yes |
| Table 2.4 | search-18 VAL accuracy | 0.949728 | `final_test_evaluation/table_2_4.csv` | 0.9497282608695652 | yes |
| Table 2.4 | search-18 VAL macro-F1 | 0.950600 | `final_test_evaluation/table_2_4.csv` | 0.9505998404845933 | yes |
| Table 2.4 | search-19 VAL accuracy | 0.951087 | `final_test_evaluation/table_2_4.csv` | 0.9510869565217391 | yes |
| Table 2.4 | search-19 VAL macro-F1 | 0.952209 | `final_test_evaluation/table_2_4.csv` | 0.952209166716315 | yes |
| Table 2.4 | search-20 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes |
| Table 2.4 | search-20 VAL macro-F1 | 0.957358 | `final_test_evaluation/table_2_4.csv` | 0.9573581966535059 | yes |
| Table 2.4 / Summary | search-13 TEST accuracy | 0.940583 | `final_test_evaluation/table_2_4.csv` | 0.940583265194876 | yes |
| Table 2.4 / Summary | search-13 TEST macro-F1 | 0.939865 | `final_test_evaluation/table_2_4.csv` | 0.9398647963387584 | yes |
| Protocol (was [[FILL]]) | sum of training seconds, 20 search trials | 11,025.6 | `classification_search/search_trials.csv` | 11025.584341139996 | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL mean IoU | 0.8139 | `final_test_evaluation/table_2_2.csv` | 0.8138811476738904 | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL IoU pet | 0.898 | `final_test_evaluation/table_2_2.csv` | 0.8981311002613847 | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL IoU background | 0.949 | `final_test_evaluation/table_2_2.csv` | 0.9490516857120321 | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL IoU border | 0.594 | `final_test_evaluation/table_2_2.csv` | 0.5944606570482546 | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL pixel accuracy | 0.9406 | `final_test_evaluation/table_2_2.csv` | 0.940582918084186 | yes |
| Table 2.2 (a) | seg-lr1e-4 training time (s) | 1,712 | `final_test_evaluation/table_2_2.csv` | 1711.7996371639988 | yes |
| Table 2.2 (a) | seg-lr1e-4 inference (ms/img) | 3.10 | `final_test_evaluation/table_2_2.csv` | 3.099132751360215 | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL mean IoU | 0.8104 | `final_test_evaluation/table_2_2.csv` | 0.8104166148907234 | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL IoU pet | 0.894 | `final_test_evaluation/table_2_2.csv` | 0.8942139916306292 | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL IoU background | 0.946 | `final_test_evaluation/table_2_2.csv` | 0.9461812372913397 | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL IoU border | 0.591 | `final_test_evaluation/table_2_2.csv` | 0.5908546157502013 | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL pixel accuracy | 0.9385 | `final_test_evaluation/table_2_2.csv` | 0.9384737844052522 | yes |
| Table 2.2 (a) | seg-lr3e-4 training time (s) | 1,762 | `final_test_evaluation/table_2_2.csv` | 1762.2296018639972 | yes |
| Table 2.2 (a) | seg-lr3e-4 inference (ms/img) | 3.11 | `final_test_evaluation/table_2_2.csv` | 3.112802275804528 | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL mean IoU | 0.7919 | `final_test_evaluation/table_2_2.csv` | 0.7919334365231836 | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL IoU pet | 0.876 | `final_test_evaluation/table_2_2.csv` | 0.8760858125995143 | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL IoU background | 0.938 | `final_test_evaluation/table_2_2.csv` | 0.9383262996412014 | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL IoU border | 0.561 | `final_test_evaluation/table_2_2.csv` | 0.561388197328835 | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL pixel accuracy | 0.9303 | `final_test_evaluation/table_2_2.csv` | 0.9303425291310186 | yes |
| Table 2.2 (a) | seg-lr1e-3 training time (s) | 1,762 | `final_test_evaluation/table_2_2.csv` | 1762.2007800499978 | yes |
| Table 2.2 (a) | seg-lr1e-3 inference (ms/img) | 3.13 | `final_test_evaluation/table_2_2.csv` | 3.1322681168470137 | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST mean IoU (3,662 images) | 0.8114 | `final_test_evaluation/table_2_2.csv` | 0.8113512014018948 | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST IoU pet | 0.8894 | `final_test_evaluation/table_2_2.csv` | 0.8893720676990483 | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST IoU background | 0.9425 | `final_test_evaluation/table_2_2.csv` | 0.9424893372961599 | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST IoU border | 0.6022 | `final_test_evaluation/table_2_2.csv` | 0.6021921992104757 | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST pixel accuracy (3,662 images) | 0.9360 | `final_test_evaluation/table_2_2.csv` | 0.936044410693066 | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST mean IoU incl. 7 excluded (3,669 images) | 0.8097 | `final_test_evaluation/table_2_2.csv` | 0.8097173816986163 | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST pixel accuracy incl. 7 excluded (3,669 images) | 0.9351 | `final_test_evaluation/table_2_2.csv` | 0.9350685666516549 | yes |
| Table 2.2 | pipeline ms/img (about 19) | 19 | `semantic_segmentation_search/segmentation_trials.csv` | 19.08210226358659 | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL mask AP (IoU 0.50:0.95) | 0.7765 | `final_test_evaluation/table_2_3.csv` | 0.7765484845107884 | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL mask AP (IoU 0.50) | 0.9897 | `final_test_evaluation/table_2_3.csv` | 0.9897227102861672 | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL box AP (IoU 0.50:0.95) | 0.8411 | `final_test_evaluation/table_2_3.csv` | 0.8411125113888929 | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL box AP (IoU 0.50) | 0.9898 | `final_test_evaluation/table_2_3.csv` | 0.9898131501831698 | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 training time (s) | 3,819 | `final_test_evaluation/table_2_3.csv` | 3819.049426713 | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 inference (ms/img) | 48.4 | `final_test_evaluation/table_2_3.csv` | 48.40288596470975 | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL mask AP (IoU 0.50:0.95) | 0.7730 | `final_test_evaluation/table_2_3.csv` | 0.7729515864422217 | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL mask AP (IoU 0.50) | 0.9899 | `final_test_evaluation/table_2_3.csv` | 0.989864616268696 | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL box AP (IoU 0.50:0.95) | 0.8378 | `final_test_evaluation/table_2_3.csv` | 0.8377699022234893 | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL box AP (IoU 0.50) | 0.9900 | `final_test_evaluation/table_2_3.csv` | 0.9900446079326551 | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 training time (s) | 3,822 | `final_test_evaluation/table_2_3.csv` | 3821.9641789669995 | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 inference (ms/img) | 48.4 | `final_test_evaluation/table_2_3.csv` | 48.43302450408299 | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL mask AP (IoU 0.50:0.95) | 0.7730 | `final_test_evaluation/table_2_3.csv` | 0.7729609295029359 | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL mask AP (IoU 0.50) | 0.9896 | `final_test_evaluation/table_2_3.csv` | 0.9896213563661039 | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL box AP (IoU 0.50:0.95) | 0.8350 | `final_test_evaluation/table_2_3.csv` | 0.8349526924272521 | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL box AP (IoU 0.50) | 0.9992 | `final_test_evaluation/table_2_3.csv` | 0.9992458262219666 | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 training time (s) | 3,827 | `final_test_evaluation/table_2_3.csv` | 3826.9806705449973 | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 inference (ms/img) | 48.7 | `final_test_evaluation/table_2_3.csv` | 48.69467499181808 | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST mask AP (IoU 0.50:0.95) | 0.7648 | `final_test_evaluation/table_2_3.csv` | 0.7648016565710274 | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST mask AP (IoU 0.50) | 0.9882 | `final_test_evaluation/table_2_3.csv` | 0.988247326134287 | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST box AP (IoU 0.50:0.95) | 0.8410 | `final_test_evaluation/table_2_3.csv` | 0.8410197980675393 | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST box AP (IoU 0.50) | 0.9894 | `final_test_evaluation/table_2_3.csv` | 0.9894222101043963 | yes |
| Table 2.3 | pipeline ms/img (about 65) | 65 | `instance_segmentation_search/instance_trials.csv` | 64.91586683559895 | yes |
| Pet IoU comparison | Semantic U-Net: mean per-image pet IoU | 0.8746 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8746335357236272 | yes |
| Pet IoU comparison | Mask R-CNN: mean per-image pet IoU | 0.8769 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8769393752261849 | yes |
| Pet IoU comparison | Semantic U-Net: pooled pet IoU | 0.8894 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8893720676990483 | yes |
| Pet IoU comparison | Mask R-CNN: pooled pet IoU | 0.8862 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8862070877346759 | yes |
| Pet IoU comparison | difference of means | +0.0023 | `final_test_evaluation/pet_iou_comparison.csv` | 0.002305839502557694 | yes |
| Pet IoU comparison | images Mask R-CNN better | 1,825 | `final_test_evaluation/pet_iou_comparison.csv` | 1825 | yes |
| Pet IoU comparison | images U-Net better | 1,834 | `final_test_evaluation/pet_iou_comparison.csv` | 1834 | yes |
| Section 4 | ViT-B/16 classifier total_parameters | 85,827,109 | `figures/architecture_summary.csv` | 85827109 | yes |
| Section 4 | ViT-B/16 classifier trainable_parameters | 7,117,861 | `figures/architecture_summary.csv` | 7117861 | yes |
| Section 4 | ResNet-50 classifier total_parameters | 23,583,845 | `figures/architecture_summary.csv` | 23583845 | yes |
| Section 4 | ResNet-50 classifier trainable_parameters | 15,040,549 | `figures/architecture_summary.csv` | 15040549 | yes |
| Section 4 | EfficientNet-B0 classifier total_parameters | 4,054,945 | `figures/architecture_summary.csv` | 4054945 | yes |
| Section 4 | EfficientNet-B0 classifier trainable_parameters | 1,176,789 | `figures/architecture_summary.csv` | 1176789 | yes |
| Section 4 | ViT-B/16 tuned classifier (search-13) total_parameters | 85,827,109 | `figures/architecture_summary.csv` | 85827109 | yes |
| Section 4 | ViT-B/16 tuned classifier (search-13) trainable_parameters | 28,381,477 | `figures/architecture_summary.csv` | 28381477 | yes |
| Section 4 | U-Net with ResNet-34 encoder total_parameters | 24,436,275 | `figures/architecture_summary.csv` | 24436275 | yes |
| Section 4 | U-Net with ResNet-34 encoder trainable_parameters | 24,436,275 | `figures/architecture_summary.csv` | 24436275 | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN total_parameters | 43,922,395 | `figures/architecture_summary.csv` | 43922395 | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN trainable_parameters | 43,922,395 | `figures/architecture_summary.csv` | 43922395 | yes |
| Section 4 | Milestone 1 frozen ViT-B/16 feature extractor + K-NN total_parameters | 85,798,656 | `figures/architecture_summary.csv` | 85798656 | yes |
| Section 4 | U-Net with ResNet-34 encoder pretrained_parameters | 21,284,672 | `figures/architecture_summary.csv` | 21284672 | yes |
| Section 4 | U-Net with ResNet-34 encoder new_parameters | 3,151,603 | `figures/architecture_summary.csv` | 3151603 | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN pretrained_parameters | 43,649,231 | `figures/architecture_summary.csv` | 43649231 | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN new_parameters | 273,164 | `figures/architecture_summary.csv` | 273164 | yes |

## Derived numbers

| Quantity | Computed from sources | Report value | Match |
|---|---|---|---|
| ViT-B/16 TEST correct | 3413 | 3,413 | yes |
| ResNet-50 TEST correct | 3384 | 3,384 | yes |
| EfficientNet-B0 TEST correct | 3385 | 3,385 | yes |
| search-13 TEST correct | 3451 | 3,451 | yes |
| search-13 VAL correct | 708 | 708 | yes |
| ViT gain over K-NN, VAL (points) | 2.99 | 2.99 | yes |
| ViT gain over K-NN, TEST (points) | 2.51 | 2.51 | yes |
| tuned gain over ViT, TEST (points) | 1.04 | 1.04 | yes |
| tuned gain over K-NN, TEST (points) | 3.54 | 3.54 | yes |
| classifier TEST gaps over K-NN: min (points) | 1.7 | 1.7 | yes |
| seg exclusion effect on mean IoU | 0.0016 | 0.0016 | yes |
| mask AP margin 1st vs 2nd (VAL) | 0.0036 | 0.0036 | yes |

Result: 173 checks, 0 not matched.
