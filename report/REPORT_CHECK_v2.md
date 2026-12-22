# Report consistency check, task-by-task version (Milestone 2)

The PDF `report/CSE480_M2_Report_v2.pdf` is built from `report/report_m2_by_task.md` by `report/build_report_m2_by_task.py`. The new source reorganises `report/report_m2.md` by task; no number was changed. This file repeats the check of `report/REPORT_CHECK.md` on the new source: every headline value is read again from its repository result file, its rounding is checked, and its exact text is searched for in `report/report_m2_by_task.md`. No TEST prediction data was opened, only the summaries in `results/milestone2/final_test_evaluation/` and the other result tables listed below.

Columns: "In source file" means the source value text occurs in that file; "Rounds to report value" means the source value rounded to the report's number of decimals equals the report value; "Found in new report" means that exact text appears in `report/report_m2_by_task.md`.

## Headline numbers

Source paths are relative to `results/milestone2/`. Section names are those of `REPORT_CHECK.md` (old layout); Section 4 there is now split over Sections 3.2, 4.2, 5.2 and 6.2.

| Section (old layout) | Quantity | Report value | Source file | Source value | In source file | Rounds to report value | Found in new report |
|---|---|---|---|---|---|---|---|
| Table 2.1 (a) / Summary | ResNet-50 VAL accuracy | 0.952446 | `final_test_evaluation/table_2_1.csv` | 0.9524456521739131 | yes | yes | yes |
| Table 2.1 (a) / Summary | ResNet-50 VAL macro-F1 | 0.953489 | `final_test_evaluation/table_2_1.csv` | 0.9534885939718886 | yes | yes | yes |
| Table 2.1 (a) / Summary | ResNet-50 TEST accuracy | 0.922322 | `final_test_evaluation/table_2_1.csv` | 0.9223221586263287 | yes | yes | yes |
| Table 2.1 (a) / Summary | ResNet-50 TEST macro-F1 | 0.920977 | `final_test_evaluation/table_2_1.csv` | 0.9209769199498518 | yes | yes | yes |
| Table 2.1 (b) | ResNet-50 total parameters | 23,583,845 | `final_test_evaluation/table_2_1.csv` | 23583845 | yes | yes | yes |
| Table 2.1 (b) | ResNet-50 trainable parameters | 15,040,549 | `final_test_evaluation/table_2_1.csv` | 15040549 | yes | yes | yes |
| Table 2.1 (b) | ResNet-50 model size (MB) | 94.66 | `final_test_evaluation/table_2_1.csv` | 94.656181 | yes | yes | yes |
| Table 2.1 (b) | ResNet-50 training time (s) | 466.2 | `final_test_evaluation/table_2_1.csv` | 466.24570117400026 | yes | yes | yes |
| Table 2.1 (b) | ResNet-50 inference (ms/img) | 1.812 | `final_test_evaluation/table_2_1.csv` | 1.811552570652739 | yes | yes | yes |
| Table 2.1 (a) | ResNet-50 best epoch | 8 | `classification/comparison/comparison.csv` | 8 | yes | yes | yes |
| Table 2.1 (a) / Summary | ViT-B/16 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_1.csv` | 0.9551630434782609 | yes | yes | yes |
| Table 2.1 (a) / Summary | ViT-B/16 VAL macro-F1 | 0.955914 | `final_test_evaluation/table_2_1.csv` | 0.9559141677163928 | yes | yes | yes |
| Table 2.1 (a) / Summary | ViT-B/16 TEST accuracy | 0.930226 | `final_test_evaluation/table_2_1.csv` | 0.9302262196783865 | yes | yes | yes |
| Table 2.1 (a) / Summary | ViT-B/16 TEST macro-F1 | 0.929154 | `final_test_evaluation/table_2_1.csv` | 0.9291539490015053 | yes | yes | yes |
| Table 2.1 (b) | ViT-B/16 total parameters | 85,827,109 | `final_test_evaluation/table_2_1.csv` | 85827109 | yes | yes | yes |
| Table 2.1 (b) | ViT-B/16 trainable parameters | 7,117,861 | `final_test_evaluation/table_2_1.csv` | 7117861 | yes | yes | yes |
| Table 2.1 (b) | ViT-B/16 model size (MB) | 343.37 | `final_test_evaluation/table_2_1.csv` | 343.371293 | yes | yes | yes |
| Table 2.1 (b) | ViT-B/16 training time (s) | 572.6 | `final_test_evaluation/table_2_1.csv` | 572.5530657969994 | yes | yes | yes |
| Table 2.1 (b) | ViT-B/16 inference (ms/img) | 3.489 | `final_test_evaluation/table_2_1.csv` | 3.488672377717767 | yes | yes | yes |
| Table 2.1 (a) | ViT-B/16 best epoch | 9 | `classification/comparison/comparison.csv` | 9 | yes | yes | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 VAL accuracy | 0.942935 | `final_test_evaluation/table_2_1.csv` | 0.9429347826086957 | yes | yes | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 VAL macro-F1 | 0.943445 | `final_test_evaluation/table_2_1.csv` | 0.9434448345444811 | yes | yes | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 TEST accuracy | 0.922595 | `final_test_evaluation/table_2_1.csv` | 0.92259471245571 | yes | yes | yes |
| Table 2.1 (a) / Summary | EfficientNet-B0 TEST macro-F1 | 0.921343 | `final_test_evaluation/table_2_1.csv` | 0.9213427452721217 | yes | yes | yes |
| Table 2.1 (b) | EfficientNet-B0 total parameters | 4,054,945 | `final_test_evaluation/table_2_1.csv` | 4054945 | yes | yes | yes |
| Table 2.1 (b) | EfficientNet-B0 trainable parameters | 1,176,789 | `final_test_evaluation/table_2_1.csv` | 1176789 | yes | yes | yes |
| Table 2.1 (b) | EfficientNet-B0 model size (MB) | 16.52 | `final_test_evaluation/table_2_1.csv` | 16.522765 | yes | yes | yes |
| Table 2.1 (b) | EfficientNet-B0 training time (s) | 430.0 | `final_test_evaluation/table_2_1.csv` | 430.0069251349996 | yes | yes | yes |
| Table 2.1 (b) | EfficientNet-B0 inference (ms/img) | 1.141 | `final_test_evaluation/table_2_1.csv` | 1.1407225638520133 | yes | yes | yes |
| Table 2.1 (a) | EfficientNet-B0 best epoch | 9 | `classification/comparison/comparison.csv` | 9 | yes | yes | yes |
| Table 2.1 (a) / Summary | M1 K-NN VAL accuracy | 0.925272 | `final_test_evaluation/table_2_1.csv` | 0.9252717391304348 | yes | yes | yes |
| Table 2.1 (a) / Summary | M1 K-NN VAL macro-F1 | 0.925101 | `final_test_evaluation/table_2_1.csv` | 0.9251010235443834 | yes | yes | yes |
| Table 2.1 (a) / Summary | M1 K-NN TEST accuracy | 0.905151 | `final_test_evaluation/table_2_1.csv` | 0.9051512673753066 | yes | yes | yes |
| Table 2.1 (a) / Summary | M1 K-NN TEST macro-F1 | 0.903743 | `final_test_evaluation/table_2_1.csv` | 0.9037428908288461 | yes | yes | yes |
| Table 2.1 (b) | K-NN inference (ms/img, cached search) | 0.232 | `final_test_evaluation/table_2_1.csv` | 0.23173260869359932 | yes | yes | yes |
| Table 2.1 (b) | K-NN feature extraction (ms/img) | 11.614 | `final_test_evaluation/table_2_1.csv` | 11.613999999999999 | yes | yes | yes |
| Table 2.1 (b) | K-NN end-to-end (ms/img) | 11.846 | `figures/table_2_1_knn_cost_row.csv` | 11.845868478258819 | yes | yes | yes |
| Table 2.1 (b) | K-NN frozen backbone parameters | 85,798,656 | `figures/table_2_1_knn_cost_row.csv` | 85798656 | yes | yes | yes |
| Table 2.1 (b) | K-NN backbone float32 bytes | 343,194,624 | `figures/table_2_1_knn_cost_row.csv` | 343194624 | yes | yes | yes |
| Table 2.1 (b) | K-NN TRAIN feature extraction (s) | 31.8 | `figures/table_2_1_knn_cost_row.csv` | 31.767704 | yes | yes | yes |
| Table 2.4 | vit-b16-lr1e-4 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_4.csv` | 0.9551630434782609 | yes | yes | yes |
| Table 2.4 | vit-b16-lr1e-4 VAL macro-F1 | 0.955914 | `final_test_evaluation/table_2_4.csv` | 0.9559141677163928 | yes | yes | yes |
| Table 2.4 | search-01 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes | yes | yes |
| Table 2.4 | search-01 VAL macro-F1 | 0.957208 | `final_test_evaluation/table_2_4.csv` | 0.9572078123676694 | yes | yes | yes |
| Table 2.4 | search-02 VAL accuracy | 0.960598 | `final_test_evaluation/table_2_4.csv` | 0.9605978260869565 | yes | yes | yes |
| Table 2.4 | search-02 VAL macro-F1 | 0.961301 | `final_test_evaluation/table_2_4.csv` | 0.9613011026113141 | yes | yes | yes |
| Table 2.4 | search-03 VAL accuracy | 0.952446 | `final_test_evaluation/table_2_4.csv` | 0.9524456521739131 | yes | yes | yes |
| Table 2.4 | search-03 VAL macro-F1 | 0.953273 | `final_test_evaluation/table_2_4.csv` | 0.9532732664979053 | yes | yes | yes |
| Table 2.4 | search-04 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes | yes | yes |
| Table 2.4 | search-04 VAL macro-F1 | 0.958653 | `final_test_evaluation/table_2_4.csv` | 0.9586533112297986 | yes | yes | yes |
| Table 2.4 | search-05 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_4.csv` | 0.9551630434782609 | yes | yes | yes |
| Table 2.4 | search-05 VAL macro-F1 | 0.955776 | `final_test_evaluation/table_2_4.csv` | 0.9557764004315019 | yes | yes | yes |
| Table 2.4 | search-06 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes | yes | yes |
| Table 2.4 | search-06 VAL macro-F1 | 0.957317 | `final_test_evaluation/table_2_4.csv` | 0.9573168745762434 | yes | yes | yes |
| Table 2.4 | search-07 VAL accuracy | 0.953804 | `final_test_evaluation/table_2_4.csv` | 0.9538043478260869 | yes | yes | yes |
| Table 2.4 | search-07 VAL macro-F1 | 0.954609 | `final_test_evaluation/table_2_4.csv` | 0.9546085324234266 | yes | yes | yes |
| Table 2.4 | search-08 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes | yes | yes |
| Table 2.4 | search-08 VAL macro-F1 | 0.958621 | `final_test_evaluation/table_2_4.csv` | 0.958621002031153 | yes | yes | yes |
| Table 2.4 | search-09 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes | yes | yes |
| Table 2.4 | search-09 VAL macro-F1 | 0.958691 | `final_test_evaluation/table_2_4.csv` | 0.9586912957130077 | yes | yes | yes |
| Table 2.4 | search-10 VAL accuracy | 0.955163 | `final_test_evaluation/table_2_4.csv` | 0.9551630434782609 | yes | yes | yes |
| Table 2.4 | search-10 VAL macro-F1 | 0.956051 | `final_test_evaluation/table_2_4.csv` | 0.9560510712770607 | yes | yes | yes |
| Table 2.4 | search-11 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes | yes | yes |
| Table 2.4 | search-11 VAL macro-F1 | 0.957302 | `final_test_evaluation/table_2_4.csv` | 0.9573023510434606 | yes | yes | yes |
| Table 2.4 | search-12 VAL accuracy | 0.960598 | `final_test_evaluation/table_2_4.csv` | 0.9605978260869565 | yes | yes | yes |
| Table 2.4 | search-12 VAL macro-F1 | 0.960974 | `final_test_evaluation/table_2_4.csv` | 0.9609738415358766 | yes | yes | yes |
| Table 2.4 | search-13 VAL accuracy | 0.961957 | `final_test_evaluation/table_2_4.csv` | 0.9619565217391305 | yes | yes | yes |
| Table 2.4 | search-13 VAL macro-F1 | 0.962374 | `final_test_evaluation/table_2_4.csv` | 0.9623740332497227 | yes | yes | yes |
| Table 2.4 | search-14 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes | yes | yes |
| Table 2.4 | search-14 VAL macro-F1 | 0.957219 | `final_test_evaluation/table_2_4.csv` | 0.9572186375074717 | yes | yes | yes |
| Table 2.4 | search-15 VAL accuracy | 0.957880 | `final_test_evaluation/table_2_4.csv` | 0.9578804347826086 | yes | yes | yes |
| Table 2.4 | search-15 VAL macro-F1 | 0.958280 | `final_test_evaluation/table_2_4.csv` | 0.9582803449870801 | yes | yes | yes |
| Table 2.4 | search-16 VAL accuracy | 0.947011 | `final_test_evaluation/table_2_4.csv` | 0.9470108695652174 | yes | yes | yes |
| Table 2.4 | search-16 VAL macro-F1 | 0.947756 | `final_test_evaluation/table_2_4.csv` | 0.9477560326485465 | yes | yes | yes |
| Table 2.4 | search-17 VAL accuracy | 0.959239 | `final_test_evaluation/table_2_4.csv` | 0.9592391304347826 | yes | yes | yes |
| Table 2.4 | search-17 VAL macro-F1 | 0.959768 | `final_test_evaluation/table_2_4.csv` | 0.959767847595277 | yes | yes | yes |
| Table 2.4 | search-18 VAL accuracy | 0.949728 | `final_test_evaluation/table_2_4.csv` | 0.9497282608695652 | yes | yes | yes |
| Table 2.4 | search-18 VAL macro-F1 | 0.950600 | `final_test_evaluation/table_2_4.csv` | 0.9505998404845933 | yes | yes | yes |
| Table 2.4 | search-19 VAL accuracy | 0.951087 | `final_test_evaluation/table_2_4.csv` | 0.9510869565217391 | yes | yes | yes |
| Table 2.4 | search-19 VAL macro-F1 | 0.952209 | `final_test_evaluation/table_2_4.csv` | 0.952209166716315 | yes | yes | yes |
| Table 2.4 | search-20 VAL accuracy | 0.956522 | `final_test_evaluation/table_2_4.csv` | 0.9565217391304348 | yes | yes | yes |
| Table 2.4 | search-20 VAL macro-F1 | 0.957358 | `final_test_evaluation/table_2_4.csv` | 0.9573581966535059 | yes | yes | yes |
| Table 2.4 / Summary | search-13 TEST accuracy | 0.940583 | `final_test_evaluation/table_2_4.csv` | 0.940583265194876 | yes | yes | yes |
| Table 2.4 / Summary | search-13 TEST macro-F1 | 0.939865 | `final_test_evaluation/table_2_4.csv` | 0.9398647963387584 | yes | yes | yes |
| Protocol (was [[FILL]]) | sum of training seconds, 20 search trials (recomputed: sum of `training_seconds`, trial_index 1 to 20) | 11,025.6 | `classification_search/search_trials.csv` | 11025.584341139996 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL mean IoU | 0.8139 | `final_test_evaluation/table_2_2.csv` | 0.8138811476738904 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL IoU pet | 0.898 | `final_test_evaluation/table_2_2.csv` | 0.8981311002613847 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL IoU background | 0.949 | `final_test_evaluation/table_2_2.csv` | 0.9490516857120321 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL IoU border | 0.594 | `final_test_evaluation/table_2_2.csv` | 0.5944606570482546 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-4 VAL pixel accuracy | 0.9406 | `final_test_evaluation/table_2_2.csv` | 0.940582918084186 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-4 training time (s) | 1,712 | `final_test_evaluation/table_2_2.csv` | 1711.7996371639988 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-4 inference (ms/img) | 3.10 | `final_test_evaluation/table_2_2.csv` | 3.099132751360215 | yes | yes | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL mean IoU | 0.8104 | `final_test_evaluation/table_2_2.csv` | 0.8104166148907234 | yes | yes | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL IoU pet | 0.894 | `final_test_evaluation/table_2_2.csv` | 0.8942139916306292 | yes | yes | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL IoU background | 0.946 | `final_test_evaluation/table_2_2.csv` | 0.9461812372913397 | yes | yes | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL IoU border | 0.591 | `final_test_evaluation/table_2_2.csv` | 0.5908546157502013 | yes | yes | yes |
| Table 2.2 (a) | seg-lr3e-4 VAL pixel accuracy | 0.9385 | `final_test_evaluation/table_2_2.csv` | 0.9384737844052522 | yes | yes | yes |
| Table 2.2 (a) | seg-lr3e-4 training time (s) | 1,762 | `final_test_evaluation/table_2_2.csv` | 1762.2296018639972 | yes | yes | yes |
| Table 2.2 (a) | seg-lr3e-4 inference (ms/img) | 3.11 | `final_test_evaluation/table_2_2.csv` | 3.112802275804528 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL mean IoU | 0.7919 | `final_test_evaluation/table_2_2.csv` | 0.7919334365231836 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL IoU pet | 0.876 | `final_test_evaluation/table_2_2.csv` | 0.8760858125995143 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL IoU background | 0.938 | `final_test_evaluation/table_2_2.csv` | 0.9383262996412014 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL IoU border | 0.561 | `final_test_evaluation/table_2_2.csv` | 0.561388197328835 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-3 VAL pixel accuracy | 0.9303 | `final_test_evaluation/table_2_2.csv` | 0.9303425291310186 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-3 training time (s) | 1,762 | `final_test_evaluation/table_2_2.csv` | 1762.2007800499978 | yes | yes | yes |
| Table 2.2 (a) | seg-lr1e-3 inference (ms/img) | 3.13 | `final_test_evaluation/table_2_2.csv` | 3.1322681168470137 | yes | yes | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST mean IoU (3,662 images) | 0.8114 | `final_test_evaluation/table_2_2.csv` | 0.8113512014018948 | yes | yes | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST IoU pet | 0.8894 | `final_test_evaluation/table_2_2.csv` | 0.8893720676990483 | yes | yes | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST IoU background | 0.9425 | `final_test_evaluation/table_2_2.csv` | 0.9424893372961599 | yes | yes | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST IoU border | 0.6022 | `final_test_evaluation/table_2_2.csv` | 0.6021921992104757 | yes | yes | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST pixel accuracy (3,662 images) | 0.9360 | `final_test_evaluation/table_2_2.csv` | 0.936044410693066 | yes | yes | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST mean IoU incl. 7 excluded (3,669 images) | 0.8097 | `final_test_evaluation/table_2_2.csv` | 0.8097173816986163 | yes | yes | yes |
| Table 2.2 (b) / Summary | seg-lr1e-4 TEST pixel accuracy incl. 7 excluded (3,669 images) | 0.9351 | `final_test_evaluation/table_2_2.csv` | 0.9350685666516549 | yes | yes | yes |
| Table 2.2 | pipeline ms/img (about 19) | 19 | `semantic_segmentation_search/segmentation_trials.csv` | 19.08210226358659 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL mask AP (IoU 0.50:0.95) | 0.7765 | `final_test_evaluation/table_2_3.csv` | 0.7765484845107884 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL mask AP (IoU 0.50) | 0.9897 | `final_test_evaluation/table_2_3.csv` | 0.9897227102861672 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL box AP (IoU 0.50:0.95) | 0.8411 | `final_test_evaluation/table_2_3.csv` | 0.8411125113888929 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 VAL box AP (IoU 0.50) | 0.9898 | `final_test_evaluation/table_2_3.csv` | 0.9898131501831698 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 training time (s) | 3,819 | `final_test_evaluation/table_2_3.csv` | 3819.049426713 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr2p5e-3 inference (ms/img) | 48.4 | `final_test_evaluation/table_2_3.csv` | 48.40288596470975 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL mask AP (IoU 0.50:0.95) | 0.7730 | `final_test_evaluation/table_2_3.csv` | 0.7729515864422217 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL mask AP (IoU 0.50) | 0.9899 | `final_test_evaluation/table_2_3.csv` | 0.989864616268696 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL box AP (IoU 0.50:0.95) | 0.8378 | `final_test_evaluation/table_2_3.csv` | 0.8377699022234893 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 VAL box AP (IoU 0.50) | 0.9900 | `final_test_evaluation/table_2_3.csv` | 0.9900446079326551 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 training time (s) | 3,822 | `final_test_evaluation/table_2_3.csv` | 3821.9641789669995 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr5e-3 inference (ms/img) | 48.4 | `final_test_evaluation/table_2_3.csv` | 48.43302450408299 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL mask AP (IoU 0.50:0.95) | 0.7730 | `final_test_evaluation/table_2_3.csv` | 0.7729609295029359 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL mask AP (IoU 0.50) | 0.9896 | `final_test_evaluation/table_2_3.csv` | 0.9896213563661039 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL box AP (IoU 0.50:0.95) | 0.8350 | `final_test_evaluation/table_2_3.csv` | 0.8349526924272521 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 VAL box AP (IoU 0.50) | 0.9992 | `final_test_evaluation/table_2_3.csv` | 0.9992458262219666 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 training time (s) | 3,827 | `final_test_evaluation/table_2_3.csv` | 3826.9806705449973 | yes | yes | yes |
| Table 2.3 (a) | maskrcnn-lr1e-2 inference (ms/img) | 48.7 | `final_test_evaluation/table_2_3.csv` | 48.69467499181808 | yes | yes | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST mask AP (IoU 0.50:0.95) | 0.7648 | `final_test_evaluation/table_2_3.csv` | 0.7648016565710274 | yes | yes | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST mask AP (IoU 0.50) | 0.9882 | `final_test_evaluation/table_2_3.csv` | 0.988247326134287 | yes | yes | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST box AP (IoU 0.50:0.95) | 0.8410 | `final_test_evaluation/table_2_3.csv` | 0.8410197980675393 | yes | yes | yes |
| Table 2.3 (b) / Summary | maskrcnn-lr2p5e-3 TEST box AP (IoU 0.50) | 0.9894 | `final_test_evaluation/table_2_3.csv` | 0.9894222101043963 | yes | yes | yes |
| Table 2.3 | pipeline ms/img (about 65) | 65 | `instance_segmentation_search/instance_trials.csv` | 64.91586683559895 | yes | yes | yes |
| Pet IoU comparison | Semantic U-Net: mean per-image pet IoU | 0.8746 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8746335357236272 | yes | yes | yes |
| Pet IoU comparison | Mask R-CNN: mean per-image pet IoU | 0.8769 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8769393752261849 | yes | yes | yes |
| Pet IoU comparison | Semantic U-Net: pooled pet IoU | 0.8894 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8893720676990483 | yes | yes | yes |
| Pet IoU comparison | Mask R-CNN: pooled pet IoU | 0.8862 | `final_test_evaluation/pet_iou_comparison.csv` | 0.8862070877346759 | yes | yes | yes |
| Pet IoU comparison | difference of means | +0.0023 | `final_test_evaluation/pet_iou_comparison.csv` | 0.002305839502557694 | yes | yes | yes |
| Pet IoU comparison | images Mask R-CNN better | 1,825 | `final_test_evaluation/pet_iou_comparison.csv` | 1825 | yes | yes | yes |
| Pet IoU comparison | images U-Net better | 1,834 | `final_test_evaluation/pet_iou_comparison.csv` | 1834 | yes | yes | yes |
| Section 4 | ViT-B/16 classifier total_parameters | 85,827,109 | `figures/architecture_summary.csv` | 85827109 | yes | yes | yes |
| Section 4 | ViT-B/16 classifier trainable_parameters | 7,117,861 | `figures/architecture_summary.csv` | 7117861 | yes | yes | yes |
| Section 4 | ResNet-50 classifier total_parameters | 23,583,845 | `figures/architecture_summary.csv` | 23583845 | yes | yes | yes |
| Section 4 | ResNet-50 classifier trainable_parameters | 15,040,549 | `figures/architecture_summary.csv` | 15040549 | yes | yes | yes |
| Section 4 | EfficientNet-B0 classifier total_parameters | 4,054,945 | `figures/architecture_summary.csv` | 4054945 | yes | yes | yes |
| Section 4 | EfficientNet-B0 classifier trainable_parameters | 1,176,789 | `figures/architecture_summary.csv` | 1176789 | yes | yes | yes |
| Section 4 | ViT-B/16 tuned classifier (search-13) total_parameters | 85,827,109 | `figures/architecture_summary.csv` | 85827109 | yes | yes | yes |
| Section 4 | ViT-B/16 tuned classifier (search-13) trainable_parameters | 28,381,477 | `figures/architecture_summary.csv` | 28381477 | yes | yes | yes |
| Section 4 | U-Net with ResNet-34 encoder total_parameters | 24,436,275 | `figures/architecture_summary.csv` | 24436275 | yes | yes | yes |
| Section 4 | U-Net with ResNet-34 encoder trainable_parameters | 24,436,275 | `figures/architecture_summary.csv` | 24436275 | yes | yes | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN total_parameters | 43,922,395 | `figures/architecture_summary.csv` | 43922395 | yes | yes | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN trainable_parameters | 43,922,395 | `figures/architecture_summary.csv` | 43922395 | yes | yes | yes |
| Section 4 | Milestone 1 frozen ViT-B/16 feature extractor + K-NN total_parameters | 85,798,656 | `figures/architecture_summary.csv` | 85798656 | yes | yes | yes |
| Section 4 | U-Net with ResNet-34 encoder pretrained_parameters | 21,284,672 | `figures/architecture_summary.csv` | 21284672 | yes | yes | yes |
| Section 4 | U-Net with ResNet-34 encoder new_parameters | 3,151,603 | `figures/architecture_summary.csv` | 3151603 | yes | yes | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN pretrained_parameters | 43,649,231 | `figures/architecture_summary.csv` | 43649231 | yes | yes | yes |
| Section 4 | Mask R-CNN ResNet-50 FPN new_parameters | 273,164 | `figures/architecture_summary.csv` | 273164 | yes | yes | yes |

## Derived numbers

Recomputed from the source values above.

| Quantity | Computed from sources | Report value | Match and found in new report |
|---|---|---|---|
| ViT-B/16 TEST correct | 3,413 | 3,413 | yes |
| ResNet-50 TEST correct | 3,384 | 3,384 | yes |
| EfficientNet-B0 TEST correct | 3,385 | 3,385 | yes |
| search-13 TEST correct | 3,451 | 3,451 | yes |
| search-13 VAL correct | 708 | 708 | yes |
| ViT gain over K-NN, VAL (points) | 2.99 | 2.99 | yes |
| ViT gain over K-NN, TEST (points) | 2.51 | 2.51 | yes |
| tuned gain over ViT, TEST (points) | 1.04 | 1.04 | yes |
| tuned gain over K-NN, TEST (points) | 3.54 | 3.54 | yes |
| classifier TEST gaps over K-NN: min (points) | 1.7 | 1.7 | yes |
| seg exclusion effect on mean IoU | 0.0016 | 0.0016 | yes |
| mask AP margin 1st vs 2nd (VAL) | 0.0036 | 0.0036 | yes |

## Figure and table numbering

- Figures 1 to 32 appear once each, in order: yes.
- Figure numbers cited in the text and tables: 9, 11, 12, 13, 19, 24, 25, 29, 31; each points to the figure it described in the old layout (renumbered).
- Table captions in order: Table 2.1 (a), Table 2.1 (b), Table 2.4, Table 2.2 (a), Table 2.2 (b), Table 2.3 (a), Table 2.3 (b). Tables 2.1 to 2.4 keep the assignment's names, so in the task-by-task order Table 2.4 (Section 4) comes before Tables 2.2 and 2.3.

Result: 173 checks, 0 not matched.
