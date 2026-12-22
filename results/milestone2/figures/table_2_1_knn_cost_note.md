# Table 2.1: cost row of the best Milestone 1 pipeline

Milestone 1 best pipeline: frozen ViT-B/16 features + cosine K-NN, K = 9. All values are read from saved Milestone 1 and Milestone 2 records (VAL and TRAIN only); see
`table_2_1_knn_cost_row.csv` for the exact source file of each value.

| Quantity | Value | Scope | Hardware |
|---|---|---|---|
| VAL accuracy | 0.925272 | VAL, 736 images | - |
| VAL macro-F1 | 0.925101 | VAL, 736 images | - |
| Feature extraction time | 11.6141 ms per image | VAL: total extraction seconds / 736 images; batched ViT-B/16 forward with input processing and transfer inside the measured loop (Milestone 1 report, Table 1.5a) | Tesla T4 GPU, batch 16, torch 2.14.1+cu130 |
| K-NN search time (cached features) | 0.2317 ms per image | K-NN prediction per VAL image on cached feature vectors (distances and vote), CPU, batch 128, 1 BLAS thread; excludes feature extraction and neighbour setup | Windows-11-10.0.26300-SP0 / Intel64 Family 6 Model 183 Stepping 1, GenuineIntel; numpy 2.5.5, python 3.14.7; batch 128, 1 BLAS thread |
| End-to-end prediction time | 11.8459 ms per image | sum of the two rows above, measured separately on different hardware; not one timed run | Tesla T4 GPU, batch 16, torch 2.14.1+cu130 + CPU |
| Neighbour setup time | 0.0133 s | one-off setup on the cached TRAIN features (2,944 vectors) | Windows-11-10.0.26300-SP0 / Intel64 Family 6 Model 183 Stepping 1, GenuineIntel; numpy 2.5.5, python 3.14.7; batch 128, 1 BLAS thread |
| TRAIN feature extraction time | 31.7677 s | one pass over 2,944 TRAIN images; this replaces training (no weights are learned) | Tesla T4 GPU, batch 16, torch 2.14.1+cu130 |
| Parameters of the frozen backbone | 85,798,656 parameters | counted from torchvision vit_b_16 with the head replaced by Identity; none is trained | - |
| Trainable parameters | 0 parameters | K-NN learns no weights | - |
| Backbone weights in float32 | 343,194,624 bytes | 4 bytes x parameters, computed; not a measured file size | - |
| Stored TRAIN feature matrix | 9,043,968 bytes | 2944 x 768 float32 array, the K-NN memory | - |
| Peak process memory of the K-NN worker | 252,108,800 bytes | resident set of the VAL worker; may include imports and inputs | Windows-11-10.0.26300-SP0 / Intel64 Family 6 Model 183 Stepping 1, GenuineIntel; numpy 2.5.5, python 3.14.7; batch 128, 1 BLAS thread |

**Caveat.** The inference times of the three neural networks in Table 2.1 are synchronized GPU forward times per
VAL image (Tesla T4, FP16, batch 16) on already preprocessed tensors. They exclude reading, decoding and transfer.
The ViT-B/16 extraction time above includes input processing and transfer inside the measured loop, and the K-NN
search runs on a CPU. The end-to-end figure is the sum of two separate measurements on different hardware. The
scopes are therefore close but not identical, and the comparison is indicative only.

Nothing was missing: the extraction time is recorded in `features/vit_extraction_times.json` (TRAIN and VAL entries used).
