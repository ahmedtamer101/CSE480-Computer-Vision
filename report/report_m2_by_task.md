<div class="cover">
<img class="logo" src="assets/asu_logo.png" alt="Ain Shams University, Faculty of Engineering">
<div class="cv-univ">Ain Shams University, Faculty of Engineering</div>
<div class="cv-course">CSE480 Machine Vision</div>
<div class="cv-title">Milestone 2: Advanced Classification, Semantic Segmentation and Instance Segmentation on the Oxford-IIIT Pet Dataset</div>
<div class="cv-term">Fall 2026</div>
<div class="cv-team">
<div class="cv-label">Team members</div>
<div>Islam Amir Mahmoud - 23P0348</div>
<div>Ahmed Tamer Abdelmomum - 23P0345</div>
<div>Mohamed Haitham Salah - 22P0156</div>
</div>
<div class="cv-staff">Teaching assistant: Mohamed Mohanna</div>
<div class="cv-staff">Course instructor: Dr. Hossam Hassan</div>
</div>

<div class="pagebreak"></div>

<!--TOC-->

<div class="pagebreak"></div>

## 1. Summary

**Task.** Pet breed classification (37 breeds) with three fine-tuned ImageNet networks, a tuned best classifier, semantic segmentation of the pet trimap, and instance segmentation with Mask R-CNN, all on Oxford-IIIT Pet with the fixed Milestone 1 splits (TRAIN 2,944, VAL 736, TEST 3,669).

**Main numbers** (VAL unless marked; TEST is evaluated once, after every selection was finished):

| Task | Chosen model | VAL | TEST |
|---|---|---|---|
| Classification, three networks | ViT-B/16 (lr 1e-4) | accuracy 0.955163, macro-F1 0.955914 | accuracy 0.930226, macro-F1 0.929154 |
| Classification, tuned | ViT-B/16, random search trial `search-13` | accuracy 0.961957 (708/736), macro-F1 0.962374 | accuracy 0.940583 (3,451/3,669), macro-F1 0.939865 |
| Milestone 1 baseline | Frozen ViT-B/16 features + cosine K-NN (K=9) | accuracy 0.925272, macro-F1 0.925101 | accuracy 0.905151, macro-F1 0.903743 (reported in Milestone 1) |
| Semantic segmentation | U-Net, ResNet-34 encoder (lr 1e-4) | mean IoU 0.8139, pixel accuracy 0.9406 | mean IoU 0.8114, pixel accuracy 0.9360 (3,662 images) |
| Instance segmentation | Mask R-CNN ResNet-50-FPN (lr 0.0025) | mask AP 0.7765, box AP 0.8411 | mask AP 0.7648 (AP50 0.9882), box AP 0.8410 (AP50 0.9894) (3,662 images) |

**Main finding.** Fine-tuning a pretrained network beats the best Milestone 1 pipeline (frozen features plus K-NN) by 3.0 percentage points on VAL and by 2.5 points on TEST (ViT-B/16: 0.9302 against 0.9052), and a small random search over six hyper-parameters adds a further 1.0 point on TEST (0.9406), mostly by unfreezing more transformer blocks. For segmentation, the thin border class is the hardest (IoU about 0.59 on VAL and 0.60 on TEST), while the pet and background classes reach 0.889 to 0.949. On the same TEST images the semantic and the instance models give practically the same pet-class IoU. Instance segmentation finds the pet almost always (AP at IoU 0.5 about 0.99) and the remaining error is in mask and box quality at strict IoU thresholds. Differences between neighbouring settings are a few images or a few thousandths of a metric, with one seed per setting, so rankings among close trials are not statistically firm.

**Evaluation caveats.** VAL was used both to select and to report, so every VAL number is optimistic; TEST was evaluated once per reported model, after all selection was finished, and is the unbiased estimate. Every setting was trained with one seed (42).

<div class="pagebreak"></div>

## 2. Data and splits

### 2.1 Dataset and splits

- **Dataset.** Oxford-IIIT Pet: 7,349 images of 37 breeds (12 cat and 25 dog breeds), with breed labels and trimap segmentation masks. The official archives were verified by size and SHA-256 before use.
- **Splits.** The Milestone 1 splits are preserved unchanged: TRAIN 2,944 and VAL 736 (a stratified, seed-42 split of the official 3,680-image trainval pool) and TEST 3,669 (the official test split). The split index files are `splits/train_indices.npy`, `splits/val_indices.npy`, `splits/test_indices.npy`; their SHA-256 values are recorded in the repository and were verified before every experiment.
- **How the splits were used.** TRAIN fits all weights. VAL selects architectures, learning rates, epochs (early stopping and best checkpoint) and hyper-parameters. TEST was kept locked until the final evaluation and is evaluated once per reported model, in a single pass.
- **Data audit.** All 7,349 images and masks were fully decoded and every image is eligible for classification. Four PNG files stored under `.jpg` names were decoded with their real format and handled as RGB images.
- **Segmentation labels.** Raw trimap values 1, 2, 3 map to pet, background, border (training labels 0, 1, 2).
- **Fourteen all-background masks.** 14 masks contain no pet pixel at all (7 in TRAIN, 0 in VAL, 7 in TEST). They remain in classification. They are excluded from both segmentation tasks (eligible images: TRAIN 2,937, VAL 736, TEST 3,662). The teaching assistant had not confirmed this policy when the experiments were run; it is therefore reported as our decision (`docs/milestone2/SEGMENTATION_DECISIONS.md`). As a sensitivity check, the semantic TEST metrics are also reported with these 7 TEST images included, from the same single TEST pass: mean IoU 0.8097 against 0.8114 without them, so the policy does not change any conclusion.
- **Milestone 1 TEST result.** Milestone 1 already contains a supplementary TEST result for its K-NN baseline. It is cited as historical evidence and was never used to make a Milestone 2 decision.

### 2.2 Protocol shared by all tasks

The items below apply to every task; the task-specific parts of the protocol are in Sections 3.3, 4.3, 5.3 and 6.3.

- **What was fitted on which split.** Weights: TRAIN only. Choices (architecture, learning rate, epochs, hyper-parameters): VAL only. TEST: evaluated once per reported model after all choices were frozen (registration SHA-256 `287a92b7…`, written before TEST was read).
- **Seeds.** Training seed 42 for every trial; one seed per setting.
- **Hardware and software.** Training on Google Colab with an NVIDIA Tesla T4 GPU (15,360 MiB), PyTorch 2.14.1 and TorchVision 0.29.1 (CUDA 13.0), as recorded by the environment check; FP16 automatic mixed precision. Local tests on an RTX 3050 Laptop GPU (6 GB) under WSL.
- **Reproducibility.** Source code is packaged into hash-pinned bundles; every experiment writes an append-only, hash-sealed result that is never overwritten; completed trials are never retrained; checkpoints carry model, optimiser, scheduler, scaler and random-number state and allow resuming at an epoch boundary. TEST has a gate that evaluates each model once and refuses a second evaluation.
- **Timing scopes.** Neural inference time is the synchronised GPU forward time per image on VAL under the stated precision and batch size; it excludes data loading.
- **Known limitations of the protocol.** A shared split check that reads TEST labels exists in the code base and was not used to make decisions. VAL both selects and reports, so VAL figures are optimistic.
- **Repository.** https://github.com/ahmedtamer101/CSE480-Computer-Vision · Milestone 1 tag `m1-final` · Milestone 2 tag `m2-final` (created at submission).

<div class="pagebreak"></div>

## 3. Classification: Table 2.1

### 3.1 Methods

Three ImageNet-pretrained classifiers are fine-tuned on TRAIN at 224 × 224 with the same protocol:

| Setting | Value |
|---|---|
| Augmentation | RandomResizedCrop 224 (scale 0.8 to 1.0, ratio 3/4 to 4/3), horizontal flip 0.5, colour jitter 0.1 (brightness, contrast, saturation) |
| Evaluation preprocessing | resize shorter side to 256, centre crop 224, ImageNet mean and standard deviation |
| Loss | cross-entropy |
| Optimiser | AdamW, weight decay 1e-4 |
| Batch size | 16 (effective 16) |
| Schedule | cosine annealing over at most 15 epochs |
| Early stopping | patience 4 on VAL accuracy (ties broken by macro-F1, then the earlier epoch) |
| Dropout | 0.2 on the new head |
| Precision | FP16 automatic mixed precision |
| Seed | 42 |

One CNN (ResNet-50), one transformer (ViT-B/16) and one more efficient CNN (EfficientNet-B0) were chosen. Two learning rates (1e-4, 3e-4) were tried per network, six trials in total (at most 8 per model, as required). The same preprocessing is used for all three so that the comparison is fair; each network's native resize recipe differs slightly and this is documented as a limitation. Layers frozen and fine-tuned are given in Section 3.2.

### 3.2 Network architectures

For every network: block diagram, input and output sizes, parameters, and which parts are pretrained, frozen, fine-tuned or new. In the diagrams, colour marks frozen, fine-tuned and new parts (taken from `requires_grad` of the instantiated model).

| Network | Input | Output | Total parameters | Trainable | Pretrained and fine-tuned | Frozen | New |
|---|---|---|---|---|---|---|---|
| ResNet-50 (ImageNet `IMAGENET1K_V2`) | 3 × 224 × 224 | 37 logits | 23,583,845 | 15,040,549 | `layer4` | stem, `layer1` to `layer3` | new 37-way head on 2048 features (with dropout 0.2) |
| ViT-B/16 (ImageNet `IMAGENET1K_V1`) | 3 × 224 × 224 | 37 logits | 85,827,109 | 7,117,861 (initial) | last encoder block (block 12) and final layer norm | patch embedding, class token, positional embedding, blocks 1 to 11 | new 37-way head on 768 features (with dropout 0.2) |
| EfficientNet-B0 (ImageNet `IMAGENET1K_V1`) | 3 × 224 × 224 | 37 logits | 4,054,945 | 1,176,789 | `features.7`, `features.8` | `features.0` to `features.6` | new 37-way classifier on 1280 features (with dropout 0.2) |
| Milestone 1 backbone | 3 × 224 × 224 | 768-d feature | 85,798,656 | 0 | ViT-B/16 encoder (ImageNet) | all | none (K-NN on cached features) |

![Figure 1. ResNet-50 classifier: ImageNet-pretrained convolutional network; stem and layer1 to layer3 frozen, layer4 fine-tuned, new dropout + linear 37-way head.](../results/milestone2/figures/architecture_resnet50.png){.arch short="ResNet-50 classifier architecture"}

![Figure 2. ViT-B/16 classifier (initial setting, Table 2.1): patch embedding and encoder blocks 1 to 11 frozen, block 12 and the final LayerNorm fine-tuned, new dropout + linear 37-way head.](../results/milestone2/figures/architecture_vit_b16.png){.arch short="ViT-B/16 classifier architecture (initial setting)"}

![Figure 3. EfficientNet-B0 classifier: features.0 to features.6 frozen, features.7 and features.8 fine-tuned, new dropout + linear 37-way head.](../results/milestone2/figures/architecture_efficientnet_b0.png){.arch short="EfficientNet-B0 classifier architecture"}

![Figure 4. Milestone 1 frozen ViT-B/16 feature extractor (classifier head replaced by Identity, 768-d class token) followed by cosine K-NN with K = 9; nothing is trained.](../results/milestone2/figures/architecture_m1_vit_extractor.png){.arch short="Milestone 1 frozen ViT-B/16 extractor and K-NN"}

<div class="pagebreak"></div>

### 3.3 Protocol

Splits, seed, hardware, software and the single TEST evaluation are as in Section 2.2.

- **Time budget (training seconds, sum of the sealed results).** Classification trials: 466, 466, 573, 618, 329, 430 (2,881.6 s, about 48 minutes in total).
- **Timing scopes.** The Milestone 1 K-NN figure is the cached K-NN search only; its end-to-end cost also includes ViT feature extraction (11.614 ms per image), so the two kinds of time are not directly comparable and are reported separately in the cost table.
- **Known limitations of the protocol.** FP16 gradient scaling started at 1.0 (the default is 65,536); it grew during training and no update was skipped. The first six classification trials differ by a few VAL images (2 of 736 between the top two). Weights are ImageNet `IMAGENET1K_V2` for ResNet-50 and `IMAGENET1K_V1` for the other two.

### 3.4 Results

VAL results of the best trial per network (chosen on VAL), the Milestone 1 baseline, and the single TEST evaluation of each chosen network.

**Table 2.1 (a). Accuracy and macro-F1.**

| Model | Trial | Best epoch | VAL accuracy | VAL macro-F1 | TEST accuracy | TEST macro-F1 | TEST confusion matrix | TEST status |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | `resnet50-lr1e-4` | 8 | 0.952446 | 0.953489 | 0.922322 | 0.920977 | Figure 11 | evaluated once on TEST |
| ViT-B/16 | `vit-b16-lr1e-4` | 9 | **0.955163** | **0.955914** | **0.930226** | **0.929154** | Figure 12 | evaluated once on TEST |
| EfficientNet-B0 | `efficientnet-b0-lr3e-4` | 9 | 0.942935 | 0.943445 | 0.922595 | 0.921343 | Figure 13 | evaluated once on TEST |
| Milestone 1 K-NN (frozen ViT-B/16 features, cosine, K=9) | `milestone1-vit-knn` | n/a | 0.925272 | 0.925101 | 0.905151 | 0.903743 | Milestone 1, `vit__knn.png` | reported in Milestone 1 (not recomputed) |

**Table 2.1 (b). Cost.**

| Model | Total parameters | Trainable parameters | Model size (MB, saved weights) | Training time (s) | Inference time (ms per image) | Inference time scope | Feature extraction (ms per image) |
|---|---|---|---|---|---|---|---|
| ResNet-50 | 23,583,845 | 15,040,549 | 94.66 | 466.2 | 1.812 | VAL, synchronised GPU forward only, FP16, batch 16, Tesla T4 | n/a |
| ViT-B/16 | 85,827,109 | 7,117,861 | 343.37 | 572.6 | 3.489 | same | n/a |
| EfficientNet-B0 | 4,054,945 | 1,176,789 | 16.52 | 430.0 | 1.141 | same | n/a |
| Milestone 1 K-NN | 85,798,656 (frozen backbone) | 0 | n/a (no saved file; 343,194,624 B of float32 backbone weights, computed) | none (no weights learned; TRAIN feature extraction 31.8 s) | 0.232 | VAL, K-NN prediction on cached features only (CPU) | 11.614 (VAL, ViT-B/16 on Tesla T4, batch 16) |

Inference time excludes image reading, decoding, transfer and metrics. The K-NN row is a different kind of cost and its two parts are listed separately: end to end, the K-NN needs 11.846 ms per image (the sum of two separate measurements on different hardware). TEST rows were evaluated once.

**Interpretation.** ViT-B/16 is the best classifier on both splits: 0.955163 on VAL and 0.930226 on TEST (3,413 of 3,669 images). Its gain over the Milestone 1 K-NN is 2.99 points on VAL (0.955163 against 0.925272) and 2.51 points on TEST (0.930226 against 0.905151). All three fine-tuned networks beat the K-NN on TEST. The VAL-to-TEST drop is 3.0 points for ResNet-50, 2.5 for ViT-B/16 and 2.0 for EfficientNet-B0, which is the optimism expected when VAL is also used to choose epochs and learning rates. On VAL the order was ViT-B/16, ResNet-50, EfficientNet-B0 with ResNet-50 0.95 points ahead of EfficientNet-B0; on TEST the two are separated by one image (3,384 against 3,385), so the order of the two smaller models is not meaningful. ViT-B/16 reaches 100 percent training accuracy while VAL stays near 95.5 percent, a generalisation gap (Figure 9). EfficientNet-B0 has 21 times fewer parameters than ViT-B/16 and is 0.8 points lower on TEST.

![Figure 5. Training and validation curves, ResNet-50, lr 1e-4 (chosen ResNet-50 trial).](../results/milestone2/classification/resnet50-lr1e-4/learning_curves.png){.curve short="Curves, ResNet-50, lr 1e-4 (chosen)"}

![Figure 6. Training and validation curves, ResNet-50, lr 3e-4.](../results/milestone2/classification/resnet50-lr3e-4/learning_curves.png){.curve short="Curves, ResNet-50, lr 3e-4"}

![Figure 7. Training and validation curves, EfficientNet-B0, lr 1e-4.](../results/milestone2/classification/efficientnet-b0-lr1e-4/learning_curves.png){.curve short="Curves, EfficientNet-B0, lr 1e-4"}

![Figure 8. Training and validation curves, EfficientNet-B0, lr 3e-4 (chosen EfficientNet-B0 trial).](../results/milestone2/classification/efficientnet-b0-lr3e-4/learning_curves.png){.curve short="Curves, EfficientNet-B0, lr 3e-4 (chosen)"}

![Figure 9. Training and validation curves, ViT-B/16, lr 1e-4 (chosen ViT-B/16 trial and trial 0 of the search).](../results/milestone2/classification/vit-b16-lr1e-4/learning_curves.png){.curve short="Curves, ViT-B/16, lr 1e-4 (chosen)"}

![Figure 10. Training and validation curves, ViT-B/16, lr 3e-4.](../results/milestone2/classification/vit-b16-lr3e-4/learning_curves.png){.curve short="Curves, ViT-B/16, lr 3e-4"}

![Figure 11. TEST confusion matrix (37 breeds, 3,669 images), ResNet-50 lr 1e-4, evaluated once.](../results/milestone2/final_test_evaluation/test_confusion_resnet50-lr1e-4.png){.cm short="TEST confusion matrix, ResNet-50"}

![Figure 12. TEST confusion matrix, ViT-B/16 lr 1e-4, evaluated once.](../results/milestone2/final_test_evaluation/test_confusion_vit-b16-lr1e-4.png){.cm short="TEST confusion matrix, ViT-B/16"}

![Figure 13. TEST confusion matrix, EfficientNet-B0 lr 3e-4, evaluated once.](../results/milestone2/final_test_evaluation/test_confusion_efficientnet-b0-lr3e-4.png){.cm short="TEST confusion matrix, EfficientNet-B0"}

![Figure 14. TEST predictions next to the ground-truth breed, ResNet-50 lr 1e-4: 8 fixed TEST images (the same for every model), with the true and the predicted breed above each image.](../results/milestone2/final_test_evaluation/test_examples_resnet50-lr1e-4.png){.ex short="TEST predictions, ResNet-50"}

![Figure 15. TEST predictions next to the ground-truth breed, ViT-B/16 lr 1e-4: 8 fixed TEST images (the same for every model), with the true and the predicted breed above each image.](../results/milestone2/final_test_evaluation/test_examples_vit-b16-lr1e-4.png){.ex short="TEST predictions, ViT-B/16"}

![Figure 16. TEST predictions next to the ground-truth breed, EfficientNet-B0 lr 3e-4: 8 fixed TEST images (the same for every model), with the true and the predicted breed above each image.](../results/milestone2/final_test_evaluation/test_examples_efficientnet-b0-lr3e-4.png){.ex short="TEST predictions, EfficientNet-B0"}

<div class="pagebreak"></div>

## 4. Hyper-parameter tuning of the best classifier: Table 2.4

### 4.1 Methods

ViT-B/16 won the comparison on VAL, so it alone was tuned with a random search of 20 sampled trials plus the initial setting as candidate 0 (21 candidates, within the 30-trial limit).

### 4.2 Network architecture

Colours in the diagram have the same meaning as in Section 3.2.

| Network | Input | Output | Total parameters | Trainable | Pretrained and fine-tuned | Frozen | New |
|---|---|---|---|---|---|---|---|
| ViT-B/16, tuned trial `search-13` | 3 × 224 × 224 | 37 logits | 85,827,109 | 28,381,477 | last 4 encoder blocks (blocks 9 to 12) and final layer norm | patch embedding, class token, positional embedding, blocks 1 to 8 | new 37-way head (dropout 0) |

![Figure 17. ViT-B/16 tuned setting (search-13, Table 2.4): blocks 9 to 12 and the final LayerNorm fine-tuned, head dropout 0.](../results/milestone2/figures/architecture_vit_b16_tuned.png){.arch short="ViT-B/16 tuned setting (search-13) architecture"}

### 4.3 Protocol

Splits, seed, hardware, software and the single TEST evaluation are as in Section 2.2.

- **Search space and selection.** Six hyper-parameters were searched: learning rate, weight decay, effective batch size, dropout, number of unfrozen transformer blocks, and label smoothing. The sampling plan and the selection rule were written to a file with a SHA-256 before any trial ran (plan hash `4cf4c203c416262e…`). The selection rule is: highest VAL accuracy, then highest VAL macro-F1, then the lowest trial index (trial 0 wins exact ties).
- **Seeds.** The random-search sampler seed and the plan are recorded in the sealed plan file.
- **Time budget (training seconds, sum of the sealed results).** Random search: 20 trials, 11,025.6 s in total (about 3.1 hours; trial 0 is the ViT-B/16 lr 1e-4 trial above and is not counted again).

<div class="pagebreak"></div>

### 4.4 Results

All 21 candidates (trial 0 is the initial setting; trials 1 to 20 are the random search). Every trial completed. Only the chosen setting was evaluated on TEST, once; the other 20 were not evaluated on TEST.

**Table 2.4. Hyper-parameter tuning of ViT-B/16.**

| Trial | Trial name | Learning rate | Weight decay | Effective batch | Dropout | Unfrozen blocks | Label smoothing | VAL accuracy | VAL macro-F1 | Chosen | TEST accuracy | TEST macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `vit-b16-lr1e-4` (initial) | 0.0001 | 0.0001 | 16 | 0.2 | 1 | 0.0 | 0.955163 | 0.955914 | | | |
| 1 | `search-01` | 0.000297 | 0.000207 | 16 | 0.5 | 1 | 0.1 | 0.956522 | 0.957208 | | | |
| 2 | `search-02` | 6.21e-05 | 0.00845 | 32 | 0.3 | 4 | 0.2 | 0.960598 | 0.961301 | | | |
| 3 | `search-03` | 6.72e-05 | 0.000224 | 32 | 0.1 | 1 | 0.2 | 0.952446 | 0.953273 | | | |
| 4 | `search-04` | 0.00022 | 0.00294 | 32 | 0.2 | 2 | 0.0 | 0.957880 | 0.958653 | | | |
| 5 | `search-05` | 0.000179 | 1.55e-05 | 32 | 0.5 | 1 | 0.1 | 0.955163 | 0.955776 | | | |
| 6 | `search-06` | 0.000286 | 0.000116 | 16 | 0.5 | 2 | 0.2 | 0.956522 | 0.957317 | | | |
| 7 | `search-07` | 0.0003 | 3.84e-05 | 16 | 0.2 | 2 | 0.0 | 0.953804 | 0.954609 | | | |
| 8 | `search-08` | 7.13e-05 | 0.00112 | 32 | 0.3 | 2 | 0.2 | 0.957880 | 0.958621 | | | |
| 9 | `search-09` | 0.000106 | 0.000129 | 16 | 0.2 | 4 | 0.0 | 0.957880 | 0.958691 | | | |
| 10 | `search-10` | 6.74e-05 | 0.000267 | 16 | 0.1 | 2 | 0.1 | 0.955163 | 0.956051 | | | |
| 11 | `search-11` | 0.000137 | 0.00315 | 32 | 0.3 | 1 | 0.05 | 0.956522 | 0.957302 | | | |
| 12 | `search-12` | 0.00034 | 0.0026 | 32 | 0.1 | 4 | 0.05 | 0.960598 | 0.960974 | | | |
| **13** | **`search-13`** | **0.000241** | **2.63e-05** | **32** | **0.0** | **4** | **0.0** | **0.961957** | **0.962374** | **yes** | **0.940583** | **0.939865** |
| 14 | `search-14` | 0.000306 | 0.000988 | 16 | 0.3 | 1 | 0.2 | 0.956522 | 0.957219 | | | |
| 15 | `search-15` | 0.000144 | 0.000508 | 16 | 0.0 | 1 | 0.0 | 0.957880 | 0.958280 | | | |
| 16 | `search-16` | 0.000233 | 0.000259 | 32 | 0.2 | 1 | 0.2 | 0.947011 | 0.947756 | | | |
| 17 | `search-17` | 0.000216 | 0.000458 | 16 | 0.2 | 4 | 0.05 | 0.959239 | 0.959768 | | | |
| 18 | `search-18` | 5.37e-05 | 0.000204 | 32 | 0.1 | 1 | 0.05 | 0.949728 | 0.950600 | | | |
| 19 | `search-19` | 0.000357 | 5.03e-05 | 32 | 0.0 | 4 | 0.05 | 0.951087 | 0.952209 | | | |
| 20 | `search-20` | 9.83e-05 | 0.000968 | 16 | 0.2 | 2 | 0.2 | 0.956522 | 0.957358 | | | |

The initial setting (candidate 0) scored 0.955163 and ranked 15 of 21; the worst candidate (`search-16`) scored 0.947011. Chosen setting TEST result, evaluated once: accuracy 0.940583 (3,451 of 3,669), macro-F1 0.939865.

**Interpretation.** The top five candidates all unfreeze four blocks (five of the six four-block trials are in the top five), so unfreezing depth is the clearest effect; the other hyper-parameters show no clear trend in the scatter plots (Figure 19). The winner leads the runner-up by one VAL image (708 against 707 of 736), so the top three are not separable with one seed per trial. Because VAL both selects and reports, 0.961957 is an optimistic estimate; the TEST number is the honest one: 0.940583, a drop of 2.1 points. The tuned setting still gains 1.04 points over the initial ViT-B/16 setting on TEST (0.940583 against 0.930226, 38 more images correct) and 3.54 points over the Milestone 1 K-NN (0.905151), so the improvement found on VAL carries over to unseen data. Note that the initial ViT-B/16 checkpoint was also evaluated once on TEST for Table 2.1; this was done after every selection was finished and did not influence any choice.

![Figure 18. Training and validation curves of the chosen search trial (search-13).](../results/milestone2/classification_search/chosen_trial_curves.png){.curve short="Curves of the chosen search trial (search-13)"}

![Figure 19. VAL accuracy against each of the six tuned hyper-parameters (20 search trials and trial 0; the star is the chosen trial 13).](../results/milestone2/classification_search/val_accuracy_vs_hyperparameters.png){.wide short="VAL accuracy against each tuned hyper-parameter"}

![Figure 20. VAL accuracy per epoch of all 21 candidates (trial 0 dashed, best trial 13 highlighted, the other search trials grey). The final ranking of the 21 candidates is Table 2.4.](../results/milestone2/classification_search/all_trials_val_accuracy.png){.mid short="VAL accuracy per epoch, all 21 candidates"}

![Figure 21. TEST confusion matrix of the chosen setting (search-13), evaluated once.](../results/milestone2/final_test_evaluation/test_confusion_search-13.png){.cm short="TEST confusion matrix, search-13"}

![Figure 22. TEST predictions next to the ground-truth breed, chosen setting (search-13): 8 fixed TEST images (the same for every model), with the true and the predicted breed above each image.](../results/milestone2/final_test_evaluation/test_examples_search-13.png){.ex short="TEST predictions, search-13"}

<div class="pagebreak"></div>

## 5. Semantic segmentation: Table 2.2

### 5.1 Methods

A U-Net with a pretrained ResNet-34 encoder predicts the three trimap classes for every pixel. Images and masks are resized to 256 × 256 (bilinear for images, nearest-neighbour for masks). The loss is pixel-wise cross-entropy.

### 5.2 Network architecture

Colours in the diagram have the same meaning as in Section 3.2.

| Network | Input | Output | Total parameters | Trainable | Pretrained and fine-tuned | Frozen | New |
|---|---|---|---|---|---|---|---|
| U-Net, ResNet-34 encoder | 3 × 256 × 256 | 3 × 256 × 256 logits | 24,436,275 | 24,436,275 (all) | ResNet-34 encoder, 21,284,672 parameters, fine-tuned | none | decoder and 1 × 1 output convolution, 3,151,603 parameters |

Notes. The decoder of the U-Net is written by us (nearest-neighbour upsampling by 2, concatenation with the encoder skip connection, two 3 × 3 convolutions with batch normalisation and ReLU per stage; decoder channels 256, 128, 64, 32, 16).

![Figure 23. U-Net with an ImageNet-pretrained ResNet-34 encoder (all layers fine-tuned) and a new decoder written for this project, 3 output classes at 256 × 256.](../results/milestone2/figures/architecture_unet_resnet34.png){.arch short="U-Net with ResNet-34 encoder architecture"}

### 5.3 Protocol

Splits, seed, hardware, software, the single TEST evaluation and the exclusion of the 14 all-background masks are as in Section 2.

- **Training.** Training uses AdamW (weight decay 1e-4), a cosine schedule, batch size 16, FP16, horizontal flip and light colour jitter on TRAIN only, seed 42, and at most 25 epochs with early stopping on VAL mean IoU (patience 5). Three learning rates were tried (1e-4, 3e-4, 1e-3). The best epoch inside a trial and the best trial are chosen by highest VAL mean IoU, then pixel accuracy, then the earlier epoch or lower index.
- **Time budget (training seconds, sum of the sealed results).** Semantic segmentation: 1,712, 1,762, 1,762 (about 87 minutes).

### 5.4 Results

**Table 2.2 (a). Settings tried on VAL.**

| Trial | Learning rate | Status | Best epoch | Epochs run | Stop reason | VAL mean IoU | IoU pet | IoU background | IoU border | VAL pixel accuracy | Training time | Inference time per image (VAL GPU forward, FP16, batch 16) | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `seg-lr1e-4` | 1e-4 | completed | 19 | 24 | patience | **0.8139** | 0.898 | 0.949 | 0.594 | 0.9406 | 1,712 s | 3.10 ms | yes |
| `seg-lr3e-4` | 3e-4 | completed | 25 | 25 | max epochs | 0.8104 | 0.894 | 0.946 | 0.591 | 0.9385 | 1,762 s | 3.11 ms | |
| `seg-lr1e-3` | 1e-3 | completed | 23 | 25 | max epochs | 0.7919 | 0.876 | 0.938 | 0.561 | 0.9303 | 1,762 s | 3.13 ms | |

**Table 2.2 (b). Chosen model `seg-lr1e-4` on TEST (evaluated once; the other two settings were not evaluated on TEST).**

| TEST images | Mean IoU | IoU pet | IoU background | IoU border | Pixel accuracy |
|---|---|---|---|---|---|
| 3,662 (eligible) | 0.8114 | 0.8894 | 0.9425 | 0.6022 | 0.9360 |
| 3,669 (sensitivity: 7 excluded images included) | 0.8097 | see Figure 25 | see Figure 25 | see Figure 25 | 0.9351 |

The per-class values on all 3,669 images exist only as labels in Figure 25 and are not in the result CSV, so they are not repeated here. Inference time is the batched FP16 GPU forward time (batch 16); the whole pipeline including data loading takes about 19 ms per image.

**Interpretation.** The border class is the weakest in every trial (0.56 to 0.59) because it is a thin band whose exact position is ambiguous even for annotators; a small shift of the predicted boundary costs many border pixels. The highest learning rate was unstable on VAL in the first ten epochs (Figure 24). The lowest learning rate won by 0.0035 mean IoU over the middle one (one seed each) and stopped early, while the other two reached the 25-epoch limit. On TEST the chosen model reaches mean IoU 0.8114, only 0.25 points below VAL, so it generalises well; the border IoU is slightly higher on TEST (0.602) than on VAL (0.594), which shows that differences of this size in the border class are noise. Including the seven excluded all-background images lowers the mean IoU by only 0.0016, so the exclusion policy does not change any conclusion.

![Figure 24. Semantic segmentation training and validation curves of the three trials (loss, VAL mean IoU, pixel accuracy, per-class VAL IoU); circles mark the selected epochs.](../results/milestone2/semantic_segmentation_search/training_curves.png){.wide short="Semantic segmentation curves, three trials"}

![Figure 25. Per-class IoU of the chosen U-Net (seg-lr1e-4) on VAL (736), TEST (3,662) and TEST including the 7 excluded images (3,669).](../results/milestone2/final_test_evaluation/test_per_class_iou.png){.mid short="Per-class IoU of the chosen U-Net, VAL and TEST"}

![Figure 26. VAL pixel confusion matrix of the chosen U-Net (seg-lr1e-4).](../results/milestone2/semantic_segmentation_search/chosen_confusion_matrix.png){.small short="VAL pixel confusion matrix, chosen U-Net"}

![Figure 27. Semantic segmentation on TEST: image, ground-truth trimap and U-Net prediction.](../results/milestone2/final_test_evaluation/test_semantic_examples.png){.tall short="Semantic segmentation examples on TEST"}

<div class="pagebreak"></div>

## 6. Instance segmentation: Table 2.3

### 6.1 Methods

A COCO-pretrained Mask R-CNN (ResNet-50 with a feature pyramid network) is fine-tuned for one class, pet, plus background. **Targets.** The instance mask is the pet pixels only (trimap value 1); the border pixels are not merged into the mask. The bounding box is the tight box around that mask. Each image has one instance. **Loss.** The built-in multi-task loss (classifier, box regression, mask, objectness, RPN box regression) is summed without weights. **Metrics.** COCO-style box AP and mask AP, computed with `pycocotools`, at IoU 0.5 and averaged over 0.5 to 0.95.

### 6.2 Network architecture

Colours in the diagram have the same meaning as in Section 3.2.

| Network | Input | Output | Total parameters | Trainable | Pretrained and fine-tuned | Frozen | New |
|---|---|---|---|---|---|---|---|
| Mask R-CNN ResNet-50-FPN | image (shorter side 512, longer side at most 853) | boxes, labels, masks, scores | 43,922,395 | 43,922,395 (all) | backbone, FPN, RPN and RoI heads from COCO, 43,649,231 parameters, fine-tuned | none (only the backbone BatchNorm statistics are fixed) | box predictor and mask predictor for 2 classes, 273,164 parameters |

Notes. The COCO pretraining of Mask R-CNN includes the categories cat and dog, so this model has seen related object classes before fine-tuning; this is disclosed here because it can favour the detector relative to a model with no such prior.

![Figure 28. Mask R-CNN with a COCO-pretrained ResNet-50 FPN backbone; all pretrained parts fine-tuned, new 2-class box and mask predictors.](../results/milestone2/figures/architecture_maskrcnn_resnet50_fpn.png){.arch short="Mask R-CNN ResNet-50 FPN architecture"}

<div class="pagebreak"></div>

### 6.3 Protocol

Splits, seed, hardware, software, the single TEST evaluation and the exclusion of the 14 all-background masks are as in Section 2.

- **Training.** SGD with momentum 0.9, weight decay 1e-4, cosine schedule with a one-epoch linear warm-up (the torchvision detection recipe), batch size 4, FP16, shorter image side 512 and longer side at most 853, horizontal flip on TRAIN only, at most 10 epochs, early stopping on VAL mask AP (patience 3). Three learning rates were tried (0.0025, 0.005, 0.01; the standard 0.02 for 16 images per batch, scaled to a batch of 4, is 0.005). The image size was our choice because the assignment gives none.
- **Time budget (training seconds, sum of the sealed results).** Instance segmentation: 3,819, 3,822, 3,827 (about 3.2 hours).

### 6.4 Results

**Table 2.3 (a). Settings tried on VAL.**

| Trial | Learning rate | Status | Best epoch | Epochs run | VAL mask AP | VAL mask AP50 | VAL box AP | VAL box AP50 | Training time | Inference time per image (VAL GPU forward, FP16, batch 4) | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `maskrcnn-lr2p5e-3` | 0.0025 | completed | 10 | 10 | **0.7765** | 0.9897 | **0.8411** | 0.9898 | 3,819 s | 48.4 ms | yes |
| `maskrcnn-lr1e-2` | 0.01 | completed | 10 | 10 | 0.7730 | 0.9896 | 0.8350 | 0.9992 | 3,827 s | 48.7 ms | |
| `maskrcnn-lr5e-3` | 0.005 | completed | 10 | 10 | 0.7730 | 0.9899 | 0.8378 | 0.9900 | 3,822 s | 48.4 ms | |

**Table 2.3 (b). Chosen model `maskrcnn-lr2p5e-3` on TEST (3,662 images, evaluated once; the other two settings were not evaluated on TEST).**

| TEST mask AP | TEST mask AP50 | TEST box AP | TEST box AP50 |
|---|---|---|---|
| 0.7648 | 0.9882 | 0.8410 | 0.9894 |

AP is averaged over IoU 0.5 to 0.95; AP50 is at IoU 0.5. Inference time is the GPU forward time per image in FP16 (batch 4), including the detector's own resizing, normalisation and mask pasting; the whole pipeline takes about 65 ms per image.

**Interpretation.** AP at IoU 0.5 is about 0.99 for every trial: the detector finds the pet and puts a box on it almost every time. The differences between trials appear only at strict thresholds, where mask and box boundaries matter. The chosen learning rate is the lowest in the grid and all trials ran to the 10-epoch limit while still improving slowly (Figure 29), so a lower learning rate or a longer schedule may give a little more; we did not test it. The margin between first and second place is 0.0036 mask AP. On TEST the box AP equals the VAL value (0.8410 against 0.8411) and the mask AP is 1.2 points lower (0.7648 against 0.7765).

![Figure 29. Mask R-CNN training and validation curves of the three trials (total and mask loss, VAL mask AP and box AP at 0.50:0.95 and at 0.50); circles mark the selected epochs.](../results/milestone2/instance_segmentation_search/training_curves.png){.wide short="Mask R-CNN curves, three trials"}

![Figure 30. Mask R-CNN predictions (boxes, masks and scores, score at least 0.5) next to the ground truth, chosen trial, VAL images. No such per-instance figure was produced on TEST; the TEST comparison with ground truth is Figure 31.](../results/milestone2/instance_segmentation_search/chosen_val_examples.png){.tall short="Mask R-CNN predictions on VAL images"}

<div class="pagebreak"></div>

### 6.5 Pet-class IoU of instance masks against the semantic model

On the same 3,662 TEST images, brought to the same 256 × 256 grid and compared with the semantic pet mask as ground truth (raw trimap value 1; the border is not pet): mean per-image pet IoU 0.8769 for Mask R-CNN and 0.8746 for the U-Net (difference +0.0023); pooled pet IoU over all pixels 0.8862 for Mask R-CNN and 0.8894 for the U-Net (difference -0.0032); Mask R-CNN is better on 1,825 images, the U-Net on 1,834, with 3 ties. The instance prediction is the union of the masks (probability above 0.5) of every detection with score at least 0.5, resized to 256 × 256 with nearest-neighbour. Examples are in Figure 31.

| | U-Net | Mask R-CNN |
|---|---|---|
| Mean per-image pet IoU | 0.8746 | 0.8769 |
| Pooled pet IoU | 0.8894 | 0.8862 |
| Images won | 1,834 | 1,825 (3 ties) |

**Interpretation.** The two models give practically the same pet-class IoU: the sign of the difference depends on whether IoU is averaged per image (Mask R-CNN ahead) or pooled over pixels (U-Net ahead, because large animals weigh more), and both differences are below 0.4 points. Mask R-CNN works at a higher input resolution (shorter side 512) and its masks are resampled to the 256 × 256 grid for this comparison. The forward-time figures differ in scope (batch of 4 with detector resizing against batch of 16 at 256 × 256), so the cost comparison is approximate: about 48 ms against about 3 ms per image on VAL.

![Figure 31. Pet IoU comparison on TEST, 6 fixed images: image, ground-truth pet, U-Net prediction and the Mask R-CNN union mask (merged pet mask, not individual instances or boxes).](../results/milestone2/final_test_evaluation/test_pet_iou_comparison.png){.tallish short="Pet IoU comparison on TEST"}

<div class="pagebreak"></div>

## 7. Accuracy against cost across both milestones

![Figure 32. VAL accuracy against cost for every configuration of both milestones: (a) trainable parameters and (b) training time for the 26 Milestone 2 classifiers, (c) inference time per VAL image for both milestones (log scale). Times come from different hardware and scopes, as stated under the figure.](../results/milestone2/figures/accuracy_vs_cost.png){.tall short="VAL accuracy against cost, both milestones"}

The Milestone 1 K-NN cost row (the same row as in Table 2.1 (b)):

| Model | Total parameters | Trainable parameters | Model size (MB, saved weights) | Training time (s) | Inference time (ms per image) | Inference time scope | Feature extraction (ms per image) |
|---|---|---|---|---|---|---|---|
| Milestone 1 K-NN | 85,798,656 (frozen backbone) | 0 | n/a (no saved file; 343,194,624 B of float32 backbone weights, computed) | none (no weights learned; TRAIN feature extraction 31.8 s) | 0.232 | VAL, K-NN prediction on cached features only (CPU) | 11.614 (VAL, ViT-B/16 on Tesla T4, batch 16) |

**Interpretation.** The figure plots 129 configurations: 26 Milestone 2 classifiers (the six initial trials and the 20 search trials) and 103 Milestone 1 configurations (`results/milestone2/figures/accuracy_vs_cost.csv`). All 26 Milestone 2 classifiers lie between 0.942935 and 0.961957 VAL accuracy, above every Milestone 1 configuration; the best Milestone 1 configuration (ViT-B/16 features, cosine K-NN, K = 9) reaches 0.925272. Of the 103 Milestone 1 points, 78 are below 0.20 VAL accuracy and 18 are at or above 0.80. Within Milestone 2, the trials with the most trainable parameters (28.4 million, four unfrozen blocks) include the best one, and EfficientNet-B0 (1.18 million trainable) is the lowest; training time (329 to 701 seconds) shows no clear relation to accuracy. Fine-tuned networks cost minutes of GPU training and 1.1 to 3.9 ms of GPU forward time per VAL image. The Milestone 1 pipeline trains nothing, but its feature extraction takes 11.614 ms per image (VAL, batched ViT-B/16 forward on a Tesla T4 with input processing and transfer inside the timed loop) plus 0.232 ms for the cached K-NN search, so end to end (11.846 ms) it is not cheaper than the fine-tuned networks, and it is 1.7 to 3.5 points less accurate on TEST (0.905151 against 0.922322 to 0.940583). The search trials have no stored inference time and the segmentation models report IoU and AP rather than accuracy, so they are not on panel (c).

## 8. Discussion

- **What worked.** Fine-tuning only the last part of a pretrained network gave 94.3 to 95.5 percent VAL accuracy for all three classifiers, with training times of five to ten minutes. The random search found that unfreezing four blocks helps. For segmentation, an ImageNet-pretrained encoder reached mean IoU above 0.81 in half an hour. The COCO-pretrained Mask R-CNN detects the pet with AP50 near 0.99.
- **What did not.** The thin border class limits mean IoU. The highest learning rate was unstable in semantic segmentation and started slowest in instance segmentation. The classification differences among the top trials (a few images) are within what a different seed could change.
- **Accuracy versus cost.** The three classifiers differ by 1.2 points on VAL while their parameter counts differ by a factor of 21; EfficientNet-B0 is the efficient choice if accuracy within 1.2 points is enough. Instance segmentation costs about 15 times more GPU time per image than the semantic U-Net (48 ms against 3 ms) and provides separate instances, which a single-pet-per-image dataset does not need.
- **Limitations.** One seed per setting; small margins between top trials; VAL used both to select and to report; hyper-parameter ranges were bounded by Colab time; the chosen instance learning rate lies at the edge of the grid; the 14 all-background masks policy was not confirmed by the teaching assistant; weights come from ImageNet and COCO, which contain related animal classes; the first classification trials start with an unusually low FP16 loss scale (1.0); timing is on one GPU type with the stated scope; TEST saw two ViT-B/16 checkpoints (the initial one for Table 2.1 and the tuned one for Table 2.4), each once, after all selection.
- **AI assistance (disclosure).** Claude and Claude Code (Anthropic) were used as coding and writing assistants: they helped plan the experiments, write and review the source code, tests and notebooks, and draft and typeset this report. The team ran the Colab experiments, checked the numbers against the sealed results, and is responsible for the results and conclusions.

## 9. Individual contributions

**Team:** Ahmed Tamer Abdelmomum (23P0345), Mohamed Haitham Salah (22P0156), Islam Amir Mahmoud (23P0348).

- **Ahmed Tamer Abdelmomum (23P0345):** implemented and ran the Milestone 2 pipeline in this repository: data audit, classification experiments and hyper-parameter random search, semantic and instance segmentation training, the single-pass TEST evaluation, and this report.
- **Mohamed Haitham Salah (22P0156):** worked on semantic segmentation and reviewed the semantic segmentation implementation and results reported here against his own work.
- **Islam Amir Mahmoud (23P0348):** worked on instance segmentation and reviewed the instance segmentation implementation and results reported here against his own work.

All results in this report come from the implementation in this repository. Claude (Anthropic) was used as a coding and writing assistant; the team ran all experiments and is responsible for the results.

## Appendix: where every number comes from

| Result | File in the repository |
|---|---|
| Three classifiers and comparison | `results/milestone2/classification/` and `results/milestone2/classification/comparison/` |
| Random search (21 candidates) | `results/milestone2/classification_search/` |
| Semantic segmentation trials | `results/milestone2/semantic_segmentation_search/` |
| Instance segmentation trials | `results/milestone2/instance_segmentation_search/` |
| One-time TEST evaluation | `results/milestone2/final_test_evaluation/` (`table_2_1.csv` to `table_2_4.csv`, `pet_iou_comparison.csv`; results note `docs/milestone2/PHASE_8_FINAL_TEST_RESULTS.md`) |
| Architecture, cost and K-NN cost row | `results/milestone2/figures/` (`architecture_summary.csv`, `accuracy_vs_cost.csv`, `table_2_1_knn_cost_row.csv`) |
| Splits and hashes | `splits/` |
