@page Executive summary

## Objective and protocol

We measure how feature representation changes nearest-neighbor classification on the 37-breed Oxford-IIIT Pet dataset. The same 2,944 TRAIN, 736 VAL and 3,669 official TEST images support three pathways: handcrafted Color, texture and gradients, frozen ImageNet ViT-B/16 embeddings, and SIFT bag of visual words. We also compare concatenations and TRAIN-only minimum-redundancy maximum-relevance (mRMR) subsets. Scaling, vocabulary fitting and ranking use TRAIN. Preprocessing and classification settings are selected on VAL. All results in this report are drawn from the saved evidence.

## Main result

**Frozen ViT-B/16 with cosine KNN at K=9 was the best full representation.** Its 768-dimensional features reached **92.53% VAL accuracy (macro-F1 0.9251)** and **90.52% supplementary TEST accuracy (macro-F1 0.9037)**. Euclidean 1-NN on the same vectors reached 89.70% TEST accuracy. The full 3,184-dimensional concatenation reached 81.90% with tuned KNN. The best full handcrafted result reached 11.26%, and the best full SIFT-BoVW result reached 10.08%. These comparisons suggest that the quality and geometry of the representation mattered more than the number of retained coordinates.

## Feature selection and cost

The VAL-selected 100-feature mRMR prefix improved the full handcrafted result to 13.49% and ALL to 89.07% on supplementary TEST. All 100 selected ALL coordinates came from ViT. A separate ViT ranking retained 89.72% TEST accuracy with 100 coordinates. Its cached-vector prediction took 0.164 ms/image compared with 0.235 ms/image for the full ViT tuned case. Both require the frozen backbone to produce the embedding. Histogram equalization won the isolated LBP preprocessing sweep at 13.45% VAL accuracy with Euclidean 1-NN.

## Reliability and interpretation

The audit verified all 102 VAL score pairs, all 30 supplementary TEST pairs and 27 feature matrices. Linux re-extraction matched every Color row and all 2,944 SIFT TRAIN histograms bit for bit. Corrected LBP matched all 7,349 rows. The Windows Color difference is limited to float32 higher moments and changed none of the 24,288 VAL decisions checked under in-memory replacement. Windows can select different tied SIFT orientations at the cap. The report keeps the original Linux representation. The supplementary TEST run followed an earlier observed TEST benchmark, so its results describe performance on a previously exposed split. No fresh TEST predictions were produced in preparing this report.

@page 1. Dataset and fixed splits

The Oxford-IIIT Pet dataset [1] contains color photographs of 37 cat and dog breeds and provides breed labels and trimaps. This project uses breed labels for 37-way classification from the full photograph. Breed-specific shapes and textures may occupy only part of the frame. Pose, lighting, scale, fur appearance and background vary across images. Masks and head annotations were not inputs to the classifiers.

@table splits

The official 3,680-image trainval list was divided by an 80/20 stratified split, using seed 42. TRAIN and VAL index into that list. The 3,669 official TEST rows follow the official TEST annotation order. The class mapping is zero-based. The three saved index arrays and ordered row manifests drive feature extraction, labels, concatenation and evaluation. Verification checked exact row order against the official annotation archive, coverage of every breed, and disjoint image IDs across the splits.

@figure pipeline|258|Figure 1. Experimental pipeline from fixed image rows through representations to locked evaluation.

Figure 1 shows why the representation comparison is interpretable. The branches share image identities, labels and downstream evaluation. Each frozen feature definition produces rows in the same order. The optional mRMR path slices original coordinates before fitting the corresponding scaler. VAL chooses among the resulting configurations, and the locked settings define the cases represented by the saved supplementary TEST evidence.

@page 2. Preprocessing design

The preprocessing experiment isolates one factor at a time. Starting at 128 × 128 grayscale, we vary the filter, the contrast map, per-image standardization, or spatial resolution. The corrected 170-D rotation-invariant uniform LBP descriptor and the Euclidean 1-NN rule remain fixed. Each arm uses its own TRAIN feature means and scales. This determines the preprocessing for the LBP branch. The other descriptors retain their own documented inputs.

## Filters, contrast and resolution

The 3 × 3 mean filter has normalized uniform weights. The 5 × 5 Gaussian weights follow exp(−r²/(2σ²)), with σ = 1 pixel and unit sum. The 3 × 3 median filter takes the center order statistic over a reflected neighborhood. The mean and Gaussian variants use library convolution for custom kernels. The histogram code counts all 256 intensity levels. Equalization maps an intensity through its cumulative count, subtracts the first occupied count and scales the remaining range to 0–255. Contrast stretching uses the occupied minimum and maximum. Constant contrast ranges are preserved safely. The intensity-normalized arm feeds a per-image floating-point z-score to LBP. Area interpolation produces the 128, 96 and 64 pixel square inputs.

@table preprocess

Histogram equalization led on accuracy at 13.45%, ahead of the 3 × 3 mean filter at 13.18%. Mean filtering had slightly higher macro-F1 (0.1283 versus 0.1280). Under the prespecified accuracy-first rule, the selected arm is equalization. The accuracy margin is just two VAL images, so this is a fixed-split choice. Normalization matched baseline scores, consistent with the stability of relative comparisons under positive affine intensity changes. Reducing to 64 × 64 sped extraction but lost much more accuracy.

@page 2.1. Preprocessing in image space

@figure preprocessing_examples|250|Figure 2. Before-and-after images for all preprocessing arms on the TRAIN example Sphynx_179.

Figure 2 illustrates the mechanisms behind Table 1.1. Mean and Gaussian smoothing soften edges; median smoothing suppresses local spikes. Equalization remaps intensity frequencies and increases visible separation in some regions. The smaller inputs alter spatial sampling as well as the number of valid LBP centers. Intensity normalization is displayed as an image for comparison, while its numerical input is a z-score field.

@figure ablation_val|274|Figure 3. Corrected LBP Euclidean 1-NN accuracy for the nine one-factor VAL preprocessing arms.

Figure 3 makes the selection criterion explicit. The 96 × 96 arm recovers some performance relative to 64 × 64, and Gaussian smoothing lies between baseline and the best two arms. The selected equalization arm is near baseline extraction cost. Differences in appearance in Figure 2 were used to explain the transforms, while the choice came from VAL accuracy.

@page 2.2. Preprocessing histograms

@figure preprocessing_histograms|485|Figure 4. TRAIN intensity distributions for Sphynx_179. Outlines show the 128 × 128 baseline. The orange z-score distribution uses its own units.

Histogram equalization redistributes mass across more intensity levels in this example. Smoothing changes the distribution by averaging or replacing local neighborhoods, whereas contrast stretching primarily remaps the occupied endpoints. The z-score histogram is centered and rescaled by the image statistics. Its x-axis cannot be read as 8-bit intensity. The 96 and 64 panels show changes from area resampling. These single-image plots illustrate mechanisms. Table 1.1 measures their aggregate relationship to nearest-neighbor accuracy.

@page 3. Handcrafted color and texture

## Color, 90 dimensions

The RGB photograph is area-resized to 128 × 128 and converted to HSV. For moment calculation RGB and the S and V channels are scaled by 255, and the OpenCV hue representation by 179. The six channels supply four population moments each. For standardized channel values z, the shape statistics are the third moment and the fourth moment minus three.

@eq μ = mean(x),   σ = √mean((x − μ)²),   z = (x − μ)/σ.

@eq Skewness = mean(z³),   excess kurtosis = mean(z⁴) − 3.

Constant channels are detected before reduction. The value is the mean, the standard deviation is exactly zero, and the two undefined shape statistics are encoded as zero. Three 16-bin RGB histograms and one 18-bin hue histogram supply another 66 features. Each histogram normalizes by its own count. The color statistics record global distributions and discard the layout of color regions. Hue statistics follow the specified ordinary moments of the encoded channel and therefore do not model circular wraparound.

## Rotation-invariant uniform LBP, 170 dimensions

On 128 × 128 histogram-equalized grayscale, LBP compares eight bilinearly sampled neighbors on a radius-one circle to the center [2]. The implementation uses float64 weighted differences relative to the center, treats roundoff-level equality as a tie, and excludes the outer one-pixel border. Along the circular bit string a uniform code has at most two transitions. A uniform pattern maps to its count of high bits (labels 0–8), while remaining patterns share label 9. Independent L1 histograms over the full code image and its 4 × 4 grid give (1 + 16) × 10 = 170 columns. Rotation invariance holds for the local code mapping. Grid histograms preserve coarse position and can still vary with whole-image orientation.

## Symmetric gray-level co-occurrence, 48 dimensions

Grayscale area-resized to 128 × 128 is quantized into 16 levels. Valid gray-level pairs at distances 1 and 2 and orientations 0°, 45°, 90° and 135° populate eight matrices [3]. Symmetrizing and dividing by the total yields P(i,j). The six per-offset statistics use Δ = i − j and marginal moments of P. The entropy extension is present in every evaluated final GLCM vector.

@eq Contrast = ΣPΔ²,   dissimilarity = ΣP|Δ|,   homogeneity = ΣP/(1 + Δ²).

@eq Energy = √ΣP²,   correlation = cov(i,j)/(σᵢσⱼ),   entropy = −Σ P log₂P over P > 0.

The code uses correlation 1 for a degenerate marginal product and entropy 0 for a point mass. These statistics compress spatial dependence at the selected offsets. They do not encode which portion of the image created a co-occurrence.

@page 3.1. Gradients and descriptor examples

Standard HOG uses differences along the image x and y axes, with one-sided differences at the image border [4]. Each 16 × 16 cell accumulates unsigned gradients, using magnitude and linear voting between adjacent centers in a circular 9-bin orientation histogram (0°, 20°, …, 160°). A 128 × 128 input yields 8 × 8 cells. With stride one cell, 7 × 7 overlapping blocks contain 2 × 2 cells each. L2-Hys normalization clips a unit block at 0.2, then renormalizes. The resulting length is 7 × 7 × 4 × 9 = 1,764.

Pooled HOG sums each disjoint 2 × 2 cell group into nine bins and uses one L2 normalization per group. This leaves 4 × 4 × 9 = 144 values. Pooled HOG sacrifices some spatial detail and reduces storage and distance computations. Standard HOG can exploit fine gradients when poses are comparable. The two descriptors use grayscale area-resized to 128 × 128 and share the same oriented cell votes.

@figure train_feature_examples|347|Figure 5. RGB and hue histograms, equalized global LBP and six GLCM-48 values at d=1, θ=0° for three TRAIN breeds.

Figure 5 contrasts a Sphynx, a Leonberger and a Bengal. Their hue peaks, local-pattern frequencies and co-occurrence summaries differ qualitatively. The GLCM cells include entropy in bits. Each column is a distinct summary of the same photograph, so overlapping curves or similar bars do not imply that another descriptor provides the same information. Three example images illustrate the descriptors and do not establish breed-level distributions.

@page 3.2. Local feature visualizations

@figure descriptor_overlays|460|Figure 6. Oxford TRAIN images with corrected LBP label maps, pooled HOG orientation glyphs and SIFT keypoint overlays.

Figure 6 shows complementary local cues. The LBP label maps emphasize local changes and repeated patterns on the animal and in the scene. Pooled HOG describes dominant directions at coarse spatial locations. SIFT responds strongly around face detail, fur boundaries and textured backgrounds. The figures support a plausible explanation for weak breed separation: the handcrafted and visual-word summaries can respond to nuisance detail as strongly as to breed-dependent marks. The experiments did not measure the causal contribution of background pixels.

@page 4. Frozen ViT-B/16 architecture

We use TorchVision ViT-B/16 with ViT_B_16_Weights.IMAGENET1K_V1 [5,6]. The weights transform resizes the short side to 256 pixels with bilinear interpolation, center-crops to 224 × 224, converts to float and applies ImageNet channel normalization. There is no random augmentation. The ImageNet classifier is replaced by Identity. All retained weights are frozen, the model runs in evaluation and inference mode, and the output is one 768-value CLS vector per image. No pet-specific neural head is attached. Classification uses the separate NumPy neighbor engine.

@figure vit_architecture|205|Figure 7. Frozen TorchVision ViT-B/16 from normalized image to the final CLS embedding.

Figure 7 distinguishes the patch projection from the encoder. Each nonoverlapping 16 × 16 RGB patch projects to 768 dimensions. A 14 × 14 patch grid and the CLS token produce a 197 × 768 sequence with learned positions. Twelve pre-normalized residual blocks apply self-attention with 12 heads and a GELU MLP of width 3,072. Attention uses scaled dot-product weights softmax(QKᵀ/√64), allowing the CLS representation to use information from across the image.

@table vit

Table 2.2 accounts for every learned term in the retained network. The 1,000-way linear head contains 768 × 1,000 weights and 1,000 biases. Identity adds zero parameters, leaving 85,798,656 frozen parameters and zero trainable parameters for the image encoder in this experiment.

@page 5. SIFT and bag of visual words

OpenCV SIFT [7] detects local extrema in scale space and represents each oriented keypoint using 128 gradient-histogram coordinates. The input is uint8 grayscale resized to 224 × 224 with area interpolation. At most 200 descriptors are retained per image. When OpenCV returns more than 200 candidates at equal response near the boundary, the reference selector keeps detector order among ties.

Visual words [8] are MiniBatchKMeans centers learned from a reservoir sample of 100,000 TRAIN descriptors, with seed 42, batch size 1,024 and three initializations. Centers are shared across splits. For descriptor x and centers c, assign the nearest word by squared Euclidean distance. Divide its count by the number of descriptors to give one L1-normalized histogram per image. The empty case is encoded as zeros. Vocabulary fitting consumes no VAL or TEST descriptors.

@eq a(x) = argminⱼ ‖x − cⱼ‖²,   hⱼ = count(a(x) = j) / number of descriptors.

@table sift

Table 2.3 shows the best recorded VAL setting per candidate vocabulary. The 200-word model reached 12.23% at K=15 with cosine distance and was selected over 100 and 500 words. This indicates that increasing the codebook capacity was not by itself sufficient to improve this task. The selected representation discards spatial order and pools quantized local evidence, so backgrounds and common fur textures can create similar image histograms. Semantic region knowledge and explicit spatial pooling were outside this experiment.

The restored fitted file has shape 200 × 128 and its hash and exact TRAIN histogram checks are documented in Section 8. It is the same vocabulary used to encode the saved 200-word features. The prototype 64-word pipeline is historical.

@page 6. Feature matrices and dictionary

Each row is one image and each column is one descriptor coordinate. The project saves float32 feature matrices and int64 breed labels as NumPy arrays. The comprehensive row manifests carry zero-based matrix indices, Oxford image IDs and class IDs. The maintained feature versions determine which path to read, particularly for corrected LBP and the GLCM-48 composites.

@table vectors

Table 2.4 describes the nine sets verified on all three splits. Handcrafted concatenates its five constituent blocks. ALL appends ViT and SIFT. The checks verify finite values, distinct feature names, label order and exact component equality inside the composite matrices. This provides an independent check against misaligned rows or differently ordered columns.

## JSON schema and one example

Each dictionary contains a feature-set identifier, its feature count, and an ordered list of entries. An entry includes **index**, **name**, **method**, **how_computed**, **preprocessing**, and **resolution**. Composite records preserve the source method in **source_method** and include **source_descriptor**, **source_feature_index** and **source_feature_name**. Block boundaries are half-open so a column can be traced without ambiguity. For example, the ALL entry at index 260 refers to GLCM-48 local index 0, the contrast for distance 1 and angle 0°. Its method uses a symmetric probability matrix after grayscale resizing and quantization. The mRMR rankings map selected integer indices back to these dictionaries.

@page 7. Classifiers, selection and protocol

## TRAIN-only scaling and nearest-neighbor rules

For each coordinate, use its TRAIN mean and population standard deviation. The same fit is applied to VAL and TEST. Exact TRAIN constants become zero. For selection, take the original values at the ranked indices and fit the scaler on the sliced TRAIN matrix. Euclidean 1-NN uses the label of the closest TRAIN vector. KNN gives each neighbor one vote. Exact distance ties retain TRAIN row order, and a label-vote tie is won by the nearest member of the tied labels.

@eq zⱼ = (xⱼ − μⱼ)/σⱼ,   squared Euclidean = Σⱼ(xⱼ − yⱼ)²,   cosine = 1 − (x·y)/(‖x‖‖y‖).

Cosine similarity is zero if either vector is all zero. The Euclidean implementation subtracts before squaring in float64 to avoid cancellation and uses a vectorized row reduction per query. Cosine uses normalized matrix products. The search has no Python loop over individual pairs. Implementation from scratch uses NumPy. Neighbor evaluation uses batches of 128 and one BLAS thread per the VAL lock.

## Grid and minimum-redundancy maximum-relevance

For every full set we sweep K ∈ {3, 5, 9, 15} across Euclidean and cosine using VAL accuracy, then macro-F1 and stable grid order. For mRMR we use mrmr-selection 0.2.8, with TRAIN-only ANOVA F relevance and mean absolute Pearson correlation as the redundancy penalty. This is a quotient implementation related to the mRMR principle [9].

@eq Candidate score = ANOVA F(candidate, breed) / mean selected |corr(candidate, selected)|.

Four independent rankings supply prefixes of 20, 50 and 100. For each representation the K and distance from its full-set winner remain fixed throughout the prefix sweep. VAL chooses prefix size. Accuracy is correct predictions divided by split size. Macro-F1 is the unweighted mean over the 37 per-breed F1 scores, with a zero value when the denominator is zero.

## Evaluation chronology

An earlier six-case TEST benchmark was observed. The comprehensive supplementary protocol later locked 9 1-NN cases, 9 tuned full cases and 12 mRMR prefixes using fixed TRAIN and VAL evidence before the later TEST run. The frozen configuration excludes recycling the old classifier outputs. These measurements are a supplementary comparison on an already exposed TEST set at the project level. Within the supplementary protocol, tuning was based on VAL. This report reads the saved TEST outputs without predicting again.

@page 8. Reproducibility and numerical checks

## Hardware, software and run scope

The supplementary cached-vector benchmark records Windows 11 and an Intel64 Family 6 Model 183 CPU, Python 3.14.7, NumPy 2.5.5, scikit-learn 1.9.1 and mrmr-selection 0.2.8. The frozen ViT extraction ran on a Tesla T4, batch size 16, Torch 2.14.1+cu130 and TorchVision 0.29.1+cu130. Reference extraction used Ubuntu 24.04, Python 3.12, OpenCV 5.0.0, NumPy 2.4.6, Pillow 13.0.0 and scikit-learn 1.6.1 for the SIFT check. The source records measured elapsed intervals by stage. A fixed wall-clock budget and an end-to-end timing common to all methods are unavailable.

## Numerical revisions and their evidence

An early Euclidean distance expression could swap near-ties through cancellation. The final classifier uses direct float64 differences and stable ranking. The new LBP sampler fixes unstable boundary comparisons and defines the final cache. GLCM-48 adds entropy while preserving the original five properties per offset. These changes occurred before the comprehensive benchmark. After publication, fixes for constant Color channels and constant TRAIN feature columns changed no dataset Color values and no tested published VAL decisions. The scaler comparison reproduced 102 score pairs and 75,072 VAL decisions. All 30 saved supplementary TEST score pairs were also independently recomputed from saved confusion counts and all 27 feature matrices passed integrity checks.

## Raw-image comparisons

Linux reproduced all 7,349 archived Color rows. Windows differed in 102 skewness or kurtosis cells across 101 rows. The maximum absolute error was 9.54 × 10⁻⁷. Windows and Linux agreed at the standardized pixel stage; they first diverged on float32 exponentiation. Replacing fresh Color in memory changed none of 24,288 VAL decisions across Color, Handcrafted and ALL.

Corrected LBP reproduced every final row. A separate archived baseline disagrees on 181 TRAIN and 44 VAL rows. Legacy interpolation can flip near-equality decisions, but the historical intermediate pixels and labels do not identify the exact cause of those 225 mismatches.

The restored original SIFT-200 model reproduced all 2,944 TRAIN histograms on Linux. Windows differed on 139 rows tied at the descriptor limit. A tested geometric secondary order agreed across both platforms, but it changed 144 published TRAIN histograms. The report therefore uses the reference ordering. The joblib checksum is recorded below and further artifact provenance is provided in [10,11].

@eq SIFT-200 SHA-256: a0d1b88987cd9482f6eaa7f3b454ef58632515cdc01792bac7a01126051d4680

@page 9. Full feature-set results

@table full

The frozen ViT results dominate both metrics in Table 1.2. Its tuned TEST result is 90.52% versus 81.90% for ALL, a difference of 8.61 percentage points computed from the unrounded scores. It also has a larger TEST macro-F1 (0.9037 versus 0.8152). The ranking is consistent on VAL, which makes the advantage visible before the supplementary run.

Handcrafted and SIFT-BoVW summarize low-level evidence such as color distributions, local texture, gradients or local-word counts. They can place images from different breeds near each other when they share backgrounds, edge patterns or coat textures. ViT's pretrained representation and context aggregation plausibly preserve more breed-relevant structure. ImageNet pretraining, architecture and preprocessing are bundled in this comparison. The design establishes the advantage of this frozen representation in this experiment and does not isolate how much each component contributes.

Tuned KNN improves TEST accuracy over Euclidean 1-NN for all nine feature sets. For GLCM, however, macro-F1 falls from 0.0599 to 0.0565 despite a small accuracy increase. This is consistent with a redistribution of errors across breeds. In nearest-neighbor systems, similar total accuracy can coexist with different per-class precision and recall. The full confusion atlas in Figures 12–19 exposes those differences.

## A useful baseline

A uniform random choice among 37 labels has expected accuracy 1/37, about 2.70%. The low handcrafted results still exceed that reference. Their absolute performance and the wide gap to ViT make them valuable comparison baselines with interpretable features, rather than similarly effective production substitutes.

@page 9.1. Complete validation grid

@table grid

Table 1.3a reports the 72 VAL score pairs. Cosine won for eight feature sets. It was particularly helpful for Standard HOG, Handcrafted and ALL, where dot-product orientation after normalizing away row length can reduce the influence of magnitude differences. LBP instead favored Euclidean at K=5. The magnitudes of standardized histogram changes can matter on this set, although the experiment does not establish a universal metric preference. The Color and GLCM metric gaps are small compared with the representation gap in Table 1.2.

K controls the bias of the local vote. The selected ViT point uses K=9 and SIFT uses K=15. Many weak descriptors improve as votes aggregate multiple neighbors, but changing K can dilute fine local distinctions. Figure 8 shows the complete trajectories without treating a TEST result as a tuning signal.

@page 9.2. Locked models and accuracy curves

@table winners

Table 1.3b reads the winners from the VAL lock and attaches their saved supplementary TEST pairs. Under that protocol the 1-NN baselines have no tuned parameters. Table 1.2 reports their TEST scores separately.

@figure knn_accuracy|330|Figure 8. Validation accuracy versus K for the nine full representations under both distances. Panels use individual vertical scales.

The cosine ViT curve peaks at K=9, while the LBP Euclidean curve peaks at K=5. The per-panel axes preserve these trends despite the much higher ViT accuracy.

@page 9.3. Macro-F1 across the grid

@figure knn_f1|395|Figure 9. Validation macro-F1 versus K for every full feature set and both distances. Panels use individual vertical scales.

Figure 9 checks whether accuracy trends extend across classes. The method choices still follow accuracy first and macro-F1 as the tie-breaker. For example, the two distances produce visibly different class-averaged trajectories for standard HOG. In weaker representations a small change in aggregate accuracy can reflect predictions concentrated in a small set of labels, so the table reports both metrics.

@page 9.4. mRMR and retained dimensions

@table mrmr

Table 1.4 reports all ordered-prefix comparisons. Table 1.5c gives the shared TRAIN ranking time and each prefix's prediction cost. In all four families, VAL selects k=100. Handcrafted improves from 11.26% to 13.49% TEST accuracy, consistent with eliminating redundant or unhelpful coordinates. ViT-100 retains 89.72%, a 0.79 percentage-point loss from the full ViT score. SIFT-100 declines to 8.75% from 10.08%, consistent with dispersed evidence across weak individual bins.

ALL-100 improves by 7.17 percentage points over full ALL on TEST. Mapping the indices back to their source dictionaries shows that all 100 entries come from the ViT block, in exactly the same order as the separately ranked ViT-100 prefix. The two classifiers nevertheless use different inherited K values (15 for ALL, 9 for ViT). The 89.07% versus 89.72% TEST gap therefore compares different neighborhood settings on the same selected coordinates. It is not evidence that mixed-feature fusion helped.

@page 9.5. Feature selection curves

@figure mrmr_accuracy|380|Figure 10. VAL accuracy versus mRMR prefix size for Handcrafted, ViT-B/16, SIFT-BoVW and ALL, using each full-set winner's locked neighborhood.

Figure 10 shows a steep gain from 20 to 50 dimensions for the two ViT-containing representations, followed by smaller gains from 50 to 100. The relative gain is different for handcrafted features and SIFT. The decreasing representation size reduces storage for a compact search index and can lower distance time, but selecting dimensions from an already computed embedding does not eliminate feature extraction.

@page 10. Extraction cost and working memory

@table extraction

Table 1.5a separates extraction from prediction. GLCM and LBP combine measured preprocessing and descriptor stages from decoded images. The Color and Handcrafted-2216 TRAIN entries are 32-image samples. The handcrafted measurement includes Color, and the SIFT rows time encoding from cached descriptors. ViT timings are batched per-image averages on Tesla T4 with transfer and input processing inside the measured loop. HOG hardware details are unavailable. Dashes mark an unavailable measurement of that scope. CPU peaks are process resident measures for feature-set VAL workers, and may include imports, inputs and ranking. They cannot stand in for GPU peak memory.

For the SIFT sample, grayscale preprocessing averaged 1.767 ms/image and detection plus description averaged 10.627 ms/image. The saved training time of the selected vocabulary was 1.220223 s for the 100,000-descriptor TRAIN sample. Encoding and extraction were measured separately, so a same-run combined timing remains unavailable. The supplementary process peak was 771.7 MiB. GPU peak and a same-run raw-image ALL extraction time are unavailable. Timing provenance and the complete cost CSV are part of the project evidence [10].

The storage of a float32 representation with N rows and D features scales as 4ND bytes excluding array headers and labels. Brute-force query distance work is O(ND) before ordering neighbors. These are scaling relations, separate from observed CPU and accelerator timings. A higher-D representation can be faster in a particular measured configuration when distance implementations differ, as Table 1.5b shows.

@page 10.1. KNN inference cost at each K

@table gridcost

Table 1.5b shows the cost per VAL vector for all 72 settings, with distance calculations and voting. K mostly changes the number of retained votes. The representation width and distance implementation dominate these measurements. For example, standard HOG's Euclidean values are several milliseconds per query. Its cosine settings use batched matrix products and take a fraction of that time. This reflects the implementation and execution regime, rather than a hardware-independent advantage of cosine distance.

The measurements combine compatible saved revised runs and cases recomputed during the comprehensive VAL stage. They are scoped to cached vectors and exclude raw-image loading, feature extraction and model fitting. Per-case scaling and setup for supplementary TEST are separated in Tables 1.5d and 1.5e.

@page 10.2. Selection cost

@table selectioncost

Table 1.5c charges ranking once per feature family because all prefixes use that same TRAIN ranking. The retained coordinates reduce the measured prediction cost in the wide ViT and ALL cases. The saved SIFT ranking duration is smaller, although mRMR also lowered its predictive accuracy. The times characterize the recorded protocol, including the use of archived timing for authenticated reused rankings.

The subset times describe search on selected coordinates. The embedding extraction still requires the full frozen ViT encoder. The complete saved timing export also retains setup, scaling, worker peak and source information so downstream comparisons can use the appropriate stages.

@page 10.3. Accuracy versus prediction cost

@figure val_accuracy_cost|230|Figure 11a. Accuracy versus prediction cost for all 102 audited VAL configurations, using their saved times.

Figure 11a shows the joint effects of distance implementation and representation. The preprocessing and weak full feature cases occupy the low-accuracy region across a wide time range. ViT remains the accuracy leader among the measured choices.

@figure accuracy_cost|230|Figure 11b. Supplementary TEST accuracy versus prediction cost for all 30 saved cases.

Figure 11b separates the accuracy gain from search cost. The full ViT tuned classifier gives the highest saved accuracy, while ViT-100 is a lower prediction-cost point with a modest drop in performance. Both plots time cached-vector search, while Table 1.5a describes the separate extraction stages.

@page 10.4. Supplementary TEST cost for full sets

@table testcost1

Table 1.5d separates scaling and neighbor setup from prediction across all 18 fixed full-set cases. The latter covers the 3,669 cached TEST vectors per case. Times distinguish Euclidean 1-NN from the tuned KNN distance, so the timing ratio includes algorithmic path effects as well as the number of neighbors. This distinction is especially important for high-dimensional HOG, ViT and ALL.

@page 10.5. Supplementary TEST cost for selected features

@table testcost2

Table 1.5e shows the same timing boundaries for all 12 mRMR prefixes. Across the 30 cases in Tables 1.5d and 1.5e, the sum of measured prediction intervals is 146.974 s. This excludes raw feature generation, scaling, neighbor setup, figure rendering and imports. Some costs are shared across prefixes. No new benchmark was conducted for the report.

@page 11. Discussion and conclusions

## What worked

The fixed-split results establish frozen ViT as the strongest representation for this task. Its semantic features are accessible to a simple distance-based classifier, with both accuracy and macro-F1 above 0.90 on supplementary TEST under tuned KNN. The best hand-built representation is useful as a transparent baseline, but its low absolute score and diffuse confusion patterns suggest weak breed separation. For SIFT, quantization and loss of location can erase spatial information that distinguishes a face, ear shape or coat markings. For HOG and LBP, pooling and coarse spatial cells trade robustness for fine detail.

Full ALL concatenation gives every standardized coordinate a role in defining distance. Per-coordinate scaling does not balance the descriptors as groups or decorrelate their coordinates. Large weak or redundant blocks can affect the neighbor geometry enough to reduce performance relative to ViT alone. The ALL ranking selected only ViT coordinates, supporting that interpretation in this experiment. We did not test group weighting, learned fusion or compare controlled background masking.

## Confusion patterns

The atlas in Appendix A normalizes each true-class row to make breed-level mistakes readable. In the full ViT tuned case, 68 of 100 Bengal examples are correct and 27 are classified as Egyptian Mau (Figure 16). Under full ALL tuned KNN, only 34 of 100 Bengals are correct and 39 map to Egyptian Mau (Figure 18). The shared off-diagonal error illustrates that the global gain from frozen features does not remove confusion between visually similar breeds. The low handcrafted and SIFT diagonal density in Figures 14 and 17 is consistent with their substantially lower macro-F1.

## Limitations and conclusion

The performance estimates describe one official dataset and one fixed VAL split. No uncertainty estimates across seeds were recorded. Pretraining overlap with Oxford data was not audited. The supplementary TEST data were previously exposed at the project level, which limits the interpretation as a first untouched generalization estimate. The cost evidence mixes scoped, documented stages across hardware. Exact historical LBP baseline extraction and exact Windows native SIFT histograms remain limited, with references and full diagnostic scope in Section 8.

For this fixed benchmark, frozen ViT-B/16 with cosine KNN at K=9 gives the strongest result. If cached-vector search cost or storage matters, the selected ViT prefix offers a measured tradeoff. The evidence favors testing every component of a proposed concatenation on VAL, since adding many coordinates can weaken neighbor geometry.

@page 12. Individual contributions

The team proposes the following individual attributions for confirmation by all members.

@contributions

## Shared responsibilities

The team shares responsibility for dataset preparation and split verification, end-to-end system integration, testing and debugging, experimental review and result validation, and technical documentation and final report preparation.

@page References

[1] O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar. “Cats and Dogs.” IEEE Conference on Computer Vision and Pattern Recognition, 2012. Oxford-IIIT Pet dataset and annotations, University of Oxford Visual Geometry Group.

[2] T. Ojala, M. Pietikäinen and T. Mäenpää. “Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns.” IEEE Transactions on Pattern Analysis and Machine Intelligence, 24(7), 971–987, 2002. doi:10.1109/TPAMI.2002.1017623.

[3] R. M. Haralick, K. Shanmugam and I. Dinstein. “Textural Features for Image Classification.” IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610–621, 1973. doi:10.1109/TSMC.1973.4309314.

[4] N. Dalal and B. Triggs. “Histograms of Oriented Gradients for Human Detection.” IEEE Conference on Computer Vision and Pattern Recognition, 2005. doi:10.1109/CVPR.2005.177.

[5] A. Dosovitskiy et al. “An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale.” International Conference on Learning Representations, 2021. arXiv:2010.11929.

[6] PyTorch and TorchVision contributors. “vit_b_16.” TorchVision 0.29 documentation. Model structure and IMAGENET1K_V1 transform. docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html.

[7] D. G. Lowe. “Distinctive Image Features from Scale-Invariant Keypoints.” International Journal of Computer Vision, 60, 91–110, 2004. doi:10.1023/B:VISI.0000029664.99615.94.

[8] J. Sivic and A. Zisserman. “Video Google: A Text Retrieval Approach to Object Matching in Videos.” IEEE International Conference on Computer Vision, 1470–1477, 2003.

[9] H. Peng, F. Long and C. Ding. “Feature Selection Based on Mutual Information Criteria of Max-Dependency, Max-Relevance, and Min-Redundancy.” IEEE Transactions on Pattern Analysis and Machine Intelligence, 27(8), 1226–1238, 2005. doi:10.1109/TPAMI.2005.159.

[10] CSE480 project team. Milestone 1 comprehensive validation lock, supplementary execution manifest, saved confusion counts and submission-evidence CSVs, 2026. Repository paths: results/milestone1_comprehensive_v3 and results/milestone1_supplementary_test_v3.

[11] CSE480 project team. Final independent technical review, experiment revision log, team handover audit and image-cache audit evidence, 2026. Repository paths: docs/ and docs/milestone1_handover_evidence/.

@page Appendix A. Confusion matrix key

The underlying matrices contain integer counts. Every case uses the same 37 × 37 order. Figures 12–19 divide each row by its true-class support and use a common 0–100% square-root color scale to make smaller off-diagonal fractions visible. Tick marks label every sixth row and column. Table A.1 resolves class IDs for every panel. Parenthetical values in the panel titles are overall TEST accuracies. Sections 9 and 11 interpret the overall metrics and selected error patterns.

@table classkey

The shared lookup preserves original annotation order across all panels. The rows have comparable support (88–100 images per class), and row-normalized plots expose error proportions while Table 1.2 and Table 1.4 retain the absolute aggregate scores.

@page Appendix A.1. Color and LBP

@figure confusion_1|510|Figure 12. Saved supplementary TEST confusion matrices for Color and corrected LBP, with Euclidean 1-NN and VAL-tuned KNN.

Diagonal concentration is generally low. LBP separates more of the classes than Color in these fixed settings, but coarse local-pattern frequencies remain weak evidence for fine-grained breed labels.

@page Appendix A.2. GLCM and standard HOG

@figure confusion_2|510|Figure 13. Saved supplementary TEST confusion matrices for GLCM-48 and standard HOG.

Standard HOG benefits more visibly from tuning than GLCM. Some columns remain brighter away from the diagonal, which indicates that different true breeds are assigned the same predicted breed.

@page Appendix A.3. Pooled HOG and Handcrafted

@figure confusion_3|510|Figure 14. Saved supplementary TEST confusion matrices for pooled HOG and the 2,216-dimensional Handcrafted set.

The coarse gradient pooling provides a small feature vector, while the concatenated handcrafted variant achieves the higher tuned accuracy in Table 1.2. Dense off-diagonal structure remains in both.

@page Appendix A.4. Handcrafted mRMR and ViT 1-NN

@figure confusion_4|510|Figure 15. Saved supplementary TEST confusion matrices for the three Handcrafted mRMR prefixes and frozen ViT Euclidean 1-NN.

The rising accuracy across Handcrafted prefixes is visible in their diagonals. The much stronger ViT 1-NN diagonal shows that the large separation between methods exists even without tuning the neighbor rule.

@page Appendix A.5. ViT tuned and selected dimensions

@figure confusion_5|510|Figure 16. Saved supplementary TEST confusion matrices for tuned frozen ViT and its three mRMR prefixes.

The 20-coordinate subset displays more off-diagonal errors than the full ViT vector. The 100-coordinate subset recovers much of the diagonal concentration. The full-vector Bengal-to-Egyptian-Mau error discussed in Section 11 lies at true class 5 and predicted class 11.

@page Appendix A.6. SIFT full and smaller prefixes

@figure confusion_6|510|Figure 17. Saved supplementary TEST confusion matrices for SIFT-BoVW-200 full 1-NN, full tuned KNN and its 20- and 50-coordinate prefixes.

Most rows have scattered off-diagonal predictions. The full histogram retains more local-word evidence and outperforms these smaller prefixes. A row-wise color scale lets the reader compare that spread across breeds.

@page Appendix A.7. SIFT-100 and ALL full features

@figure confusion_7|510|Figure 18. Saved supplementary TEST confusion matrices for SIFT mRMR-100, the two full ALL classifiers and ALL mRMR-20.

Tuning ALL improves its diagonal compared with Euclidean 1-NN. Its remaining large errors on some breeds are consistent with full ALL's lower macro-F1 relative to ViT. The first selected ALL prefix already consists of ViT coordinates.

@page Appendix A.8. Larger ALL prefixes

@figure confusion_8|510|Figure 19. Saved supplementary TEST confusion matrices for the 50- and 100-coordinate ALL prefixes.

These prefixes improve diagonal concentration relative to full ALL. The improvement matches the trend in Table 1.4. The selected 100 coordinates agree with the ViT ranking, and the ALL-derived K=15 remains fixed throughout the sweep.
