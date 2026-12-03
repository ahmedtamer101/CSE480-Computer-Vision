# Milestone 1 handover evidence

## Color and LBP

The [full image audit](image-cache-audit.json) records every differing Color cell by split, zero-based matrix index, Oxford image ID, dictionary column, archived and regenerated values, and absolute and relative error. Relative error uses the magnitude of the archived value. This run used Windows, NumPy 2.5.5, OpenCV 5.1.0 and Pillow 13.0.0. A second run with NumPy 2.4.6 and OpenCV 5.0.0 found the same differing cells. [Second environment](color-windows-reference-versions.json)

| Split | Images | Different Color rows | Different cells | Maximum absolute error | Maximum relative error | Corrected LBP exact |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN | 2,944 | 37 | 37 | 4.76837158e-7 | 3.17177375e-6 | 2,944 |
| VAL | 736 | 12 | 12 | 4.76837158e-7 | 4.89074803e-7 | 736 |
| TEST | 3,669 | 52 | 53 | 9.53674316e-7 | 2.22952018e-6 | 3,669 |

All 102 Color cell differences are skewness or excess kurtosis. The archived and current extractors emitted the same values on every decoded image. Pillow and OpenCV decoded identical RGB for all rows, and disabling OpenCV optimizations recovered zero mismatches. Means, standard deviations and histograms all agreed with the cache. The evidence localizes the differences to float32 higher moments. In a controlled arithmetic probe on the 102 affected cells, replacing exponentiation with explicit multiplication reproduced 40 cached cells, and using float64 exponentiation with a cast to float32 before reduction reproduced 14. The exact historical NumPy implementation or math kernel remains unidentified.

The affected zero-based columns are `2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23`. TEST index 1796 (`keeshond_22`) accounts for two differing cells.

**Ubuntu 24.04 reproduced all 7,349 Color rows bit for bit** with NumPy 2.4.6, OpenCV 5.0.0 and Pillow 13.0.0. Windows with those same version numbers retained the 101 residual rows. A cross-build trace of the 102 affected cells located the first divergence. The normalized channel, mean, standard deviation and complete standardized pixel array were bit-identical in all 102 cases. NumPy's float32 elementwise `z ** 3` or `z ** 4` differed in all 102 cases before reduction. The Linux moments matched every archived value. This isolates the difference to platform arithmetic in float32 exponentiation. [Linux Color comparison](color-linux.json) · [Cross-build stage trace](color-stage-comparison.json)

To test scientific impact, the audit substituted freshly extracted Color in memory into Color (90), handcrafted (2,216), and ALL (3,184). It preserved the other blocks and refitted each scaler solely on the corresponding TRAIN values. The same 24,288 VAL decisions were produced across 33 cases, including the locked handcrafted and ALL mRMR subsets. Every cached Color value remains authoritative for the published benchmark.

Histogram equalization followed by corrected RIU2 LBP reproduced 7,349/7,349 final LBP rows. The comprehensive verifier checked the corrected LBP slices in both composite matrices on all splits. A fresh read-only run of the legacy diagnostic confirmed 181 TRAIN and 44 VAL mismatches, with maximum component errors of 0.0020161420 and 0.0020161308. The experiments rule out the tested JPEG decoder, grayscale conversion, and OpenCV optimization variants as explanations for those 225 rows. Legacy bilinear interpolation can flip near-equal comparisons, and the historical intermediate pixels and bit labels needed to locate the original trigger are unavailable. The archived cache remains available for its original benchmark. [Legacy LBP diagnostic](../../results/milestone1_lbp_reproducibility_v3.json)

## SIFT cutoff

The [Windows SIFT probe](sift-windows-cutoff.json) contains the build and mismatch records. OpenCV 5.0.0 on Windows returned more than 200 candidates because of equal responses at the cutoff on 286 TRAIN images. The production stable sort preserves detector order among equal responses. Of the 139 unmatched histograms, all were consistent with an alternative selection among the tied candidates. All candidate descriptors in those rows agreed between scikit-learn and independent float64 Euclidean word assignment. The smallest count change in a 200-descriptor row is 1/200. The first mismatch, `leonberger_164`, contains two orientations at the same subpixel coordinate and response, one predicting word 26 and the other word 43.

Both environments used OpenCV 5.0.0 with the same reported CPU dispatch levels. The Windows wheel was built with MSVC 19.44 and the Linux wheel with GCC 14.2.1. The archived native Linux path matched 2,944/2,944 histograms. A stable secondary sort by exact subpixel position, octave, scale and orientation produced **identical histogram bytes across both platforms for all 2,944 rows** despite different ordered-descriptor byte digests. It matched only 2,800/2,944 archived histograms. Adopting it would change 144 authoritative TRAIN rows and require a separately versioned representation with new feature caches and VAL validation. The production extractor retains its original selection order. [Linux build and hash evidence](sift-linux-cutoff.json)
