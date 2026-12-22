# Report figures and tables (no TEST data)

Built by `src/milestone2/report_assets.py` and `src/milestone2/report_diagrams.py` from saved VAL and TRAIN
records only. Command (WSL, CPU, no network), from the repository root:

```bash
PYTHONPATH=src:/usr/lib/python3/dist-packages MPLBACKEND=Agg python -B -m milestone2.report_assets
```

TEST columns stay empty here; TEST is evaluated once, at the final gate.

## Files

| File | Bytes | SHA-256 | Content |
|---|---|---|---|
| `accuracy_vs_cost.csv` | 68297 | `b99013718f89a8ca29da2b7af321ac0d6699fe9a21e1c5bb05742c81a9112077` | Plotted values with cost scopes and hardware; omissions as rows of type `omitted`. |
| `accuracy_vs_cost.png` | 252803 | `30973c743011f475a73634db2d9777db55bbe345fd9c29f870556a566433552c` | Figure: VAL accuracy against trainable parameters, training time and inference time. |
| `accuracy_vs_cost.svg` | 122722 | `0a59dada805ba6f021e7f3b9c94c32293180acf188d5861a7156c3adfdd886c1` | Same figure, vector. |
| `architecture_efficientnet_b0.png` | 234832 | `de816680d52db3a1d703713b23868360ae708be279e669476874455c4de94808` | Block diagram: EfficientNet-B0 classifier (convolutional, our choice). |
| `architecture_efficientnet_b0.svg` | 103409 | `09e2f8fde09c662190f324c26b577b8d399e15acf8a006e9cdfee72e1f678415` | Same diagram, vector. |
| `architecture_m1_vit_extractor.png` | 209798 | `21264b397b1f123be42b19f0ff297cd20f800d17d2b892522b3d14f3e6f0ba1f` | Block diagram: Milestone 1: frozen ViT-B/16 feature extractor + K-NN. |
| `architecture_m1_vit_extractor.svg` | 98443 | `17e5e22ad7b11d6e6c2f1deda5f6f7ff683c6be5db90fb7a0b0896d83c7da8eb` | Same diagram, vector. |
| `architecture_maskrcnn_resnet50_fpn.png` | 343557 | `c464ec928a106315762a077c375113a066ad84cf60f744b0e510904bc7305437` | Block diagram: Mask R-CNN with a ResNet-50 FPN backbone. |
| `architecture_maskrcnn_resnet50_fpn.svg` | 137262 | `da196461339046dd491ff7de16bddd71e893bd67f0249c3452ddc46a21830246` | Same diagram, vector. |
| `architecture_resnet50.png` | 195461 | `06a0ba63ccb0fd386d13c81e2cdbae6eb3827f9890c46ec76b5aa52f9c0dfb1a` | Block diagram: ResNet-50 classifier (convolutional). |
| `architecture_resnet50.svg` | 88494 | `bf585e3328ac57db73643886454dcb62a3978ed3c5c0dce5c7382fb8bc7671c0` | Same diagram, vector. |
| `architecture_summary.csv` | 3125 | `81bbcbafafe2422beb74c144aa20f51042c2047385ec3d809ba09e79dbf4c725` | Input, output, parameter counts and pretrained, frozen, fine-tuned and new parts. |
| `architecture_unet_resnet34.png` | 336702 | `71f4ea0a03936225c5ed029a7b483ad39459fefa4587c9f1502a1c4f22a5f6f9` | Block diagram: U-Net with a ResNet-34 encoder (semantic segmentation). |
| `architecture_unet_resnet34.svg` | 126818 | `ca2c730c4ba50b6acf95dfa775477d3099c548fb43710fa35e0e93372daf20c1` | Same diagram, vector. |
| `architecture_vit_b16.png` | 216039 | `27185e2d1931acd4d6fe1dd15ec1eeb78ca5ff27bbee7b0c25ce6d80ddc3db3c` | Block diagram: ViT-B/16 classifier (transformer). |
| `architecture_vit_b16.svg` | 94941 | `b66bbccea6d3feef9d8d881a106308cf1a86a16779f50b23b45608e9bfd61590` | Same diagram, vector. |
| `architecture_vit_b16_tuned.png` | 225564 | `085dd2e1042e9c67708ee0b16995fc34f67dc940570930d1290b94a9f29e5b25` | Block diagram: ViT-B/16 tuned setting (search-13, 4 unfrozen blocks). |
| `architecture_vit_b16_tuned.svg` | 100103 | `07915cf4d5075e1c5f2eb291eab63a699aa2e61c978f5dcb4a5f515bbc4eba07` | Same diagram, vector. |
| `table_2_1_knn_cost_note.md` | 3033 | `bfdb5097af41c9941ac52373b0c21a3d3f3cc1f65e1b87a82bf0f17e48aeb3e0` | The same row as a table, with the timing-scope caveat. |
| `table_2_1_knn_cost_row.csv` | 2528 | `49e77bf39b26142da0eaad499115d6e45efa290eaabcbbe3fc80426329db3fc7` | Cost row of the Milestone 1 K-NN for Table 2.1, with scope, hardware, source. |

## Notes

- Parameter counts come from the instantiated architectures (`weights=None`); colours (frozen, fine-tuned, new) come
  from `requires_grad`. They equal the counts recorded in the training results.
- Training and validation curves: every trained model already has one in `results/milestone2/` (six
  `classification/<trial>/learning_curves.png`, `classification_search/chosen_trial_curves.png` and
  `all_trials_val_accuracy.png`, `semantic_segmentation_search/training_curves.png`,
  `instance_segmentation_search/training_curves.png`). None was added. The per-epoch histories of the 19 other search
  trials, the U-Net and Mask R-CNN are not stored in the repository, so no further curve can be drawn from them.
- `accuracy_vs_cost.csv` lists every plotted value and, as rows of type `omitted`, what was left out and why.
