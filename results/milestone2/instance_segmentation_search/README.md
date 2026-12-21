# Instance segmentation search results (VAL only)

Source summary folder: `summary-fb8d6dd9971a425bac1664387356131e`, copied byte-for-byte from the Google Drive download `summary-fb8d6dd9971a425bac1664387356131e-20261221T234826Z-1-001.zip` (`experiments/instance_segmentation/summaries/` on Drive). No checkpoints or weights are included. TEST was not used: every TEST field is empty or null.

`completion.json` is the seal of the source folder. All 8 files it lists matched their recorded size and SHA-256, and the folder held no other file.

## Files

| File | Bytes | SHA-256 | Content |
|---|---|---|---|
| `chosen_ap_per_iou_threshold.png` | 68441 | `2001e437d90a0cb4f07a54352517f64c2fda9bc6a55ea9cd12c62ed46ce0ddb5` | Figure: VAL box and mask AP at each IoU threshold, chosen trial. |
| `chosen_coco_metrics.json` | 3154 | `d7afa0b027739f43fdd557b6a97330b35dcb4ae9142f5bbb608255190980ed5d` | Full pycocotools VAL results of the chosen trial (best epoch and its replay). |
| `chosen_setting.json` | 1300 | `30d16df6fecf6f2e6ff0c0a0117cebcb275dead20ea62013b3cafdc296477182` | The chosen setting and its hashes (`choice` is `final`). |
| `chosen_val_examples.png` | 3198090 | `fa8431a939fb788f0970921effa0273c0aef2eca79b87911c7b3ef7e6e601f01` | Figure: fixed VAL examples, prediction next to ground truth. |
| `completion.json` | 1336 | `021469a0558a5527ccb635491bbb52030568ff7f6228a15ce67f91e5a08bb62e` | Seal: size and SHA-256 of the other 8 files, plan SHA-256. |
| `instance_trials.csv` | 2246 | `9c7acd3dd9da45d1edad07e6a8669c0e17e8dc32a3d1e786590d4b2c1fdf0c02` | All 3 trials with settings, results, costs and hashes. |
| `table_2_3.csv` | 901 | `5bd21e2419160948d581ff8e1a7aec43275211d5ba434a34c8dc3eb77730e938` | Rows for the course's Table 2.3 (TEST columns empty). |
| `training_curves.png` | 357587 | `2051f8ccad17acd86b026d4d03ffa33b9a3e33e7a5a743a37d73310cde2c012f` | Figure: TRAIN and VAL curves of all 3 trials. |
| `val_ap_bars.png` | 42876 | `5df1b75de9cb184e671d445f8cd9307727e97275bfed95df90225c7e766f04bd` | Figure: VAL AP bars of all 3 trials. |

## The three trials

Read from `instance_trials.csv`, rounded to 4 decimals. Plan SHA-256 (from `completion.json`): `a9a52be70ec35555ebf4f0f879270822e82a3aedba0d5f261fa8231568e9fd32`. All 3 trials completed; 0 failed, 0 incomplete, 0 missing.

| Rank | Trial | Learning rate | Status | Best epoch | Epochs run | VAL mask AP | VAL mask AP50 | VAL box AP | VAL box AP50 | Completion SHA-256 (start) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `maskrcnn-lr2p5e-3` (chosen) | 0.0025 | completed | 10 | 10 | 0.7765 | 0.9897 | 0.8411 | 0.9898 | `a10ebfdefa2ed8de` |
| 2 | `maskrcnn-lr1e-2` | 0.01 | completed | 10 | 10 | 0.7730 | 0.9896 | 0.8350 | 0.9992 | `dbefd6f7d90713d9` |
| 3 | `maskrcnn-lr5e-3` | 0.005 | completed | 10 | 10 | 0.7730 | 0.9899 | 0.8378 | 0.9900 | `4800d63ad0ff4d95` |

The mask AP of ranks 2 and 3 is equal at 4 decimals; the exact values are 0.7729609295 (`maskrcnn-lr1e-2`) and 0.7729515864 (`maskrcnn-lr5e-3`), a difference of 0.0000093.

TEST was not used. The TEST columns of `table_2_3.csv` and the TEST fields of `chosen_setting.json` are empty or null ("filled once at final evaluation").
