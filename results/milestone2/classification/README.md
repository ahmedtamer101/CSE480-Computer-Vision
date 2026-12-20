# Phase 4 classification results (VAL only)

Copied unchanged from `results/milestone2/CSE480_M2_Phase4_Colab_Evidence.zip` (not modified).
Its SHA-256 is in `EVIDENCE_ZIP_SHA256.txt`.

Not exported: `.pt` weight files (not in the ZIP; they are on Drive), per-epoch `epoch-*` folders
(the final `history.json` already holds every epoch) and `attempt-*.json` runtime logs.

| File | SHA-256 | Source path inside the ZIP | Checked against |
|---|---|---|---|
| `comparison/comparison.csv` | `471261c890c391921def4192cdeb3e8a82db7610f1aee6032654d177522a6330` | `comparisons/comparison-4adf175205994e43b09e0f25a830abc1/comparison.csv` | comparison seal |
| `comparison/comparison.json` | `cca9064b151efa47cff442a5c7efff68c24c152cfd03cd7ab8aa48deb2657268` | `comparisons/comparison-4adf175205994e43b09e0f25a830abc1/comparison.json` | comparison seal |
| `comparison/completion.json` | `41f4abdccdddb38f36e3f4be54e328504ae1182d43946bbb9b03127472048763` | `comparisons/comparison-4adf175205994e43b09e0f25a830abc1/completion.json` | no seal in ZIP |
| `efficientnet-b0-lr1e-4/completion.json` | `8a411ce16fe4c7320ed3bfe7ea1e0095a78ea23a1c78b1f068c291e6f2d1f03f` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/completion.json` | comparison.csv completion_sha256 |
| `efficientnet-b0-lr1e-4/confusion_matrix.json` | `33c21525b346833a2f980a983d6d5d282058635b5302083c9184a79b8b82e523` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/confusion_matrix.json` | result seal |
| `efficientnet-b0-lr1e-4/confusion_matrix.png` | `5def191a0ff212b961f7faba757cd2da55cae82727b2683569f4fcec4c9ef323` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/confusion_matrix.png` | result seal |
| `efficientnet-b0-lr1e-4/history.json` | `0b563e75334f1ceb68617cd7eb6097cbbab50924200ccc77df3de585d1cfd22b` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/history.json` | result seal |
| `efficientnet-b0-lr1e-4/learning_curves.png` | `79ace709689d4b49bbd98ea87fc55b883ef89f95bebb521690309ff074fd92c0` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/learning_curves.png` | result seal |
| `efficientnet-b0-lr1e-4/per_class.csv` | `b1d585c2b234a51722ac99a6eca83ee2424e625e8d5d310b0fede2035a446b1d` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/per_class.csv` | result seal |
| `efficientnet-b0-lr1e-4/result.json` | `b4d9b31d650e70be4a3a0f3b11cba69989c4a3b6b11f9275bac82b9c8fd2f4d4` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/result.json` | result seal |
| `efficientnet-b0-lr1e-4/val_examples.png` | `ca71beb7406a168f19d52463f96e42e653753a9c4d86e2156e29f770a3f0cf9c` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/val_examples.png` | result seal |
| `efficientnet-b0-lr1e-4/val_predictions.csv` | `3afc19c9726d7c33ec4159fcba744946f353af21dbd1fe954b0b20009e06feb7` | `efficientnet-b0-lr1e-4/result-51d6f72f29b142358c248ed525290b43/val_predictions.csv` | result seal |
| `efficientnet-b0-lr1e-4/run.json` | `989dc5c17c6cc360134eefc1e43d4085ca92ac87a39902051c14f7f821774c06` | `efficientnet-b0-lr1e-4/run.json` | no seal in ZIP |
| `efficientnet-b0-lr3e-4/completion.json` | `ecfd9e0fac3b6e44ec25b543cb53f12949ce650722c8c76797497d79fb50eae4` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/completion.json` | comparison.csv completion_sha256 |
| `efficientnet-b0-lr3e-4/confusion_matrix.json` | `6f2d1157dbd1f9b4bdfebfb7fa60e82756a10b3e97eca312bf6a7027031d821f` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/confusion_matrix.json` | result seal |
| `efficientnet-b0-lr3e-4/confusion_matrix.png` | `f4753f581939324cd847c85f7101634213fed616fa2342d11e354cc557b9c3ed` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/confusion_matrix.png` | result seal |
| `efficientnet-b0-lr3e-4/history.json` | `5dcb0409a99a9b6d646ad214e1c10f96bdd95a52721b71b7a341647a5ddcfac8` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/history.json` | result seal |
| `efficientnet-b0-lr3e-4/learning_curves.png` | `403febb9ea4a70608d673dd8c96a53a9ab258e66034414bb6ba3b8307228e6d7` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/learning_curves.png` | result seal |
| `efficientnet-b0-lr3e-4/per_class.csv` | `e1227995b0ce1141b0e8a59c51570cfbd4b1c945534ec3813898faf85ede94d4` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/per_class.csv` | result seal |
| `efficientnet-b0-lr3e-4/result.json` | `41890c8088e0388f99b588234b2c76486212525fb8646a440e1b55a94f57c639` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/result.json` | result seal |
| `efficientnet-b0-lr3e-4/val_examples.png` | `108839bbe333ce1e050f647eeabb078776927bba1b3d02132e6a2f81838ebb11` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/val_examples.png` | result seal |
| `efficientnet-b0-lr3e-4/val_predictions.csv` | `ba7520383848371b0f3317750c745865cd0bd47e003c7be2d55e63c366d7b348` | `efficientnet-b0-lr3e-4/result-2bffc0f3a406401396a31b5a836a057b/val_predictions.csv` | result seal |
| `efficientnet-b0-lr3e-4/run.json` | `61f1d06abbc551fba5d5cdaae24fa300c60b8196b7de47ff8c3da4369037b148` | `efficientnet-b0-lr3e-4/run.json` | no seal in ZIP |
| `resnet50-lr1e-4/completion.json` | `462d299fa5abae1c5bf9083bf202fa192693ed1c36b01278a8b2404cab71e99a` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/completion.json` | comparison.csv completion_sha256 |
| `resnet50-lr1e-4/confusion_matrix.json` | `fcc1aeb3f64d55aa6a904def22e43312eaf88acda8c7a6455976ce4045fc7cfd` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/confusion_matrix.json` | result seal |
| `resnet50-lr1e-4/confusion_matrix.png` | `f4569039abd47fa69bfa16d3e785380024ec0c66c3ea1da871b1dcacdffc477f` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/confusion_matrix.png` | result seal |
| `resnet50-lr1e-4/history.json` | `ca622a061eaad033a467f1db1f76188927cd823aff5df9f54e0c1089003ea84e` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/history.json` | result seal |
| `resnet50-lr1e-4/learning_curves.png` | `3b10ceac99e65317d6e2ad2c82369cce0bed267d3508e9f491d1b17b647054ac` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/learning_curves.png` | result seal |
| `resnet50-lr1e-4/per_class.csv` | `2778f8084af5cd2df694f03536562d35b8e33289c2701728caa52e3e58e85fed` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/per_class.csv` | result seal |
| `resnet50-lr1e-4/result.json` | `44215fcb4a7c90b8a55385442e0fee7fbb0ba57331970d3692c2e3f40d922f91` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/result.json` | result seal |
| `resnet50-lr1e-4/val_examples.png` | `71b6d7a7771325db1ae135807932d0480430d322c3b0272c895a573682c2fed1` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/val_examples.png` | result seal |
| `resnet50-lr1e-4/val_predictions.csv` | `5c20868c781003d7cd3dfa89ae04b7ffa7858ad9031987088786c9632e47681e` | `resnet50-lr1e-4/result-92b47e9ad31f4076b4b4c925eaea8a40/val_predictions.csv` | result seal |
| `resnet50-lr1e-4/run.json` | `7385a4870a574321e72b4e2932d9ea6ccf205458c96188cf44276b8509cc01a4` | `resnet50-lr1e-4/run.json` | no seal in ZIP |
| `resnet50-lr3e-4/completion.json` | `87c0d0574fdff5a5108b1390db3bf45d18dd9a329bf950d4452c231e52aa95cf` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/completion.json` | comparison.csv completion_sha256 |
| `resnet50-lr3e-4/confusion_matrix.json` | `5c009f28c848cdc4f877c075e27c1539bfdc2f39a772fbcf8a8879b0d23a7e5b` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/confusion_matrix.json` | result seal |
| `resnet50-lr3e-4/confusion_matrix.png` | `4cf94e84f2270d6f47cd8d48c8e4f498a48f219ccf481578eca382b40b24f190` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/confusion_matrix.png` | result seal |
| `resnet50-lr3e-4/history.json` | `be21e0ab77f92372dfc0bbb9e5e6eec128092d99f8e73931829eaa47e5a69cb0` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/history.json` | result seal |
| `resnet50-lr3e-4/learning_curves.png` | `e9b3d579a57a3c37a112fdc35a4d0ac02d57ceb1249b60d737cdc3edc4bdaf10` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/learning_curves.png` | result seal |
| `resnet50-lr3e-4/per_class.csv` | `7580eeb99ced6d7ec2e208ef67f0f085617ed0fa07e80cc058e4840d53375255` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/per_class.csv` | result seal |
| `resnet50-lr3e-4/result.json` | `c11b66780a8e3ca51591185f7863ad9a30ebff121d13e98021621c703a79f0fb` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/result.json` | result seal |
| `resnet50-lr3e-4/val_examples.png` | `bd0606352c078277d1c021c5edb60d2f43158d6584b0134dc871f80c0520f513` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/val_examples.png` | result seal |
| `resnet50-lr3e-4/val_predictions.csv` | `90f7c3d4144fc833f5008aef8918355b999df9c0f6dafd39c95bdee690b9e93e` | `resnet50-lr3e-4/result-ee3d857f66b4427a9b8acca3e5afc64e/val_predictions.csv` | result seal |
| `resnet50-lr3e-4/run.json` | `2a7bd5d03ed20e94d99840f9d2185dca567efede6d05866544c982fa8de3e770` | `resnet50-lr3e-4/run.json` | no seal in ZIP |
| `vit-b16-lr1e-4/completion.json` | `a3428d5491db62fd70e6416bea130ddc739d3f64f47f6e1c31a577e22f7248a8` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/completion.json` | comparison.csv completion_sha256 |
| `vit-b16-lr1e-4/confusion_matrix.json` | `bb2dce9b78b833cda9ddb7ccea23ce765e847ff328d449e422bdb8ed6ae62e74` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/confusion_matrix.json` | result seal |
| `vit-b16-lr1e-4/confusion_matrix.png` | `5ba0cc2dc60e10f30943705a57686113bb438e8dedb2a88de232ccbdf488fceb` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/confusion_matrix.png` | result seal |
| `vit-b16-lr1e-4/history.json` | `4555d2b078b048da05f1c9c72fe29a9192179a1eb734696521e3f2dfc5e8c1fb` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/history.json` | result seal |
| `vit-b16-lr1e-4/learning_curves.png` | `769eed407fbee8a09393c228dc4e6ffa08cb22a4c0c3dd4cda009db5fd9070ef` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/learning_curves.png` | result seal |
| `vit-b16-lr1e-4/per_class.csv` | `05ce6499b4cb04cdc4284661bb0d76f841879a382b74c139161aa0d68ad02093` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/per_class.csv` | result seal |
| `vit-b16-lr1e-4/result.json` | `27da1bde60ceec1f446355e057572e56d1f6f4fc46d978db6138ec2d377b8568` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/result.json` | result seal |
| `vit-b16-lr1e-4/val_examples.png` | `593f297cca062623124aade74504c76d33838a07f90c1b01e8cc8ed8c4af126c` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/val_examples.png` | result seal |
| `vit-b16-lr1e-4/val_predictions.csv` | `ac6c62213be6b0d3216f550a1a054e2ad614ca350bb3948b751d14847e8280be` | `vit-b16-lr1e-4/result-a9dc11f33a03466fab3eb0cc4c52fd14/val_predictions.csv` | result seal |
| `vit-b16-lr1e-4/run.json` | `93272c65017908233cdaa8d2104f7cd7a1f3e624628b42921537122a8e002d21` | `vit-b16-lr1e-4/run.json` | no seal in ZIP |
| `vit-b16-lr3e-4/completion.json` | `cdcbbc782b7bc13280dfee6b4b2625a4fc8c1a19fa437f6aa0ab7ab198c13158` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/completion.json` | comparison.csv completion_sha256 |
| `vit-b16-lr3e-4/confusion_matrix.json` | `27038c60361d808797febeddeba83fcdfb5fbbe1c472cb400793dc148fcc5644` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/confusion_matrix.json` | result seal |
| `vit-b16-lr3e-4/confusion_matrix.png` | `af9d57da742b6a21cbdcdfba31fc4559c8f5568293a5accb324296584d45a374` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/confusion_matrix.png` | result seal |
| `vit-b16-lr3e-4/history.json` | `841f60efb76feb1ebc134cf03a666122327b79766e6d7df5a5f57910dcb4517a` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/history.json` | result seal |
| `vit-b16-lr3e-4/learning_curves.png` | `e07a08f97c5dc9690eaf3ee054c69f34b9a54fc5a40d609c05ec620e424df90f` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/learning_curves.png` | result seal |
| `vit-b16-lr3e-4/per_class.csv` | `baf55fea91886a4579f3847b927c4824b4582882aac728e33e46e271732b43f7` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/per_class.csv` | result seal |
| `vit-b16-lr3e-4/result.json` | `d158ffc82a0239197311175affa79e183cf0b86d5f2dc7b594dd9b9dcc54fc8f` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/result.json` | result seal |
| `vit-b16-lr3e-4/val_examples.png` | `d210530eb5d10bb1c1e9d0ef404d914ab0cec0b39bdddf84272ccf08550bbcae` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/val_examples.png` | result seal |
| `vit-b16-lr3e-4/val_predictions.csv` | `8273e9c9894b8b2e5b6c5ff531735f304c7fff2cf42e35c50aff0e2284b27440` | `vit-b16-lr3e-4/result-ab874cb364704ebc81d85cbc07765aaf/val_predictions.csv` | result seal |
| `vit-b16-lr3e-4/run.json` | `6ab3524fed00641e2668b185665d9c67bfd0129791cb0cd5d446fb7a6fe2a8d0` | `vit-b16-lr3e-4/run.json` | no seal in ZIP |
