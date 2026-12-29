# Does the lost depth matter for ink?

**In PHerc. 9B and PHerc. Paris 4, yes, while nothing could be concluded in the other four scrolls that we trained on.** We cut the depth of healthy volumes on purpose and trained a small model from scratch. Against the challenge's own labels it scored AUC 0.546 without the lost layers and 0.676 with them in PHerc. 9B, and 0.545 and 0.726 in PHerc. Paris 4. Chance is 0.5.

This is a small test with a model trained from scratch. It does not recover text, does not use the challenge's released models, and does not measure a volume that was published damaged.

## What was real and what was made by us

| | |
|---|---|
| **Damage** | **Simulated.** Healthy public 2.4 µm volumes, of which the model got only the first 27 of 109 layers, as the first 17 of 65 reach a reader in the damaged Hugging Face volumes |
| **Model** | A small U-Net that we trained from zero, once per input, same settings everywhere, nothing tuned |
| **Labels, four splits** | The challenge's published ink map of the same segment. **Another model made it,** and it is not a human reading. In PHerc. 9B it read a different scan, at 8.64 µm |
| **Labels, one split per scroll** | The challenge's own training labels (`ink-labels`, 18 September 2026), only inside their supervision mask. Which scan they were first drawn on is not stated |
| **Training and testing** | Same segment, opposite sides. The test side is never seen in training. In PHerc. 9B every test tile is at least 2.2 mm away from the training side inside the scroll. The PHerc. Paris 4 segment winds around the scroll, so 34 of its 100 test tiles came close to the training side. They are left out of the numbers above, see below |
| **Leak we cannot rule out** | The published map was made by a model that may have been trained on parts of these segments. It is the same map for both inputs, so it cannot by itself favour the whole depth, but it can raise both numbers. The splits that use the challenge's own labels do not depend on that map |

## PHerc. 9B, five splits

| Split | Labels | Tiles, train + test | Without the lost depth | Whole depth, averaged | 27 layers from the middle | Whole depth, gain with 95% interval |
|---|---|---:|---:|---:|---:|---|
| Round 1: segment A, trained on the left | published ink map | 200 + 80 | 0.515 | 0.925 | not run | **+0.410** [+0.364, +0.458] |
| Segment A, trained on the right | published ink map | 200 + 80 | 0.538 | 0.953 | 0.944 | **+0.415** [+0.354, +0.474] |
| Segment B, trained on the left | published ink map | 84 + 80 | 0.534 | 0.878 | 0.873 | **+0.344** [+0.295, +0.394] |
| Segment C, trained on the left | published ink map | 200 + 80 | 0.531 | 0.911 | 0.922 | **+0.380** [+0.334, +0.431] |
| Segment A, trained on the left | **the challenge's own labels** | 78 + 25 | 0.546 | 0.676 | 0.735 | **+0.130** [+0.054, +0.209] |

Segment A is `20250919125754`, B is `20250919131642` and C is `20250919130642`.

- **The effect repeats.** The rule we fixed first asked for a gain of at least 0.05, with an interval above zero, in all four new splits. All four pass.
- **It is smaller with the official labels:** 0.546 to 0.676. That split has 78 training tiles in place of 200, and stricter labels. Read 0.925 and 0.953 as agreement with a published map, and 0.676 as agreement with the challenge's own labels.
- **The place matters, not the averaging.** 27 single layers from the middle do as well as the whole averaged depth, and slightly better with the official labels. The likely reason for the cut copy's score is that it never reaches the sheet.
- **Not independent scrolls.** All five splits are in one scroll, scanned once at 2.4 µm. Between 17% and 24% of segment A and of segment C are the same papyrus. Segment B shares less than 5% with either.
- **Every test tile holds some ink,** at least 2% of it, by the plan. The official split has 25 such tiles, out of 41 with enough supervision.
- **Intervals** come from resampling tiles, so they cover the choice of tiles and not a new scroll or a new training run.

## Other scrolls, the challenge's own labels

| Scroll | Tiles, train + test | Without the lost depth | Whole depth | Gain, 95% interval |
|---|---:|---:|---:|---|
| PHerc. 139 | 57 + 21 | 0.566 | 0.560 [0.514, 0.617] | -0.005 [-0.075, +0.054] |
| PHerc. 500P2 | 70 + 16 | 0.484 | 0.554 [0.515, 0.595] | +0.070 [+0.008, +0.131] |
| PHerc. 1667 | 390 + 100 | 0.506 | 0.557 [0.525, 0.589] | +0.050 [+0.011, +0.092] |
| PHerc. Paris 4 | 400 + 100 | 0.530 | 0.703 [0.674, 0.735] | +0.174 [+0.132, +0.216] |
| PHerc. Paris 4, only test tiles far from the training side | 400 + 66 | 0.545 | 0.726 [0.689, 0.763] | +0.182 [+0.126, +0.238] |
| PHerc. 814, PHerc. 841 | 6 and 2 test tiles | not trained | | |

- **PHerc. Paris 4 is the second scroll with a clear effect.** Round 1 had found nothing there with a published ink map as the label. With the challenge's labels and twice the training tiles, the model learned.
- **We found a leak there and removed it.** A tile shows 109 layers, so two tiles less than 109 voxels apart can show the same papyrus. 26 of the 100 test tiles were that close to a training tile, on a neighbouring turn. We scored again with the 66 that are more than 218 voxels (0.52 mm) away. This was not in the plan. The gain did not come from the leak.
- **PHerc. 139, 500P2 and 1667 stay below 0.60 at full depth,** the line we had fixed for "the model did not learn". They say nothing, in either direction. In round 1, PHerc. 814 did not learn either.
- **This does not mean that ink cannot be read there.** The model is small, and we did not run the challenge's own models.

```sh
pip install jax optax scipy tifffile imagecodecs matplotlib
python examples/ink_depth_round2.py plan  --work ink2     # chooses the sites, from the labels only
python examples/ink_depth_round2.py run   --work ink2     # about two hours on four cores
python examples/ink_depth_round2.py score --work ink2
python examples/ink_depth_distance.py     --work ink2 --site 9   # distance to the training side, and the score without close tiles
python examples/tile_overlap.py           --work ink2     # papyrus shared by the PHerc. 9B segments
```

## Round 1, results

The lost depth had to matter in at least three scrolls. It did in one, so **that goal was not met.** Run once on 29 December 2026, with nothing changed after the plan. 200 training and 80 test tiles in every scroll.

| Scroll | Full depth | Cut | Gain, 95% interval | Trained at full depth, tested on cut | Did the model learn? |
|---|---:|---:|---|---:|---|
| **PHerc. 9B** | **0.925** | **0.515** | **+0.410 [0.364, 0.458]** | 0.560 | **yes** |
| PHerc. 139 | 0.599 | 0.512 | +0.087 [0.048, 0.126] | 0.489 | just below our line of 0.60 |
| PHerc. 814 | 0.519 | 0.486 | +0.033 [-0.012, 0.078] | 0.510 | no |
| PHerc. 1667 | 0.552 | 0.518 | +0.033 [-0.019, 0.084] | 0.508 | no |
| PHerc. Paris 4 | 0.529 | 0.492 | +0.036 [-0.006, 0.079] | 0.527 | no |

- **Repaired input is as good as the published copy.** On the 16 tiles rebuilt from level 0, the AUC is 0.9644 against 0.9643 in PHerc. 9B, and never more than 0.0003 apart in any scroll.
- **The cut input carried almost no signal in any scroll:** 0.486 to 0.518, where 0.5 is chance.
- **It fits what the reporter saw** with the released model on another scroll: 0.54 on cut input, 0.91 to 0.93 after a rebuild.
- **Why only one scroll taught the model in this round is not known.** The label of PHerc. 9B comes from a scan of about the same pixel size as the input. The others come from models that read scans near 1 µm, which may show ink that this input does not. That is a guess. 200 tiles and a small network are little, and this says nothing about what the challenge's models can read there.

![Ink found by the same small model on the cut copy and at full depth, next to the published map](images/PHerc0009B-ink.png)

*The block of PHerc. 9B test tiles with the most ink. Neither model was trained on this part. Data: Vesuvius Challenge, CC BY-NC 4.0.*

```sh
pip install jax optax scipy tifffile imagecodecs matplotlib
python examples/ink_depth_test.py plan  --work ink
python examples/ink_depth_test.py run   --work ink --scroll PHerc0009B
python examples/ink_depth_test.py score --work ink
```

About 12 minutes per scroll on four cores, plus the downloads.

## Round 1, plan

Written and committed before any result was seen.

- **Volumes:** 2.4 µm surface volumes with 109 layers, level 2, that also have a published ink map. In each scroll, segments are taken in the order of the SHA-256 of `ink` + segment path. The first one whose map has at least 4% of its pixels at 160 or more is used, among the first six. Maps above 4 gigapixels are skipped, because the machine has 15 GB of memory. A scroll without a segment is left out.
- **Labels:** the challenge's published ink map. 160 or more is ink, 80 or less is not, and anything between is ignored. These labels come from models, not from people.
- **Tiles:** 128 × 128 pixels on the volume's chunk grid, fully published, at least 90% papyrus, with 2% to 60% ink. Up to 200 for training from the left 60% of the segment and up to 80 for testing from the right 35%, drawn with seed 0. The strip between them is not used.
- **Two inputs of the same shape, 27 layers:**
  - *cut:* the first 27 layers, what a damaged level offers,
  - *full:* layers averaged in fours over the whole depth, what `inkdepth repair --depth xyz` writes.
- **Model:** a small U-Net with 27 input channels, each tile normalised by its own mean and deviation, 1,200 steps of 8 tiles, Adam 1e-3 with cosine decay, flips and quarter turns, seeds 0 and 1. The same settings for both inputs and every scroll. Nothing is tuned.
- **Measure:** AUC over all labelled pixels of the test tiles, at a quarter of the resolution, from the mean of the two seeds. 95% intervals from 2,000 resamples of the tiles.
- **Three comparisons:** trained and tested on *full*. Trained and tested on *cut*. Trained on *full* and tested on *cut*, which is what a released model meets.
- **Repaired input:** 16 of the test tiles are rebuilt from level 0 and given to the *full* model. Their AUC must equal that of the published copy within 0.01.

### What would count

- **The lost depth matters** if *full* beats *cut* by at least 0.05 AUC with an interval above zero in at least three scrolls.
- A scroll where *full* stays below 0.60 says nothing, because the model did not learn.
- Any other outcome is reported as it is.

## Round 2, plan

**Written and committed before the run.** Round 1 has two weak points. Its labels are another model's output, and its one clear result comes from one split of one segment. Round 2 uses the challenge's own training labels where they exist, repeats PHerc. 9B on other papyrus, and separates two causes that round 1 mixed: reading the wrong place and reading a thinner, unaveraged slab.

- **Sites, by rule:**
  1. *Official labels.* In each scroll with published `ink-labels` for a 2.2 to 2.4 µm volume, the segment with the most supervised pixels: seven scrolls, one segment each. Tiles need at least a quarter of their pixels supervised. The split column leaves 65% of the supervised tiles on the left for training. Two tile columns next to it are dropped. A site with fewer than 12 test tiles is listed but not trained. That already rules out PHerc. 814 (6) and PHerc. 841 (2), counted from the labels before any scan data was read.
  2. *PHerc. 9B again, published ink maps as labels.* The round 1 segment with the sides swapped, trained on the right 60% and tested on the left 35%. Then the next two segments of round 1's order with at least 2% ink.
- **Inputs:** *full* and *cut* as before. In PHerc. 9B also *middle*: 27 single layers from the middle of the depth, not averaged. It has the thickness of *cut* in the place where the sheet is.
- **Same model, steps, seeds, measure and intervals** as round 1. Up to 400 training and 100 test tiles for official labels, because those are sparser. Volumes with 118 layers use the first 108 for *full*.
- **What would count:** the effect is confirmed in PHerc. 9B if *full* beats *cut* by at least 0.05 AUC, with an interval above zero, on all four 9B sites, the official-label one included. For the other six scrolls the rule of round 1 stands: below 0.60 on *full* says nothing. All sites are reported. There is no round 3 before the deadline.
- **Known limits, fixed now:** the damage is made by us on healthy volumes. Training and testing are on the same segment, on separate sides. Different 9B segments can cover some of the same papyrus, and we report how much.
