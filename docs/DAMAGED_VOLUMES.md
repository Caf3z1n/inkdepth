# The 33 Hugging Face volumes

Checked on 29 December 2026 on Windows with an earlier revision of [`huggingface_2107.py`](../examples/huggingface_2107.py), which reported totals and the largest difference only.

| | Result |
|---|---|
| Volumes read | 33 of 33 |
| Level 2 still cut in depth | **18**, the same number as in October |
| Planes a reader of level 2 never gets | 48 of 65, in every damaged volume |
| Largest difference between a stored plane and its rebuild | **135 of 255. Our limit, set before the run, was 1, so this part failed** |

## Why the difference is so large

**It is not one bad voxel.** The reporter measured the same comparison in October with separate code and published every plane ([pyramid_pixel_all.json](https://github.com/EhimenNathan/vesuvius-ink-generalization/tree/main/pyramid-repair/evidence)). We grouped those numbers by volume:

| Damaged volumes | Mean difference from level 0 | Correlation, volume median |
|---|---|---|
| 9: PHerc. 9B (1), 139 w016, w017 and w028, and five others | 0.33 grey levels, rounding | 0.993 to 1.000 |
| **9: PHerc. 139 w029 and w030, 1667 w013, w018, w023, w028, w029 and w031, and the 500p2a volume in the `unused` folder** | **0.7 to 15.9, on every one of the 17 planes** | **0.857 to 0.995** |

**It is not the reader.** The same code on 35 healthy volumes of 14 scrolls never differs by more than 1, and on synthetic cut volumes it differs by 0. The reporter's code found the mismatch too.

**The likely cause is position, not brightness or compression.** We changed healthy volumes in one known way at a time ([`mismatch_controls.py`](../examples/mismatch_controls.py), 16 volumes, 17 planes each):

| Change | Correlation, median [range] | Mean difference, median [range] | Largest |
|---|---|---|---:|
| Rounding only | 1.000 | 0.2 [0.2, 0.3] | 0 |
| Depth shifted by 1 plane | 0.962 [0.925, 0.970] | 6.3 [3.6, 9.5] | 73 |
| Depth shifted by 2 planes | 0.862 [0.739, 0.887] | 12.2 [6.8, 18.1] | 135 |
| Image shifted by 2 full-size pixels | 0.964 [0.928, 0.983] | 5.0 [2.7, 7.6] | 96 |
| Image shifted by 4 full-size pixels | 0.881 [0.770, 0.941] | 9.2 [5.1, 14.2] | 180 |
| Contrast x1.2, offset -15 | 1.000 [0.998, 1.000] | 6.2 [3.9, 7.9] | 30 |
| Gamma 0.7 | 0.998 [0.997, 0.999] | 31.2 [28.7, 32.3] | 34 |
| JPEG quality 10 | 0.988 [0.974, 0.994] | 3.4 [2.9, 3.5] | 16 |

Moderate contrast changes and compression keep the correlation high. Shifts of one or two planes, or of a few pixels, give the values seen in the worst volumes. So in these nine the small copies and the full-size copy were probably rendered from slightly different surfaces. **This is an inference.** We have not measured the shift on the volumes themselves, and heavy clipping is not ruled out.

## Repairing the damaged volumes themselves

Run on 29 December 2026 with [`repair_published.py`](../examples/repair_published.py). The volumes, the places and the pass rule were written down before each run.

**Second run: the middle of all 18.** One window of 128 x 128 pixels of level 2 in the middle of each volume. We predicted from an earlier check, which compared a smaller window (32 x 32) at the same place, that 9 would be repaired and 9 refused. A window counted only if at least half of its stored voxels were not blank. In all 18, all of them were.

- **Repaired, 9 of 9:** `0009b/auto_grown_20250919055754487_inp_hr_2um`, `0139/w016_2025010815`, `0139/w017_2025010815`, `0139/w028_20260115221`, `0500p2/-1`, `814/814_46527_2um_try2`, `841/auto_grown_20260220144552896`, `841/auto_grown_20260220174252405`, `841/w00`. Each went from 17 layers to 65. The 17 stored layers were compared with their rebuild at all 278,528 voxels, and none was more than 1 grey level away. A second check with separate code, at 96 pixels in each window, compared the 48 recovered layers with the plain mean of the full-size voxels. The largest gap was 0.5, which is rounding.
- **Refused, 9 of 9, with nothing written:**

| Volume | Difference that stopped the repair, of 255 |
|---|---:|
| `0139/w029_202601261946` | 8 |
| `0139/w030_202601301912` | 66 |
| `1667/w013_20240304141531_2um` | 112 |
| `1667/w018_20240304144031_2um` | 104 |
| `1667/w023_20240304161941_2um` | 136 |
| `1667/w028_20251208130119156_2um` | 50 |
| `1667/w029_20251212185248662_2um` | 139 |
| `1667/w031_2025122323_2um` | 47 |
| `unused/500p2a` | 58 |

A larger window, 512 x 512 pixels of the PHerc. 814 volume, was planned too. Its download did not finish, so it was not measured.

**First run: 5% of one volume, and a mistake in our plan.** The first 128 rows of `814/814_46527_2um_try2`, at full width, came back with 65 layers, within 1 grey level at all 7,159,040 stored voxels. Most of that strip is background: about 10% of the recovered layers was not blank. Of two volumes that should have been refused, one was (PHerc. 139 w029, difference 46) and one was not (PHerc. 1667 w013). We had chosen the first corner of the volume, and there both copies are blank, so there was no mismatch to find. By the rule that we had set, that run failed. The second run was planned to avoid this, and w013 was refused in it.

**The lesson for users:** a repair of one part says nothing about the rest of the volume. The command line tool always reads every stored voxel of the level.

## What villa does with a cut volume

[`villa_loaders.py`](../examples/villa_loaders.py) gives villa's own loaders a volume of 65 layers, whole and then cut to 17 at level 2. Run on 29 December 2026 with villa main `c85d0ea`:

| villa step, at level 2 | Whole volume | Cut volume |
|---|---|---|
| Inference with a 17-layer model | reads layers 24 to 40 | **runs without a warning, reads layers 0 to 16** |
| Training with a fixed 17-layer window | reads layers 24 to 40 | **runs without a warning, reads layers 0 to 16** |
| Training with the shipped 9 µm recipe, which moves the window by up to 2 layers | runs | stops: the window "exceeds array shape" |
| `prepare_9um_isotropic_input` | stops: it needs 84 layers | stops, with the same message |

So one of the four stops because of the damage, and its message speaks of the window, not of a volume that lost layers. No step compares the depth with the metadata. Pull requests that proposed such a refusal (#2256, #2282, #2501 and #2933) were closed without being merged.

## What this means in practice

- **Nine volumes:** the 17 stored planes come from the full-size copy, and `inkdepth repair` adds the 48 missing ones. We ran it on windows of them, not on a whole volume.
- **The other nine:** the rebuild is a correct reduction of the full-size copy, but that copy is not the one the small levels were made from. Before training on them, check which of the two the ink labels were drawn on. Rebuilding only the small levels does not answer that.
- `inkdepth check --pixels` reports this mismatch for any volume, and `inkdepth repair` stops on it.

## Not known

Which copy is the intended one, and whether the labels line up with it. We did not measure ink detection.
