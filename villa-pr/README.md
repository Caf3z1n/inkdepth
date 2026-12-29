# Merge ink predictions faster, same pixels

A patch for villa's `merge_predictions`. Its default vote builds four full-size arrays and repeats the arithmetic for every map. With the patch, two maps use one 256 × 256 table, and three to eight maps are packed into one 32-bit sum. One map, or more than eight, behaves as before. Output, options and file format do not change.

Measured with villa's own TIFF reader, `vc_reader`, built from the same commit (villa `583a11aa0`, Linux, 4 cores, Python 3.13), one worker, median of 5 votes and 3 full commands. The merged pixels are the same in all 11 scrolls, in memory and in the written file.

| Scroll | Maps | Vote, s | Peak memory of the vote, MB | Whole command, s |
|---|---:|---|---|---|
| PHerc. 9B | 4 | 1.75 → 0.88 | 249 → 159 | 3.04 → 2.21 |
| PHerc. 172 | 2 | 4.86 → 0.70 | 372 → 283 | 7.15 → 2.99 |
| PHerc. 211 | 4 | 0.43 → 0.25 | 217 → 127 | 0.82 → 0.58 |
| PHerc. 306B | 4 | 1.42 → 0.67 | 243 → 153 | 2.47 → 1.76 |
| PHerc. 343 | 4 | 0.76 → 0.39 | 228 → 138 | 1.25 → 0.94 |
| PHerc. 343P | 4 | 0.32 → 0.17 | 203 → 119 | 0.54 → 0.41 |
| PHerc. 500P2 | 2 | 0.04 → 0.01 | 67 → 3 | 0.08 → 0.03 |
| PHerc. 800 | 4 | 0.18 → 0.10 | 176 → 103 | 0.31 → 0.24 |
| PHerc. 814 | 4 | 5.34 → 2.84 | 338 → 262 | 8.54 → 6.23 |
| PHerc. 841 | 4 | 0.92 → 0.51 | 233 → 143 | 1.66 → 1.19 |
| PHerc. 1447 | 4 | 0.76 → 0.46 | 228 → 138 | 1.33 → 0.97 |
| **All** | | **16.8 → 7.0** | | **27.2 → 17.6** |

The data are the published predictions of one segment per scroll, drawn by hash order. They come from different models on one grid and are merged only to time the operation.

```sh
git -C VILLA apply faster-confidence-vote.patch
python -m pytest vesuvius/tests/ink_detection/test_merge_confidence_vote.py     # 34 tests
python compare_merge.py VILLA_BEFORE VILLA_AFTER MAPS                           # the table above
```

The table is built on first use, so a first call on a tiny 16 × 16 tile takes 2.4 ms instead of 0.13 ms.

villa is MIT licensed, see [LICENSE-Villa.txt](LICENSE-Villa.txt).
