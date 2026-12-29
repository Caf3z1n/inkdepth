# inkdepth

**Find surface volumes that lost depth, repair them, and prove the repair before an ink model reads them.**

A surface volume stores the papyrus sheet and a few layers above and below it, at several sizes. Ink models usually read a smaller size. In 18 of the 33 ink volumes on the Vesuvius Challenge Hugging Face bucket, that smaller copy keeps only the first 17 of 65 layers, while its metadata says that all of them are there ([villa #2107](https://github.com/ScrollPrize/villa/issues/2107), found by EhimenNathan and reproduced by AndreasHad04). villa's 9 µm model reads a window of [17 layers](https://github.com/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json), so the shape fits and inference runs. On a whole volume it reads layers 24 to 40, around the sheet. On a cut one it reads layers 0 to 16, all on one side of it, and [nothing says so](docs/DAMAGED_VOLUMES.md#what-villa-does-with-a-cut-volume). The reporter measured AUC 0.54 on such an input, and 0.91 to 0.93 once it was rebuilt.

## Why this exists

Ink detection models use a reduced version of the papyrus. The problem is that, in 18 of the published volumes, this version has only 17 of the 65 layers it should have, and none of the programs warns about it.

I used AI agents to develop and test a tool that does this check in about a second and automatically fixes what can be fixed. If it finds a mismatch between the copies, it stops and says so.

That way, nobody runs the risk of training a model with a good part of the papyrus missing without even noticing.

_(My words, edited and translated from Portuguese with AI help.)_

## What it does

<!-- Figure made by: python examples/demo.py -->
![The same window of PHerc. 9B from a cut copy, rebuilt by inkdepth, and as published](docs/images/demo.png)

*The depth of this healthy volume was cut on purpose, so that the rebuild can be compared with the published copy. The cut copy keeps 28 of 109 layers and never reaches the middle of the sheet. The rebuild is within 1 grey level of 255 of the published copy. Data: Vesuvius Challenge, CC BY-NC 4.0.*

```sh
inkdepth check  VOLUME              # healthy or DAMAGED, in a second, local or online
inkdepth repair VOLUME fixed.zarr   # the whole small copy again, with every layer
```

- **`check`** compares the depth of each copy with what its metadata promises. With `--pixels` it also tells whether the small copy still comes from the full-size one.
- **`repair`** rebuilds the small copy from the full-size one into a new Zarr group. While it works, it compares every voxel that the damaged copy still has with its rebuild. If one differs by more than rounding, it writes nothing and says so. villa's `vc_reader` opens the result as it opens any volume.
- **`DepthView`** does the same on the fly, for a loader that should not wait for a repair or store a second copy.

The original volume is never changed.

## Results on public data

| Question | Data | Result |
|---|---|---|
| Does a repaired volume equal the published one? | one whole volume from each of 11 scrolls, cut on purpose, 228 million voxels | **never more than 1 grey level of 255 apart, at any voxel**, 78% to 95% identical |
| Does villa's ink preparation run on it? | a PHerc. 814 volume, 109 layers | `prepare_9um_isotropic_input` stops on the damaged copy, with "Cannot take 84 centered planes from 28". On the repaired copy it runs, and the model input is within 2 grey levels of the one from the published volume, 85.2% identical |
| Does the lost depth matter for ink? | healthy volumes **cut by us**, a small model trained from scratch, test tiles from the other side of the same segment | Against the challenge's own ink labels, AUC goes from **0.546 to 0.676 in PHerc. 9B** and from **0.545 to 0.726 in PHerc. Paris 4**, while in the other four scrolls the model learned too little to say. In PHerc. 9B it repeats in three segments against published ink maps: 0.51 to 0.54 cut, 0.88 to 0.95 at full depth. See [docs/INK_TEST.md](docs/INK_TEST.md) |
| Which open volumes are affected? | all 1,009 surface volumes in the open data bucket with a readable pyramid, 14 scrolls | **none.** The defect is in the Hugging Face copies |
| And the damaged volumes themselves? | 33 Hugging Face volumes | 18 still cut on 29 December, 48 of 65 layers missing. **In 9 of the 18, the small copy also does not match its own full-size copy** |
| Does `repair` work on them? | a window of papyrus from the middle of each of the 18, the outcome predicted for each before the run | **18 of 18 as predicted.** The 9 that match got all 65 layers back, within 1 grey level at every voxel. The other 9 were refused, with nothing written. No whole volume was repaired, see [docs/DAMAGED_VOLUMES.md](docs/DAMAGED_VOLUMES.md) |
| Is reading on the fly practical? | 14 scrolls, 16 windows each at 50% overlap | same bytes, **2.0 to 2.5 times faster** than rebuilding each window |

The one-grey-level difference is rounding: the published copies were halved in steps, and the rebuild averages once.

This package also carries a patch for villa that merges ink predictions **1.7 to 6.9 times faster with the same pixels**, measured on 11 scrolls with villa's own reader. The whole command went from 27.2 s to 17.6 s in total. See [villa-pr/](villa-pr/README.md).

## Install

Python 3.11 to 3.13. Tested on Linux with all three, and on Windows with 3.12.

From this folder, on Linux or macOS:

```sh
python -m venv .venv
. .venv/bin/activate
pip install ".[demo,test]"
pytest                         # needs no network
```

On Windows, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install ".[demo,test]"
pytest
```

## See it in one command

```sh
python examples/demo.py
```

It downloads about 230 MB of open data, cuts the depth of one window, rebuilds it, compares the result with the published copy and writes the figure above to `demo.png`. It took half a minute here.

```text
cut copy: 28 of 109 layers
rebuilt:  109 layers in 25.0 s, download included the first time
against the published copy: largest difference 1 of 255, 74.9% identical
```

## Use

**Check.** Several volumes at once are fine. The exit code is 1 if any is damaged, so it fits in a training script.

```sh
inkdepth check --pixels https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/surface-volumes/9.362um-1.2m-113keV-volume-20250821151803.zarr
```

**Repair.** There are two forms, by what reads the volume next.

```sh
# Every layer. For volumes of 84 layers or more, villa's own preparation runs on the result:
inkdepth repair VOLUME.zarr fixed.zarr
python -m vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input fixed.zarr input.zarr --level 2

# Equal spacing in all directions. The damaged 65-layer volumes become 17 averaged layers:
inkdepth repair VOLUME.zarr fixed.zarr --depth xyz
```

**Read on the fly.** `DepthView` behaves like the array it replaces.

```python
from inkdepth import DepthView, Source

volume = DepthView(Source("VOLUME.zarr", cache="chunks"), level=2, intent="xy")
patch = volume[:, 1280:1408, 3072:3200]
```

`intent="xy"` keeps every layer. `"xyz"` also averages depth by the same factor as the image, for a model that expects equal spacing in all three directions. `inkdepth export` writes one such window.

## Limits

- The repair is only as right as the full-size copy. When the two copies do not match, the tool stops and cannot tell which one the labels belong to. `--allow-mismatch` rebuilds from the full-size copy anyway.
- `repair` counts chunks that were never written as zeros, as Zarr defines, and reports how many there were. `export` and `DepthView` refuse them.
- `repair` writes one level, not a new pyramid. Choose the level whose pixel size your model expects: for a 9.6 µm model that is level 2 of a 2.4 µm render, and level 1 of a 4.7 µm one.
- Zarr v2, `uint8`, ZYX order, raw or Blosc chunks, integer scale factors.
- Whole volumes were repaired only after we cut healthy ones on purpose. Of the damaged Hugging Face volumes we repaired only windows: 128 x 128 pixels in the middle of each one that can be repaired, and a strip of 5% of a PHerc. 814 volume.
- **Our ink test is small and the damage in it is simulated.** It shows a clear effect in two scrolls of six. Most of its labels are ink maps made by another model. We did not run the challenge's released model. The AUC of 0.54 and 0.91 to 0.93 is the reporter's.

## Reproduce

```sh
python examples/repair_whole.py  --cache data            # eleven whole volumes, a few minutes
python examples/villa_prepare.py VILLA --python VILLA_PYTHON
python examples/public_checks.py audit                   # about a minute
python examples/public_checks.py rebuild --cache data
python examples/public_checks.py reuse   --cache data
python examples/huggingface_2107.py      --cache data
python examples/repair_published.py      --centre --rows 128 --columns 128   # part of one damaged volume, about 160 MB
python examples/ink_depth_test.py        ...             # the ink test, see docs/INK_TEST.md
python examples/ink_depth_round2.py      ...
python examples/ink_depth_distance.py    ...
python examples/mismatch_controls.py     --cache data    # needs Pillow
VILLA_PYTHON examples/villa_loaders.py                   # with PYTHONPATH=VILLA/vesuvius/src
```

## Credits

The defect was found and first worked around by [EhimenNathan](https://github.com/EhimenNathan/vesuvius-ink-generalization), who also published a rebuild script. [Villa #2282](https://github.com/ScrollPrize/villa/pull/2282) and [#2933](https://github.com/ScrollPrize/villa/pull/2933), by Bryant Le and Jonathan Marrs, proposed a rebuild tool and a refusal inside villa. This package builds on their diagnosis. It adds a repair that checks itself against every layer that survived, a stop when the two copies do not belong together, and reading on the fly.

The patch in `villa-pr/` changes villa code, MIT, see `villa-pr/LICENSE-Villa.txt`. Data: G. Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, <https://scrollprize.org/data>. Code and text were written with AI assistance (OpenAI Codex and Anthropic Claude).

## License

[MIT](LICENSE). Figures made from the scans follow the data terms, CC BY-NC 4.0.
