"""How close, in the scroll, are the test tiles of round 2 to the papyrus that the model was trained on?

    python examples/ink_depth_distance.py --work ink2 --site 0

A long segment winds around the scroll, so its two sides can lie on neighbouring turns. A tile shows
109 layers. Two tiles less than 109 voxels apart can therefore show some of the same volume. This
prints the distances and scores the site again without every test tile closer than --keep voxels.
"""
import argparse
import io
import json
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import ink_depth_round2 as two
import ink_depth_test as one
import numpy as np
import tifffile
from public_checks import BUCKET, folders
from scipy.spatial import cKDTree

from inkdepth import Source


def surface(volume):
    segment, scan = volume.split("/surface-volumes")[0], re.search(r"volume-(\d+)", volume).group(1)
    (mesh,) = [m for m in folders(segment + "/mesh/") if scan in m and "-t2" not in m]
    axes = []
    for axis in "xyz":
        with urlopen(BUCKET + quote(f"{mesh}{axis}.tif"), timeout=120) as r:
            axes.append(tifffile.imread(io.BytesIO(r.read())))
    return np.stack(axes, -1).astype(np.float32)


def points(grid, shape, tile):
    """Known surface points under one tile. `shape` is that of level 2."""
    part = tuple(slice(int(t * one.SIZE / n * g), int((t + 1) * one.SIZE / n * g) + 1)
                 for t, n, g in zip(tile, shape, grid.shape))
    p = grid[part].reshape(-1, 3)
    return p[(p > 0).all(1)]


def tiles(work, item):
    """The tiles that `run` used, found again with its own code and seed."""
    src = Source(BUCKET + quote(item["volume"]), work / "cache")
    shape = src.array(2)["shape"]
    # Label values are not needed here, so each label cell carries its own tile number.
    lab = two.official(item) if item["kind"] == "official" else one.labels(one.load_map(item["ink"]), shape)
    left, right, most, few = two.split(lab, item, shape[2])
    rows, cols = np.indices(lab.shape) // two.CELL
    names, rng = rows * 100_000 + cols, np.random.default_rng(0)
    return shape, *([divmod(int(t["label"][0, 0]), 100_000) for t in two.read(src, names, side, count, rng)]
                    for side, count in ((left, most), (right, few)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=Path("ink2"))
    p.add_argument("--site", type=int, required=True)
    p.add_argument("--keep", type=float, default=218, help="twice the depth of a tile")
    a = p.parse_args()
    item = json.loads((a.work / "plan.json").read_text())[a.site]
    shape, learn, test = tiles(a.work, item)
    with np.load(a.work / f"{item['name']}.npz") as saved:
        d = {k: saved[k] for k in saved.files}
    if (len(learn), len(test)) != (int(d["learn"]), len(d["truth"])):
        raise SystemExit("These are not the tiles that were trained and tested")
    grid = surface(item["volume"])
    tree = cKDTree(np.concatenate([points(grid, shape[1:], t) for t in learn]))
    near = np.array([tree.query(points(grid, shape[1:], t))[0].min() for t in test])
    far = near > a.keep
    print(f"{item['name']}: closest test tile {near.min():.0f} voxels, {(near <= 109).sum()} of {len(near)} within 109, "
          f"{far.sum()} beyond {a.keep:.0f}", flush=True)
    if far.all() or far.sum() < 12:
        raise SystemExit
    n = int(far.sum())
    weights = np.vstack([np.ones(n, np.int64), np.random.default_rng(0).multinomial(n, np.ones(n) / n, 2000)])
    got = {k: two.auc(d[k][far], d["truth"][far], weights) for k in item["inputs"]}
    got["full - cut"] = got["full"] - got["cut"]
    print("  only those: " + "  ".join(f"{k} {v[0]:.3f} [{', '.join(f'{q:.3f}' for q in np.nanpercentile(v[1:], (2.5, 97.5)))}]" for k, v in got.items()))
