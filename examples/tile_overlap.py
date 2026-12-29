"""How much papyrus do the PHerc. 9B segments of round 2 share, and how close are the two sides of each?

    python examples/tile_overlap.py --work ink2
"""
import argparse
import io
import json
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from public_checks import BUCKET, folders


def points(volume):
    """Surface points of a segment, in voxels of the 2.4 um scan, thinned to every second."""
    segment, scan = volume.split("/surface-volumes")[0], re.search(r"volume-(\d+)", volume).group(1)
    (mesh,) = [m for m in folders(segment + "/mesh/") if scan in m and "-t2" not in m]
    axes = []
    for axis in "xyz":
        with urlopen(BUCKET + quote(f"{mesh}{axis}.tif"), timeout=120) as r:
            axes.append(tifffile.imread(io.BytesIO(r.read()))[::2, ::2])
    grid = np.stack(axes, -1).astype(np.float32)
    known, column = (grid > 0).all(-1), np.arange(grid.shape[1]) / grid.shape[1]
    left, right = (grid[:, side][known[:, side]] for side in (column <= .6, column >= .65))
    print(f"{segment.split('/')[-1]}: the two sides come no closer than {cKDTree(left).query(right)[0].min():.0f} voxels", flush=True)
    return grid[known]


p = argparse.ArgumentParser()
p.add_argument("--work", type=Path, default=Path("ink2"))
sites = {s["volume"]: s["name"] for s in json.loads((p.parse_args().work / "plan.json").read_text()) if s["name"].startswith("PHerc0009B")}
clouds = {name: points(volume) for volume, name in sites.items()}
for a, x in clouds.items():
    for b, y in clouds.items():
        if a != b:
            print(f"{a} ({len(x)} points): {(cKDTree(y).query(x)[0] <= 100).mean():.1%} lie within 100 voxels (0.24 mm) of {b}", flush=True)
