"""Repair a volume that was published with its depth cut, or a part of it, and check the result in a second way.

    python examples/repair_published.py --centre --rows 128 --columns 128
    python examples/repair_published.py --limit 5
    python examples/repair_published.py --volume 1667/w013_20240304141531_2um/w013_20240304141531_2um.zarr

The default is the smallest damaged volume of villa #2107. Nothing is kept but the repaired level. If the
download would pass --limit, only the first rows of the volume are used, and the output says how many.

Without a direct connection, --list writes every file that is needed, one key per line. Download them under one
folder with the same names, and run again with --base FOLDER/ --volume "" and the same --rows, --columns and --centre.
"""
import argparse
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
import zarr

from inkdepth import Source
from inkdepth.pyramid import ratios
from inkdepth.repair import TILE, _Sparse, repair

BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/"
SMALLEST = "814/814_46527_2um_try2/814_46527_2um_try2.zarr"


class Budget(Source):
    """A source that can be one part of a volume, and that stops when it has read its budget."""

    def __init__(self, path, budget):
        super().__init__(path)
        self.budget, self.read, self.rows, self.columns, self.first = budget, 0, None, None, (0, 0)

    def get(self, key):
        if self.read > self.budget:
            raise RuntimeError("the download budget is spent")
        data = super().get(key)
        self.read += len(data)
        return data

    def array(self, level):
        """The part that starts at `first` and has `rows` by `columns`, all in pixels of level 2."""
        a, two = super().array(level), super().array(2)["shape"]
        shape = [a["shape"][0]]
        for axis, (first, count) in enumerate(zip(self.first, (self.rows, self.columns)), 1):
            scale = round(a["shape"][axis] / two[axis])
            left = a["shape"][axis] - first * scale
            shape.append(min(left, count * scale) if count else left)
        return dict(a, shape=shape)

    def moved(self, level, key):
        """The file that holds this chunk of the part."""
        a, two = super().array(level), super().array(2)["shape"]
        place = [int(n) for n in key.partition("/")[2].replace("/", ".").split(".")]
        for axis, first in enumerate(self.first, 1):
            chunks, rest = divmod(first * round(a["shape"][axis] / two[axis]), a["chunks"][axis])
            if rest:
                raise ValueError("the part must start at the edge of a chunk")
            place[axis] += chunks
        return key_of(a, level, *place)

    def chunk(self, level, key):
        return super().chunk(level, self.moved(level, key))


def key_of(array, level, z, y, x):
    return f"{level}/" + array.get("dimension_separator", ".").join(map(str, (z, y, x)))


def needed(src):
    """Every file that the repair of these rows and columns reads."""
    yield ".zattrs"
    for d in src.meta(".zattrs")["multiscales"][0]["datasets"]:
        if d["path"] in ("0", "1", "2"):
            yield f"{d['path']}/.zarray"
    for level in (2, 0):
        a = src.array(level)
        yield from (src.moved(level, key_of(a, level, z, y, x)) for z, y, x in np.ndindex(*(-(-s // c) for s, c in zip(a["shape"], a["chunks"]))))


def material(src):
    """Share of the stored layers of level 2 that is not blank. On a blank part the repair has nothing to compare."""
    a, whole, seen = src.array(2), _Sparse(src), []
    for place in np.ndindex(*(-(-s // c) for s, c in zip(a["shape"], a["chunks"]))):
        room = [slice(0, s - n * c) for n, s, c in zip(place, a["shape"], a["chunks"])]
        seen.append((whole.chunk(2, key_of(a, 2, *place))[tuple(room)][:, ::4, ::4] > 0).ravel())
    return round(float(np.concatenate(seen).mean()), 3)


def estimate(src, rng, count=48):
    """Bytes of level 0, from the mean size of some chunks. An unwritten chunk counts as empty."""
    a = src.array(0)
    grid = [-(-s // c) for s, c in zip(a["shape"], a["chunks"])]
    sizes = []
    for _ in range(count):
        try:
            sizes.append(len(src.get(src.moved(0, key_of(a, 0, *(int(rng.integers(n)) for n in grid))))))
        except (FileNotFoundError, OSError) as error:
            if getattr(error, "code", 404) != 404:
                raise
            sizes.append(0)
    return float(np.mean(sizes)) * float(np.prod(grid))


def second_look(src, fixed, rng, spots=96, workers=8):
    """Without the package's own averaging: stored layers against the repair, and lost layers against level 0."""
    whole, (depth, height, width) = _Sparse(src), fixed.shape
    two, zero = src.array(2), src.array(0)
    kept, scale = two["shape"][0], round(zero["shape"][1] / height)

    def column(chunk, array, level, count, y, x):
        """Every layer at one pixel, as stored."""
        cz, cy, cx = array["chunks"]
        return np.concatenate([chunk(level, key_of(array, level, z, y // cy, x // cx))[:, y % cy, x % cx]
                               for z in range(-(-count // cz))])[:count].astype(float)

    def one(spot):
        y, x = spot
        chunk = lru_cache(maxsize=None)(whole.chunk)      # the pixels under one spot share their chunks
        under = [column(chunk, zero, 0, depth, min(y * scale + dy, zero["shape"][1] - 1), min(x * scale + dx, zero["shape"][2] - 1))
                 for dy in range(scale) for dx in range(scale)]
        repaired = fixed[:, y, x].astype(float)
        return (np.abs(repaired[:kept] - column(chunk, two, 2, kept, y, x)).max(),
                np.abs(repaired[kept:] - np.mean(under, 0)[kept:]).max())

    with ThreadPoolExecutor(workers) as pool:
        gaps = np.array(list(pool.map(one, [(int(rng.integers(height)), int(rng.integers(width))) for _ in range(spots)])))
    return dict(spots=spots, stored_layers_largest_gap=float(gaps[:, 0].max()), lost_layers_largest_gap=round(float(gaps[:, 1].max()), 2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default=BASE)
    p.add_argument("--volume", default=SMALLEST)
    p.add_argument("--limit", type=float, default=5, help="largest download, in GB")
    p.add_argument("--rows", type=int, help="use only this many rows of level 2, a multiple of 128")
    p.add_argument("--columns", type=int, help="use only this many columns of level 2, a multiple of 128")
    p.add_argument("--centre", action="store_true", help="take them from the middle of the volume, and not from its first corner")
    p.add_argument("--list", type=Path, help="write the files that are needed, and stop")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    rng, src = np.random.default_rng(2107), Budget(a.base + a.volume, a.limit * 1e9)
    full_shape = src.array(0)["shape"]
    stored, height, width = src.array(2)["shape"]
    dz, _, _ = ratios(src.meta(".zattrs"), 2)
    out = dict(volume=(a.volume or "local copy").split("/")[-1], full_shape=full_shape,
               layers_stored=stored, layers_promised=ceil(full_shape[0] / dz))
    src.rows, src.columns = a.rows, a.columns
    if a.centre:           # the chunk of the middle pixel is in the middle of the part
        src.first = tuple(max(0, n // 2 // TILE - (c or n) // TILE // 2) * TILE for n, c in ((height, a.rows), (width, a.columns)))
    if a.list:
        a.list.write_text("\n".join(needed(src)) + "\n", encoding="utf8", newline="\n")
        print(f"{sum(1 for _ in needed(src))} files, about {estimate(src, rng) / 1e9:.2f} GB")
        return
    if a.rows is None and a.columns is None:
        size = estimate(src, rng)
        out["estimated_gb"] = round(size / 1e9, 2)
        share = min(1.0, .88 * (a.limit * 1e9 - src.read) / size) if size else 1.0
        if share < 1:
            src.rows = max(TILE, int(height * share) // TILE * TILE)
    out["rows_used"], out["columns_used"] = src.array(2)["shape"][1:]
    out["rows_in_volume"], out["columns_in_volume"] = height, width
    out["starts_at"] = list(src.first)
    out["non_empty_stored_layers"] = material(src)
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        try:
            record = repair(src, Path(tmp) / "fixed.zarr", 2, workers=a.workers)
        except ValueError as error:
            out.update(refused=str(error).split(".")[0], anything_written=any(Path(tmp).iterdir()))
        else:
            fixed = zarr.open_group(str(Path(tmp) / "fixed.zarr"), mode="r")["2"]
            out.update({k: record[k] for k in ("planes_before", "planes_after", "compared_voxels", "beyond_rounding", "largest_difference", "unwritten_chunks")})
            out.update(seconds=round(time.perf_counter() - start, 1), repaired_shape=list(fixed.shape),
                       non_empty_lost_layers=round(float((fixed[record["planes_before"]:, ::16, ::16] > 0).mean()), 3))
            src.budget += .3e9          # the second look reads a few chunks again
            out["second_look"] = second_look(src, fixed, rng)
    out["downloaded_gb"] = round(src.read / 1e9, 2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
