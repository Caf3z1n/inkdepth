"""Write a whole level again at full depth, and check it against what the damaged level still holds."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from urllib.error import HTTPError

import numpy as np

from .pyramid import (MAX_ROUNDING, _MAX_CHUNK_BYTES, _check_destination, _comparison_plan,
                      _region, _tile_limit, agreement, plan, pool_mean, stored)

TILE = 128


class _Sparse:
    """A chunk that was never written reads as zeros, as Zarr defines, and is remembered."""

    def __init__(self, src):
        self.src, self.missing = src, set()
        self.array, self.meta = src.array, src.meta

    def chunk(self, level, key):
        try:
            return self.src.chunk(level, key)
        except (FileNotFoundError, HTTPError) as error:
            if isinstance(error, HTTPError) and error.code != 404:
                raise
            if self.array(level).get("fill_value") != 0:
                raise ValueError("unwritten chunks require an explicit fill value of 0") from error
            self.missing.add(key)
            return np.zeros(self.array(level)["chunks"], np.uint8)


def repair(src, out, level=2, *, depth="xy", workers=4, allow_mismatch=False, report=lambda done, total: None):
    """Rebuild a depth-damaged level from level 0 into a new Zarr v2 group. The source is only read.

    depth="xy" writes every plane. "xyz" also averages planes by the image factor, which gives equal spacing in
    all directions, the input that models trained on smaller isotropic volumes expect.

    Every plane that the damaged level still holds is compared with its rebuild. If one voxel differs by more
    than rounding, nothing is written, unless `allow_mismatch` is set. Returns the record that is also written
    to the group's attributes.
    """
    import zarr

    out = Path(out)
    partial = out.with_name(out.name + ".partial")
    if out.exists() or partial.exists():
        raise FileExistsError(f"will not replace {out} or {partial}")
    _check_destination(out, src.path)
    if depth not in ("xy", "xyz"):
        raise ValueError("depth must be xy or xyz")
    first = _comparison_plan(src, level, depth)
    if not first.depth_conflict:
        raise ValueError(f"level {level} already has its full depth, nothing to repair")

    def refuse(gap):
        return ValueError(
            f"level {level} was not made from the full-size copy (difference up to {gap} of 255). Find out which copy "
            "the labels follow, then use --allow-mismatch to rebuild from the full-size copy")

    look = None if allow_mismatch else agreement(src, level)   # a quick look before the long work
    if look and not look["same_data"]:
        raise refuse(look["largest_difference"])

    source = _Sparse(src)
    kept, height, width = first.stored_shape_zyx
    planes, factors = first.output_depth, first.output_factors_zyx
    tile = min(TILE, _tile_limit(first))
    tiles = [(y, x, min(tile, height - y), min(tile, width - x))
             for y in range(0, height, tile) for x in range(0, width, tile)]

    def one(roi):
        y, x, h, w = roi
        p = plan(source, level, roi, "xy")
        block = _region(source, 0, p.read_roi_yxhw, p.chunks, 2)
        whole = pool_mean(block, p.declared_zyx)
        gap = np.abs(stored(source, level, roi, 2).astype(np.int16) - whole[:kept])
        target[:, y:y + h, x:x + w] = whole if factors == p.declared_zyx else pool_mean(block, factors)
        return int(gap.max()), int((gap > MAX_ROUNDING).sum())

    largest = beyond = 0
    partial.mkdir(parents=True, exist_ok=False)
    try:
        group = zarr.open_group(str(partial), mode="a")
        chunk_depth = min(planes, _MAX_CHUNK_BYTES // (tile * tile))
        target = group.create_dataset(str(level), shape=(planes, height, width), dtype="uint8", fill_value=0,
                                      chunks=(chunk_depth, tile, tile), dimension_separator="/")
        with ThreadPoolExecutor(workers) as pool:
            for done, (top, count) in enumerate(pool.map(one, tiles), 1):
                largest, beyond = max(largest, top), beyond + count
                report(done, len(tiles))
        if beyond and not allow_mismatch:
            raise refuse(largest)
        (multiscale,) = src.meta(".zattrs")["multiscales"]
        scales = {d["path"]: d["coordinateTransformations"][0]["scale"] for d in multiscale["datasets"]}
        record = dict(source=src.path, level=level, planes_before=kept, planes_after=planes, depth=depth,
                      compared_voxels=kept * height * width, beyond_rounding=beyond, largest_difference=largest,
                      unwritten_chunks=len(source.missing), kernel="level 0 box mean, ties to even")
        group.attrs["multiscales"] = [dict(version=multiscale.get("version", "0.4"), axes=multiscale["axes"], datasets=[dict(
            path=str(level), coordinateTransformations=[dict(type="scale", scale=[scales["0"][0] * factors[0], *scales[str(level)][1:]])])])]
        group.attrs["inkdepth"] = json.loads(json.dumps(record))
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)   # our own unfinished output, so a second try can start clean
        raise
    return record
