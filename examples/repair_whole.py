"""Damage healthy public volumes on purpose, repair them whole, and compare with the published copy.

    python examples/repair_whole.py --cache data [--only PHerc0343P]

For each volume in repair_volumes.txt, level 2 is presented with the first quarter of its layers, as in
villa #2107. `repair` rebuilds the level, and every voxel is compared with the published level 2.
"""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import zarr

from inkdepth import Source
from inkdepth.repair import _Sparse, repair
from public_checks import BUCKET, Damaged


class Twin(Damaged):
    """A damaged twin that also passes for a source with a path."""

    def __init__(self, src):
        super().__init__(src)
        self.path = src.path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="data")
    p.add_argument("--only", default="")
    a = p.parse_args()
    names = [n for n in Path(__file__).with_name("repair_volumes.txt").read_text().splitlines() if n and n[0] != "#"]
    for name in names:
        if not name.startswith(a.only):
            continue
        src = Source(BUCKET + name, a.cache)
        with tempfile.TemporaryDirectory() as tmp:
            start = time.perf_counter()
            record = repair(Twin(src), Path(tmp) / "fixed.zarr", 2, workers=8)
            seconds = time.perf_counter() - start
            fixed = zarr.open_group(str(Path(tmp) / "fixed.zarr"), mode="r")["2"]
            whole = _Sparse(src)
            worst = same = beyond = 0
            depth, height, width = fixed.shape
            sz, sy, sx = whole.array(2)["chunks"]
            for y in range(0, height, sy):
                for x in range(0, width, sx):
                    block = np.zeros((depth, min(sy, height - y), min(sx, width - x)), np.uint8)
                    for z in range(0, depth, sz):
                        sep = whole.array(2).get("dimension_separator", ".")
                        chunk = whole.chunk(2, "2/" + sep.join(map(str, (z // sz, y // sy, x // sx))))
                        part = block[z:z + sz]
                        part[...] = chunk[:part.shape[0], :part.shape[1], :part.shape[2]]
                    gap = np.abs(fixed[:, y:y + sy, x:x + sx].astype(int) - block)
                    worst, same, beyond = max(worst, int(gap.max())), same + int((gap == 0).sum()), beyond + int((gap > 1).sum())
        size = depth * height * width
        print(f"{name.split('/')[0]:12s} {record['planes_before']:2d} -> {depth} layers of {height}x{width}, {seconds:5.1f} s with "
              f"download, largest difference {worst} of 255, {beyond} of {size} voxels beyond 1, {same / size:.1%} identical", flush=True)


if __name__ == "__main__":
    main()
