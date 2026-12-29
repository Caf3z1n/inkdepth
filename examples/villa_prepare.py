"""Does villa's own 9 um preparation run again on a repaired volume?

    python examples/villa_prepare.py VILLA --python VILLA_PYTHON --work data/villa

VILLA is a villa checkout and VILLA_PYTHON an interpreter with vc_reader installed. The script copies one
small public volume of PHerc. 814 (2.4 um, 109 layers), makes a damaged twin that keeps 28 layers at level 2,
repairs the twin, and runs `prepare_9um_isotropic_input` on all three.
"""
import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import ceil
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import zarr

from inkdepth import Source, repair

VOLUME = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/segments/"
          "20260226110425-auto_grown_20260226110425097_abf/surface-volumes/"
          "2.399um-0.22m-78keV-volume-20260309142202.zarr")


def copy(out):
    """Levels 0 and 2 as published. Chunks that were never written stay unwritten."""
    if out.exists():
        return
    src, tmp = Source(VOLUME), out.with_name(out.name + ".partial")
    keys = [".zattrs", "0/.zarray", "2/.zarray"]
    for level in (0, 2):
        a = src.array(level)
        sep = a.get("dimension_separator", ".")
        keys += [f"{level}/" + sep.join(map(str, t)) for t in product(*(range(ceil(s / c)) for s, c in zip(a["shape"], a["chunks"])))]

    def one(key):
        try:
            data = src.get(key)
        except HTTPError as error:
            if error.code != 404:
                raise
            return
        (tmp / key).parent.mkdir(parents=True, exist_ok=True)
        (tmp / key).write_bytes(data)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, keys))
    (tmp / ".zgroup").write_text('{"zarr_format": 2}')
    tmp.rename(out)


def cut(whole, out):
    if out.exists():
        return
    shutil.copytree(whole, out, ignore=lambda folder, names: ["2"] if Path(folder) == whole else [])
    level = zarr.open_group(str(whole), mode="r")["2"]
    kept = ceil(level.shape[0] / 4)
    zarr.open_group(str(out), mode="a").create_dataset("2", data=level[:kept], chunks=(kept, 128, 128), fill_value=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("villa", type=Path)
    p.add_argument("--python", required=True)
    p.add_argument("--work", type=Path, default=Path("data/villa"))
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    published, damaged, repaired = (a.work / f"{n}.zarr" for n in ("published", "damaged", "repaired"))
    copy(published)
    cut(published, damaged)
    if not repaired.exists():
        repair(Source(damaged), repaired)
    env = dict(os.environ, PYTHONPATH=str((a.villa / "vesuvius/src").resolve()))
    made = {}
    for volume in (published, damaged, repaired):
        out = a.work / f"input-{volume.name}"
        if not out.exists():
            run = subprocess.run([a.python, "-m", "vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input",
                                  str(volume), str(out), "--level", "2"], env=env, capture_output=True, text=True)
            print(f"{volume.stem:10s}", (run.stdout if run.returncode == 0 else run.stderr).strip().splitlines()[-1])
        if out.exists():
            made[volume.stem] = zarr.open_group(str(out), mode="r")["0"][:].astype(int)
    gap = np.abs(made["published"] - made["repaired"])
    print(f"input made from the repaired volume against the published one: largest difference {gap.max()} of 255, "
          f"{(gap == 0).mean():.1%} identical, {gap.size} voxels")


if __name__ == "__main__":
    main()
