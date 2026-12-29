"""What would make a stored level differ from its own full-size copy?

    python examples/mismatch_controls.py --cache data      # needs Pillow

Takes 16 healthy public volumes, damages the full-size data in one known way at a time, and measures how far
level 2 would then be from it. Correlation and mean difference are per plane, median over 17 planes.
"""
import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from inkdepth import Source, stored

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PLANES, N, PAD = 17, 32, 4       # planes compared, window at level 2, spare border at level 2


def pool(v):
    return v.reshape(len(v), N, 4, N, 4).mean((2, 4))


def jpeg(plane, quality):
    file = io.BytesIO()
    Image.fromarray(plane.astype(np.uint8)).save(file, "JPEG", quality=quality)
    return np.asarray(Image.open(file)).astype(float)


def distance(a, b):
    r = [np.corrcoef(p.ravel(), q.ravel())[0, 1] for p, q in zip(a, b)]
    return np.median(r), np.median(np.abs(a - b).mean((1, 2))), np.abs(a - b).max()


def one(name, cache):
    src, rng = Source(BUCKET + name, cache), np.random.default_rng(9)
    depth, h, w = src.array(2)["shape"]
    for _ in range(12):
        y, x = int(rng.integers(PAD, h - N - 2 * PAD)), int(rng.integers(PAD, w - N - 2 * PAD))
        try:
            full = stored(src, 0, [4 * v for v in (y - PAD, x - PAD, N + 2 * PAD, N + 2 * PAD)], 4).astype(float)
        except OSError:      # a chunk that was never written
            continue
        if (full > 0).mean() > .95:
            break
    else:
        return None
    z, c, e = depth // 2 - 8, 4 * PAD, 4 * (PAD + N)
    cut = lambda dz=0, dx=0: full[z + dz:z + dz + PLANES, c + dx:e + dx, c:e]
    level = np.rint(pool(cut()))
    out = {"nothing, rounding only": pool(cut())}
    out |= {f"depth shifted by {k} plane{'s' * (k > 1)}": pool(cut(dz=k)) for k in (1, 2, 3)}
    out |= {f"image shifted by {k} full-size pixel{'s' * (k > 1)}": pool(cut(dx=k)) for k in (1, 2, 4, 8)}
    out["contrast x1.2 and offset -15, clipped"] = np.clip(pool(cut()) * 1.2 - 15, 0, 255)
    out["gamma 0.7"] = 255 * (pool(cut()) / 255) ** .7
    out["one pixel in four kept, no averaging"] = cut()[:, 2::4, 2::4]
    out |= {f"JPEG quality {q}": pool(np.stack([jpeg(p, q) for p in cut()])) for q in (50, 10)}
    return {k: distance(level, v) for k, v in out.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="data")
    cache = p.parse_args().cache
    names = Path(__file__).with_suffix(".txt").read_text().split()
    with ThreadPoolExecutor(4) as pool_:
        rows = [r for r in pool_.map(lambda n: one(n, cache), names) if r]
    print(f"{len(rows)} volumes\n| Change | Correlation, median [range] | Mean difference, median [range] | Largest |\n|---|---|---|---:|")
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        print(f"| {k} | {np.median(v[:, 0]):.3f} [{v[:, 0].min():.3f}, {v[:, 0].max():.3f}] | "
              f"{np.median(v[:, 1]):.1f} [{v[:, 1].min():.1f}, {v[:, 1].max():.1f}] | {v[:, 2].max():.0f} |")
