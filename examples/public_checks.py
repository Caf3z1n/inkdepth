"""Three checks on the Vesuvius Challenge open data bucket. Nothing is uploaded.

    python examples/public_checks.py audit                     # every published surface volume
    python examples/public_checks.py rebuild --cache data      # rebuilt level 2 against the stored one
    python examples/public_checks.py reuse   --cache data      # overlapping windows, time and decodes

Data: Vesuvius Challenge open data, see https://scrollprize.org/data
"""
import argparse
import hashlib
import re
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import numpy as np

from inkdepth import DepthView, Source, execute, levels, plan

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def folders(prefix):
    found, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "delimiter": "/"} | ({"continuation-token": token} if token else {})
        text = urlopen(BUCKET + "?" + urlencode(q), timeout=60).read().decode()
        found += re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>", text)
        more = re.search(r"<NextContinuationToken>(.*?)</", text)
        if not more:
            return found
        token = more.group(1)


def volumes(pool):
    scrolls = [p for p in folders("") if p.startswith("PHerc")]
    segments = [s for part in pool.map(lambda p: folders(p + "segments/"), scrolls) for s in part]
    return [v for part in pool.map(lambda s: folders(s + "surface-volumes/"), segments) for v in part
            if v.endswith(".zarr/")]


def source(key, cache=None):
    return Source(BUCKET + quote(key.rstrip("/")), cache)


def audit(cache):
    def look(key):
        try:
            return key, all(r["healthy"] for r in levels(source(key)))
        except Exception as error:
            return key, f"not read: {error}"
    with ThreadPoolExecutor(32) as pool:
        got = list(pool.map(look, volumes(pool)))
    print("volumes", len(got), "scrolls", len({k.split("/")[0] for k, _ in got}))
    print(Counter({True: "healthy", False: "damaged"}.get(v, v) if isinstance(v, bool) else v for _, v in got))
    for k, v in got:
        if v is False:
            print("damaged", k)


def one_per_scroll(seed):
    """One volume per scroll with a stored level 2, drawn by hash order, not by eye."""
    with ThreadPoolExecutor(32) as pool:
        keys = volumes(pool)
    groups = defaultdict(list)
    for k in sorted(keys, key=lambda k: hashlib.sha256(f"{seed}{k}".encode()).hexdigest()):
        groups[k.split("/")[0]].append(k)
    return {s: g[0] for s, g in sorted(groups.items())}


def windows(src, rng, size, count, tries=40):
    """Random windows whose chunks are all published and that are mostly papyrus."""
    _, h, w = src.array(2)["shape"]
    for _ in range(tries):
        if not count or min(h, w) < size:
            return
        roi = (int(rng.integers(h - size + 1)), int(rng.integers(w - size + 1)), size, size)
        try:
            stored = execute(src, plan(src, 2, roi), 4)
            rebuilt = execute(src, plan(src, 2, roi, force_mean=True), 4)
        except OSError:
            continue
        if (stored > 0).mean() >= .5:
            count -= 1
            yield roi, stored, rebuilt


def rebuild(cache):
    def look(item):
        scroll, key = item
        src, worst, same, n = source(key, cache), 0, [], 0
        for _, stored, rebuilt in windows(src, np.random.default_rng(7), 64, 6):
            d = np.abs(stored.astype(int) - rebuilt)
            worst, n = max(worst, int(d.max())), n + 1
            same.append((d == 0).mean())
        return scroll, n, worst, float(np.mean(same)) if same else 0.
    with ThreadPoolExecutor(12) as pool:
        for scroll, n, worst, same in pool.map(look, one_per_scroll("rebuild").items()):
            print(f"{scroll:12s} {n} windows, largest difference {worst} of 255, {same:.1%} identical")


def reuse(cache):
    """A 4 by 4 block of 64-pixel windows at 50% overlap, rebuilt from level 0."""
    for scroll, key in one_per_scroll("reuse").items():
        src = source(key, cache)
        found = next(windows(src, np.random.default_rng(11), 160, 1), None)
        if not found:
            print(f"{scroll:12s} no fully published window")
            continue
        (y, x, _, _), _, _ = found
        rois = [(y + 32 * i, x + 32 * j, 64, 64) for i in range(4) for j in range(4)]
        plans = [plan(src, 2, r, force_mean=True) for r in rois]
        shape = src.array(2)["shape"]
        one = [execute(src, p) for p in plans]         # warm the disk cache first
        clock = [[], []]
        for _ in range(5):
            t = time.perf_counter()
            one = [execute(src, p) for p in plans]
            clock[0].append(time.perf_counter() - t)
            view = Rebuilt(src, cache_bytes=32 << 20)
            t = time.perf_counter()
            two = view.read_regions([((0, a, b), (shape[0], h, w)) for a, b, h, w in rois])
            clock[1].append(time.perf_counter() - t)
        assert all(np.array_equal(a, b) for a, b in zip(one, two))
        a, b = map(statistics.median, clock)
        print(f"{scroll:12s} identical, separate {a * 1e3:7.1f} ms, shared {b * 1e3:7.1f} ms, {a / b:4.2f}x")


class Rebuilt(DepthView):
    """The view as it behaves on a damaged level, exercised on a healthy one."""

    def __init__(self, src, **options):
        super().__init__(Damaged(src), 2, "xy", **options)


class Damaged:
    """Reports level 2 as the first quarter of its planes, the defect in villa #2107."""

    def __init__(self, src):
        self.src = src

    def meta(self, key):
        return self.src.meta(key)

    def chunk(self, level, key):
        return self.src.chunk(level, key)

    def array(self, level):
        a = self.src.array(level)
        if level != 2:
            return a
        z, y, x = a["shape"]
        return dict(a, shape=[(z + 3) // 4, y, x])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=("audit", "rebuild", "reuse"))
    p.add_argument("--cache", default="data")
    a = p.parse_args()
    globals()[a.check](a.cache)
