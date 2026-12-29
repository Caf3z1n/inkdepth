"""Round 2 of the test in docs/INK_TEST.md.

    python examples/ink_depth_round2.py plan  --work ink2
    python examples/ink_depth_round2.py run   --work ink2 [--site 0]
    python examples/ink_depth_round2.py score --work ink2
"""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import ink_depth_test as one
import numpy as np
from numcodecs import blosc
from public_checks import BUCKET, folders, volumes

from inkdepth import Source, stored

CELL = one.SIZE // 4                     # a tile on the label grid, a quarter of level 2


def crc32c(data):
    """Castagnoli checksum for the small Zarr shard index."""
    crc = 0xffffffff
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    return crc ^ 0xffffffff


def shard(root, level):
    """One level of a published label: Zarr v3, 2-D, sharded Blosc, index at the end."""
    def get(key):
        with urlopen(BUCKET + quote(root + key), timeout=120) as r:
            return r.read()
    meta = json.loads(get(f"{level}/zarr.json"))
    shape, outer = meta["shape"], meta["chunk_grid"]["configuration"]["chunk_shape"]
    (codec,) = meta["codecs"]
    config = codec["configuration"]
    inner = config["chunk_shape"]
    if (codec["name"] != "sharding_indexed" or config["index_location"] != "end"
            or [c["name"] for c in config["codecs"]] != ["bytes", "blosc"]
            or config["index_codecs"] != [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}]
            or meta["data_type"] != "uint8" or meta["fill_value"] != 0 or meta["dimension_names"] != ["y", "x"]
            or len(shape) != 2 or any(o % i for o, i in zip(outer, inner, strict=True))):
        raise ValueError("unsupported label shard layout")
    out = np.zeros([ceil(s / c) * c for s, c in zip(shape, outer)], np.uint8)
    per = [o // i for o, i in zip(outer, inner)]
    for a in range(ceil(shape[0] / outer[0])):
        for b in range(ceil(shape[1] / outer[1])):
            try:
                data = get(f"{level}/c/{a}/{b}")
            except HTTPError as error:
                if error.code != 404:
                    raise
                continue
            size = per[0] * per[1] * 16
            raw = data[-size - 4:-4]
            if len(raw) != size or crc32c(raw) != int.from_bytes(data[-4:], "little"):
                raise ValueError("invalid shard index checksum")
            index = np.frombuffer(raw, "<u8").reshape(*per, 2)
            for i in range(per[0]):
                for j in range(per[1]):
                    start, length = map(int, index[i, j])
                    if start == length == 2 ** 64 - 1:
                        continue
                    if length < 16 or start + length > len(data) - size - 4:
                        raise ValueError("invalid shard index entry")
                    y, x = a * outer[0] + i * inner[0], b * outer[1] + j * inner[1]
                    out[y:y + inner[0], x:x + inner[1]] = np.frombuffer(
                        blosc.decompress(data[start:start + length]), np.uint8).reshape(inner)
    return out[:shape[0], :shape[1]]


def official(item):
    ink, known = shard(item["ink"] + "inklabels.zarr/", 4) > 0, shard(item["ink"] + "supervision.zarr/", 4) > 0
    if ink.shape != known.shape:
        raise ValueError("ink and supervision grids differ")
    return np.where(known, ink, -1).astype(np.int8)


def make_plan(work, round1_plan=None):
    if round1_plan is None:
        bundled = Path(__file__).with_name("ink_depth_round1.txt")
        round1_plan = bundled if bundled.is_file() else Path("ink/plan.json")
    first = json.loads(round1_plan.read_text())
    (nine,) = [p for p in first if p["scroll"] == "PHerc0009B"]
    with ThreadPoolExecutor(32) as pool:
        fine = sorted(v.rstrip("/") for v in volumes(pool) if re.search(r"/2\.[234]\d*um-", v) and "-t2" not in v)
        segments = {v.split("/surface-volumes")[0]: v for v in fine}

        def look(segment):
            wanted = re.search(r"volume-(\d+)", segments[segment]).group(1)
            return [(segment, d) for v in folders(segment + "/ink-labels/") if wanted in v for d in folders(v)]
        found = [f for part in pool.map(look, segments) for f in part]
        areas = list(pool.map(lambda f: int((shard(f[1] + "supervision.zarr/", 4) > 0).sum()), found))
    best, sites = {}, []
    for (segment, label), area in zip(found, areas):
        scroll = segment.split("/")[0]
        if area > best.get(scroll, (0,))[0]:
            best[scroll] = area, segment, label
    for scroll in sorted(best, key=lambda s: s != "PHerc0009B"):
        area, segment, label = best[scroll]
        sites.append({"name": scroll + "-official", "volume": segments[segment], "ink": label, "kind": "official",
                          "inputs": ["full", "cut"] + ["middle"] * (scroll == "PHerc0009B")})
    more = [{"name": "PHerc0009B-swapped", "volume": nine["volume"], "ink": nine["ink"], "kind": "swapped"}]
    # Continue in round one's segment order, including its depth and map size checks.
    previous = nine["volume"].split("/surface-volumes")[0]
    order = sorted((s for s, v in segments.items() if s.startswith("PHerc0009B/") and re.search(r"/2\.[34]\d*um-", v)),
                   key=lambda s: hashlib.sha256(("ink" + s).encode()).hexdigest())
    for segment in order[order.index(previous) + 1:]:
        if len(more) == 3:
            break
        maps = one.listing(segment + "/ink-detection/")
        if not maps:
            continue
        src = Source(BUCKET + quote(segments[segment]))
        if any(src.array(level)["shape"][0] != 109 for level in (0, 2)):
            continue
        key = one.newest(maps)
        try:
            share = float((one.load_map(key)[::4, ::4] >= one.INK).mean())
        except MemoryError:
            continue
        print(segment.split("/")[-1], f"{share:.1%} ink", flush=True)
        if share >= .02:
            more.append({"name": f"PHerc0009B-segment{len(more) + 1}", "volume": segments[segment], "ink": key, "kind": "map"})
    sites[1:1] = [dict(s, inputs=["full", "cut", "middle"]) for s in more]
    (work / "plan.json").write_text(json.dumps(sites, indent=1))
    for s in sites:
        print(s["name"], s["volume"].split("/")[2], s["inputs"])


def split(lab, item, width):
    """Training and test tiles as (row, column) of the tile grid, chosen from the labels alone."""
    rows, cols = lab.shape[0] // CELL, lab.shape[1] // CELL
    grid = lab[:rows * CELL, :cols * CELL].reshape(rows, CELL, cols, CELL).transpose(0, 2, 1, 3)
    ink, known = (grid == 1).mean((2, 3)), (grid >= 0).mean((2, 3))
    if item["kind"] == "official":
        good = (known >= .25) & (ink >= .02) & (known - ink > 0)
        spots = np.argwhere(good)
        if not len(spots):
            return [], [], 400, 100
        column = int(np.quantile(spots[:, 1], .65))
        return [tuple(s) for s in spots if s[1] <= column], [tuple(s) for s in spots if s[1] > column + 2], 400, 100
    good = (ink >= .02) & (ink <= .6) & (known > ink)
    spots, size = np.argwhere(good), one.SIZE
    if item["kind"] == "swapped":
        return ([tuple(s) for s in spots if s[1] * size >= .4 * width],
                [tuple(s) for s in spots if (s[1] + 1) * size <= .35 * width], 200, 80)
    return ([tuple(s) for s in spots if (s[1] + 1) * size <= .6 * width],
            [tuple(s) for s in spots if s[1] * size >= .65 * width], 200, 80)


def read(src, lab, spots, count, rng):
    rng.shuffle(spots)

    def tile(spot):
        i, j = map(int, spot)
        try:
            data = stored(src, 2, (i * one.SIZE, j * one.SIZE, one.SIZE, one.SIZE), 2)
        except HTTPError as error:
            if error.code != 404:
                raise
            return None
        if (data > 0).mean() < .9:
            return None
        middle = (len(data) - one.LAYERS) // 2
        return {"cut": data[:one.LAYERS].copy(), "full": one.full(data), "middle": data[middle:middle + one.LAYERS].copy(),
                    "label": lab[i * CELL:(i + 1) * CELL, j * CELL:(j + 1) * CELL]}
    got = []
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(spots), 32):
            got += [t for t in pool.map(tile, spots[start:start + 32]) if t]
            if len(got) >= count:
                break
    return got[:count]


def run(work, item):
    src = Source(BUCKET + quote(item["volume"]), work / "cache")
    shape = src.array(2)["shape"]
    lab = official(item) if item["kind"] == "official" else one.labels(one.load_map(item["ink"]), shape)
    if item["kind"] == "official" and lab.shape != tuple(ceil(n / 4) for n in shape[1:]):
        raise ValueError("official label grid must match level 2 at quarter resolution")
    left, right, most, few = split(lab, item, shape[2])
    if len(right) < 12:
        print(item["name"], "not trained:", len(right), "test tiles", flush=True)
        return
    rng = np.random.default_rng(0)
    learn, test = read(src, lab, left, most, rng), read(src, lab, right, few, rng)
    if not learn or len(test) < 12:
        print(item["name"], "not trained:", len(learn), "training and", len(test), "readable test tiles", flush=True)
        return
    print(item["name"], len(learn), "training", len(test), "test tiles", flush=True)
    y, truth, out = np.stack([t["label"] for t in learn]), np.stack([t["label"] for t in test]), {}
    for kind in item["inputs"]:
        x, q = (one.ready(np.stack([t[kind] for t in part])) for part in (learn, test))
        got = []
        for seed in (0, 1):
            predict, value = one.train(x, y, seed)
            got.append(predict(q))
            print(item["name"], kind, seed, f"loss {value:.3f}", flush=True)
        out[kind] = np.mean(got, 0)
    np.savez_compressed(work / f"{item['name']}.npz", truth=truth, learn=len(learn), **out)


def auc(score, truth, weights):
    """Exact pooled AUC for each vector of tile multiplicities, with half credit for ties."""
    if score.shape != truth.shape or not np.isfinite(score[truth >= 0]).all():
        raise ValueError("invalid scores for labelled pixels")
    ink = [s[t == 1] for s, t in zip(score, truth)]
    blank = [np.sort(s[t == 0]) for s, t in zip(score, truth)]
    # Entry i,j counts wins for ink on tile i against blanks on tile j.
    wins = np.empty((len(ink), len(blank)))
    for j, negatives in enumerate(blank):
        for i, positives in enumerate(ink):
            left = negatives.searchsorted(positives)
            right = negatives.searchsorted(positives, side="right")
            wins[i, j] = (left.sum() + right.sum()) / 2
    pairs = (weights @ list(map(len, ink))) * (weights @ list(map(len, blank)))
    total = ((weights @ wins) * weights).sum(axis=1)
    return np.divide(total, pairs, out=np.full_like(total, np.nan), where=pairs > 0)


def score(work):
    for item in json.loads((work / "plan.json").read_text()):
        path = work / f"{item['name']}.npz"
        if not path.exists():
            print(item["name"], "no saved result")
            continue
        with np.load(path) as d:
            truth = d["truth"]
            n = len(truth)
            draws = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 2000)
            weights = np.vstack([np.ones(n, dtype=np.int64), draws])
            results = {k: auc(d[k], truth, weights) for k in item["inputs"]}
            text = f"{item['name']:22s} {int(d['learn'])} + {n} tiles  "
        for k, values in results.items():
            low, high = np.nanpercentile(values[1:], (2.5, 97.5))
            text += f"{k} {values[0]:.3f} [{low:.3f}, {high:.3f}]  "
        for k in item["inputs"][1:]:
            gap = results["full"] - results[k]
            low, high = np.nanpercentile(gap[1:], (2.5, 97.5))
            text += f"full - {k} {gap[0]:+.3f} [{low:+.3f}, {high:+.3f}]  "
        print(text, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("plan", "run", "score"))
    p.add_argument("--work", type=Path, default=Path("ink2"))
    p.add_argument("--site", type=int)
    p.add_argument("--round1-plan", type=Path, help="Saved plan.json from round one (default: bundled plan or ink/plan.json)")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    if a.step == "run":
        for i, item in enumerate(json.loads((a.work / "plan.json").read_text())):
            if a.site in (None, i) and not (a.work / f"{item['name']}.npz").exists():
                run(a.work, item)
    elif a.step == "plan":
        make_plan(a.work, a.round1_plan)
    else:
        score(a.work)
