"""The defect of villa issue #2107 on the real volumes it was reported for.

    python examples/huggingface_2107.py --cache data

Reads one window of 128 by 128 level-2 pixels from each of the 33 ink volumes listed by the reporter and
asks two questions. How many planes does a reader of level 2 never get? And do the planes that are stored
still match the full-size copy in the same volume? A level can be complete and stale, or cut and exact.
Volume list: EhimenNathan, vesuvius-ink-generalization. Data: Vesuvius Challenge.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from inkdepth import Source, execute, levels, plan, stored

LIST = Path(__file__).with_name("huggingface_2107_volumes.txt")   # copied from the reporter's survey on 2026-12-29
BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/"


def look(name, base, cache):
    src = Source(base + name, cache)
    row = dict(volume=name)
    try:
        two = next(r for r in levels(src) if r["level"] == 2)
        row.update(stored=two["stored"], expected=two["promised"], damaged=not two["healthy"], planes_missing=two["promised"] - two["stored"])
        rng = np.random.default_rng(2107)
        _, h, w = src.array(2)["shape"]
        intent = "xy" if row["damaged"] else "strict"
        for _ in range(6):   # look for a window inside the sheet, within a download budget
            roi = (int(rng.integers(h // 2 - 64)) * 2, int(rng.integers(w // 2 - 64)) * 2, 128, 128)
            whole = execute(src, plan(src, 2, roi, intent, force_mean=True), 4)
            if (whole > 0).mean() > .8 or sum(f["size"] for f in src.fetches.values()) > 150e6:
                break
        kept = stored(src, 2, roi, 4)
        row.update(window=roi, papyrus=round(float((whole > 0).mean()), 2), **compare(kept, whole[:len(kept)], "l2_l0_"))
        if row["damaged"]:
            # Where does a mismatch enter? Level 1 against level 0, then level 2 against level 1.
            roi1 = tuple(2 * v for v in roi)
            one = stored(src, 1, roi1, 4)
            full = execute(src, plan(src, 1, roi1, "xy", force_mean=True), 4)
            row.update(compare(one, full[:len(one)], "l1_l0_"))
            half = one[:len(kept)].reshape(len(kept), 128, 2, 128, 2).astype(float).mean((2, 4))
            row.update(compare(kept, half, "l2_l1_"))
            row.update(best_match(kept, whole))
        row["matches"] = row["l2_l0_mean_difference"] <= .5 and row["l2_l0_within_1"] >= .999
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"[:120]
    return row


def compare(a, b, prefix):
    d = np.abs(a.astype(float) - b)
    r = np.corrcoef(a.ravel(), b.ravel())[0, 1] if a.std() and b.std() else float("nan")
    return {prefix + "mean_difference": round(float(d.mean()), 3), prefix + "largest_difference": round(float(d.max()), 1),
            prefix + "within_1": round(float((d <= 1).mean()), 4), prefix + "correlation": round(float(r), 4)}


def best_match(kept, whole):
    """Is a stored plane really another plane, a shifted one, or a rescaled one?"""
    k = len(kept) // 2
    a = kept[k, 8:-8, 8:-8].astype(float)
    if not a.std():
        return {}
    best = max(((float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), z - k, y, x)
                for z in range(max(0, k - 6), min(len(whole), k + 7)) for y in range(-3, 4) for x in range(-3, 4)
                if (b := whole[z, 8 + y:120 + y, 8 + x:120 + x].astype(float)).std()), default=(float("nan"), 0, 0, 0))
    gain, offset = np.polyfit(whole[k].ravel().astype(float), kept[k].ravel().astype(float), 1) if whole[k].std() else (float("nan"),) * 2
    return dict(best_correlation=round(best[0], 4), best_shift_zyx=list(best[1:]), gain=round(float(gain), 3), offset=round(float(offset), 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="data")
    p.add_argument("--base", default=BASE)
    p.add_argument("--out", type=Path, default=Path("huggingface_2107.csv"))
    a = p.parse_args()
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda n: look(n, a.base, a.cache), LIST.read_text().split()))
    with a.out.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    bad, failed = [r for r in rows if r.get("damaged")], [r for r in rows if "error" in r]
    good = [r for r in rows if r.get("damaged") is False]
    print(json.dumps(dict(volumes=len(rows), damaged=len(bad), healthy=len(good), not_read=len(failed),
                          planes_missing=sorted({r["planes_missing"] for r in bad}),
                          damaged_matching=sum(r.get("matches", False) for r in bad), healthy_matching=sum(r.get("matches", False) for r in good),
                          per_volume=[{k: v for k, v in r.items() if k not in ("stored", "expected", "window")} for r in rows]), allow_nan=True))
    for r in failed[:3]:
        print(" ", r["volume"], r["error"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
