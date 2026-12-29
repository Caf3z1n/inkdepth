"""The test in docs/INK_TEST.md. Needs jax, optax, tifffile and imagecodecs.

    python examples/ink_depth_test.py plan  --work ink
    python examples/ink_depth_test.py run   --work ink --scroll PHerc0009B
    python examples/ink_depth_test.py score --work ink
    python examples/ink_depth_test.py figure --work ink --scroll PHerc0009B
"""
import argparse
import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

from inkdepth import Source, execute, plan as window, stored
from public_checks import BUCKET, volumes

INK, BLANK, SIZE, LAYERS = 160, 80, 128, 27


def fetch(key):
    with urlopen(BUCKET + quote(key), timeout=120) as r:
        return r.read()


def listing(prefix):
    text = urlopen(BUCKET + "?list-type=2&prefix=" + quote(prefix), timeout=60).read().decode()
    return re.findall(r"<Key>([^<]+\.tif)</Key>", text)


def load_map(key):
    import tifffile
    file = tifffile.TiffFile(io.BytesIO(fetch(key)))
    if np.prod(file.pages[0].shape[:2], dtype=np.int64) > 4e9:
        raise MemoryError(f"map above 4 gigapixels: {key}")
    ink = file.asarray()
    ink = ink if ink.ndim == 2 else ink[..., 0]
    if ink.dtype != np.uint8:
        raise ValueError(f"not an 8-bit map: {key}")
    return ink


def newest(keys):
    """Prefer maps from another scan of the segment, then the latest model."""
    def order(key):
        name = key.split("/")[-1]
        return (not re.search(r"-2\.\d+um-", name), re.findall(r"-(20\d{12})-", name)[-1:])
    return sorted(keys, key=order)[-1]


def make_plan(work):
    with ThreadPoolExecutor(32) as pool:
        fine = sorted(v.rstrip("/") for v in volumes(pool) if re.search(r"/2\.[34]\d*um-", v))
    segments = {}
    for v in fine:
        segments.setdefault(v.split("/surface-volumes")[0], []).append(v)
    chosen = []
    for scroll in sorted({s.split("/")[0] for s in segments}):
        order = sorted((s for s in segments if s.startswith(scroll + "/")),
                       key=lambda s: hashlib.sha256(("ink" + s).encode()).hexdigest())
        looked = 0
        for segment in order:
            maps = listing(segment + "/ink-detection/")
            if not maps:
                continue
            looked += 1
            if looked > 6:
                break
            volume = sorted(segments[segment], key=lambda v: "-t2" in v)[0]
            src = Source(BUCKET + quote(volume))
            if src.array(0)["shape"][0] != 109 or src.array(2)["shape"][0] != 109:
                continue
            key = newest(maps)
            try:
                share = float((load_map(key)[::4, ::4] >= INK).mean())
            except MemoryError as error:
                print(scroll, error, flush=True)
                continue
            print(scroll, segment.split("/")[-1], f"{share:.1%} ink", flush=True)
            if share >= .04:
                chosen.append(dict(scroll=scroll, volume=volume, ink=key))
                break
    (work / "plan.json").write_text(json.dumps(chosen, indent=1))


def labels(ink, shape):
    """1 ink, 0 blank, -1 ignored, on the volume's grid at a quarter of the resolution."""
    from PIL import Image
    small = np.asarray(Image.fromarray(ink).resize((shape[2] // 4, shape[1] // 4), Image.BOX))
    out = np.full(small.shape, -1, np.int8)
    out[small >= INK], out[small <= BLANK] = 1, 0
    return out


def full(data):
    return np.rint(data[:4 * LAYERS].reshape(LAYERS, 4, *data.shape[1:]).mean(1)).astype(np.uint8)


def tiles(src, lab, low, high, count, rng):
    _, _, width = src.array(2)["shape"]
    rows, cols = lab.shape[0] // (SIZE // 4), lab.shape[1] // (SIZE // 4)
    spots = [(i, j) for i in range(rows) for j in range(cols)
             if low * width <= j * SIZE and (j + 1) * SIZE <= high * width]
    wanted = []
    for i, j in spots:
        part = lab[i * 32:i * 32 + 32, j * 32:j * 32 + 32]
        if .02 <= (part == 1).mean() <= .6 and (part == 0).any():
            wanted.append((i, j))
    rng.shuffle(wanted)

    def one(spot):
        roi = (spot[0] * SIZE, spot[1] * SIZE, SIZE, SIZE)
        try:
            data = stored(src, 2, roi, 2)
        except HTTPError as error:
            if error.code != 404:
                raise
            return None
        return (roi, data[:LAYERS].copy(), full(data), lab[roi[0] // 4:roi[0] // 4 + 32, roi[1] // 4:roi[1] // 4 + 32]) \
            if (data > 0).mean() >= .9 else None
    got = []
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(wanted), 32):
            got += [t for t in pool.map(one, wanted[start:start + 32]) if t]
            if len(got) >= count:
                break
    return got[:count]


def model():
    import jax
    import jax.numpy as jnp

    widths = [(LAYERS, 32), (32, 32), (32, 48), (48, 64), (64, 64), (112, 48), (48, 1)]

    def init(key):
        keys = jax.random.split(key, len(widths))
        return [(jax.random.normal(k, (3, 3, a, b)) * (2 / (9 * a)) ** .5, jnp.zeros(b)) for k, (a, b) in zip(keys, widths)]

    def conv(x, p, stride=1, last=False):
        x = jax.lax.conv_general_dilated(x, p[0], (stride, stride), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + p[1]
        if last:
            return x
        mean, var = x.mean((1, 2), keepdims=True), x.var((1, 2), keepdims=True)
        return jax.nn.gelu((x - mean) / jnp.sqrt(var + 1e-5) * 1. + p[1])

    def apply(ps, x):
        x = conv(conv(x, ps[0]), ps[1], 2)
        quarter = conv(x, ps[2], 2)                        # 32 x 32
        deep = conv(conv(quarter, ps[3], 2), ps[4])        # 16 x 16
        deep = jnp.repeat(jnp.repeat(deep, 2, 1), 2, 2)
        return conv(conv(jnp.concatenate([quarter, deep], -1), ps[5]), ps[6], last=True)[..., 0]
    return init, apply


def ready(x):
    """uint8 tiles, layers first, to normalised float32, layers last."""
    x = x.astype(np.float32)
    x = (x - x.mean((1, 2, 3), keepdims=True)) / (x.std((1, 2, 3), keepdims=True) + 1e-3)
    return x.transpose(0, 2, 3, 1)


def train(x, y, seed, steps=1200, batch=8):
    import jax
    import jax.numpy as jnp
    import optax

    init, apply = model()
    params = init(jax.random.PRNGKey(seed))
    optimiser = optax.adam(optax.cosine_decay_schedule(1e-3, steps))
    state = optimiser.init(params)

    def loss(ps, a, b):
        keep = b >= 0
        each = optax.sigmoid_binary_cross_entropy(apply(ps, a), (b == 1).astype(jnp.float32))
        return (each * keep).sum() / jnp.maximum(keep.sum(), 1)

    @jax.jit
    def step(ps, st, a, b):
        value, grad = jax.value_and_grad(loss)(ps, a, b)
        change, st = optimiser.update(grad, st)
        return optax.apply_updates(ps, change), st, value

    rng = np.random.default_rng(seed)
    for _ in range(steps):
        pick = rng.integers(len(x), size=batch)
        a, b, turn = x[pick], y[pick], int(rng.integers(4))
        a, b = np.rot90(a, turn, (1, 2)), np.rot90(b, turn, (1, 2))
        if rng.integers(2):
            a, b = a[:, ::-1], b[:, ::-1]
        params, state, value = step(params, state, a.copy(), b.copy())
    run = jax.jit(apply)
    return lambda q: np.concatenate([np.asarray(run(params, q[i:i + 16])) for i in range(0, len(q), 16)]), float(value)


def run(work, scroll):
    (item,) = [p for p in json.loads((work / "plan.json").read_text()) if p["scroll"] == scroll]
    src = Source(BUCKET + quote(item["volume"]), work / "cache")
    lab = labels(load_map(item["ink"]), src.array(2)["shape"])
    rng = np.random.default_rng(0)
    learn, test = tiles(src, lab, 0, .6, 200, rng), tiles(src, lab, .65, 1, 80, rng)
    print(scroll, len(learn), "training tiles", len(test), "test tiles", flush=True)
    y, truth = np.stack([t[3] for t in learn]), np.stack([t[3] for t in test])
    x = {k: ready(np.stack([t[i] for t in learn])) for k, i in (("cut", 1), ("full", 2))}
    q = {k: ready(np.stack([t[i] for t in test])) for k, i in (("cut", 1), ("full", 2))}
    fixed = ready(np.stack([execute(src, window(src, 2, t[0], "xyz", force_mean=True), 8)[:LAYERS] for t in test[:16]]))
    out = {}
    for kind in ("full", "cut"):
        for seed in (0, 1):
            predict, value = train(x[kind], y, seed)
            print(scroll, kind, seed, f"loss {value:.3f}", flush=True)
            out.setdefault(f"{kind}_{kind}", []).append(predict(q[kind]))
            if kind == "full":
                out.setdefault("full_cut", []).append(predict(q["cut"]))
                out.setdefault("full_repaired", []).append(predict(fixed))
    np.savez_compressed(work / f"{scroll}.npz", truth=truth, learn=len(learn), **{k: np.mean(v, 0) for k, v in out.items()})


def figure(work, scroll, rows=6, cols=8):
    """The same models on the block of test tiles with the most ink, as pictures. Input rebuilt from level 0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (item,) = [p for p in json.loads((work / "plan.json").read_text()) if p["scroll"] == scroll]
    src = Source(BUCKET + quote(item["volume"]), work / "cache")
    shape, ink = src.array(2)["shape"], load_map(item["ink"])
    lab, rng = labels(ink, shape), np.random.default_rng(0)
    learn = tiles(src, lab, 0, .6, 200, rng)
    first = int(np.ceil(.65 * shape[2] / SIZE))
    spots = [((lab[i * 32:(i + rows) * 32, j * 32:(j + cols) * 32] == 1).mean(), i, j)
             for i in range(shape[1] // SIZE - rows + 1) for j in range(first, shape[2] // SIZE - cols + 1)]
    _, top, left = max(spots)
    parts, seen = [], []
    for i in range(rows):
        for j in range(cols):
            roi = ((top + i) * SIZE, (left + j) * SIZE, SIZE, SIZE)
            whole = execute(src, window(src, 2, roi, "xy", force_mean=True), 8)
            parts.append(full(whole))
            seen.append(whole[:LAYERS])
    out = {}
    for name, pick, data in (("full", 2, parts), ("cut", 1, seen)):
        x, y = ready(np.stack([t[pick] for t in learn])), np.stack([t[3] for t in learn])
        logit = np.mean([train(x, y, seed)[0](ready(np.stack(data))) for seed in (0, 1)], 0)
        out[name] = (1 / (1 + np.exp(-logit))).reshape(rows, cols, 32, 32).transpose(0, 2, 1, 3).reshape(rows * 32, cols * 32)
    sy, sx = ink.shape[0] / shape[1], ink.shape[1] / shape[2]
    y0, x0, h, w = top * SIZE, left * SIZE, rows * SIZE, cols * SIZE
    crop = ink[round(y0 * sy):round((y0 + h) * sy), round(x0 * sx):round((x0 + w) * sx)]
    plt.rcParams.update({"font.size": 10.5, "text.color": "#0b0b0b"})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor="#fcfcfb")
    fig.subplots_adjust(left=.02, right=.98, top=.78, bottom=.13, wspace=.04)
    for ax, title, data, top_value in zip(axes, (
            "Trained and tested on the cut copy", "Trained and tested at full depth, rebuilt by inkdepth",
            "The challenge's published ink map, used as the label"), (out["cut"], out["full"], crop), (1, 1, 255)):
        ax.imshow(data, cmap="gray", vmin=0, vmax=top_value, interpolation="bilinear")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.axis("off")
    fig.suptitle("The same small model, with and without the lost depth", x=.02, y=.96, ha="left", fontsize=15)
    fig.text(.02, .865, f"{scroll}, a part of the segment that neither model was trained on: the test block with the most ink. "
             "The depth was cut here on purpose.", color="#52514e")
    fig.text(.02, .04, "Data: Vesuvius Challenge open data, CC BY-NC 4.0. The first two panels are from models trained from scratch "
             "on 200 tiles. They are a test of the input, not a new reading.", color="#52514e", fontsize=9)
    fig.savefig(work / f"{scroll}-ink.png", dpi=110, facecolor=fig.get_facecolor())
    np.savez_compressed(work / f"figure-{scroll}.npz", **out, crop=crop)
    print("wrote", work / f"{scroll}-ink.png", "tiles from", top, left)


def auc(score, truth):
    from scipy.stats import rankdata
    keep = truth.ravel() >= 0
    s, t = score.ravel()[keep], truth.ravel()[keep] == 1
    if t.all() or not t.any():
        return np.nan
    rank = rankdata(s)
    return float((rank[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum()))


def score(work):
    for path in sorted(work.glob("PHerc*.npz")):
        d = np.load(path)
        truth, names = d["truth"], ("full_full", "cut_cut", "full_cut")
        got = {k: auc(d[k], truth) for k in names}
        rng, gaps = np.random.default_rng(0), []
        for _ in range(2000):
            i = rng.integers(len(truth), size=len(truth))
            a = {k: auc(d[k][i], truth[i]) for k in names}
            gaps.append((a["full_full"] - a["cut_cut"], a["full_full"] - a["full_cut"]))
        low, high = np.nanpercentile(gaps, (2.5, 97.5), axis=0)
        n = len(d["full_repaired"])
        print(f"{path.stem:12s} {int(d['learn'])} + {len(truth)} tiles  full {got['full_full']:.3f}  cut {got['cut_cut']:.3f}  "
              f"gain {got['full_full'] - got['cut_cut']:+.3f} [{low[0]:+.3f}, {high[0]:+.3f}]  "
              f"full model on cut input {got['full_cut']:.3f}, loses {got['full_full'] - got['full_cut']:.3f} [{low[1]:+.3f}, {high[1]:+.3f}]  "
              f"{n} tiles published {auc(d['full_full'][:n], truth[:n]):.4f} repaired {auc(d['full_repaired'], truth[:n]):.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("plan", "run", "score", "figure"))
    p.add_argument("--work", type=Path, default=Path("ink"))
    p.add_argument("--scroll")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    make_plan(a.work) if a.step == "plan" else run(a.work, a.scroll) if a.step == "run" \
        else figure(a.work, a.scroll) if a.step == "figure" else score(a.work)
