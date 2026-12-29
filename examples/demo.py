"""See the defect and the repair on one public window. Nothing is uploaded.

    pip install ".[demo]"
    python examples/demo.py            # downloads about 230 MB, writes demo.png

The window is a healthy one of PHerc. 9B. Its small copy is cut here on purpose, the way villa #2107
describes, so that the rebuild can be compared with the published copy, which serves as the answer.
"""
import argparse
import io
import time
from urllib.request import urlopen

import numpy as np

from inkdepth import DepthView, Source
from inkdepth.pyramid import stored

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SEGMENT = "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
VOLUME = "surface-volumes/2.401um-0.35m-77keV-volume-20250820154339.zarr"
INK = ("ink-detection/PHerc0009B-20250919125754-8.64um-1.2m-116keV-volume-20250521125136-"
       "20261128161652-reader-v4-tile384-stride192.tif")


class Cut:
    """The volume as a damaged copy would present it: level 2 keeps the first quarter of its layers."""

    def __init__(self, source):
        self.meta, self.chunk, self.full = source.meta, source.chunk, source

    def array(self, level):
        a = self.full.array(level)
        return a if level != 2 else dict(a, shape=[(a["shape"][0] + 3) // 4, *a["shape"][1:]])


def ink_map(roi, shape):
    """The ink map that the challenge published for this segment, cropped to the same window."""
    import tifffile
    whole = tifffile.imread(io.BytesIO(urlopen(BUCKET + SEGMENT + INK, timeout=120).read()))
    y, x, h, w = roi
    sy, sx = whole.shape[0] / shape[1], whole.shape[1] / shape[2]
    return whole[round(y * sy):round((y + h) * sy), round(x * sx):round((x + w) * sx)]


def draw(path, published, seen, rebuilt, ink):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": "#0b0b0b"})
    fig = plt.figure(figsize=(12, 7.9), facecolor="#fcfcfb")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 2), hspace=.12, wspace=.08,
                            left=.05, right=.98, top=.86, bottom=.07)
    depth, row, low, high = len(rebuilt), rebuilt.shape[1] // 2, *np.percentile(rebuilt, (1, 99.7))
    look = dict(cmap="gray", vmin=low, vmax=high)
    side = np.full((depth, rebuilt.shape[2]), np.nan)
    side[:len(seen)] = seen[:, row]
    for i, (title, data) in enumerate((
            (f"What a cut copy gives: {len(seen)} of {depth} layers", side),
            (f"Rebuilt by inkdepth: {depth} of {depth}", rebuilt[:, row]),
            (f"Published copy: {depth} of {depth}", published[:, row]))):
        ax = fig.add_subplot(grid[0, i], facecolor="#f0efec")
        ax.imshow(data, aspect="auto", interpolation="nearest", **look)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([0, depth // 2, depth - 1] if i == 0 else [])
        if i == 0:
            ax.set_ylabel("layer")
            ax.text(rebuilt.shape[2] / 2, (len(seen) + depth) / 2, "never read, and nothing says so",
                    ha="center", va="center")
        ax.spines[:].set_visible(False)
    for i, (title, data, style) in enumerate((
            (f"Middle layer of the cut copy, really layer {len(seen) // 2}", seen[len(seen) // 2], look),
            (f"Middle layer after the rebuild, layer {depth // 2}", rebuilt[depth // 2], look),
            ("The challenge's own ink map, same window", ink, dict(cmap="gray")))):
        ax = fig.add_subplot(grid[1, i])
        ax.imshow(data, interpolation="nearest", **style)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.axis("off")
    fig.suptitle("A surface volume whose small copy lost its depth, before and after", x=.05, ha="left",
                 fontsize=15, y=.965)
    fig.text(.05, .905, "Top: a slice through the sheet. Bottom: the sheet seen from above. PHerc. 9B, 2.4 µm scan at "
             "level 2. The depth was cut here on purpose.", color="#52514e")
    fig.text(.05, .02, "Data: Vesuvius Challenge open data, CC BY-NC 4.0. The ink map comes from another scan of the "
             "same segment.\nIt shows where the writing is. inkdepth did not produce it.",
             color="#52514e", fontsize=9)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roi", type=int, nargs=4, default=(4688, 2980, 320, 320), metavar=("Y", "X", "H", "W"))
    p.add_argument("--cache", default="data")
    p.add_argument("--out", default="demo.png")
    a = p.parse_args()
    source, (y, x, h, w) = Source(BUCKET + SEGMENT + VOLUME, a.cache), a.roi
    published = stored(source, 2, tuple(a.roi), 4)
    cut = Cut(source)
    start = time.perf_counter()
    rebuilt = DepthView(cut, 2, "xy", workers=2)[:, y:y + h, x:x + w]
    seconds = time.perf_counter() - start
    seen = published[:cut.array(2)["shape"][0]]
    gap = np.abs(rebuilt.astype(int) - published)
    print(f"cut copy: {len(seen)} of {len(published)} layers")
    print(f"rebuilt:  {len(rebuilt)} layers in {seconds:.1f} s, download included the first time")
    print(f"against the published copy: largest difference {gap.max()} of 255, {(gap == 0).mean():.1%} identical")
    draw(a.out, published, seen, rebuilt, ink_map(a.roi, source.array(2)["shape"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
