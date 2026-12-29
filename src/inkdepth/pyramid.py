"""Read a small full-depth window from a ZYX Zarr v2 surface volume.

When the requested pyramid level lost part of its depth, the window is rebuilt from
level 0. When the level is healthy, it is read as stored.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from math import ceil, isqrt, prod
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import urlopen

from numcodecs import blosc
import numpy as np


# Published copies are halved in steps and the rebuild averages once. In healthy volumes that is one grey level.
MAX_ROUNDING = 1
_MAX_CHUNK_BYTES = 32 << 20
_MAX_WINDOW_BYTES = 128 << 20


class Source:
    """Public HTTPS or local Zarr. A missing chunk is not proof of blank papyrus."""

    def __init__(self, path, cache=None):
        self.path = str(path).rstrip("/")
        if "://" in self.path and not self.path.startswith("https://"):
            raise ValueError("use a local path or a public HTTPS URL")
        self.cache = (
            None
            if cache is None or not self.path.startswith("https://")
            else Path(cache) / hashlib.sha256(self.path.encode()).hexdigest()
        )
        self.fetches = {}

    def get(self, key):
        if key.startswith("/") or ".." in key or "\\" in key or ":" in key:
            raise ValueError(f"unsafe key: {key}")   # keys can come from remote metadata
        if self.cache is not None:
            cached = self.cache / key
            if cached.is_file():
                return cached.read_bytes()
        if self.path.startswith("https://"):
            for attempt in range(3):
                try:
                    with urlopen(f"{self.path}/{key}", timeout=45) as r:
                        if r.status != 200:
                            raise IOError(f"expected 200, got {r.status}")
                        data = r.read(32 * 1024**2 + 1)
                        length = r.headers.get("Content-Length")
                    if len(data) > 32 * 1024**2:
                        raise ValueError(f"object exceeds 32 MiB ceiling: {key}")
                    if length is not None and int(length) != len(data):   # read(n) returns short without an error
                        raise OSError(f"cut short: {key}, {len(data)} of {length} bytes")
                    break
                except OSError as exc:
                    if (
                        attempt == 2
                        or isinstance(exc, HTTPError)
                        and exc.code in (401, 403, 404)
                    ):
                        raise
                    time.sleep(2**attempt)
        else:
            data = (Path(self.path) / key).read_bytes()
        self.fetches[key] = dict(
            size=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
        if self.cache is not None:
            cached.parent.mkdir(exist_ok=True, parents=True)
            from tempfile import NamedTemporaryFile

            with NamedTemporaryFile(dir=cached.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(cached)
        return data

    @lru_cache(maxsize=32)
    def meta(self, key):
        return json.loads(self.get(key))

    def array(self, level):
        a = self.meta(f"{level}/.zarray")
        for key in ("shape", "chunks"):
            if len(a[key]) != 3 or any(type(n) is not int or n < 1 for n in a[key]):
                raise ValueError(f"invalid {key}")
        if (
            a["zarr_format"] != 2
            or a["dtype"] != "|u1"
            or a["order"] != "C"
            or a["filters"]
            or a.get("dimension_separator", ".") not in (".", "/")
            or prod(a["chunks"]) > _MAX_CHUNK_BYTES
            or a["compressor"] is not None
            and a["compressor"]["id"] != "blosc"
        ):
            raise ValueError("requires C-order uint8 Zarr v2, raw or Blosc, no filters")
        return a

    def chunk(self, level, key):
        a = self.array(level)
        blob = self.get(key)
        expected = prod(a["chunks"])
        if a["compressor"] is not None:
            # Blosc trusts its header and does not always notice a file that ends early, so check both sizes here.
            if (len(blob) < 16 or int.from_bytes(blob[4:8], "little") != expected
                    or int.from_bytes(blob[12:16], "little") != len(blob)):
                raise ValueError(f"unexpected Blosc size, the chunk may be cut short: {key}")
            blob = blosc.decompress(blob)
        if len(blob) != expected:
            raise ValueError(f"wrong byte count: {key}")
        return np.frombuffer(blob, np.uint8).reshape(a["chunks"])


def ratios(attrs, level):
    """Level-zero-relative integer scales, same origin. Never infer micrometers."""
    (group,) = attrs["multiscales"]
    axes = group["axes"]
    if (not isinstance(axes, list) or [a["name"] for a in axes] != ["z", "y", "x"]
            or group.get("coordinateTransformations")):
        raise ValueError("requires axes z,y,x and per-level transforms")

    def scale(i):
        (d,) = [d for d in group["datasets"] if d["path"] == str(i)]
        transforms = d["coordinateTransformations"]
        if [t["type"] for t in transforms] not in (["scale"], ["scale", "translation"]):
            raise ValueError("unsupported transform")
        if len(transforms) == 2 and transforms[1]["translation"] != [0, 0, 0]:
            raise ValueError("translated grid is ambiguous")
        s = np.asarray(transforms[0]["scale"], dtype=float)
        if s.shape != (3,) or not np.isfinite(s).all() or np.any(s <= 0):
            raise ValueError("invalid scale")
        return s

    with np.errstate(over="ignore"):
        f = scale(level) / scale(0)
    rounded = np.round(f)
    if (
        not np.isfinite(f).all() or np.any(rounded < 1)
        or not np.allclose(f, rounded, atol=1e-8, rtol=0)
        or rounded[1] != rounded[2]
    ):
        raise ValueError("requires integer scale factors and equal XY factors")
    return tuple(map(int, rounded))


@dataclass(frozen=True)
class Plan:
    level: int
    intent: str
    declared_zyx: tuple
    stored_shape_zyx: tuple
    base_shape_zyx: tuple
    depth_conflict: bool
    read_level: int
    read_roi_yxhw: tuple
    output_roi_yxhw: tuple
    output_factors_zyx: tuple
    output_depth: int
    chunks: tuple
    decoded_input_bytes: int


def plan(src, level, roi, intent="strict", *, force_mean=False):
    """The ROI is in target-level XY. All Z planes are returned."""
    if type(level) is not int or level < 1 or intent not in ("strict", "xy", "xyz"):
        raise ValueError("positive integer level and intent strict, xy or xyz required")
    base = tuple(src.array(0)["shape"])
    stored = tuple(src.array(level)["shape"])
    dz, fy, fx = ratios(src.meta(".zattrs"), level)
    if stored[1:] != (ceil(base[1] / fy), ceil(base[2] / fx)):
        raise ValueError("ambiguous XY shape/scale mismatch")
    y, x, h, w = _checked_roi(roi, stored)
    conflict = stored[0] != ceil(base[0] / dz)
    if conflict and intent == "strict":
        raise ValueError(
            f"depth conflict: L0={base[0]}, L{level}={stored[0]}, z ratio={dz}; "
            "choose xy to keep every Z plane or xyz to bin Z like XY"
        )
    zf = {"strict": dz, "xy": 1, "xyz": fy}[intent]
    native = not force_mean and not conflict and zf == dz
    read = level if native else 0
    region = (
        tuple(roi)
        if native
        else (
            y * fy,
            x * fx,
            min(h * fy, base[1] - y * fy),
            min(w * fx, base[2] - x * fx),
        )
    )
    a = src.array(read)
    chunks = _chunks(a, read, region)
    return Plan(
        level,
        intent,
        (dz, fy, fx),
        stored,
        base,
        conflict,
        read,
        region,
        tuple(roi),
        (zf, fy, fx),
        ceil(base[0] / zf),
        chunks,
        len(chunks) * prod(a["chunks"]),
    )


def _checked_roi(roi, shape):
    if len(roi) != 4 or any(type(n) is not int for n in roi):
        raise ValueError("integer y,x,height,width required")
    y, x, h, w = roi
    if min(y, x) < 0 or min(h, w) < 1 or y + h > shape[1] or x + w > shape[2]:
        raise ValueError("outside stored XY grid")
    return y, x, h, w


def _tile_limit(p):
    """Square output tile that fits the input budget, even away from edges."""
    depth = p.base_shape_zyx[0] if not p.read_level else p.stored_shape_zyx[0]
    factor = p.declared_zyx[1] if not p.read_level else 1
    return max(1, isqrt(_MAX_WINDOW_BYTES // depth) // factor)


def _chunks(a, level, region):
    y, x, h, w = region
    if a["shape"][0] * h * w > _MAX_WINDOW_BYTES:
        raise ValueError("read window too large for a small ROI, use smaller tiles")
    cz, cy, cx = a["chunks"]
    sep = a.get("dimension_separator", ".")
    return tuple(
        (f"{level}/" + sep.join(map(str, (i, j, k))), i * cz, j * cy, k * cx)
        for i in range(ceil(a["shape"][0] / cz))
        for j in range(y // cy, ceil((y + h) / cy))
        for k in range(x // cx, ceil((x + w) / cx))
    )


def _region(src, level, region, chunks, workers):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("choose 1..8 workers")
    y, x, h, w = region
    depth = src.array(level)["shape"][0]
    out = np.empty((depth, h, w), dtype=np.uint8)
    with ThreadPoolExecutor(workers) as pool:
        # Keep the number of pending allocations bounded even on very thin ROIs.
        for start in range(0, len(chunks), workers):
            batch = chunks[start : start + workers]
            for (_, iz, iy, ix), block in zip(
                batch, pool.map(lambda c: src.chunk(level, c[0]), batch)
            ):
                end = min(depth, iz + block.shape[0])
                y0, y1 = max(y, iy), min(y + h, iy + block.shape[1])
                x0, x1 = max(x, ix), min(x + w, ix + block.shape[2])
                out[iz:end, y0 - y : y1 - y, x0 - x : x1 - x] = block[
                    : end - iz, y0 - iy : y1 - iy, x0 - ix : x1 - ix
                ]
    return out


def pool_mean(block, factors):
    """One rounded mean per valid box, including partial edges, no zero padding."""
    # Integer sums are exact under the 128 MiB input cap. Divide once, round ties to even.
    counts = 1
    for axis in (2, 1, 0):
        factor = factors[axis]
        if factor == 1:
            continue
        n = block.shape[axis]
        starts = np.arange(0, n, factor)
        block = np.add.reduceat(block, starts, axis=axis, dtype=np.uint64)
        shape = [1, 1, 1]
        shape[axis] = len(starts)
        counts = counts * np.minimum(factor, n - starts).reshape(shape)
    return np.rint(block / counts).astype(np.uint8)


def execute(src, p, workers=1):
    data = _region(src, p.read_level, p.read_roi_yxhw, p.chunks, workers)
    if p.read_level == 0:
        data = pool_mean(data, p.output_factors_zyx)
    if data.shape != (p.output_depth, *p.output_roi_yxhw[2:]):
        raise ValueError("unexpected output geometry")
    return data


def stored(src, level, roi, workers=1):
    """The planes a level really holds, whatever its metadata promises."""
    a = src.array(level)
    roi = _checked_roi(roi, a["shape"])
    return _region(src, level, roi, _chunks(a, level, roi), workers)


def _comparison_plan(src, level, intent="xy"):
    p = plan(src, level, (0, 0, 1, 1), intent, force_mean=True)
    if p.stored_shape_zyx[0] > ceil(p.base_shape_zyx[0] / p.declared_zyx[0]):
        raise ValueError("cannot compare extra planes beyond the declared depth")
    return p


def agreement(src, level, size=64, tries=12, seed=0, workers=4):
    """Do the stored planes of a level still come from level 0? Compares one window on papyrus.

    A healthy level differs by rounding only. A larger difference means that the level and the
    full-size copy were made from different data, and only their owner can say which one is right.
    Returns None when no window with papyrus was found.
    """
    probe = _comparison_plan(src, level)
    _, h, w = probe.stored_shape_zyx
    rng = np.random.default_rng(seed)
    size = min(size, h, w, _tile_limit(probe))
    for _ in range(tries):
        roi = (int(rng.integers(h - size + 1)), int(rng.integers(w - size + 1)), size, size)
        p = plan(src, level, roi, "xy", force_mean=True)
        try:
            block = _region(src, 0, p.read_roi_yxhw, p.chunks, workers)
            whole = pool_mean(block, p.declared_zyx)
            kept = stored(src, level, roi, workers)
        except (HTTPError, FileNotFoundError) as error:
            if isinstance(error, HTTPError) and error.code != 404:
                raise
            continue
        if (whole > 0).mean() < 0.8:
            continue
        d = np.abs(kept.astype(int) - whole[: len(kept)])
        return dict(level=level, window=roi, mean_difference=round(float(d.mean()), 2), largest_difference=int(d.max()),
                    same_data=bool(d.max() <= MAX_ROUNDING))
    return None


def _check_destination(dest, source):
    if not str(source).startswith("https://") and dest.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("output must be outside the source volume")


def export_zarr(dest, data, p, source):
    """Write a new Zarr v2 group with one array at 0 and a record of what was read."""
    import zarr

    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    _check_destination(dest, source)
    tmp = dest.with_name(dest.name + ".partial")
    tmp.mkdir(parents=False, exist_ok=False)
    info = dict(asdict(p), source=str(source), sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                kernel="stored" if p.read_level else "level 0 box mean, ties to even")
    group = zarr.open_group(str(tmp), mode="a")
    group.create_dataset("0", data=data, chunks=(min(len(data), _MAX_CHUNK_BYTES // (128 * 128)), 128, 128))
    group.attrs["inkdepth"] = json.loads(json.dumps(info))
    if not np.array_equal(zarr.open_group(str(tmp), mode="r")["0"][:], data):
        raise OSError(f"round trip failed, inspect {tmp}")
    tmp.rename(dest)


def levels(src):
    """One row per level: stored depth against the depth its own Z scale promises."""
    base = src.array(0)["shape"][0]
    (group,) = src.meta(".zattrs")["multiscales"]
    if not group["datasets"]:
        raise ValueError("expected at least one dataset")
    rows = []
    for entry in group["datasets"]:
        level = int(entry["path"])
        dz, fy, _ = ratios(src.meta(".zattrs"), level)
        stored, promised = src.array(level)["shape"][0], ceil(base / dz)
        rows.append(dict(level=level, stored=stored, promised=promised, z_factor=dz,
                         xy_factor=fy, healthy=stored == promised))
    return rows
