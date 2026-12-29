"""Read-only, bounded-memory XYZ reconstruction for Villa's padded bbox functions."""
from collections import OrderedDict
from operator import index
import numpy as np

from .pyramid import _tile_limit, execute, plan


class DepthView:
    """One immutable source per view. Use one view per worker.

    Supports positive unit-stride Z,Y,X slices and read_regions(start/size pairs).
    Positions refer to the requested level. A tile is always pooled on the global
    output grid, even when the requested rectangle begins between chunk boundaries.
    """
    dtype = np.dtype("uint8")
    ndim = 3

    def __init__(self, source, level=2, intent="strict", *, cache_bytes=8 << 20,
                 tile=128, workers=1):
        if type(tile) is not int or not 1 <= tile <= 512:
            raise ValueError("tile must be an integer in [1, 512]")
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("invalid cache budget")
        if type(workers) is not int or not 1 <= workers <= 2:
            raise ValueError("expected one or two workers")
        probe = plan(source, level, (0, 0, 1, 1), intent)
        self.shape = (probe.output_depth, *probe.stored_shape_zyx[1:])
        self.read_level = probe.read_level
        self.factors = probe.output_factors_zyx
        self._source, self._level, self._intent = source, level, intent
        self._tile, self._workers, self._limit = min(tile, _tile_limit(probe)), workers, cache_bytes
        self._cache = OrderedDict()
        self.hits = self.misses = self.resident_bytes = 0

    def _fill(self, key, pieces):
        def copy(i, j, value):
            for dst, (z, y, x) in pieces:
                dst[...] = value[z, y.start-i:y.stop-i, x.start-j:x.stop-j]

        # Union bounding box inside this output tile, in tile-relative coordinates.
        # One partial rectangle per grid key. Never treat its edges as padded data.
        y0 = min(s[1].start for _, s in pieces)
        y1 = max(s[1].stop for _, s in pieces)
        x0 = min(s[2].start for _, s in pieces)
        x1 = max(s[2].stop for _, s in pieces)
        if key in self._cache:
            i, j, old = self._cache[key]
            if i <= y0 and j <= x0 and i + old.shape[1] >= y1 and j + old.shape[2] >= x1:
                self._cache.move_to_end(key)
                self.hits += 1
                return copy(i, j, old)
        roi = (key[0] + y0, key[1] + x0, y1-y0, x1-x0)
        request = plan(self._source, self._level, roi, self._intent)
        # Separate distant windows if their enclosing box costs more chunk reads.
        # Every piece needs at least one chunk, so dense batches skip this check.
        if 1 < len(pieces) < len(request.chunks):
            cost = 0
            for _, (_, y, x) in pieces:
                sub = (key[0]+y.start, key[1]+x.start, y.stop-y.start, x.stop-x.start)
                cost += len(plan(self._source, self._level, sub, self._intent).chunks)
                if cost >= len(request.chunks):
                    break
            if cost < len(request.chunks):
                for piece in pieces:
                    self._fill(key, [piece])
                return
        self.misses += 1
        value = execute(self._source, request, workers=self._workers)
        value.flags.writeable = False
        if value.nbytes <= self._limit:
            if key in self._cache:
                self.resident_bytes -= self._cache.pop(key)[2].nbytes
            while self.resident_bytes + value.nbytes > self._limit or len(self._cache) >= 4096:
                self.resident_bytes -= self._cache.popitem(last=False)[1][2].nbytes
            self._cache[key] = y0, x0, value
            self.resident_bytes += value.nbytes
        copy(y0, x0, value)

    def __getitem__(self, selection):
        if not isinstance(selection, tuple) or len(selection) != 3:
            raise TypeError("expected three slices")
        if not all(isinstance(s, slice) and s.step in (1, None) for s in selection):
            raise TypeError("only unit-stride slices are supported")
        ranges = [s.indices(n) for s, n in zip(selection, self.shape)]
        start = tuple(a for a, _, _ in ranges)
        size = tuple(max(0, b-a) for a, b, _ in ranges)
        if not all(size):
            return np.empty(size, self.dtype)
        return self.read_regions([(start, size)])[0]

    def read_regions(self, regions, *, out=None):
        """Fill caller arrays, including padded strided views, in supplied order."""
        regions = [(tuple(map(index, start)), tuple(map(index, size))) for start, size in regions]
        total = intersections = 0
        t = self._tile
        for start, size in regions:
            if len(start) != 3 or len(size) != 3 or any(
                a < 0 or n <= 0 or a+n > dim for a, n, dim in zip(start, size, self.shape)
            ):
                raise ValueError("invalid in-bounds ZYX region")
            total += size[0] * size[1] * size[2]
            _, y, x = start
            _, h, w = size
            intersections += ((y+h-1)//t - y//t + 1) * ((x+w-1)//t - x//t + 1)
            if intersections > 32768:
                raise ValueError("too many tile intersections, split the batch")
        if total > 128 << 20:
            raise ValueError("batch output exceeds 128 MiB")
        supplied = out is not None
        if out is None:
            out = [np.empty(size, self.dtype) for _, size in regions]
        if len(out) != len(regions):
            raise ValueError("one output per region required")
        for dst, (_, size) in zip(out, regions):
            if dst.shape != size or dst.dtype != self.dtype or not dst.flags.writeable:
                raise ValueError("invalid output buffer")
        # Tile order must not change which write wins in overlapping buffers.
        if supplied and len(out) > 1:
            bounds = sorted(np.lib.array_utils.byte_bounds(dst) for dst in out)
            if any(end > start for (_, end), (start, _) in zip(bounds, bounds[1:])):
                for region, dst in zip(regions, out):
                    self.read_regions([region], out=[dst])
                return out
        # Group by output tile, then compare the enclosing box with separate reads.
        jobs = {}
        for dst, ((z, y, x), (d, h, w)) in zip(out, regions):
            for ty in range(y//t*t, y+h, t):
                for tx in range(x//t*t, x+w, t):
                    a, b = max(y, ty), min(y+h, ty+t)
                    u, v = max(x, tx), min(x+w, tx+t)
                    jobs.setdefault((ty, tx), []).append((
                        dst[:, a-y:b-y, u-x:v-x],
                        np.s_[z:z+d, a-ty:b-ty, u-tx:v-tx],
                    ))
        for key, pieces in jobs.items():
            self._fill(key, pieces)
        return out
