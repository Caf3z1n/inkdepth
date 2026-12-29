"""inkdepth check ZARR... | inkdepth repair ZARR OUT | inkdepth export ZARR OUT --roi Y X H W"""
import argparse
import sys

from .pyramid import Source, agreement, execute, export_zarr, levels, plan
from .repair import repair


def main(argv=None):
    parser = argparse.ArgumentParser(prog="inkdepth", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="Compare each level's depth with its own Z scale")
    c.add_argument("zarr", nargs="+", help="Local path or https address of the volume group")
    c.add_argument("--pixels", action="store_true", help="Also compare one window of level 2 with the full-size copy")
    r = sub.add_parser("repair", help="Write a damaged level again, whole and at full depth, into a new Zarr group")
    r.add_argument("zarr")
    r.add_argument("out")
    r.add_argument("--level", type=int, default=2)
    r.add_argument("--depth", choices=("xy", "xyz"), default="xy",
                   help="xy: keep every plane. xyz: also average depth by the XY factor, for equal spacing")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--allow-mismatch", action="store_true",
                   help="Rebuild even when the stored planes were not made from the full-size copy")
    e = sub.add_parser("export", help="Write one full-depth window")
    e.add_argument("zarr")
    e.add_argument("out")
    e.add_argument("--level", type=int, default=2)
    e.add_argument("--roi", type=int, nargs=4, metavar=("Y", "X", "H", "W"), required=True,
                   help="Window in pixels of the requested level")
    e.add_argument("--depth", choices=("strict", "xy", "xyz"), default="strict",
                   help="strict: refuse a damaged level. xy: keep every plane. "
                        "xyz: also bin depth by the XY factor")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--cache", help="Keep downloaded chunks here")
    a = parser.parse_args(argv)
    try:
        if a.command == "check":
            bad = 0
            for path in a.zarr:
                source = Source(path)
                made = source.meta(".zattrs").get("inkdepth", {})
                if "planes_after" in made:   # our own output holds one level and the record of its repair
                    actual = source.array(made["level"])["shape"][0]
                    if actual != made["planes_after"]:
                        print(f"DAMAGED {path}: {actual} planes stored, {made['planes_after']} expected")
                        bad += 1
                        continue
                    print(f"repaired {path}: level {made['level']}, {made['planes_after']} planes, "
                          f"{made['beyond_rounding']} of {made['compared_voxels']} surviving voxels beyond rounding")
                    continue
                rows = levels(source)
                lost = [r for r in rows if not r["healthy"]]
                print("DAMAGED" if lost else "healthy", path)
                for r in lost:
                    print(f"  level {r['level']}: {r['stored']} planes stored, {r['promised']} expected")
                pixels = agreement(source, 2) if a.pixels else None
                if a.pixels and pixels is None:
                    print("  pixels: no window with papyrus found")
                elif pixels:
                    print(f"  pixels: level 2 {'matches' if pixels['same_data'] else 'DOES NOT MATCH'} the full-size copy "
                          f"(mean difference {pixels['mean_difference']}, largest {pixels['largest_difference']})")
                bad += bool(lost) or bool(pixels and not pixels["same_data"])
            return 1 if bad else 0
        if a.command == "repair":
            def report(done, total):
                if done == total or done % 50 == 0:
                    print(f"  {done} of {total} tiles", file=sys.stderr, flush=True)
            got = repair(Source(a.zarr), a.out, a.level, depth=a.depth, workers=a.workers, allow_mismatch=a.allow_mismatch, report=report)
            print(f"{a.out}: level {a.level} has the full depth again, {got['planes_after']} planes"
                  + (" averaged in depth" if a.depth == "xyz" else "") + f" in place of the first {got['planes_before']}")
            print(f"  the planes it already had differ from the rebuild by {got['largest_difference']} of 255 at most")
            if got["unwritten_chunks"]:
                print(f"  Unwritten chunks across both levels counted as zeros: {got['unwritten_chunks']}")
            return 0
        src = Source(a.zarr, a.cache)
        p = plan(src, a.level, tuple(a.roi), a.depth)
        export_zarr(a.out, execute(src, p, a.workers), p, src.path)
        print(f"{a.out}: {p.output_depth} planes from level {p.read_level}"
              + (", level %d is damaged" % a.level if p.depth_conflict else ""))
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"inkdepth: {error}\n")
