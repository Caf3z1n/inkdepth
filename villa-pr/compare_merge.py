"""Run villa's merge_predictions before and after the patch on the same real maps.

    python compare_merge.py VILLA_BEFORE VILLA_AFTER FOLDER [--stand-in]

FOLDER has one subfolder per segment with prediction TIFFs of one grid whose names end in
_forward.tif. Each side runs in its own process. --stand-in replaces vc_reader.images with
tifffile when vc_reader is not built, so file times then describe tifffile, not vc_reader.
"""
import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import types
from pathlib import Path


def side(root, folder, stand_in):
    import numpy as np
    sys.path.insert(0, str(Path(root) / "vesuvius" / "src"))
    if stand_in:
        import tifffile
        images = types.ModuleType("vc_reader.images")
        images.memmap = lambda p: tifffile.memmap(p, mode="r")
        images.read = lambda p, page=0: tifffile.imread(p, key=page)
        images.write_tiff = lambda p, a, compression=None: tifffile.imwrite(p, a, compression=compression)
        package = types.ModuleType("vc_reader")
        package.images = images
        sys.modules.update({"vc_reader": package, "vc_reader.images": images})
    from vc_reader import images
    from vesuvius.ink_detection.preprocessing import merge_predictions as m
    files = sorted(Path(folder).glob("*_forward.tif"))
    maps = [m.normalize_chunk_to_u8(m.normalize_prediction_array(images.read(f, page=0), path=f)) for f in files]
    rows = m.choose_row_chunk_size(maps[0].shape[1], len(maps))

    def vote():
        return np.concatenate([m.merge_confidence_vote_chunk([a[i:i + rows] for a in maps])
                               for i in range(0, len(maps[0]), rows)])

    clock = []
    for _ in range(5):
        t = time.perf_counter()
        out = vote()
        clock.append(time.perf_counter() - t)
    tracemalloc.start()
    vote()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    whole = []
    for _ in range(3):
        with tempfile.TemporaryDirectory() as tmp:
            preds = Path(tmp) / "preds"
            preds.mkdir()
            for f in files:
                shutil.copy(f, preds)
            t = time.perf_counter()
            m.main([tmp, "--workers", "1", "--direction", "forward"])
            whole.append(time.perf_counter() - t)
            merged = images.read(next(preds.glob("merged_*")), page=0)
    print(json.dumps(dict(maps=len(maps), shape=maps[0].shape, vote_s=statistics.median(clock), first_s=clock[0],
                          peak_mb=peak / 1e6, command_s=statistics.median(whole),
                          sha256=hashlib.sha256(out.tobytes()).hexdigest(),
                          file_sha256=hashlib.sha256(np.ascontiguousarray(merged).tobytes()).hexdigest())))


if __name__ == "__main__":
    if sys.argv[1] == "--side":
        side(sys.argv[2], sys.argv[3], sys.argv[4] == "True")
        raise SystemExit
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("folder", type=Path)
    p.add_argument("--stand-in", action="store_true")
    a = p.parse_args()
    for case in sorted(f for f in a.folder.iterdir() if f.is_dir()):
        got = [json.loads(subprocess.run([sys.executable, __file__, "--side", root, str(case), str(a.stand_in)],
                                         check=True, capture_output=True, text=True).stdout.splitlines()[-1])
               for root in (a.before, a.after)]
        b, c = got
        equal = b["sha256"] == c["sha256"] and b["file_sha256"] == c["file_sha256"]
        print(f"{case.name:12s} {b['maps']} maps {b['shape'][0]}x{b['shape'][1]}  {'identical' if equal else 'DIFFERENT'}  "
              f"vote {b['vote_s']:.2f} -> {c['vote_s']:.2f} s ({b['vote_s'] / c['vote_s']:.1f}x)  "
              f"peak {b['peak_mb']:.0f} -> {c['peak_mb']:.0f} MB  command {b['command_s']:.2f} -> {c['command_s']:.2f} s", flush=True)
