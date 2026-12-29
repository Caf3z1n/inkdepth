"""The run on a published volume: whole or only the first rows, with a second look, and a refusal that writes nothing."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest
import zarr

from test_damaged_level import damaged  # noqa: F401


@pytest.fixture
def published(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import repair_published

    return repair_published


def run(module, path, monkeypatch, capsys, *more):
    monkeypatch.setattr(sys, "argv", ["repair_published.py", "--base", "", "--volume", str(path), *more])
    module.main()
    return json.loads(capsys.readouterr().out)


def test_whole_volume_and_second_look(published, damaged, monkeypatch, capsys):  # noqa: F811
    path, pooled = damaged
    out = run(published, path, monkeypatch, capsys)
    assert out["repaired_shape"] == list(pooled.shape) and out["rows_used"] == out["rows_in_volume"]
    assert out["largest_difference"] == 0 and out["second_look"]["stored_layers_largest_gap"] == 0
    assert out["second_look"]["lost_layers_largest_gap"] <= .5


def test_second_look_sees_a_wrong_lost_layer(published, damaged, tmp_path):  # noqa: F811
    path, pooled = damaged
    wrong = pooled.copy()
    wrong[40] = 255 - wrong[40]
    fixed = zarr.open_group(str(tmp_path / "w.zarr"), mode="w").create_dataset("2", data=wrong)
    look = published.second_look(published.Budget(str(path), 1e9), fixed, np.random.default_rng(0), 20)
    assert look["lost_layers_largest_gap"] > 1 >= look["stored_layers_largest_gap"]


def test_a_volume_whose_copies_differ_is_refused(published, damaged, monkeypatch, capsys):  # noqa: F811
    path, pooled = damaged
    level = zarr.open_group(str(path), mode="a")["2"]
    level[:] = np.roll(level[:], 3, axis=2)
    out = run(published, path, monkeypatch, capsys)
    assert "not made from the full-size copy" in out["refused"] and out["anything_written"] is False


def test_only_the_first_rows_when_the_limit_is_small(published, tmp_path, monkeypatch, capsys):
    base = np.random.default_rng(1).integers(1, 256, (65, 2048, 256), dtype=np.uint8)
    pooled = np.rint(base.reshape(65, 512, 4, 64, 4).mean((2, 4))).astype(np.uint8)
    group = zarr.open_group(str(tmp_path / "big.zarr"), mode="w")
    group.create_dataset("0", data=base, chunks=(65, 128, 128), compressor=None)
    group.create_dataset("2", data=pooled[:17], chunks=(17, 128, 128), compressor=None)
    group.attrs["multiscales"] = [dict(version="0.4", axes=[dict(name=n, type="space") for n in "zyx"], datasets=[
        dict(path=p, coordinateTransformations=[dict(type="scale", scale=[1, s, s])]) for p, s in (("0", 1), ("2", 4))])]
    total = base.size
    monkeypatch.setattr(published, "estimate", lambda src, rng: float(total))
    out = run(published, tmp_path / "big.zarr", monkeypatch, capsys, "--limit", str(total * .8 / 1e9))
    assert out["rows_used"] == 256 and out["rows_in_volume"] == 512 and out["repaired_shape"] == [65, 256, 64]
    assert out["largest_difference"] <= 1 and out["second_look"]["lost_layers_largest_gap"] <= .5


def test_listed_files_are_enough(published, tmp_path, monkeypatch, capsys):
    base = np.random.default_rng(2).integers(1, 256, (65, 1024, 1024), dtype=np.uint8)
    pooled = np.rint(base.reshape(65, 256, 4, 256, 4).mean((2, 4))).astype(np.uint8)
    group = zarr.open_group(str(tmp_path / "big.zarr"), mode="w")
    group.create_dataset("0", data=base, chunks=(65, 128, 128), compressor=None)
    group.create_dataset("2", data=pooled[:17], chunks=(17, 128, 128), compressor=None)
    group.attrs["multiscales"] = [dict(version="0.4", axes=[dict(name=n, type="space") for n in "zyx"], datasets=[
        dict(path=p, coordinateTransformations=[dict(type="scale", scale=[1, s, s])]) for p, s in (("0", 1), ("2", 4))])]
    names, part = tmp_path / "files.txt", ["--rows", "128", "--columns", "128"]
    monkeypatch.setattr(sys, "argv", ["x", "--base", "", "--volume", str(tmp_path / "big.zarr"), "--list", str(names), *part])
    published.main()
    assert capsys.readouterr().out.startswith("20 files")      # .zattrs, two .zarray, 1 + 16 chunks
    for name in names.read_text().split():
        (tmp_path / "copy" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "copy" / name).write_bytes((tmp_path / "big.zarr" / name).read_bytes())
    out = run(published, tmp_path / "copy", monkeypatch, capsys, *part)
    assert out["repaired_shape"] == [65, 128, 128] and out["largest_difference"] <= 1
    (tmp_path / "copy" / "0" / "0.1.1").unlink()               # a file that was not downloaded is not taken for blank papyrus
    assert "refused" in run(published, tmp_path / "copy", monkeypatch, capsys, *part)


def test_local_copy_with_unavailable_coarser_levels(published, damaged, tmp_path, monkeypatch, capsys):  # noqa: F811
    path, pooled = damaged
    group = zarr.open_group(str(path), mode="a")
    scales = group.attrs["multiscales"]
    scales[0]["datasets"].append(dict(path="3", coordinateTransformations=[dict(type="scale", scale=[1, 8, 8])]))
    group.attrs["multiscales"] = scales
    names = tmp_path / "keys.txt"
    args = ["x", "--base", str(path), "--volume", "", "--rows", "40", "--columns", "44"]
    monkeypatch.setattr(sys, "argv", [*args, "--list", str(names)])
    published.main()
    capsys.readouterr()
    assert "3/.zarray" not in names.read_text().splitlines()
    monkeypatch.setattr(sys, "argv", args)
    published.main()
    out = json.loads(capsys.readouterr().out)
    assert (out["layers_stored"], out["layers_promised"]) == (17, 65)
    assert out["repaired_shape"] == list(pooled.shape)


def test_a_part_from_the_middle(published, tmp_path, monkeypatch, capsys):
    base = np.zeros((65, 2048, 2560), np.uint8)
    base[:, 1024:1536, 1024:1536] = np.random.default_rng(3).integers(1, 256, (65, 512, 512), dtype=np.uint8)
    pooled = np.rint(base.reshape(65, 512, 4, 640, 4).mean((2, 4))).astype(np.uint8)
    group = zarr.open_group(str(tmp_path / "big.zarr"), mode="w")
    group.create_dataset("0", data=base, chunks=(65, 128, 128), compressor=None)
    group.create_dataset("2", data=pooled[:17], chunks=(17, 128, 128), compressor=None, dimension_separator="/")
    group.attrs["multiscales"] = [dict(version="0.4", axes=[dict(name=n, type="space") for n in "zyx"], datasets=[
        dict(path=p, coordinateTransformations=[dict(type="scale", scale=[1, s, s])]) for p, s in (("0", 1), ("2", 4))])]
    part = ["--rows", "128", "--columns", "128", "--centre"]
    out = run(published, tmp_path / "big.zarr", monkeypatch, capsys, *part)
    assert out["starts_at"] == [256, 256] and out["non_empty_lost_layers"] == 1 and out["largest_difference"] <= 1
    assert out["non_empty_stored_layers"] > .99
    assert out["second_look"]["stored_layers_largest_gap"] <= 1 and out["second_look"]["lost_layers_largest_gap"] <= .5
    names = tmp_path / "files.txt"
    monkeypatch.setattr(sys, "argv", ["x", "--base", "", "--volume", str(tmp_path / "big.zarr"), "--list", str(names), *part])
    published.main()
    capsys.readouterr()
    listed = names.read_text().split()
    assert "2/0/2/2" in listed and {"0/0.8.8", "0/0.11.11"} <= set(listed) and "0/0.7.8" not in listed
    group["2"][:, 256:384, 256:384] = np.roll(pooled[:17, 256:384, 256:384], 1, 0)
    assert "refused" in run(published, tmp_path / "big.zarr", monkeypatch, capsys, *part)
    corner = run(published, tmp_path / "big.zarr", monkeypatch, capsys, "--rows", "128", "--columns", "128")
    assert "refused" not in corner and corner["non_empty_stored_layers"] == 0     # a blank corner shows nothing about the volume
