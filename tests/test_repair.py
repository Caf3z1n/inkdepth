"""A repaired level is whole, checks itself, and never replaces or guesses."""
from importlib import import_module

import numpy as np
import pytest
import zarr

from inkdepth import Source, levels, repair
from inkdepth.cli import main
from test_damaged_level import damaged  # noqa: F401


def test_the_whole_level_comes_back(damaged, tmp_path, capsys):  # noqa: F811
    path, pooled = damaged
    out = tmp_path / "fixed.zarr"
    assert main(["repair", str(path), str(out)]) == 0
    group = zarr.open_group(str(out), mode="r")
    np.testing.assert_array_equal(group["2"][:], pooled)
    (dataset,) = group.attrs["multiscales"][0]["datasets"]
    assert dataset["path"] == "2" and dataset["coordinateTransformations"][0]["scale"] == [1, 4, 4]
    assert group.attrs["inkdepth"]["planes_before"] == 17 and group.attrs["inkdepth"]["beyond_rounding"] == 0
    assert "65 planes in place of the first 17" in capsys.readouterr().out
    assert main(["check", str(out)]) == 0 and capsys.readouterr().out.startswith("repaired")
    assert [r["healthy"] for r in levels(Source(path))] == [True, False]   # the source is untouched
    with pytest.raises(FileExistsError):
        repair(Source(path), out)


def test_equal_spacing_averages_depth_too(damaged, tmp_path):  # noqa: F811
    path, _ = damaged
    base = zarr.open_group(str(path), mode="r")["0"][:]
    record = repair(Source(path), tmp_path / "fixed.zarr", depth="xyz")
    group = zarr.open_group(str(tmp_path / "fixed.zarr"), mode="r")
    want = np.rint(base[:64].reshape(16, 4, 40, 4, 44, 4).mean((1, 3, 5))).astype(np.uint8)
    np.testing.assert_array_equal(group["2"][:16], want)
    np.testing.assert_array_equal(group["2"][16], np.rint(base[64].reshape(40, 4, 44, 4).mean((1, 3))).astype(np.uint8))
    assert group["2"].shape == (17, 40, 44) and record["beyond_rounding"] == 0
    assert group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"] == [4, 4, 4]


def test_one_wrong_voxel_stops_it(damaged, tmp_path):  # noqa: F811
    path, pooled = damaged
    level = zarr.open_group(str(path), mode="a")["2"]
    level[16, 39, 43] = int(pooled[16, 39, 43]) ^ 64
    out = tmp_path / "fixed.zarr"
    with pytest.raises(ValueError, match="not made from the full-size copy"):
        repair(Source(path), out)
    assert not out.exists() and not (tmp_path / "fixed.zarr.partial").exists()
    assert repair(Source(path), out, allow_mismatch=True)["beyond_rounding"] == 1


def test_a_broken_read_leaves_nothing_behind(damaged, tmp_path):  # noqa: F811
    path, pooled = damaged
    chunk = path / "0" / "1.1.1"
    good = chunk.read_bytes()
    chunk.write_bytes(good[:40])
    with pytest.raises((ValueError, RuntimeError)):
        repair(Source(path), tmp_path / "fixed.zarr")
    assert not (tmp_path / "fixed.zarr.partial").exists()
    chunk.write_bytes(good)
    assert repair(Source(path), tmp_path / "fixed.zarr")["beyond_rounding"] == 0


def test_a_healthy_level_is_left_alone(damaged, tmp_path):  # noqa: F811
    path, pooled = damaged
    group = zarr.open_group(str(path), mode="a")
    del group["2"]
    group.create_dataset("2", data=pooled, chunks=(32, 64, 64))
    with pytest.raises(ValueError, match="nothing to repair"):
        repair(Source(path), tmp_path / "fixed.zarr")


def test_unwritten_chunks_are_zero_and_counted(tmp_path):
    base = np.random.default_rng(5).integers(1, 256, (65, 512, 256), dtype=np.uint8)
    base[:, 256:] = 0
    pooled = np.rint(base.reshape(65, 128, 4, 64, 4).mean((2, 4))).astype(np.uint8)
    path = tmp_path / "volume.zarr"
    group = zarr.open_group(str(path), mode="w")
    for level, data in ((0, base), (2, pooled[:17])):
        group.create_dataset(str(level), data=data, chunks=(65, 128, 128), fill_value=0, write_empty_chunks=False)
    group.attrs["multiscales"] = [dict(axes=[dict(name=a, type="space") for a in "zyx"], datasets=[
        dict(path=str(k), coordinateTransformations=[dict(type="scale", scale=s)]) for k, s in ((0, [1, 1, 1]), (2, [1, 4, 4]))])]
    record = repair(Source(path), tmp_path / "fixed.zarr")
    assert record["unwritten_chunks"] == 4
    np.testing.assert_array_equal(zarr.open_group(str(tmp_path / "fixed.zarr"), mode="r")["2"][:], pooled)


def small_volume(tmp_path, values, kept, dz=1, fill=0):
    path = tmp_path / "small.zarr"
    group = zarr.open_group(str(path), mode="w")
    data = np.array(values, dtype=np.uint8)[:, None, None]
    group.create_dataset("0", data=data, chunks=(1, 1, 1), fill_value=fill)
    group.create_dataset("2", data=np.array(kept, dtype=np.uint8)[:, None, None])
    group.attrs["multiscales"] = [dict(axes=[dict(name=a) for a in "zyx"], datasets=[
        dict(path=str(i), coordinateTransformations=[dict(type="scale", scale=[z, 1, 1])])
        for i, z in ((0, 1), (2, dz))])]
    return Source(path)


def test_compare_surviving_planes_at_declared_spacing(tmp_path):
    src = small_volume(tmp_path, [10, 30, 60], [20], dz=2)
    result = repair(src, tmp_path / "fixed")
    assert result["largest_difference"] == 0
    assert result["planes_after"] == 3


def test_reject_false_match_at_wrong_spacing(tmp_path):
    src = small_volume(tmp_path, [10, 30, 60], [10], dz=2)
    with pytest.raises(ValueError, match="not made"):
        repair(src, tmp_path / "fixed")


def test_extra_planes_cannot_be_compared_by_broadcasting(tmp_path):
    src = small_volume(tmp_path, [10], [10, 10])
    with pytest.raises(ValueError, match="extra planes"):
        repair(src, tmp_path / "fixed", allow_mismatch=True)


def test_missing_chunk_with_undefined_fill(tmp_path, monkeypatch):
    src = small_volume(tmp_path, [10, 30], [10], fill=None)
    read = src.chunk

    def missing(level, key):
        if key == "0/1.0.0":
            raise FileNotFoundError(key)
        return read(level, key)

    monkeypatch.setattr(src, "chunk", missing)
    with pytest.raises(ValueError, match="fill value"):
        repair(src, tmp_path / "fixed")


def test_check_verifies_repaired_array_depth(tmp_path):
    src = small_volume(tmp_path, [10, 30], [10])
    out = tmp_path / "fixed"
    repair(src, out)
    zarr.open_group(str(out), mode="a")["2"].resize(1, 1, 1)
    assert main(["check", str(out)]) == 1


def test_partial_reserved_during_preflight(tmp_path, monkeypatch):
    src = small_volume(tmp_path, [10, 30], [10])
    partial = tmp_path / "fixed.partial"

    def concurrent_writer(*args):
        partial.mkdir()

    monkeypatch.setattr(import_module("inkdepth.repair"), "agreement", concurrent_writer)
    with pytest.raises(FileExistsError):
        repair(src, tmp_path / "fixed")
    assert partial.is_dir()


@pytest.mark.parametrize("stage", ["create_dataset", "rename"])
def test_failed_repair_can_be_retried(tmp_path, monkeypatch, stage):
    src = small_volume(tmp_path, [10, 30], [10])
    out = tmp_path / "fixed"

    def fail(*args, **kwargs):
        raise OSError("write failure")

    with monkeypatch.context() as patch:
        patch.setattr(zarr.Group if stage == "create_dataset" else type(out), stage, fail)
        with pytest.raises(OSError, match="write failure"):
            repair(src, out)
    assert not (tmp_path / "fixed.partial").exists()
    assert repair(src, out)["planes_after"] == 2


def test_cli_counts_missing_chunks_from_both_levels(tmp_path, monkeypatch, capsys):
    src = small_volume(tmp_path, [0, 30], [0])
    read = Source.chunk

    def missing(self, level, key):
        if level == 2:
            raise FileNotFoundError(key)
        return read(self, level, key)

    monkeypatch.setattr(Source, "chunk", missing)
    assert main(["repair", src.path, str(tmp_path / "fixed")]) == 0
    assert "Unwritten chunks across both levels counted as zeros: 1" in capsys.readouterr().out


def test_large_factor_uses_smaller_repair_tiles(tmp_path, monkeypatch):
    src = small_volume(tmp_path, [10, 30], [10])
    datasets = src.meta(".zattrs")["multiscales"][0]["datasets"]
    datasets[1]["coordinateTransformations"][0]["scale"] = [1, 128, 128]
    src.array(0)["shape"] = [2, 8193, 8193]
    src.array(2)["shape"] = [1, 65, 65]
    src.array(0)["chunks"] = [2, 128, 128]

    def unavailable(*args):
        raise OSError("reached chunk read")

    monkeypatch.setattr(src, "chunk", unavailable)
    with pytest.raises(OSError, match="reached chunk read"):
        repair(src, tmp_path / "fixed", allow_mismatch=True)


def test_repaired_chunks_fit_reader_limit(tmp_path):
    src = small_volume(tmp_path, [10, 30], [10])
    src.array(0).update(shape=[2049, 1, 1], chunks=[2049, 1, 1])
    src.chunk = lambda level, key: np.full(src.array(level)["chunks"], 10, np.uint8)
    out = tmp_path / "fixed"
    repair(src, out)
    assert Source(out).array(2)["shape"] == [2049, 1, 1]
