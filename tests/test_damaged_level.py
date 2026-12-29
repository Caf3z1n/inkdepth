"""A level that keeps only the first planes must never pass for the whole sheet."""
import io
from urllib.error import HTTPError

import numpy as np
import pytest
import zarr
from numcodecs import Blosc

from inkdepth import DepthView, Source, agreement, execute, levels, plan, stored
from inkdepth.cli import main
from inkdepth.pyramid import export_zarr


@pytest.fixture
def damaged(tmp_path):
    base = np.random.default_rng(3).integers(0, 256, (65, 160, 176), dtype=np.uint8)
    pooled = np.rint(base.reshape(65, 40, 4, 44, 4).mean((2, 4))).astype(np.uint8)
    group = zarr.open_group(str(tmp_path / "volume.zarr"), mode="w")
    codec = Blosc(cname="zstd", clevel=1)
    for level, data in ((0, base), (2, pooled[:17])):
        group.create_dataset(str(level), data=data, chunks=(32, 64, 64), compressor=codec)
    group.attrs["multiscales"] = [dict(
        axes=[dict(name=a, type="space") for a in "zyx"],
        datasets=[dict(path=str(k), coordinateTransformations=[dict(type="scale", scale=s)])
                  for k, s in ((0, [1, 1, 1]), (2, [1, 4, 4]))])]
    return tmp_path / "volume.zarr", pooled


def test_check_reports_the_damage(damaged, capsys):
    path, _ = damaged
    assert [r["healthy"] for r in levels(Source(path))] == [True, False]
    assert main(["check", str(path)]) == 1
    assert "level 2: 17 planes stored, 65 expected" in capsys.readouterr().out


def test_damaged_level_is_refused_by_default(damaged):
    with pytest.raises(ValueError, match="depth conflict"):
        plan(Source(damaged[0]), 2, (0, 0, 8, 8))


def test_every_plane_comes_back(damaged):
    path, pooled = damaged
    src = Source(path)
    got = execute(src, plan(src, 2, (5, 7, 20, 30), "xy"))
    np.testing.assert_array_equal(got, pooled[:, 5:25, 7:37])
    view = DepthView(src, intent="xy")
    np.testing.assert_array_equal(view[:, 5:25, 7:37], got)


def test_missing_chunk_is_an_error(damaged):
    path, _ = damaged
    (path / "0" / "1.0.0").unlink()
    src = Source(path)
    with pytest.raises(OSError):
        execute(src, plan(src, 2, (0, 0, 8, 8), "xy"))


def test_export_is_new_and_exact(damaged, tmp_path, capsys):
    path, pooled = damaged
    args = ["export", str(path), str(tmp_path / "out.zarr"), "--depth", "xy", "--roi", "0", "0", "16", "16"]
    assert main(args) == 0
    group = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")
    np.testing.assert_array_equal(group["0"][:], pooled[:, :16, :16])
    assert group.attrs["inkdepth"]["depth_conflict"] is True
    with pytest.raises(SystemExit):
        main(args)


def test_a_key_cannot_leave_the_volume(tmp_path):
    for key in ("../secret", "/absolute", "C:file", "0/..\\x"):
        with pytest.raises(ValueError, match="unsafe key"):
            Source(tmp_path).get(key)


def test_a_level_made_from_other_data_is_reported(damaged, capsys):
    path, pooled = damaged
    fresh = agreement(Source(path), 2, size=16)
    assert fresh["same_data"] and fresh["largest_difference"] == 0
    group = zarr.open_group(str(path), mode="r+")
    group["2"][:] = pooled[2:19]   # the same sheet, two planes deeper
    stale = agreement(Source(path), 2, size=16)
    assert not stale["same_data"] and stale["largest_difference"] > 50
    assert main(["check", "--pixels", str(path)]) == 1
    assert "DOES NOT MATCH" in capsys.readouterr().out


def test_a_download_cut_short_is_never_kept(tmp_path, monkeypatch):
    class Reply(io.BytesIO):
        status, headers = 200, {"Content-Length": "8"}

    replies = [b"half", b"complete"]
    monkeypatch.setattr("inkdepth.pyramid.urlopen", lambda *a, **k: Reply(replies.pop(0)))
    monkeypatch.setattr("inkdepth.pyramid.time.sleep", lambda s: None)
    src = Source("https://example.org/volume.zarr", tmp_path)
    assert src.get("0/0.0.0") == b"complete"
    assert src.get("0/0.0.0") == b"complete" and not replies


@pytest.mark.parametrize("roi", [(40, 0, 1, 1), (0, 43, 1, 2), (0, 0, 0, 1)])
def test_stored_refuses_incomplete_windows(damaged, roi):
    with pytest.raises(ValueError, match="outside"):
        stored(Source(damaged[0]), 2, roi)


@pytest.mark.parametrize("status", [403, 503])
def test_agreement_propagates_read_errors(damaged, monkeypatch, status):
    src = Source(damaged[0])

    def unavailable(level, key):
        raise HTTPError(key, status, "unavailable", {}, None)

    monkeypatch.setattr(src, "chunk", unavailable)
    with pytest.raises(HTTPError):
        agreement(src, 2, tries=1)


def test_missing_metadata_is_not_blank_papyrus(damaged, monkeypatch):
    src = Source(damaged[0])
    read = src.array

    def missing(level):
        if level == 0:
            raise FileNotFoundError("metadata")
        return read(level)

    monkeypatch.setattr(src, "array", missing)
    with pytest.raises(FileNotFoundError):
        agreement(src, 2, tries=1)


def test_independent_roundoff_on_xy_scales(damaged):
    src = Source(damaged[0])
    datasets = src.meta(".zattrs")["multiscales"][0]["datasets"]
    datasets[1]["coordinateTransformations"][0]["scale"][1] = 4.000000000000001
    assert plan(src, 2, (0, 0, 1, 1), "xy").declared_zyx == (1, 4, 4)


def test_check_handles_malformed_axes(damaged, capsys):
    path, _ = damaged
    group = zarr.open_group(str(path), mode="a")
    attrs = group.attrs["multiscales"]
    attrs[0]["axes"] = None
    group.attrs["multiscales"] = attrs
    with pytest.raises(SystemExit) as exc:
        main(["check", str(path)])
    assert exc.value.code == 2
    assert "inkdepth:" in capsys.readouterr().err


def test_exported_chunks_fit_reader_limit(damaged, tmp_path):
    src = Source(damaged[0])
    src.array(0).update(shape=[2049, 160, 176], chunks=[2049, 1, 1])
    src.chunk = lambda level, key: np.full(src.array(level)["chunks"], 7, np.uint8)
    request = plan(src, 2, (0, 0, 1, 1), "xy")

    export_zarr(tmp_path / "window", execute(src, request), request, "synthetic")
    assert Source(tmp_path / "window").array(0)["shape"] == [2049, 1, 1]


def test_stored_enforces_read_budget(damaged, monkeypatch):
    src = Source(damaged[0])
    src.array(2).update(shape=[129, 1024, 1024], chunks=[1, 1024, 1024])
    monkeypatch.setattr("inkdepth.pyramid._region", lambda *args: pytest.fail("oversized read"))
    with pytest.raises(ValueError, match="too large"):
        stored(src, 2, (0, 0, 1024, 1024))


def test_scale_ratio_overflow_rejected(damaged):
    src = Source(damaged[0])
    datasets = src.meta(".zattrs")["multiscales"][0]["datasets"]
    datasets[0]["coordinateTransformations"][0]["scale"][0] = 1e-300
    datasets[1]["coordinateTransformations"][0]["scale"][0] = 1e300
    with pytest.raises(ValueError, match="scale"):
        plan(src, 2, (0, 0, 1, 1), "xy")


def test_local_edits_visible_to_new_source(damaged, tmp_path):
    path, _ = damaged
    cache = tmp_path / "cache"

    def read():
        return stored(Source(path, cache), 2, (0, 0, 1, 1))[0, 0, 0]

    changed = int(read()) ^ 64
    zarr.open_group(str(path), mode="a")["2"][0, 0, 0] = changed
    assert read() == changed


def test_empty_dataset_list_is_not_healthy(damaged):
    path, _ = damaged
    group = zarr.open_group(str(path), mode="a")
    attrs = group.attrs["multiscales"]
    attrs[0]["datasets"] = []
    group.attrs["multiscales"] = attrs
    with pytest.raises(SystemExit) as exc:
        main(["check", str(path)])
    assert exc.value.code == 2


@pytest.mark.parametrize("command", ["repair", "export"])
def test_output_cannot_modify_input_group(damaged, command):
    path, _ = damaged
    out = path / "nested"
    args = [command, str(path), str(out), "--depth", "xy"]
    if command == "export":
        args += ["--roi", "0", "0", "1", "1"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert not out.exists()
