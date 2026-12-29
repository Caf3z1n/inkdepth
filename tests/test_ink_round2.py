"""Offline regression checks for the second ink experiment. No model or scans required."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def two(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import ink_depth_round2

    return ink_depth_round2


def test_score_uses_exact_paired_tile_resamples(two, tmp_path, capsys):
    # Rare supervised pixels can share a quantile bin despite different scores.
    truth = np.full((12, 32, 32), -1, np.int8)
    truth[:, 0, :2] = [0, 1]
    full = np.zeros_like(truth, dtype=float)
    full[:, 0, :2] = np.arange(1, 25).reshape(12, 2)
    cut = full.copy()
    cut[::2, 0, 1] -= 1  # tied with the blank on half the tiles
    item = {"name": "example", "inputs": ["full", "cut"]}
    (tmp_path / "plan.json").write_text(json.dumps([item]))
    np.savez(tmp_path / "example.npz", truth=truth, learn=12, full=full, cut=cut)

    two.score(tmp_path)
    text = capsys.readouterr().out
    rng = np.random.default_rng(0)
    draws = rng.multinomial(12, np.ones(12) / 12, 2000)
    ids = np.repeat(np.tile(np.arange(12), len(draws)), draws.ravel()).reshape(-1, 12)

    def direct(s):
        diff = s[ids, 0, 1][:, :, None] - s[ids, 0, 0][:, None, :]
        return ((diff > 0) + 0.5 * (diff == 0)).mean((1, 2))

    lo, hi = np.percentile(direct(full) - direct(cut), (2.5, 97.5))
    assert "full 0.542" in text
    assert f"full - cut +0.021 [{lo:+.3f}, {hi:+.3f}]" in text


def test_too_few_readable_tiles_skip_training(two, monkeypatch, tmp_path, capsys):
    class Source:
        def array(self, level):
            return {"shape": (109, 128, 128 * 40)}

    lab = np.zeros((32, 32 * 40), np.int8)
    lab[:8] = 1
    monkeypatch.setattr(two, "Source", lambda *args: Source())
    monkeypatch.setattr(two, "official", lambda *args: lab)
    monkeypatch.setattr(two, "read", lambda *args: [{"label": lab, "full": np.ones((27, 1, 1))}] * 11)
    monkeypatch.setattr(two.one, "train", lambda *args: pytest.fail("training called"))
    two.run(tmp_path, {"name": "example", "volume": "", "kind": "official", "inputs": ["full"]})
    assert "not trained" in capsys.readouterr().out
    assert not (tmp_path / "example.npz").exists()


def test_official_masks_cannot_broadcast(two, monkeypatch):
    arrays = iter([np.ones((2, 3)), np.ones((1, 3))])
    monkeypatch.setattr(two, "shard", lambda *args: next(arrays))
    with pytest.raises(ValueError, match="grid"):
        two.official({"ink": ""})


def test_shard_crops_edge_and_checks_index(two, monkeypatch):
    config = {
        "chunk_shape": [2, 2],
        "index_location": "end",
        "codecs": [{"name": "bytes"}, {"name": "blosc"}],
        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
    }
    meta = {
        "shape": [2, 3],
        "dimension_names": ["y", "x"],
        "data_type": "uint8",
        "fill_value": 0,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
        "codecs": [{"name": "sharding_indexed", "configuration": config}],
    }
    assert two.crc32c(b"123456789") == 0xE3069283
    block = two.blosc.compress(bytes([1, 2, 3, 4]), b"zstd", 3)
    index = np.array([0, len(block)], dtype="<u8").tobytes() + b"\xff" * 16
    shard = block + index + two.crc32c(index).to_bytes(4, "little")
    header = json.dumps(meta).encode()
    blobs = iter([header, shard, header, b"\xff" * 32 + bytes(4)])
    monkeypatch.setattr(two, "urlopen", lambda *args, **kwargs: io.BytesIO(next(blobs)))
    np.testing.assert_array_equal(two.shard("", 4), [[1, 2, 0], [3, 4, 0]])
    with pytest.raises(ValueError, match="index"):
        two.shard("", 4)


def test_separate_sides_layers_and_normalisation(two, monkeypatch):
    lab = np.zeros((32, 32 * 40), np.int8)
    lab[:8] = 1
    for kind in ("official", "map", "swapped"):
        learn, test, *_ = two.split(lab, {"kind": kind}, 40 * 128)
        left, right = (test, learn) if kind == "swapped" else (learn, test)
        assert max(left)[1] + 2 < min(right)[1]
    data = np.arange(1, 119, dtype=np.uint8)[:, None, None]
    monkeypatch.setattr(two, "stored", lambda *args: data)
    (tile,) = two.read(None, lab, [(0, 0)], 1, np.random.default_rng(0))
    np.testing.assert_array_equal(tile["cut"], data[:27])
    np.testing.assert_array_equal(tile["middle"], data[45:72])
    np.testing.assert_array_equal(tile["full"].ravel(), np.arange(2, 108, 4))
    pair = np.stack([tile["cut"], tile["middle"]])
    np.testing.assert_array_equal(two.one.ready(pair)[0], two.one.ready(pair[:1])[0])


def test_plan_continues_after_round_one(two, tmp_path, monkeypatch):
    segments = sorted(
        (f"PHerc0009B/segments/{n}" for n in range(5)),
        key=lambda s: hashlib.sha256(("ink" + s).encode()).hexdigest(),
    )
    volumes = [s + "/surface-volumes/2.4um-volume-1.zarr" for s in segments]
    first = tmp_path / "first.json"
    first.write_text(json.dumps([{"scroll": "PHerc0009B", "volume": volumes[1], "ink": "prior"}]))

    class Source:
        def __init__(self, url):
            self.depth = 17 if url.endswith(volumes[2]) else 109

        def array(self, level):
            return {"shape": (self.depth, 128, 128)}

    monkeypatch.setattr(two, "Source", Source)
    monkeypatch.setattr(two, "volumes", lambda pool: volumes)
    monkeypatch.setattr(two, "folders", lambda prefix: [])
    monkeypatch.setattr(two.one, "listing", lambda prefix: ["ink.tif"])
    monkeypatch.setattr(two.one, "load_map", lambda key: np.full((8, 8), 255))
    two.make_plan(tmp_path, first)
    sites = json.loads((tmp_path / "plan.json").read_text())
    assert [s["volume"] for s in sites] == [volumes[i] for i in (1, 3, 4)]
