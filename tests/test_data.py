import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from inspectline import data


def png(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def img(seed: int, h: int = 8, w: int = 8) -> bytes:
    rng = np.random.default_rng(seed)
    return png(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def mask(h: int = 8, w: int = 8) -> bytes:
    m = np.zeros((h, w), np.uint8)
    m[2:4, 2:4] = 255
    return png(m)


def sample(fp, split, defect="good", mask_path=None, category="carpet"):
    s = {"filepath": fp, "split": split, "category": {"label": category}, "defect": {"label": defect}}
    if mask_path:
        s["defect_mask"] = {"mask_path": mask_path}
    return s


class FakeHub:
    """Serves files by repo path; records every requested URL."""

    def __init__(self, samples, files):
        self.files = dict(files)
        self.files["samples.json"] = json.dumps({"samples": samples}).encode()
        self.requested = []
        self.fail_after = None  # raise RuntimeError mid-stream on the n-th asset request

    def __call__(self, url):
        self.requested.append(url)
        path = url.split(f"/resolve/{data.REVISION}/", 1)[1]
        body = self.files[path]
        n_assets = sum(1 for u in self.requested if not u.endswith("samples.json"))
        if self.fail_after is not None and n_assets > self.fail_after:
            yield body[:5]
            raise RuntimeError("simulated interruption")
        yield body


def basic_hub():
    samples = [sample(f"data/tr/{i}.png", "train") for i in range(5)]
    samples += [
        sample("data/te/good.png", "test"),
        sample("data/te/bad.png", "test", "cut", "masks/bad_mask.png"),
        sample("data/other.png", "train", category="bottle"),
    ]
    files = {f"data/tr/{i}.png": img(i) for i in range(5)}
    files.update({"data/te/good.png": img(100), "data/te/bad.png": img(101), "masks/bad_mask.png": mask()})
    return FakeHub(samples, files)


def read_csv(p: Path):
    import csv

    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def test_split_five(tmp_path):
    hub = basic_hub()
    data.prepare(tmp_path, fetch=hub)
    rows = read_csv(tmp_path / "train.csv")
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)
    ids = [f"data/tr/{i}.png" for i in range(5)]
    first = min(ids, key=lambda i: (hashlib.sha256(f"42:{i}".encode()).hexdigest(), i))
    assert {r["id"]: r["split"] for r in rows} == {i: ("val" if i == first else "train") for i in ids}
    assert list(rows[0]) == ["id", "category", "split", "defect", "image", "mask", "sha256"]
    raw = (tmp_path / "train.csv").read_bytes()
    assert b"\r\n" not in raw and not raw.startswith(b"#")


def test_good_mask_is_zero(tmp_path):
    data.prepare(tmp_path, fetch=basic_hub())
    rows = {r["id"]: r for r in read_csv(tmp_path / "test.csv")}
    rgb, m = data.read_sample(tmp_path, rows["data/te/good.png"])
    assert rgb.shape == (8, 8, 3) and rgb.dtype == np.uint8
    assert m.shape == (8, 8) and m.dtype == bool and not m.any()
    _, m2 = data.read_sample(tmp_path, rows["data/te/bad.png"])
    assert m2.sum() == 4


def test_missing_mask(tmp_path):
    hub = basic_hub()
    hub.files["samples.json"] = json.dumps(
        {"samples": [sample("data/tr/0.png", "train"), sample("data/te/bad.png", "test", "cut")]}
    ).encode()
    with pytest.raises(ValueError, match="data/te/bad.png"):
        data.prepare(tmp_path, fetch=hub)


def test_mask_size_mismatch(tmp_path):
    hub = basic_hub()
    hub.files["masks/bad_mask.png"] = mask(9, 8)
    with pytest.raises(ValueError, match="data/te/bad.png"):
        data.prepare(tmp_path, fetch=hub)


def test_cross_split_duplicate(tmp_path):
    hub = basic_hub()
    hub.files["data/te/good.png"] = hub.files["data/tr/3.png"]
    with pytest.raises(ValueError, match="data/te/good.png"):
        data.prepare(tmp_path, fetch=hub)


def test_train_only_fetch(tmp_path):
    hub = basic_hub()
    out = data.prepare(tmp_path, train_only=True, fetch=hub)
    assert not any("/te/" in u or "mask" in u for u in hub.requested)
    assert not any("other.png" in u for u in hub.requested)
    assert not (tmp_path / "test.csv").exists()
    assert out["n_images"] == 5 and out["n_masks"] == 0


def test_rejects_unsafe_paths(tmp_path):
    for bad in ("/abs.png", "../x.png", "data/../../x.png"):
        hub = basic_hub()
        hub.files["samples.json"] = json.dumps({"samples": [sample(bad, "train")]}).encode()
        with pytest.raises(ValueError, match="unsafe"):
            data.prepare(tmp_path, fetch=hub)


def test_gray_and_rgba_decode():
    gray = png(np.full((5, 6), 77, np.uint8))
    rgba = png(np.dstack([np.full((5, 6), v, np.uint8) for v in (10, 20, 30, 255)]))  # BGRA
    g = data.read_rgb(gray)
    a = data.read_rgb(rgba)
    assert g.shape == (5, 6, 3) and g.dtype == np.uint8 and (g == 77).all()
    assert a.shape == (5, 6, 3) and a[0, 0].tolist() == [30, 20, 10]
    with pytest.raises(ValueError):
        data.read_rgb(b"not an image")


def test_prepare_resume_after_interrupt(tmp_path):
    hub = basic_hub()
    hub.fail_after = 2
    with pytest.raises(RuntimeError):
        data.prepare(tmp_path, fetch=hub)
    assets = tmp_path / "assets"
    finished = [p for p in assets.rglob("*.png")]
    assert len(finished) == 2
    for p in finished:  # nothing truncated under a final name
        assert data.read_rgb(p.read_bytes()).shape == (8, 8, 3)
    hub.fail_after = None
    hub.requested.clear()
    out = data.prepare(tmp_path, fetch=hub)
    refetched = [u for u in hub.requested if not u.endswith("samples.json")]
    assert len(refetched) == out["n_images"] + out["n_masks"] - 2
    assert not list(assets.rglob("*.part"))


def test_retries_transient(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(data.time, "sleep", waits.append)
    hub = basic_hub()
    calls = {"n": 0}

    def flaky(url):
        if url.endswith("data/tr/0.png") and calls["n"] < 2:
            calls["n"] += 1
            raise ConnectionError("reset")
        return hub(url)

    data.prepare(tmp_path, train_only=True, fetch=flaky)
    assert waits == [1, 2]
