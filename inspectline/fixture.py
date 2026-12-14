"""Independently generated images (no dataset pixels) for tests, CI and the demo."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .data import COLUMNS


def checkerboard(lo: int, hi: int, size: int = 256, cell: int = 8) -> np.ndarray:
    """Gray checkerboard as HxWx3 uint8 RGB with cells of `cell` px."""
    yy, xx = np.indices((size, size))
    board = np.where(((yy // cell) + (xx // cell)) % 2 == 0, lo, hi).astype(np.uint8)
    return np.repeat(board[:, :, None], 3, axis=2)


def write_train_fixture(root: Path) -> None:
    """One 'carpet' category: ids 0-7 train, 8-9 val, cells 96+i / 128+i (spec T3)."""
    root = Path(root)
    d = root / "assets" / "fixture"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(10):
        rgb = checkerboard(96 + i, 128 + i)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        raw = buf.tobytes()
        (d / f"{i}.png").write_bytes(raw)
        rows.append({
            "id": f"fixture/{i}.png", "category": "carpet", "split": "train" if i < 8 else "val",
            "defect": "good", "image": f"assets/fixture/{i}.png", "mask": "",
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    with open(root / "train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["id"]))


def _write_png(path: Path, arr: np.ndarray) -> bytes:
    img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr
    ok, buf = cv2.imencode(".png", img)
    assert ok
    raw = buf.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def write_eval_fixture(root: Path) -> None:
    """One 'carpet' category for assessment tests: 8 train, 20 val, 4 good + 4 'cut' test images."""
    root = Path(root)
    d = root / "assets" / "evalfix"
    rows = []

    def add(i, split, defect, rgb, mask=None):
        raw = _write_png(d / f"{i}.png", rgb)
        mrel = ""
        if mask is not None:
            _write_png(d / f"{i}_mask.png", (mask * 255).astype(np.uint8))
            mrel = f"assets/evalfix/{i}_mask.png"
        rows.append({"id": f"evalfix/{i}.png", "category": "carpet", "split": split, "defect": defect,
                     "image": f"assets/evalfix/{i}.png", "mask": mrel,
                     "sha256": hashlib.sha256(raw).hexdigest()})

    for i in range(28):
        add(i, "train" if i < 8 else "val", "good", checkerboard(96 + i % 9, 128 + i % 11))
    for i in range(28, 32):
        add(i, "test", "good", checkerboard(97 + i % 5, 129 + i % 7))
    for i in range(32, 36):
        rgb = checkerboard(96 + i % 5, 128 + i % 7)
        m = np.zeros((256, 256), np.uint8)
        y, x = 20 * (i - 31), 30 + 10 * (i - 32)
        m[y:y + 12, x:x + 40] = 1
        rgb[m.astype(bool)] = 20
        add(i, "test", "cut", rgb, m)
    for name, split in (("train.csv", ("train", "val")), ("test.csv", ("test",))):
        with open(root / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(sorted((r for r in rows if r["split"] in split), key=lambda r: r["id"]))


def service_fixture() -> tuple[dict, list[bytes], list[bytes]]:
    """Reference bundle and replay images for the service demo (spec T8).

    Reference: 40 identical normal rows (20 train, 20 val) from a 96/128 checkerboard with the
    normalized embedding [1, 0, ..., 0] and an all-zero probability map. Replay: 20 clean and 20
    bright (+40) copies of the same board, so the clean window scores exactly 0.
    """
    from .drift import fit_reference, luminance_stats, perturb

    board = checkerboard(96, 128)
    emb = np.zeros(512, np.float32)
    emb[0] = 1.0
    rows = [{"id": f"fixture-{i:02d}", "stats": luminance_stats(board), "embedding": emb} for i in range(40)]
    ref = fit_reference(rows[:20], rows[20:])
    bundle = {"categories": {"carpet": {"checkpoint": "", "sha256": "fixture", "image_threshold": 0.5,
                                        "pixel_cutoff": 0.5, "drift": ref}}}

    def enc(rgb):
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        return buf.tobytes()

    clean = [enc(board) for _ in range(20)]
    bright = [enc(perturb(board, "bright", f"replay-{i}")) for i in range(20)]
    return bundle, clean, bright
