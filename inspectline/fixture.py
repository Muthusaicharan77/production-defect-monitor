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
