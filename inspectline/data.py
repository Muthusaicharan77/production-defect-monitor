"""Pinned MVTec AD mirror: download, validate and split into deterministic manifests.

Source: huggingface.co/datasets/Voxel51/mvtec-ad at a fixed revision (CC BY-NC-SA 4.0).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

import cv2
import numpy as np

REVISION = "30a183a3b96e3aef953f230784b123b719b09d97"
REPO_URL = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve"
CATEGORIES = ("carpet", "grid", "leather", "tile")
COLUMNS = ["id", "category", "split", "defect", "image", "mask", "sha256"]
RETRY_WAITS = (1, 2, 4)
TRANSIENT = (urllib.error.URLError, ConnectionError, TimeoutError)

Fetch = Callable[[str], Iterable[bytes]]


def url_for(path: str) -> str:
    return f"{REPO_URL}/{REVISION}/{path}"


def http_fetch(url: str, chunk: int = 1 << 20) -> Iterable[bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "inspectline/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        while True:
            b = r.read(chunk)
            if not b:
                return
            yield b


def _safe_rel(path: str) -> PurePosixPath:
    p = PurePosixPath(path)
    if not path or p.is_absolute() or ".." in p.parts or "\\" in path:
        raise ValueError(f"unsafe path in manifest: {path!r}")
    return p


def _download(fetch: Fetch, rel: str, dest: Path) -> None:
    """Stream to dest.part and rename; a file under its final name is always complete."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            with open(part, "wb") as f:
                for b in fetch(url_for(rel)):
                    f.write(b)
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, dest)
            return
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == len(RETRY_WAITS):
                raise
        except TRANSIENT:
            if attempt == len(RETRY_WAITS):
                raise
        finally:
            if part.exists() and not dest.exists():
                part.unlink()
        time.sleep(RETRY_WAITS[attempt])


def read_rgb(src: bytes | Path) -> np.ndarray:
    """Decode any PNG/JPEG to HxWx3 uint8 RGB (gray and RGBA included)."""
    raw = src.read_bytes() if isinstance(src, Path) else src
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("could not decode image")
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    if a.shape[2] == 4:
        return cv2.cvtColor(a, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    m = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"could not decode mask {path}")
    return m > 0


def read_sample(root: Path, row: dict) -> tuple[np.ndarray, np.ndarray]:
    rgb = read_rgb(Path(root) / row["image"])
    if row["mask"]:
        m = read_mask(Path(root) / row["mask"])
    else:
        m = np.zeros(rgb.shape[:2], bool)
    return rgb, m


def load_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def _split_key(fp: str) -> tuple[str, str]:
    return hashlib.sha256(f"42:{fp}".encode()).hexdigest(), fp


def _write_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["id"]):
            w.writerow({k: r[k] for k in COLUMNS})
    os.replace(tmp, path)


def prepare(root: Path, train_only: bool = False, fetch: Fetch | None = None) -> dict:
    fetch = fetch or http_fetch
    root = Path(root)
    t0 = time.time()
    assets = root / "assets"
    manifest = assets / "samples.json"
    _download(fetch, "samples.json", manifest)
    samples = json.loads(manifest.read_text())["samples"]

    chosen = [
        s for s in samples
        if s["category"]["label"] in CATEGORIES and (s["split"] == "train" or not train_only)
    ]
    for s in chosen:  # validate every path before any asset request
        _safe_rel(s["filepath"])
        if s.get("defect_mask"):
            _safe_rel(s["defect_mask"]["mask_path"])

    rows, payload, n_masks = [], 0, 0
    for s in sorted(chosen, key=lambda s: s["filepath"]):
        fp, defect = s["filepath"], s["defect"]["label"]
        _download(fetch, fp, assets / fp)
        img_path = assets / fp
        raw = img_path.read_bytes()
        payload += len(raw)
        rgb = read_rgb(raw)
        mask_rel = ""
        if defect != "good":
            mp = (s.get("defect_mask") or {}).get("mask_path")
            if not mp:
                raise ValueError(f"defective sample without mask: {fp}")
            _download(fetch, mp, assets / mp)
            m = read_mask(assets / mp)
            payload += (assets / mp).stat().st_size
            if m.shape != rgb.shape[:2]:
                raise ValueError(f"mask size {m.shape} != image size {rgb.shape[:2]} for {fp}")
            mask_rel = f"assets/{mp}"
            n_masks += 1
        rows.append({
            "id": fp, "category": s["category"]["label"], "split": s["split"], "defect": defect,
            "image": f"assets/{fp}", "mask": mask_rel, "sha256": hashlib.sha256(raw).hexdigest(),
        })

    for cat in CATEGORIES:  # deterministic 1-in-5 validation split of the official train set
        tr = sorted((r for r in rows if r["category"] == cat and r["split"] == "train"),
                    key=lambda r: _split_key(r["id"]))
        for r in tr[: len(tr) // 5]:
            r["split"] = "val"

    seen: dict[str, dict] = {}
    for r in rows:
        prev = seen.get(r["sha256"])
        if prev is not None and prev["split"] != r["split"]:
            raise ValueError(f"same image in {prev['split']} and {r['split']}: {prev['id']} / {r['id']}")
        seen.setdefault(r["sha256"], r)

    root.mkdir(parents=True, exist_ok=True)
    _write_csv(root / "train.csv", [r for r in rows if r["split"] in ("train", "val")])
    if not train_only:
        _write_csv(root / "test.csv", [r for r in rows if r["split"] == "test"])

    counts: dict = {}
    for r in rows:
        counts.setdefault(r["category"], {}).setdefault(r["split"], 0)
        counts[r["category"]][r["split"]] += 1
    out = {
        "revision": REVISION, "train_only": train_only, "counts": counts,
        "n_images": len(rows), "n_masks": n_masks, "payload_bytes": payload,
        "seconds": round(time.time() - t0, 1),
    }
    (root / "prepare.json").write_text(json.dumps(out, indent=2) + "\n")
    return out
